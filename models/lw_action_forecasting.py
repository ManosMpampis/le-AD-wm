"""Forecast several normal continuations of a history, then score what happened.

Each randomly initialized row of the trainable embedding table is one possible
way to continue a whole crop. The same row can produce different trajectories
in different histories. No physical meaning or order is assigned to the rows.
For example, when two continuations recur, a code that predicts a rise better
gets more of the gradient from rises. The prior learns how often this happens
given the history. See check_learned_actions in tests/check_action_forecasting.py.

K is a capacity choice. Try 1, 2, 4, ... on the same frozen features and compare
validation prediction loss, action_usage_* and whether forecasts actually differ.
With one code its embedding just contributes a constant to every query.

forecast(history) needs only raw history. The prior predicts action frequencies
from that history. A code plus horizon positions queries historical keys and
values. A shared residual head maps each answer back to the encoder space.
Training uses all K candidates and an independently encoded target. See
losses/lw_action_forecasting.py for the exact marginal objective.

score_details(window) also explains the decision. With E the full trajectory
cost, the default mixture score is -log sum_k prior[k] exp(-E[k]). It equals
posterior-weighted mismatch plus KL(posterior || prior). The other modes keep
one explanation and charge E[k] - log prior[k], using the ORIGINAL prior.

  mixture   integrate all codes (default)
  map       choose the best of all codes
  top_k     decode only the most probable codes given history, then choose one
  cem       use a bounded cross-entropy search over the learned code vectors

CEM uses the observed target to rank proposals. This is retrospective search,
without executing controls. It can miss the best code. For a small table the
exact parallel calculation is usually simpler. Change search settings before
calibration and recalibrate whenever they change. All modes score only the
target span. The shared encoder may look ahead within that span, so treat
these as delayed scores for a completed window.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

from losses.lw_action_forecasting import log_joint, token_costs
from models.blocks import CrossAttention
from models.lw_guided_forecasting import ForecastingEngine
from models.scoring import evaluation_mode


def _positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class ActionPredictor(nn.Module):
    """Share the history projections across all requested action IDs."""

    def __init__(self, dim, num_actions, action_dim, width, num_heads, horizon_bins, dropout):
        super().__init__()
        if width % _positive("num_heads", num_heads):
            raise ValueError("width must be divisible by num_heads")
        self.codes = nn.Embedding(num_actions, action_dim)
        self.prior = nn.Sequential(nn.Linear(2 * dim, width), nn.GELU(),
                                   nn.Linear(width, num_actions))
        self.horizon = nn.Parameter(0.05 * torch.randn(1, width, horizon_bins))
        self.to_query = nn.Linear(action_dim, width)
        self.key = nn.Conv1d(dim, width, 1)
        self.value = nn.Conv1d(dim, width, 1)
        self.attention = CrossAttention(num_heads=num_heads, dropout=dropout,
                                        position_encoding="sinusoidal", position_on="key")
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                  nn.GELU(), nn.Linear(2 * width, dim))

    def prepare(self, history, steps):
        last = history[..., -1]
        logits = self.prior(torch.cat((history.mean(-1), last), dim=1))
        # Interpolate learned positions to support different evaluation lengths.
        positions = F.interpolate(self.horizon, size=steps, mode="linear", align_corners=False)
        return logits, (last, self.key(history), self.value(history), positions)

    def forward(self, memory, ids):
        """Decode [B,M] candidate IDs to [B,M,D,T] in one attention call."""
        last, key, value, positions = memory
        codes = self.to_query(self.codes(ids))
        q = codes.unsqueeze(2) + positions.transpose(1, 2).to(codes.dtype)
        # Only the query axis is flattened. Actions never attend to each other.
        query = q.flatten(1, 2).transpose(1, 2)
        read = self.attention(query, key, value).transpose(1, 2).reshape_as(q)
        delta = self.head(q + read).transpose(2, 3)
        return last[:, None, :, None] + delta


class ActionForecastingLeWM(nn.Module):
    """One shared encoder, one discrete action per future, no action labels."""

    def __init__(self, encoder, backbone=None, freeze_backbone=False, freeze_encoder=False,
                 context_crop=1, target_crop=1, num_actions=4, action_dim=8, width=32,
                 num_heads=4, horizon_bins=32, dropout=0.0, sigma=1.0,
                 score_mode="mixture", top_k=1, cem=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else nn.Identity()
        self.encoder = encoder
        self.backbone_frozen, self.encoder_frozen = freeze_backbone, freeze_encoder
        self.backbone.requires_grad_(not freeze_backbone)
        self.encoder.requires_grad_(not freeze_encoder)
        self.total_stride = getattr(self.backbone, "total_stride", 1) * encoder.total_stride
        self.engine = ForecastingEngine(self.total_stride, context_crop, target_crop)
        self.anti_collapse = "sigreg"
        self.num_actions = _positive("num_actions", num_actions)
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite")
        self.sigma = float(sigma)
        if score_mode not in ("mixture", "map", "top_k", "cem"):
            raise ValueError("score_mode must be mixture, map, top_k or cem")
        self.score_mode = score_mode
        self.top_k = _positive("top_k", top_k)
        if score_mode == "top_k" and self.top_k > num_actions:
            raise ValueError("top_k exceeds num_actions")
        search = dict(samples=8, iterations=3, elites=2, seed=4)
        if set(cem or {}) - search.keys():
            raise ValueError("unknown CEM setting")
        search.update(cem or {})
        for name in ("samples", "iterations", "elites"):
            _positive(name, search[name])
        if search["elites"] > search["samples"] or type(search["seed"]) is not int:
            raise ValueError("CEM needs elites <= samples and an integer seed")
        self.cem = search
        self.predictor = ActionPredictor(
            encoder.output_dims, num_actions, _positive("action_dim", action_dim),
            _positive("width", width), num_heads, _positive("horizon_bins", horizon_bins), dropout,
        )
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        if self.encoder_frozen:
            self.encoder.eval()
        return self

    def validate_window(self, window):
        return self.engine.raw_crops(window)

    def score_length(self, window):
        _, (start, end) = self.validate_window(window)
        return end - start

    def _prepare(self, history):
        group = self.total_stride * self.engine.context
        if not history.size(-1) or history.size(-1) % group:
            raise ValueError(f"history length must be a positive multiple of {group}")
        steps = history.size(-1) // group * self.engine.target
        h = self.encoder(self.backbone(history))
        logits, memory = self.predictor.prepare(h, steps)
        return h, logits, memory

    def _all_ids(self, logits):
        return torch.arange(self.num_actions, device=logits.device).expand_as(logits)

    def forecast(self, history):
        """Return all trajectories before observing the target. Use eval() for inference."""
        h, logits, memory = self._prepare(history)
        return {"known_latents": h, "action_logits": logits, "sigma": self.sigma,
                "predicted": self.predictor(memory, self._all_ids(logits))}

    def forward(self, x):
        _, (split, _) = self.validate_window(x.size(-1))
        outputs = self.forecast(x[..., :split])
        target = self.encoder(self.backbone(x[..., split:]))
        return dict(outputs, unknown_latents=target, latents=target)

    def fit(self, x):
        return self(x)

    def _cem_candidates(self, memory, log_prior, target):
        """Fit a diagonal Gaussian to elite embeddings, sampling only real codes.

        Start from the history prior and always try its argmax. Gumbel ranking
        samples without replacement. Shared seeded noise makes a window's search
        independent of batch position and replay order. Each decoder call sees
        only fresh IDs. The proposal never replaces the prior in the objective.
        """
        cfg = self.cem
        codes = self.predictor.codes.weight.float()
        generator = torch.Generator(device=codes.device).manual_seed(cfg["seed"])
        seen = torch.zeros_like(log_prior, dtype=torch.bool)
        proposal = log_prior
        ids_so_far, costs_so_far = [], []
        remaining = self.num_actions
        for step in range(cfg["iterations"]):
            count = min(cfg["samples"], remaining)
            noise = torch.empty(self.num_actions, device=codes.device).exponential_(generator=generator)
            ranks = (proposal - noise.log()).masked_fill(seen, -torch.inf)
            if step == 0:
                ranks.scatter_(1, log_prior.argmax(-1, keepdim=True), torch.inf)
            ids = ranks.topk(count, dim=1).indices
            seen.scatter_(1, ids, True)
            ids_so_far.append(ids)
            costs_so_far.append(token_costs(self.predictor(memory, ids), target, self.sigma))
            remaining -= count
            if not remaining or step + 1 == cfg["iterations"]:
                break

            tried = torch.cat(ids_so_far, dim=1)
            joint = log_joint(log_prior.gather(1, tried), torch.cat(costs_so_far, dim=1))
            elite_ids = tried.gather(1, joint.topk(cfg["elites"], dim=1).indices)
            elite = codes[elite_ids]
            # A variance floor keeps even a single elite from collapsing the search.
            variance = elite.var(1, unbiased=False) + 0.1 * codes.var(0, unbiased=False) + 1e-6
            distance = (codes[None] - elite.mean(1, keepdim=True)).square() / variance[:, None]
            proposal = log_prior - 0.5 * distance.sum(-1)
        return torch.cat(ids_so_far, dim=1), torch.cat(costs_so_far, dim=1)

    def score_details(self, x):
        """Return candidate IDs, full prior, scores and the winning explanation.

        In mixture mode weights are the posterior. In the three single-action
        modes they are one-hot on the best evaluated joint probability. Both
        the weights and candidate_ids share the same order. best_action is
        the original code ID. Scores sum to window_score over raw target time.
        """
        with evaluation_mode(self):
            _, (split, _) = self.validate_window(x.size(-1))
            _, logits, memory = self._prepare(x[..., :split])
            log_prior = logits.float().log_softmax(-1)
            target = self.encoder(self.backbone(x[..., split:]))
            if self.score_mode == "cem":
                ids, costs = self._cem_candidates(memory, log_prior, target)
            else:
                ids = (log_prior.topk(self.top_k, dim=1).indices
                       if self.score_mode == "top_k" else self._all_ids(logits))
                costs = token_costs(self.predictor(memory, ids), target, self.sigma)

            selected_prior = log_prior.gather(1, ids)
            joint = log_joint(selected_prior, costs)
            best = joint.argmax(-1, keepdim=True)
            if self.score_mode == "mixture":
                log_r = joint.log_softmax(-1)
                weights = log_r.exp()
                surprise = (weights * (log_r - selected_prior)).sum(-1)
                # Incremental negative log evidence, conditioning only on
                # earlier target tokens. This avoids subtracting large totals.
                previous = F.pad(costs.cumsum(-1)[..., :-1], (1, 0))
                log_before = (selected_prior[..., None] - previous).log_softmax(1)
                tokens = -(log_before - costs).logsumexp(1)
            else:
                weights = torch.zeros_like(joint).scatter_(1, best, 1.)
                surprise = -selected_prior.gather(1, best).squeeze(1)
                # The selected code explains the whole crop. Spread its one
                # prior penalty evenly, without charging it again at each token.
                tokens = (weights[..., None] * costs).sum(1) + surprise[:, None] / costs.size(-1)
            mismatch = (weights * costs.sum(-1)).sum(-1)
            # Preserve total surprise when expanding tokens back to raw time.
            scores = tokens.repeat_interleave(self.total_stride, dim=-1) / self.total_stride
            return {"scores": scores, "window_score": mismatch + surprise,
                    "mismatch": mismatch, "action_surprise": surprise,
                    "prior": log_prior.exp(), "candidate_ids": ids, "weights": weights,
                    "best_action": ids.gather(1, best).squeeze(1)}

    def score(self, x):
        return self.score_details(x)["scores"]
