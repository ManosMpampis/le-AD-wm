"""CPU checks for history-only forecasting, action search, loss and CLI replay."""

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from check_training_workflow import FINAL, ROOT, cli, fixture, load, write_config
from losses.lw_action_forecasting import ActionForecastingLoss, log_joint, token_costs
from models.builders import get_model
from utils.evaluator import Evaluator


PRESET = ROOT / "configs/smd_lewm_action_forecasting.yml"
close = torch.testing.assert_close


def build(**settings):
    config = dict(name="lewm_action_forecasting", num_actions=4, width=12, num_heads=3,
                  encoder={"name": "resnet", "in_ch": 3, "out_ch": [5, 6],
                           "strides": [2, 2], "dropout": 0.0})
    return get_model({**config, **settings})


def check_objective():
    # The exact same fit is more surprising for an unlikely action.
    means = torch.tensor([2., -2.]).view(1, 2, 1, 1).expand(3, -1, -1, -1)
    target = torch.tensor([2., -2., 0.]).reshape(3, 1, 1)
    logits = torch.tensor([[.01, .99]]).log().expand(3, -1).clone().requires_grad_()
    joint = log_joint(logits.log_softmax(-1), token_costs(means, target, .5))
    expected = torch.tensor([-math.log(.01), -math.log(.99), 8.])
    close(-joint.logsumexp(-1), expected)
    loss = ActionForecastingLoss(lambda_sigreg=0, lambda_sigreg_tgt=0)
    parts = loss(dict(known_latents=target, unknown_latents=target, predicted=means,
                      action_logits=logits, sigma=.5))
    close(parts["loss"], expected.mean())
    close(parts["mismatch"] + parts["action_surprise"], expected.mean())
    parts["loss"].backward()
    close(logits.grad, (logits.softmax(-1) - joint.softmax(-1)) / 3)

    # Neither constant trajectory explains a switch, even though each token
    # individually matches one of them perfectly.
    means = torch.tensor([1., 1., -1., -1.]).reshape(1, 2, 1, 2)
    target = torch.tensor([1., -1.]).reshape(1, 1, 2)
    joint = log_joint(torch.zeros(1, 2).log_softmax(-1), token_costs(means, target, .5))
    close(-joint.logsumexp(-1), torch.tensor([8.]))


def check_learned_actions():
    # No action labels. Both histories can lead to -2 or +2, with reversed odds.
    torch.manual_seed(4)
    model = build(encoder={"name": "identity", "in_ch": 1}, num_actions=2,
                  width=16, num_heads=2, action_dim=4, sigma=.5)
    criterion = ActionForecastingLoss(lambda_sigreg=0, lambda_sigreg_tgt=0)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    history = torch.tensor([-1., 1.]).repeat_interleave(32)
    rise = torch.arange(32).repeat(2) < torch.where(history < 0, 8, 24)
    pairs = torch.stack((history, torch.where(rise, 2., -2.)), dim=1)[:, None, :]
    for _ in range(200):
        opt.zero_grad()
        criterion(model.fit(pairs))["loss"].backward()
        opt.step()
    forecast = model.eval().forecast(torch.tensor([[[-1.]], [[1.]]]))
    # Sort by predicted outcome because the numbering of learned codes is arbitrary.
    values, order = forecast["predicted"].flatten(1).sort(dim=1)
    probabilities = forecast["action_logits"].softmax(-1).gather(1, order)
    close(values, torch.tensor([[-2., 2.], [-2., 2.]]), atol=.05, rtol=0)
    close(probabilities, torch.tensor([[.75, .25], [.25, .75]]), atol=.05, rtol=0)


def check_model():
    x = torch.randn(8, 3, 48, requires_grad=True)
    model = build(context_crop=2, target_crop=1, sigma=.7)
    assert model.validate_window(48) == ((0, 32), (32, 48))
    assert model.score_length(48) == 16
    out = model.fit(x)
    assert out["predicted"].shape == (8, 4, 6, 4)
    assert out["known_latents"].shape == (8, 6, 8)
    loss = ActionForecastingLoss()(out)
    loss["loss"].backward()
    for grad in (x.grad[..., :32], x.grad[..., 32:], model.predictor.codes.weight.grad,
                 model.predictor.prior[-1].weight.grad, model.predictor.horizon.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    close(sum(loss[f"action_usage_{i}"] for i in range(4)), torch.tensor(1.))

    scores = model.score(x)
    assert model.training and not scores.requires_grad and scores.shape == (8, 16)
    model.eval()
    forecast = model.forecast(x[..., :32])
    changed = x.detach().clone()
    changed[..., 32:] += 11
    for key in ("predicted", "action_logits"):
        close(forecast[key], model(changed)[key])
    assert not torch.allclose(scores, model.score(changed))

    out = model(x)
    details = model.score_details(x)
    # Compare against a normalized PyTorch mixture over the full trajectory.
    dist = torch.distributions
    density = dist.MixtureSameFamily(
        dist.Categorical(logits=out["action_logits"]),
        dist.Independent(dist.Normal(out["predicted"], .7), 2),
    )
    y = out["unknown_latents"]
    expected = -density.log_prob(y) - y[0].numel() * math.log(.7 * math.sqrt(2 * math.pi))
    close(details["window_score"], expected)
    close(scores.sum(-1), expected)
    close(details["mismatch"] + details["action_surprise"], expected)
    costs = token_costs(out["predicted"], y, .7)
    prefixes = -(out["action_logits"].log_softmax(-1)[..., None] - costs.cumsum(-1)).logsumexp(1)
    close(scores.cumsum(-1)[:, 3::4], prefixes)
    close(details["weights"].sum(-1), torch.ones(len(x)))

    frozen = build(num_actions=1, backbone={"name": "conv1d", "in_ch": 3, "out_ch": 3,
                                           "Freeze": True}, freeze_encoder=True)
    frozen.train()
    info = frozen.score(x)
    assert info.shape == (8, 24)
    assert frozen.training and not frozen.encoder.training and not frozen.backbone.training
    close(frozen.score_details(x)["action_surprise"], torch.zeros(8))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert torch.isfinite(ActionForecastingLoss()(frozen.fit(x))["loss"])
    assert model.score(torch.randn(2, 3, 72)).shape == (2, 24)


def check_search():
    x = torch.randn(7, 3, 48)
    model = build(num_actions=100, score_mode="map", top_k=1,
                  cem={"samples": 8, "iterations": 3, "elites": 2, "seed": 17}).eval()
    exact = model.score_details(x)
    calls = []
    hook = model.predictor.register_forward_pre_hook(lambda module, args: calls.append(args[1].size(1)))
    model.score_mode = "top_k"
    one = model.score_details(x)
    assert calls == [1]
    close(one["best_action"], one["prior"].argmax(-1))
    close(one["action_surprise"], -one["prior"].max(-1).values.log())
    assert torch.all(one["window_score"] >= exact["window_score"] - 1e-5)

    calls.clear()
    model.score_mode = "cem"
    before = torch.get_rng_state()
    result = model.score_details(x)
    close(before, torch.get_rng_state())
    assert calls == [8, 8, 8]
    hook.remove()
    assert all(len(row.unique()) == 24 for row in result["candidate_ids"])
    close(result["candidate_ids"][:, 0], one["best_action"])
    close(result["scores"].sum(-1), result["window_score"])
    assert torch.all(result["window_score"] >= exact["window_score"] - 1e-5)
    assert torch.all(result["window_score"] <= one["window_score"] + 1e-5)
    # Search and scoring are reproducible across batch boundaries.
    separate = torch.cat([model.score(row) for row in x.split(1)])
    close(result["scores"], separate, rtol=2e-5, atol=2e-5)
    model.cem["iterations"] = 13
    exhaustive = model.score_details(x)
    assert exhaustive["candidate_ids"].size(1) == 100
    close(exhaustive["best_action"], exact["best_action"])
    close(exhaustive["scores"], exact["scores"], rtol=2e-5, atol=2e-5)


def check_alignment():
    rng = np.random.default_rng(4)
    series = SimpleNamespace(data=rng.normal(size=(111, 3)).astype("float32"),
                             targets=(np.arange(111) >= 85).astype("uint8"))
    plan = dict(input_window=48, stride=24, latency_offset=24, include_last_window=True,
                require_non_overlap=True)
    evaluator = Evaluator({"plans": {"future": plan}, "metrics": ["f1_score"], "batch_size": 2})
    model = build()
    evaluator.check_plans(model, series)
    fitted = evaluator.calibrate(model, series)
    assert fitted["future"]["covered_count"] == 111 - 24
    result = evaluator.evaluate(model, series, live=True)
    assert "f1_score" in result["future"]["oracle"]
    full = evaluator.aggregated["future"]["test"]
    live = evaluator.live_results["future"]
    for key in ("scores", "labels", "cover_counts", "decisions"):
        np.testing.assert_array_equal(full[key], live[key])
    np.testing.assert_array_equal(full["cover_counts"], np.arange(111) >= 24)
    np.testing.assert_array_equal(full["labels"], series.targets)


def check_cli():
    config = yaml.safe_load(PRESET.read_text())
    config.update(epochs=1, batch_size=4, tensorboard=False, eval_every=0)
    config["data"].update(wsz=48, stride=6, val_fraction=.3)
    config["framework"]["encoder"].update(in_ch=3, out_ch=[4, 6])
    config["framework"]["backbone"]["in_ch"] = 3
    config["evaluator"].update(metrics=["f1_score"], batch_size=4)
    config["evaluator"]["artifacts"]["html"] = False
    for plan in config["evaluator"]["plans"].values():
        plan.update(input_window=48, latency_offset=24)
        if plan.get("require_non_overlap"):
            plan["stride"] = 24

    with TemporaryDirectory(prefix="lewm-actions-") as tmp:
        root = Path(tmp)
        fixture(root)
        output = root / "run"
        path = write_config(root / "config.yml", config)
        args = ("--config", path, "--data-root", root / "data", "--output-dir", output)
        cli("lewm.py", *args)
        config["epochs"] = 2
        write_config(path, config)
        cli("lewm.py", *args, "--resume")
        assert load(output / "checkpoint.pth.tar")["epoch"] == 2
        export = load(output / FINAL)
        assert export["inference"]["score_mode"] == "mixture"
        cli("lewm.py", *args, "--score")
        for name in config["evaluator"]["plans"]:
            for artifact in ("scores.csv", "metrics.csv"):
                file = Path(f"epoch_{export['epoch']:06d}") / name / artifact
                assert (output / "evaluation" / file).read_bytes() == (output / "score" / file).read_bytes()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(4)
    check_objective()
    check_model()
    check_search()
    check_alignment()
    check_learned_actions()
    check_cli()
    print("Action forecasting, search budgets, alignment, training, resume and replay passed.")
