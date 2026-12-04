"""Shared residual-to-score reduction for all reconstruction arms."""

SCORE_MODES = ("l1", "l2", "mse")


def normalize_score_mode(mode: str) -> str:
    normalized = str(mode).lower()
    if normalized not in SCORE_MODES:
        raise ValueError(f"score_mode must be one of {SCORE_MODES}; got {mode!r}")
    return normalized


def residual_scores(prediction, target, mode, *, stride=1):
    """Reduce residuals over channels and return one score per raw timestep."""
    mode = normalize_score_mode(mode)
    residual = prediction.float() - target.float()
    if mode == "mse":
        scores = residual.square().mean(dim=1)
    elif mode == "l2":
        scores = residual.square().mean(dim=1).sqrt()
    else:
        scores = residual.abs().mean(dim=1)
    return scores.repeat_interleave(stride, dim=-1) if stride != 1 else scores
