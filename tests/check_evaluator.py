"""Check named plans, raw-time alignment, calibration, and independent passes."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import f1_score
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.evaluator import Evaluator


class Model(torch.nn.Module):
    def __init__(self, crop=0):
        super().__init__()
        self.crop = crop
        self.seen = []

    def score(self, x):
        assert not self.training and not torch.is_grad_enabled()
        self.seen.extend(x[:, 0, 0].cpu().tolist())
        return {"fused": x[:, 0, self.crop:], "offset": self.crop}


def reference(series, labels, crop, latency, stride, include_last, axis):
    """Independently map each raw score onto its destination."""
    starts = list(range(0, len(series) - 6 + 1, stride))
    if include_last and starts[-1] != len(series) - 6:
        starts.append(len(series) - 6)
    contributions = [[] for _ in series]
    windows = []
    for start in starts:
        points = [(source + latency, series[source, 0])
                  for source in range(start + crop, start + 6)
                  if 0 <= source + latency < len(series)]
        if not points:
            continue
        left, right = points[0][0], points[-1][0] + 1
        windows.append((left, right, np.mean([score for _, score in points], dtype=np.float64)))
        for position, value in points:
            contributions[position].append(value)
    if axis == "window":
        return (np.array([v for _, _, v in windows]),
                np.array([[left, right] for left, right, _ in windows]),
                np.array([labels[left:right].any() for left, right, _ in windows]),
                np.ones(len(windows)))
    return (np.array([np.mean(row, dtype=np.float64) for row in contributions if row]),
            np.array([[i, i + 1] for i, row in enumerate(contributions) if row]),
            np.array([labels[i] for i, row in enumerate(contributions) if row]),
            np.array([len(row) for row in contributions if row]))


def check_alignment():
    train = (np.arange(17, dtype=np.float32) / 100)[:, None]
    test = (np.arange(17, dtype=np.float32) / 10)[:, None]
    labels = np.zeros(17, dtype=np.int32)
    labels[7:10] = 1
    for crop, latency, stride in ((0, 0, 4), (2, 1, 3), (2, -4, 3), (0, 0, 8)):
        include_last = stride < 6
        common = {"input_window": 6, "latency_offset": latency}
        plans = {
            "timeseries": dict(common, axis="timestep", stride=stride, include_last_window=include_last),
            "window": dict(common, axis="window", stride=stride, include_last_window=include_last),
            "non_overlap_window": dict(common, axis="timestep", stride=6-crop, require_non_overlap=True),
        }
        config = {"batch_size": 3, "calibration_quantile": .75,
                  "metrics": ["f1_score"], "plans": plans}
        original = deepcopy(config)
        model = Model(crop)
        evaluator = Evaluator(config)
        # The caller supplies the normalized training split.
        fitted = evaluator.calibrate(model, SimpleNamespace(data=train))
        model.seen.clear()
        result = evaluator.evaluate(model, SimpleNamespace(data=test, targets=labels),
                                    calibration=json.loads(json.dumps(fitted)), live=True)
        assert config == original
        assert model.training
        expected_seen = []
        for name, plan in plans.items():
            mode_stride = plan["stride"]
            tail = plan.get("include_last_window", False)
            starts = list(range(0, len(test)-6+1, mode_stride))
            if tail and starts[-1] != len(test)-6:
                starts.append(len(test)-6)
            expected_seen += [float(test[start, 0]) for start in starts] * 2
            expected = reference(test, labels, crop, latency, mode_stride, tail, plan["axis"])
            actual = evaluator.aggregated[name]["test"]
            running = evaluator.live_results[name]
            keep = actual["cover_counts"] > 0
            for key, values in zip(("scores", "intervals", "labels", "cover_counts"), expected):
                np.testing.assert_allclose(actual[key][keep], values)
                np.testing.assert_array_equal(actual[key], running[key])
            train_scores, *_ = reference(train, labels, crop, latency, mode_stride, tail, plan["axis"])
            assert fitted[name] == {"threshold": float(np.quantile(train_scores, .75)),
                                    "quantile": .75, "source": "training_split",
                                    "covered_count": len(train_scores)}
            assert result[name]["calibrated"]["threshold"] == fitted[name]["threshold"]
            scores, _, targets, _ = expected
            best = max(f1_score(targets, scores >= threshold, zero_division=0)
                       for threshold in np.unique(scores))
            assert np.isclose(result[name]["oracle"]["f1_score"], best)
        assert sorted(model.seen) == sorted(expected_seen)
        assert evaluator.evaluate(model, SimpleNamespace(data=test, targets=labels), live=False) == result
        assert not evaluator.live_results
    print("Named plans, raw placement, overlap, coverage, frozen calibration, oracle and reset passed.")


def check_configuration():
    config = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/smd_reconstruction.yml").read_text())
    assert set(Evaluator(config).plans) == {"window", "timeseries", "non_overlap_window"}
    config["evaluator"]["plans"]["window"]["enabled"] = False
    assert set(Evaluator(config).plans) == {"timeseries", "non_overlap_window"}

    good = {"plans": {"custom": {"axis": "window", "input_window": 6, "stride": 4,
                                 "include_last_window": True, "crop": [2, 6], "reduction": "sum"}}}
    dataset = SimpleNamespace(data=np.arange(17, dtype=np.float32)[:, None], targets=np.zeros(17))
    evaluator = Evaluator(good)
    try:
        evaluator.evaluate(Model(), dataset)
    except ValueError as error:
        assert "calibrat" in str(error)
    else:
        raise AssertionError("test scores must require calibrated thresholds")
    fitted = evaluator.calibrate(Model(), dataset)
    for label in (0, 1):
        dataset.targets.fill(label)
        metrics = evaluator(Model(), dataset, calibration=fitted)
        np.testing.assert_array_equal(evaluator.aggregated["custom"]["test"]["scores"], [14, 30, 46, 58])
        assert metrics["custom"]["oracle"]["f1_score"] == label
    for overrides in ({"calibration_quantile": 1.1}, {"batch_size": 0},
                      {"plans": {}}, {"metrics": "f1_score"}):
        try:
            Evaluator({**good, **overrides})
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid evaluator settings accepted: {overrides}")

    class BrokenModel(Model):
        def score(self, x):
            raise RuntimeError("intentional model failure")

    broken = BrokenModel()
    try:
        evaluator.calibrate(broken, dataset)
    except RuntimeError as error:
        assert str(error) == "intentional model failure"
    else:
        raise AssertionError("model error did not propagate")
    assert broken.training
    print("Canonical preset, custom sum/crop, constant label oracles and configuration checks passed.")


if __name__ == "__main__":
    check_alignment()
    check_configuration()
