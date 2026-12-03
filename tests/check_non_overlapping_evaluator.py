"""Check interval labels, non-overlap and score shape at the evaluation boundary."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.mapping_dataset import MappingDataset
from utils.evaluator import Evaluator


class Model(torch.nn.Module):
    def score(self, windows):
        return {"fused": windows[:, 0]}


def preset(**settings):
    plan = {"input_window": 4, "stride": 4, "require_non_overlap": True}
    return {"batch_size": 7, "metrics": ["f1_score", "Event F1", "pa_f1_score"],
            "plans": {"non_overlap": dict(plan, **settings)}}


def reject(action, expected):
    try:
        action()
    except ValueError as error:
        assert expected in str(error), str(error)
    else:
        raise AssertionError(f"expected ValueError mentioning {expected!r}")


def main():
    data = np.arange(28, dtype=np.float32)[:, None]
    labels = np.array([0] * 12 + [1] * 16)
    series = SimpleNamespace(data=data, targets=labels)
    model = Model()
    evaluator = Evaluator(preset())
    evaluator.calibrate(model, series)
    metrics = evaluator.evaluate(model, series)["non_overlap"]
    result = evaluator.aggregated["non_overlap"]["test"]
    np.testing.assert_array_equal(result["scores"], data[:, 0])
    np.testing.assert_array_equal(result["cover_counts"], np.ones(len(data)))
    np.testing.assert_array_equal(result["labels"], labels)
    assert metrics["oracle"]["threshold"] == 12
    assert metrics["oracle"]["f1_score"] == 1
    assert model.training

    # The labels use the actual scored span, independent of data access order.
    series = SimpleNamespace(data=data[:11], targets=np.array([1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0]))
    mapped = MappingDataset(series, 4, 2, include_last_window=True)
    assert mapped[4]["meta"]["start_idx"] == 7
    assert mapped[0]["meta"]["start_idx"] == 0
    assert mapped[1]["meta"]["start_idx"] == 2
    spans = np.array([[0, 2], [2, 6], [5, 8]])
    np.testing.assert_array_equal(mapped.labels_for(spans, "count", 2), [True, False, True])
    np.testing.assert_array_equal(mapped.labels_for(spans, "percent", .7), [True, False, False])
    np.testing.assert_array_equal(mapped.labels_for(spans), [True, True, True])
    for rule, threshold, labels in (("count", 2, [1, 0, 1]), ("percent", .75, [1, 0, 1])):
        evaluator = Evaluator(preset(axis="window", crop=[1, 4], latency_offset=-2, stride=4,
                                     include_last_window=True,
                                     label={"rule": rule, "threshold": threshold},
                                     require_non_overlap=False))
        evaluator.calibrate(model, series)
        evaluator.evaluate(model, series)
        result = evaluator.aggregated["non_overlap"]["test"]
        np.testing.assert_array_equal(result["intervals"], [[0, 2], [3, 6], [6, 9]])
        np.testing.assert_array_equal(result["labels"], labels)
        assert len(evaluator.traces["non_overlap"]["updates"]) == 3

    # True non-overlap is checked on the scored spans, including an off-grid tail.
    for settings in ({"stride": 2}, {"stride": 4, "include_last_window": True}):
        evaluator = Evaluator(preset(**settings))
        reject(lambda: evaluator.calibrate(model, series), "intervals overlap")
        assert model.training

    # Warn about gaps and feed covered observations directly into the metrics.
    gapped = SimpleNamespace(data=np.array([2, 0, 0, 0, 9, 0, 1, 0, 0, 0], dtype=np.float32)[:, None],
                             targets=np.ones(10))
    messages = []
    evaluator = Evaluator(preset(stride=6), logger=SimpleNamespace(log=messages.append))
    metrics = evaluator.evaluate(model, gapped, calibration={"non_overlap": {"threshold": 2}})
    metrics = metrics["non_overlap"]["calibrated"]
    assert metrics["f1_score"] == 2 / 9
    assert metrics["Event F1"] == 1
    assert metrics["pa_f1_score"] == 1
    assert any("gaps in score coverage" in message for message in messages)

    too_short = SimpleNamespace(data=data[:2])
    assert len(MappingDataset(too_short, 4, 2, include_last_window=True)) == 0
    evaluator = Evaluator(preset())
    reject(lambda: evaluator.calibrate(model, too_short), "no covered training scores")
    reject(lambda: evaluator.evaluate(model, too_short,
                                      calibration={"non_overlap": {"threshold": 1}}), "no covered test scores")

    class LowPrecisionScore(Model):
        def score(self, windows):
            return {"fused": windows[:, 0].to(torch.bfloat16)}

    assert evaluator.calibrate(LowPrecisionScore(), series)["non_overlap"]["covered_count"] == 8
    print("Non-overlap, label rules, coverage warnings, short series and bfloat16 scores passed.")


if __name__ == "__main__":
    main()
