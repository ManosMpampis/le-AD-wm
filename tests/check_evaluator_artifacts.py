"""Verify CSV and HTML export parity and the chronological decision replay."""

import base64
from copy import deepcopy
import csv
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.evaluator import Evaluator


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def score(self, x):
        self.calls += 1
        return {"fused": x[:, 0, :1].expand_as(x[:, 0])}


def decode(html, pattern):
    encoded = re.search(pattern, Path(html).read_text(encoding="utf-8")).group(1)
    return json.loads(base64.b64decode(encoded))


def unpack(report, name, dtype):
    return np.frombuffer(base64.b64decode(report["arrays"][name]), dtype=dtype)


def read_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    config = {"metrics": ["f1_score"], "calibration_quantile": .5, "batch_size": 2,
              "plans": {
                  "step": {"input_window": 4, "stride": 2},
                  "window": {"input_window": 4, "stride": 1, "axis": "window", "latency_offset": -4},
              }}
    train = SimpleNamespace(data=np.full((8, 1), 2, dtype=np.float32))
    series = SimpleNamespace(data=np.array([2, 1, 0, 4, 6, 0, 0, 1], dtype=np.float32)[:, None],
                             targets=np.array([0, 1, 1, 0, 0, 0, 1, 1]))
    model = Model()
    evaluator = Evaluator(config)
    assert evaluator.calibrate(model, train)["step"]["threshold"] == 2
    model.calls = 0
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        result = evaluator.evaluate(model, series, output_dir=root, epoch=7)
        calls = model.calls
        assert calls == 10
        for name, paths in evaluator.artifacts.items():
            assert Path(paths["scores_csv"]).parent == root / "epoch_000007" / name
            rows = read_rows(paths["scores_csv"])
            report = decode(paths["html"], r'<script id="evaluation-data" type="text/plain">([^<]+)</script>')
            trace = decode(paths["live_html"], r"const encodedTrace = '([^']+)';")
            assert report["name"] == trace["title"] == name
            assert trace["threshold"] == 2
            assert report["prediction_operator"] == trace["prediction_operator"] == ">="
            assert {row["threshold_source"] for row in read_rows(paths["metrics_csv"])} == {"calibrated", "oracle"}
            for name_, dtype in (("indices", "<f8"), ("scores", "<f8"), ("labels", "u1"),
                                 ("counts", "<u4"), ("calibrated", "u1"), ("oracle", "u1")):
                column = {"indices": "index", "scores": "score", "labels": "label", "counts": "cover_count",
                          "calibrated": "calibrated_prediction", "oracle": "oracle_prediction"}[name_]
                np.testing.assert_array_equal(unpack(report, name_, dtype), [float(row[column]) for row in rows])
            np.testing.assert_array_equal(unpack(report, "intervals", "<f8").reshape(-1, 2),
                                          [[float(row["start"]), float(row["end"])] for row in rows])
            state = {}
            for update in trace["updates"]:
                assert update["available_at"] == update["window_end"]
                for index, score, label, decision, count in zip(
                    update["output_indices"], update["scores"], update["labels"],
                    update["decisions"], update["counts"],
                ):
                    assert decision == (score >= trace["threshold"])
                    state[index] = (score, int(label), int(decision), count)
            for row in rows:
                assert state[int(row["index"])] == (float(row["score"]), int(row["label"]),
                                                    int(row["calibrated_prediction"]),
                                                    int(row["cover_count"]))
            oracle_threshold = result[name]["oracle"]["threshold"]
            assert all(int(row["oracle_prediction"]) == (float(row["score"]) >= oracle_threshold) for row in rows)
        trace = evaluator.traces["step"]
        first, second, _ = trace["updates"]
        assert first["scores"][2] == 2 and first["decisions"][2]
        assert second["scores"][:2] == [1, 1] and second["decisions"][:2] == [False, False]
        assert second["changed_output_indices"][:2] == [2, 3]
        shifted = evaluator.traces["window"]["updates"]
        assert shifted[0]["output_indices"] == []
        assert [item["indices"] for item in shifted[1:5]] == [[0], [0], [0], [0]]
        assert [item["output_indices"] for item in shifted[1:5]] == [[1], [2], [3], [4]]

        evaluator.write_artifacts(root / "repeat")
        assert model.calls == calls
        no_csv = Evaluator({**config, "artifacts": {"csv": False, "html": True}})
        no_csv.evaluate(model, series, calibration=evaluator.calibration, live=False, output_dir=root / "html")
        assert set(no_csv.artifacts["step"]) == {"html"}
        no_html = Evaluator({**config, "artifacts": {"csv": True, "html": False}})
        no_html.evaluate(model, series, calibration=evaluator.calibration, output_dir=root / "csv")
        assert set(no_html.artifacts["step"]) == {"scores_csv", "metrics_csv"}
        fresh = Evaluator(config)
        try:
            fresh.write_artifacts(root / "before")
        except ValueError:
            pass
        else:
            raise AssertionError("export before evaluation must fail")
        assert not (root / "before").exists()
        unsafe = deepcopy(config)
        unsafe["plans"]["../outside"] = unsafe["plans"].pop("window")
        try:
            Evaluator(unsafe)
        except ValueError as error:
            assert "single directory names" in str(error)
        else:
            raise AssertionError("a plan name must not escape the output directory")
    print("CSV and HTML parity, exact threshold, live revisions, shifted windows and export options passed.")


if __name__ == "__main__":
    main()
