"""Save scores, metrics and decision replays from a completed evaluation."""

import base64
import csv
import json
from pathlib import Path

import numpy as np

from utils.decision_trace import save_decision_trace_html


def _json_metric(value):
    if isinstance(value, dict):
        return {key: _json_metric(item) for key, item in value.items()}
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None if np.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value


def _write_report(path, name, axis, values, predictions, metrics, label_rule):
    def packed(array, dtype):
        return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")

    payload = {
        "name": name, "axis": axis, "prediction_operator": ">=", "label_rule": label_rule,
        "metrics": _json_metric(metrics),
        "arrays": {
            "indices": packed(values["indices"], "<f8"),
            "scores": packed(values["scores"], "<f8"),
            "labels": packed(values["labels"], "u1"),
            "intervals": packed(values["intervals"], "<f8"),
            "counts": packed(values["cover_counts"], "<u4"),
            **{source: packed(prediction, "u1") for source, prediction in predictions.items()},
        },
    }
    encoded = base64.b64encode(json.dumps(payload, allow_nan=False).encode("utf-8")).decode("ascii")
    template = Path(__file__).with_name("evaluation_report.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__EVALUATION_DATA__", encoded), encoding="utf-8")


def write_plan_artifacts(directory, name, result, metrics, options, *, trace=None, label_rule="any"):
    """Write covered scores and original coordinates, plus optional replay data."""
    keep = result["cover_counts"] > 0
    values = {key: result[key][keep] for key in ("indices", "intervals", "scores", "labels", "cover_counts")}
    predictions = {source: (values["scores"] >= row["threshold"]).astype(np.uint8)
                   for source, row in metrics.items()}
    axis = result["axis"]
    files = {}
    csv_enabled, html_enabled = options.get("csv", True), options.get("html", True)
    if csv_enabled or html_enabled:
        directory.mkdir(parents=True, exist_ok=True)
    if csv_enabled:
        path = directory / "scores.csv"
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            header = ["axis", "index", "start", "end", "score", "label", "cover_count",
                      "calibrated_prediction", "oracle_prediction"]
            if axis == "window":
                header += ["input_start", "input_end"]
            writer.writerow(header)
            for i, (start, end) in enumerate(values["intervals"]):
                index = int(values["indices"][i])
                row = [axis, index, int(start), int(end), float(values["scores"][i]),
                       int(values["labels"][i]), int(values["cover_counts"][i]),
                       int(predictions["calibrated"][i]), int(predictions["oracle"][i])]
                if axis == "window":
                    row.extend(map(int, result["input_intervals"][index]))
                writer.writerow(row)
        files["scores_csv"] = str(path)
        path = directory / "metrics.csv"
        fields = list(dict.fromkeys(key for row in metrics.values() for key in row))
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["threshold_source", *fields])
            writer.writeheader()
            writer.writerows({"threshold_source": source, **row} for source, row in metrics.items())
        files["metrics_csv"] = str(path)
    if html_enabled:
        path = directory / "report.html"
        _write_report(path, name, axis, values, predictions, metrics, label_rule)
        files["html"] = str(path)
        if trace is not None:
            path = directory / "decision_trace.html"
            save_decision_trace_html(trace, path)
            files["live_html"] = str(path)
    return files
