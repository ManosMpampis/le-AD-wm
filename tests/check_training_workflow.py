"""Exercise two-phase training, exported scoring, and resume through the CLI."""

import base64
from copy import deepcopy
import csv
import json
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.builders import get_model

SERIES = "machine-1-1.txt"
LATEST = "checkpoint.pth.tar"
BEST = "best_checkpoint.pth.tar"
FINAL = "final.pth.tar"
EVALUATION_WINDOW = 48


def cli(script, *args, error=None):
    command = [sys.executable, str(ROOT / script), "--device", "cpu", "--threads", "1"]
    completed = subprocess.run(
        command + [str(arg) for arg in args],
        cwd=ROOT,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=90,
    )
    if error is None:
        assert completed.returncode == 0, completed.stdout
    else:
        assert completed.returncode != 0 and error in completed.stdout, completed.stdout
    return completed.stdout


def write_series(root, split, data):
    folder = root / split
    folder.mkdir(exist_ok=True, parents=True)
    np.savetxt(folder / SERIES, data, delimiter=",", fmt="%d" if split == "test_label" else "%.8g")


def fixture(root):
    time = np.arange(195, dtype=np.float32)
    train = np.column_stack((np.sin(time / 7), np.cos(time / 13), (time % 11 - 5) / 3))
    train[150:160] += 6
    labels = np.zeros(len(train), dtype=np.uint8)
    labels[28:32] = labels[150:160] = 1
    other_root = root / "scoring-data"
    write_series(root / "data", "train", train)
    # Both locations should produce identical scoring reports.
    for destination in (root / "data", other_root):
        write_series(destination, "test", train)
        write_series(destination, "test_label", labels)
    return np.loadtxt(root / "data" / "train" / SERIES, delimiter=",", dtype=np.float32), labels


def experiment():
    path = ROOT / "configs/smd_reconstruction.yml"
    config = yaml.safe_load(path.read_text())
    config.update(epochs=3, batch_size=4, tensorboard=False, amp={"enabled": False, "dtype": "torch.bfloat16"})
    config["data"].update(wsz=48, stride=12, val_fraction=0.3)
    for phase in config["phases"].values():
        phase["framework"]["encoder"].update(in_ch=3, out_ch=[4, 6], dropout=0.0)
        phase["framework"]["backbone"]["in_ch"] = 3
    evaluator = config["evaluator"]
    evaluator.update(batch_size=4, calibration_quantile=1.0)
    evaluator["plans"]["timeseries"].update(input_window=48, stride=26, crop=[5, 43])
    evaluator["plans"]["non_overlap_window"].update(input_window=48, stride=48, crop=[0, 48])
    evaluator["plans"]["window"].update(input_window=48, stride=23, crop=[4, 44])
    first = config["phases"]["pretrain"]
    first["epochs"] = 2
    first["eval_every"] = 0
    first["seed"] = 2
    first["validation_seed"] = 2
    # The shifted validation tail and these learning rates select an earlier epoch in both phases.
    first["optimizer"]["optimizer_kwargs"]["lr"] = 0.06
    first["framework"]["aux"].update(channels=[4, 4], kernels=[5, 3], strides=[1, 1])
    first["framework"]["predictor"].update(
        stem_channels=4, neck_widths=[4, 6, 8], n_fft=16, hop_length=4, win_length=16,
    )
    first["criterion"]["sigreg_kwargs"]["num_slices"] = 3
    reconstruction = config["phases"]["reconstruction"]
    reconstruction.update(eval_every=2, data={"wsz": 32, "stride": 8})
    reconstruction["optimizer"]["optimizer_kwargs"]["lr"] = 0.1
    return config


def write_config(path, config):
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_training_checkpoints(directory, completed):
    assert {path.name for path in directory.glob("*.pth.tar")} == {LATEST, BEST, FINAL}
    latest, best = load(directory / LATEST), load(directory / BEST)
    history = jsonl(directory / "epochs.jsonl")
    assert [row["epoch"] for row in history] == list(range(1, completed + 1))
    for split in ("train", "validation"):
        rows = csv_rows(directory / f"{split}.csv")
        assert [int(row["epoch"]) for row in rows] == list(range(1, completed + 1))
        for row, epoch in zip(rows, history):
            assert {key: float(value) for key, value in row.items() if key != "epoch"} == epoch["losses"][split]
            assert all(isfinite(value) for value in epoch["losses"][split].values())
    best_row = min(history, key=lambda row: row["losses"]["validation"]["loss"])
    expected_best = {"epoch": best_row["epoch"], "validation_loss": best_row["losses"]["validation"]["loss"]}
    assert latest["best"] == best["best"] == expected_best
    assert latest["epoch"] == completed
    assert best["epoch"] == expected_best["epoch"]
    for checkpoint in (latest, best):
        assert checkpoint["kind"] == "training"
        assert checkpoint["losses"] == history[checkpoint["epoch"] - 1]["losses"]
        assert checkpoint["optimizer"]["state"]
        assert checkpoint["scheduler"]["last_epoch"] == checkpoint["epoch"]
        assert {"model", "criterion", "scaler", "rng", "config", "inference"} <= checkpoint.keys()
        assert {"python", "numpy", "torch"} <= checkpoint["rng"].keys()
    return latest, best


def check_handoff(pretrain, reconstruction, raw_train):
    latest, selected = check_training_checkpoints(pretrain, completed=2)
    assert selected["epoch"] < latest["epoch"], "fixture must distinguish pretrain best from latest"
    assert selected["config"]["framework"]["predictor"]["domain"] == "frequency"
    for values in (latest["losses"]["train"], latest["losses"]["validation"]):
        assert {"reconstruction loss", "sigreg", "sigreg_tgt", "aux_loss"} <= values.keys()
    evaluations = jsonl(pretrain / "test_evaluations.jsonl")
    assert [(row["epoch"], row["selected"]) for row in evaluations] == [(selected["epoch"], True)]

    decoder_latest, decoder_best = check_training_checkpoints(reconstruction, completed=3)
    final = load(reconstruction / FINAL)
    assert decoder_best["epoch"] < decoder_latest["epoch"], "fixture must exercise an earlier selected epoch"
    assert final["kind"] == "inference"
    assert final["epoch"] == decoder_best["epoch"] and final["best"] == decoder_best["best"]
    assert final["inference"] == decoder_best["inference"]
    assert final["config"] == decoder_best["config"]
    assert not {"optimizer", "scheduler", "rng"} & final.keys()
    torch.testing.assert_close(final["model"], decoder_best["model"], rtol=0, atol=0)
    assert any(not torch.equal(value, decoder_latest["model"][name])
               for name, value in decoder_best["model"].items()
               if name.startswith("head.") and name.endswith(".weight"))
    encoder = {name: value for name, value in selected["model"].items() if name.startswith("encoder.")}
    assert any(name.endswith(".weight") for name in encoder)
    assert any(not torch.equal(value, latest["model"][name])
               for name, value in encoder.items() if name.endswith(".weight"))
    buffers = [value for name, value in encoder.items() if name.endswith(".num_batches_tracked")]
    assert buffers and all(value > 0 for value in buffers)
    for checkpoint in (decoder_latest, decoder_best, final):
        torch.testing.assert_close(
            {name: value for name, value in checkpoint["model"].items() if name.startswith("encoder.")},
            encoder, rtol=0, atol=0,
        )
        assert checkpoint["inference"]["encoder_source"] == str(pretrain / BEST)
        assert checkpoint["inference"]["framework"]["encoder"]["Freeze"] is True
    assert selected["inference"]["window_length"] == 48 and final["inference"]["window_length"] == 32
    for metadata in (selected["inference"], final["inference"]):
        assert metadata["input_channels"] == 3 and metadata["feature_order"] == [0, 1, 2]
        assert metadata["training_split"] == {
            "official_train_rows": 195, "train_rows": 136, "validation_start": 136, "validation_rows": 59,
        }
        prefix = raw_train[:136].astype(np.float64)
        np.testing.assert_allclose(metadata["normalization"]["mean"], prefix.mean(axis=0), atol=2e-8)
        np.testing.assert_allclose(metadata["normalization"]["scale"], prefix.std(axis=0))
    return final


def decode(path, pattern):
    payload = re.search(pattern, path.read_text(encoding="utf-8"))
    assert payload is not None, f"missing artifact payload in {path}"
    return json.loads(base64.b64decode(payload.group(1)))


def f1(labels, decisions):
    positives = int(labels.sum() + decisions.sum())
    return 2 * np.count_nonzero(labels & decisions) / positives if positives else 0.0


def check_plan(directory, calibration, labels, plan):
    size = EVALUATION_WINDOW
    starts = list(range(0, len(labels) - size + 1, plan["stride"]))
    has_tail = plan.get("include_last_window") and starts[-1] != len(labels) - size
    if has_tail:
        starts.append(len(labels) - size)
    left, right = plan.get("crop", (0, size))
    intervals = [(start + left, start + right) for start in starts]
    if has_tail and plan.get("require_non_overlap"):
        start, end = intervals[-1]
        intervals[-1] = (max(start, intervals[-2][1]), end)
    axis = plan["axis"]
    counts = np.zeros(len(labels), dtype=np.int32)
    for start, end in intervals:
        counts[start:end] += 1
    expected_indices = np.flatnonzero(counts) if axis == "timestep" else np.arange(len(starts))
    if axis == "timestep":
        expected_intervals = [(index, index + 1) for index in expected_indices]
        expected_counts = counts[expected_indices]
    else:
        expected_intervals = intervals
        expected_counts = np.ones(len(starts), dtype=np.int32)
    expected_labels = [int(labels[start:end].any()) for start, end in expected_intervals]

    rows = csv_rows(directory / "scores.csv")
    assert {row["axis"] for row in rows} == {axis}
    scores = np.array([float(row["score"]) for row in rows])
    threshold = calibration["threshold"]
    np.testing.assert_array_equal([int(row["index"]) for row in rows], expected_indices)
    np.testing.assert_array_equal([(int(row["start"]), int(row["end"])) for row in rows], expected_intervals)
    np.testing.assert_array_equal([int(row["cover_count"]) for row in rows], expected_counts)
    np.testing.assert_array_equal([int(row["label"]) for row in rows], expected_labels)
    if axis == "window":
        assert [(int(row["input_start"]), int(row["input_end"])) for row in rows] == [
            (start, start + size) for start in starts
        ]

    metrics = {row["threshold_source"]: row for row in csv_rows(directory / "metrics.csv")}
    assert metrics.keys() == {"calibrated", "oracle"}
    assert float(metrics["calibrated"]["threshold"]) == threshold
    truth = np.array(expected_labels, dtype=bool)
    for source, metric in metrics.items():
        predictions = scores >= float(metric["threshold"])
        np.testing.assert_array_equal([int(row[f"{source}_prediction"]) for row in rows], predictions)
        np.testing.assert_allclose(float(metric["f1_score"]), f1(truth, predictions))
    np.testing.assert_allclose(float(metrics["oracle"]["f1_score"]),
                               max(f1(truth, scores >= candidate) for candidate in scores))

    report = decode(directory / "report.html", r'<script id="evaluation-data" type="text/plain">([^<]+)</script>')
    assert report["name"] == directory.name and report["prediction_operator"] == ">="
    for key, column, dtype in (
        ("scores", "score", "<f8"), ("indices", "index", "<f8"), ("labels", "label", "u1"),
        ("counts", "cover_count", "<u4"), ("calibrated", "calibrated_prediction", "u1"),
        ("oracle", "oracle_prediction", "u1"),
    ):
        packed = np.frombuffer(base64.b64decode(report["arrays"][key]), dtype=dtype)
        np.testing.assert_array_equal(packed, [float(row[column]) for row in rows])

    trace = decode(directory / "decision_trace.html", r"const encodedTrace = '([^']+)';")
    assert trace["title"] == directory.name and trace["axis"] == axis
    assert trace["threshold"] == threshold and trace["prediction_operator"] == ">="
    assert trace["ground_truth_intervals"] == [[28, 32], [150, 160]]
    assert trace["series_length"] == len(labels)
    assert trace["scope"] == {"total_windows": len(starts), "recorded_windows": len(starts)}
    assert len(trace["updates"]) == len(starts)
    state = {}
    for index, (update, start, interval) in enumerate(zip(trace["updates"], starts, intervals)):
        assert update["window_index"] == index
        assert (update["window_start"], update["window_end"], update["available_at"]) == (
            start, start + size, start + size,
        )
        assert (update["checking_start"], update["checking_end"]) == interval
        output_indices = list(range(*interval)) if axis == "timestep" else [index]
        assert update["output_indices"] == output_indices
        assert update["indices"] == (output_indices if axis == "timestep" else [interval[0]])
        for field in ("scores", "labels", "decisions", "counts"):
            assert len(update[field]) == len(output_indices)
        changed = []
        for position, score, label, decision, count in zip(
            output_indices, update["scores"], update["labels"], update["decisions"], update["counts"],
        ):
            previous = state.get(position)
            assert decision == (score >= threshold)
            assert count == (1 if previous is None else previous[3] + 1)
            if previous is None or previous[2] != decision:
                changed.append(position)
            state[position] = (score, label, decision, count)
        assert update["changed_output_indices"] == changed
    assert state.keys() == set(expected_indices)
    for row in rows:
        score, label, decision, count = state[int(row["index"])]
        np.testing.assert_allclose(score, float(row["score"]), rtol=1e-7)
        assert (label, int(decision), count) == (
            int(row["label"]), int(row["calibrated_prediction"]), int(row["cover_count"]),
        )


def check_evaluation(reconstruction, final, raw_train, labels, plans):
    history = jsonl(reconstruction / "test_evaluations.jsonl")
    assert [(row["epoch"], row["selected"]) for row in history] == [(2, False), (3, False), (final["epoch"], True)]
    for row in history:
        assert row["results"].keys() == row["calibration"].keys() == plans.keys()
        for name, values in row["results"].items():
            assert values.keys() == {"calibrated", "oracle"}
            assert values["calibrated"]["threshold"] == row["calibration"][name]["threshold"]
    assert history[-1]["calibration"] == final["calibration"]
    assert final["inference"]["evaluator"]["plans"] == plans
    result_dir = reconstruction / "evaluation" / f"epoch_{final['epoch']:06d}"
    torch.set_num_threads(1)
    model = get_model(final["inference"]["framework"]).eval()
    model.load_state_dict(final["model"])
    normalizer = final["inference"]["normalization"]
    train = (raw_train[:136] - np.array(normalizer["mean"])) / np.array(normalizer["scale"])
    for name, plan in plans.items():
        fitted = final["calibration"][name]
        check_plan(result_dir / name, fitted, labels, plan)
        window = plan["input_window"]
        end = len(train) - window
        starts = list(range(0, end + 1, plan["stride"]))
        if plan.get("include_last_window") and starts[-1] != end:
            starts.append(end)
        windows = torch.from_numpy(np.stack([train[start:start + window] for start in starts])).float()
        with torch.no_grad():
            rows = torch.cat([model.score(batch.transpose(1, 2).contiguous())
                              for batch in windows.split(4)]).numpy()
        left, right = plan.get("crop", (0, window))
        contributions = [[] for _ in train]
        for start, row in zip(starts, rows):
            for time, score in enumerate(row[left:right], start + left):
                if not plan.get("require_non_overlap") or not contributions[time]:
                    contributions[time].append(score)
        expected = [np.mean(values, dtype=np.float64) for values in contributions if values]
        if plan["axis"] == "window":
            expected = rows[:, left:right].mean(axis=1, dtype=np.float64)
        assert fitted["source"] == "training_split" and fitted["quantile"] == 1
        assert fitted["covered_count"] == len(expected)
        np.testing.assert_allclose(fitted["threshold"], max(expected), rtol=2e-6)
    return result_dir


def check_score_only(root, reconstruction, final, report_dir, plans):
    score_dir = root / "score"
    cli("lewm.py", "--score-checkpoint", reconstruction / FINAL, "--output-dir", score_dir,
        "--data-root", root / "scoring-data")
    replayed = score_dir / f"epoch_{final['epoch']:06d}"
    for plan in plans:
        for name in ("scores.csv", "metrics.csv", "decision_trace.html", "report.html"):
            assert (replayed / plan / name).read_bytes() == (report_dir / plan / name).read_bytes()
    assert jsonl(score_dir / "test_evaluations.jsonl") == jsonl(
        reconstruction / "test_evaluations.jsonl"
    )[-1:]


def check_resume(root, reconstruction, config):
    overrides = deepcopy(config)
    overrides["phases"]["reconstruction"]["epochs"] = 4
    resume_config = write_config(root / "resume.yml", overrides)
    original = jsonl(reconstruction / "epochs.jsonl")
    resumed_runs = {}
    for filename, name in ((LATEST, "resume-latest"), (BEST, "resume-best")):
        source = reconstruction / filename
        previous = load(source)
        output = root / name
        cli("lewm.py", "--config", resume_config, "--data-root", root / "data", "--output-dir", output,
            "--resume", source)
        resumed_dir = output / "reconstruction"
        assert not (output / "pretrain").exists()
        continued, _ = check_training_checkpoints(resumed_dir, completed=4)
        assert continued["inference"]["encoder_source"] == previous["inference"]["encoder_source"]
        saved_settings = previous["config"]
        assert continued["config"] == {**saved_settings, "epochs": 4, "dir": str(resumed_dir)}
        history = jsonl(resumed_dir / "epochs.jsonl")
        assert history[:previous["epoch"]] == original[:previous["epoch"]]
        assert history[:3] == original
        assert continued["scheduler"]["last_epoch"] == previous["scheduler"]["last_epoch"] + 4 - previous["epoch"]
        before = previous["optimizer"]["state"]
        after = continued["optimizer"]["state"]
        assert before.keys() == after.keys()
        assert all(after[key]["step"] > before[key]["step"] for key in before)
        resumed_runs[name] = continued
    for field in ("model", "optimizer", "scheduler"):
        torch.testing.assert_close(resumed_runs["resume-best"][field], resumed_runs["resume-latest"][field],
                                   rtol=0, atol=0)


def main():
    with TemporaryDirectory(prefix="lewm-workflow-") as temporary:
        root = Path(temporary)
        train, labels = fixture(root)
        config = experiment()
        config_path = write_config(root / "experiment.yml", config)
        plans = config["evaluator"]["plans"]
        run = root / "run"
        cli("lewm_reconstruction.py", "--config", config_path, "--data-root", root / "data",
            "--output-dir", run)
        pretrain = run / "pretrain"
        reconstruction = run / "reconstruction"
        final = check_handoff(pretrain, reconstruction, train)
        report_dir = check_evaluation(reconstruction, final, train, labels, plans)
        pretrain.rename(root / "relocated-pretrain")
        assert not pretrain.exists()
        data = root / "data"
        relocated_data = data.rename(root / "relocated-data")
        check_score_only(root, reconstruction, final, report_dir, plans)
        relocated_data.rename(data)
        check_resume(root, reconstruction, config)

        invalid = deepcopy(config)
        invalid["evaluator"]["plans"]["non_overlap_window"]["stride"] = 1
        invalid["phases"]["reconstruction"]["framework"]["encoder"]["Pretrain"] = False
        bad_path = write_config(root / "invalid.yml", invalid)
        cli("lewm.py", "--config", bad_path, "--phase", "reconstruction",
            "--data-root", root / "data", "--output-dir", root / "invalid",
            error="non_overlap_window requires non-overlapping scored windows")
        assert not (root / "invalid").exists()
    print("Two-phase CLI training, selected checkpoint, calibrated live scoring, and explicit resume passed.")


if __name__ == "__main__":
    main()
