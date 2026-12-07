"""Calibrate named evaluation plans and score held-out series."""

from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve

from data.mapping_dataset import MappingDataset
from metrics.metrics import METRIC_NAMES, combine_all_evaluation_scores, RANGE_METRICS
from utils.common_config import get_val_dataloader
from utils.decision_trace import DecisionTrace
from utils.evaluation_artifacts import write_plan_artifacts
from utils.timeseries_aggregation import TimeseriesAggregator


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _covered(result):
    return result["cover_counts"] > 0


class EvaluationPlan:
    def __init__(self, name, config, device, amp=None):
        self.name = name
        self.config = dict(config)
        self.device = device
        self.amp = amp
        self.input_window = _positive_integer(config.get("input_window"), f"{name}.input_window")
        self.stride = _positive_integer(config.get("stride"), f"{name}.stride")
        self.metric_window_size = _positive_integer(config.get("metric_window_size", 100),
                                                    f"{name}.metric_window_size")
        self.include_last = config.get("include_last_window", False)
        self.require_non_overlap = config.get("require_non_overlap", False)
        if not isinstance(self.include_last, bool) or not isinstance(self.require_non_overlap, bool):
            raise ValueError(f"{name} window policy must use boolean switches")
        label = _mapping(config.get("label", {}), f"{name}.label")
        self.label_rule = label.get("rule", "any")
        self.label_threshold = label.get("threshold")
        if self.label_rule == "count":
            self.label_threshold = _positive_integer(self.label_threshold, f"{name}.label.threshold")
        elif self.label_rule == "percent":
            threshold = self.label_threshold
            if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 < threshold <= 1:
                raise ValueError(f"{name}.label.threshold must be a fraction in (0, 1]")
        elif self.label_rule != "any":
            raise ValueError(f"{name}.label.rule must be any, count or percent")
        self.aggregator()  # Validate score placement and reduction without scoring.

    def aggregator(self):
        return TimeseriesAggregator(
            self.input_window,
            axis=self.config.get("axis", "timestep"),
            crop=self.config.get("crop"),
            latency_offset=self.config.get("latency_offset", 0),
            reduction=self.config.get("reduction"),
            require_non_overlap=self.require_non_overlap,
            device=self.device,
            amp=self.amp,
        )

    def dataset(self, series):
        return MappingDataset(series, self.input_window, self.stride, self.include_last,
                              defer_tail=self.require_non_overlap)

    def add_labels(self, result, dataset):
        keep = _covered(result)
        labels = np.zeros(len(keep), dtype=np.uint8)
        labels[keep] = dataset.labels_for(result["intervals"][keep], self.label_rule, self.label_threshold)
        result["labels"] = labels
        return result


class Evaluator:
    """Use the same named plan geometry for calibration, final scoring and live replay."""

    def __init__(self, config, *, device="cpu", logger=None):
        self.config = deepcopy(_mapping(config, "configuration"))
        options = _mapping(self.config.get("evaluator", self.config), "evaluator")
        self.device = device
        self.logger = logger
        self.batch_size = _positive_integer(options.get("batch_size", 64), "evaluator.batch_size")
        self.quantile = options.get("calibration_quantile", .99)
        if isinstance(self.quantile, bool) or not isinstance(self.quantile, Real) or not 0 <= self.quantile <= 1:
            raise ValueError("calibration_quantile must be in [0, 1]")
        self.metrics = options.get("metrics")
        if self.metrics is not None and (
            not isinstance(self.metrics, (list, tuple)) or any(not isinstance(m, str) for m in self.metrics)
        ):
            raise ValueError("metrics must be a list of metric names or null")
        if self.metrics is not None and set(self.metrics) - METRIC_NAMES:
            raise ValueError(f"unknown evaluation metrics: {sorted(set(self.metrics) - METRIC_NAMES)}")
        # Reuse the selection across thresholds, plans, epochs and checkpoint replay.
        metrics = sorted(METRIC_NAMES) if self.metrics is None else self.metrics
        self.curve_based_metrics = tuple(key for key in metrics if key in RANGE_METRICS)
        self.point_based_metrics = tuple(key for key in metrics if key not in RANGE_METRICS)
        self.artifact_options = _mapping(options.get("artifacts", {}), "evaluator.artifacts")
        plans = _mapping(options.get("plans"), "evaluator.plans")
        self.plans = {}
        for name, plan in plans.items():
            if (not isinstance(name, str) or not name or name in (".", "..") or Path(name).name != name
                    or "\\" in name or "\0" in name):
                raise ValueError("plan names must be single directory names")
            plan = _mapping(plan, name)
            if plan.get("enabled", True):
                self.plans[name] = EvaluationPlan(name, plan, self.device, options.get("amp"))
        if not self.plans:
            raise ValueError("configure at least one enabled evaluation plan")
        self.calibration = {}
        self.aggregated = {}
        self.results = {}
        self.live_results = {}
        self.traces = {}
        self.artifacts = {}

    def _loader(self, dataset):
        return get_val_dataloader({"num_workers": 0, "batch_size": self.batch_size}, dataset)

    def check_plans(self, model, *series):
        for name, plan in self.plans.items():
            aggregator = plan.aggregator()
            left, right = aggregator.crop
            right = min(right, model.score_length(plan.input_window))
            if left >= right:
                raise ValueError(f"{name} crop does not intersect model score span")
            for dataset in series:
                starts = plan.dataset(dataset).starts
                if not starts:
                    raise ValueError(f"{name} needs {plan.input_window} rows, found {len(dataset.data)}")
                if plan.require_non_overlap and np.any(np.diff(starts) < right - left):
                    raise ValueError(f"{name} requires non-overlapping scored windows")

    def _score_plan(self, model, series, plan, split):
        dataset = plan.dataset(series)
        result = plan.aggregator().evaluate_ts(model, self._loader(dataset),
                                               log=self.logger.log if self.logger else None)
        if not _covered(result).any():
            raise ValueError(f"evaluation plan {plan.name!r} has no covered {split} scores "
                             f"({len(dataset.data)} timesteps, input window {plan.input_window})")
        return plan.add_labels(result, dataset)

    def calibrate(self, model, train_dataset):
        """Fit quantile thresholds on the normalized training split."""
        self.calibration = {}
        fitted = {}
        for name, plan in self.plans.items():
            result = self._score_plan(model, train_dataset, plan, "training")
            scores = result["scores"][_covered(result)]
            fitted[name] = {"threshold": float(np.quantile(scores, self.quantile)),
                            "quantile": float(self.quantile), "source": "training_split",
                            "covered_count": int(scores.size)}
        self.calibration = fitted
        return deepcopy(fitted)

    def _thresholds(self, calibration):
        calibration = _mapping(self.calibration if calibration is None else calibration, "calibration")
        if calibration.keys() != self.plans.keys():
            raise ValueError("calibration must supply one threshold for every configured plan")
        thresholds = {}
        for name, item in calibration.items():
            value = _mapping(item, f"{name} calibration").get("threshold")
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} calibration must supply a finite threshold")
            thresholds[name] = float(value)
        return thresholds

    @staticmethod
    def _oracle_threshold(scores, targets):
        if not targets.any():
            # Pick the next representable value so a score tied at the maximum stays normal.
            return math.nextafter(float(scores.max()), math.inf)
        precision, recall, thresholds = precision_recall_curve(targets, scores)
        precision, recall = precision[:-1], recall[:-1]
        total = precision + recall
        f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
        return float(thresholds[np.argmax(f1)])

    def _compute_metrics(self, result, plan, threshold):
        keep = _covered(result)
        scores, labels = result["scores"][keep], result["labels"][keep]
        intervals = result["intervals"][keep]
        start = intervals[0, 0]
        interior = np.maximum(0, intervals[1:, 0] - intervals[:-1, 1]).sum()
        tail = result["series_length"] - intervals[-1, 1]
        if self.logger is not None and (start or interior or tail):
            self.logger.log(f"Warning: {plan.name} has gaps in score coverage "
                            f"(unscored timesteps: start={start}, interior={interior}, tail={tail}). "
                            "Metrics use the covered observations.")
        oracle = self._oracle_threshold(scores, labels)
        out = {
            source: {
                "threshold": value,
                **combine_all_evaluation_scores(scores, labels, value, plan.metric_window_size,
                                                metrics=self.point_based_metrics),
            }
            for source, value in (("calibrated", threshold), ("oracle", oracle))
        }
        if self.curve_based_metrics:
            out[""] = {"threshold": 0.0, **combine_all_evaluation_scores(
                scores, labels, 0.0, plan.metric_window_size, metrics=self.curve_based_metrics,
            )}
        return out

    def running_evaluator(self, model, dataset, *, calibration=None):
        """Replay each complete window in chronological order with independent plan state."""
        thresholds = self._thresholds(calibration)
        snapshots, traces = {}, {}
        for name, plan in self.plans.items():
            mapped = plan.dataset(dataset)
            aggregator = plan.aggregator()
            trace = DecisionTrace(name, aggregator.axis, mapped.targets, thresholds[name])
            for index, affected in aggregator.iter_updates(model, self._loader(mapped)):
                labels = mapped.labels_for(aggregator.intervals[affected],
                                           plan.label_rule, plan.label_threshold)
                trace.record(aggregator, index, affected, labels)
            snapshot = plan.add_labels(aggregator.result(), mapped)
            snapshot["decisions"] = _covered(snapshot) & (snapshot["scores"] >= thresholds[name])
            snapshots[name] = snapshot
            traces[name] = trace.result()
        self.live_results, self.traces = snapshots, traces
        return snapshots

    def evaluate(self, model, dataset, *, calibration=None, live=True, output_dir=None, epoch=None):
        """Score test data against fixed thresholds and optionally replay the live pass."""
        self.aggregated, self.results, self.live_results, self.traces, self.artifacts = {}, {}, {}, {}, {}
        thresholds = self._thresholds(calibration)
        aggregated, results = {}, {}
        for name, plan in self.plans.items():
            snapshot = self._score_plan(model, dataset, plan, "test")
            snapshot["decisions"] = _covered(snapshot) & (snapshot["scores"] >= thresholds[name])
            aggregated[name] = {"test": snapshot}
            results[name] = self._compute_metrics(snapshot, plan, thresholds[name])
        if live:
            self.running_evaluator(model, dataset, calibration=calibration)
        self.aggregated, self.results = aggregated, results
        if output_dir is not None or self.artifact_options.get("enabled", False):
            self.write_artifacts(output_dir, epoch)
        return results

    __call__ = evaluate

    def write_artifacts(self, output_dir=None, epoch=None):
        """Export the latest completed evaluation without running the model again."""
        if not self.results:
            raise ValueError("complete an evaluation before exporting artifacts")
        if output_dir is None:
            output_dir = self.artifact_options.get("output_dir")
        if output_dir is None:
            run_dir = self.config.get("tag_dir") or self.config.get("jepa_dir")
            if run_dir is None:
                raise ValueError("set evaluator.artifacts.output_dir or pass output_dir to export artifacts")
            output_dir = Path(run_dir) / "evaluation"
        root = Path(output_dir).expanduser().resolve()
        if epoch is not None:
            if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
                raise ValueError("artifact epoch must be a nonnegative integer")
            root /= f"epoch_{epoch:06d}"
        self.artifacts = {
            name: write_plan_artifacts(root / name, name, self.aggregated[name]["test"],
                                       values, self.artifact_options, trace=self.traces.get(name),
                                       label_rule=self.plans[name].label_rule)
            for name, values in self.results.items()
        }
        return deepcopy(self.artifacts)
