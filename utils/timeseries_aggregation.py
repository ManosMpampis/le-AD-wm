"""Place model score rows on the raw-time axis or reduce them per input window."""

from contextlib import contextmanager
from numbers import Integral

import numpy as np
import torch


@contextmanager
def evaluation_mode(model):
    """Temporarily put every submodule in eval mode without discarding mixed modes."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


class TimeseriesAggregator:
    """Accumulate complete windows using one placement rule in either pass.

    A model score is a dict with a real-valued tensor `fused` of shape
    (batch, raw timesteps). A cropped row specifies its window-relative
    `offset`. The optional plan crop intersects this native span before
    signed latency is applied and the resulting span is clipped to the series.
    """

    def __init__(self, input_window, *, axis="timestep", crop=None, latency_offset=0,
                 reduction=None, require_non_overlap=False, device="cpu"):
        if isinstance(input_window, bool) or not isinstance(input_window, Integral) or input_window < 1:
            raise ValueError("input_window must be a positive integer")
        if axis not in ("timestep", "window"):
            raise ValueError("axis must be timestep or window")
        if reduction not in (None, "mean", "sum") or (axis == "timestep" and reduction is not None):
            raise ValueError("window reduction must be mean or sum; timestep scores retain raw values")
        if isinstance(latency_offset, bool) or not isinstance(latency_offset, Integral):
            raise ValueError("latency_offset must be a signed integer")
        if crop is not None and (
            not isinstance(crop, (list, tuple)) or len(crop) != 2
            or any(isinstance(bound, bool) or not isinstance(bound, Integral) for bound in crop)
            or not 0 <= crop[0] < crop[1] <= input_window
        ):
            raise ValueError("crop must be a nonempty [start, end) interval within the input window")
        self.input_window = input_window
        self.axis = axis
        self.crop = (0, input_window) if crop is None else tuple(crop)
        self.latency_offset = latency_offset
        self.reduction = reduction or "mean"
        self.require_non_overlap = require_non_overlap
        self.device = torch.device(device)
        self.reset(0, 0)

    def reset(self, series_length, window_count):
        self.series_length = series_length
        output_count = series_length if self.axis == "timestep" else window_count
        self.record = np.zeros(output_count, dtype=np.float64)
        self.counts = np.zeros(output_count, dtype=np.int32)
        self.indices = np.arange(output_count)
        self.input_intervals = np.zeros((window_count, 2), dtype=np.int64)
        self.scored_intervals = np.zeros((window_count, 2), dtype=np.int64)
        self.intervals = (self.scored_intervals if self.axis == "window" else
                          np.column_stack((self.indices, self.indices + 1)))
        self._last_scored_end = 0

    def _score_rows(self, output):
        fused = output["fused"]
        offset = output.get("offset", 0)
        left = max(offset, self.crop[0])
        right = min(offset + fused.shape[1], self.crop[1])
        values = fused[:, left - offset:max(left, right) - offset]
        if torch.is_tensor(values):
            values = values.detach().cpu()
            if values.dtype == torch.bfloat16:
                values = values.float()
            values = values.numpy()
        return values, left + self.latency_offset

    def update_record(self, output, starts, indices):
        """Consume a batch in chronological order, yielding each affected output slice."""
        scores, offset = self._score_rows(output)
        for row, start, index in zip(scores, starts, indices, strict=True):
            start, index = int(start), int(index)
            self.input_intervals[index] = (start, start + self.input_window)
            position = start + offset
            a = min(self.series_length, max(0, position))
            b = min(self.series_length, max(0, position + len(row)))
            self.scored_intervals[index] = (a, b)
            if a == b:
                yield index, slice(0, 0)
                continue
            if self.require_non_overlap and a < self._last_scored_end:
                raise ValueError("scored intervals overlap in a non-overlap plan")
            self._last_scored_end = b
            values = row[a - position:b - position]
            if self.axis == "window":
                placed = slice(index, index + 1)
                values = (values.sum(dtype=np.float64) if self.reduction == "sum"
                          else values.mean(dtype=np.float64))
            else:
                placed = slice(a, b)
            self.record[placed] += values
            self.counts[placed] += 1
            yield index, placed

    def update(self, model, batch):
        """Score complete input windows and yield their chronological arrivals."""
        x = batch["ts_org"].to(self.device, dtype=torch.float32).transpose(1, 2).contiguous()
        meta = batch["meta"]
        return self.update_record(model.score(x), meta["start_idx"], meta["index"])

    def evaluate_ts(self, model, dataloader):
        """Score a dataset in batches and return the final accumulated state."""
        dataset = dataloader.dataset
        self.reset(len(dataset.data), len(dataset))
        with evaluation_mode(model):
            for batch in dataloader:
                for _ in self.update(model, batch):
                    pass
        return self.result()

    def result(self):
        """Snapshot scores, original half-open intervals and coverage."""
        scores = np.divide(self.record, self.counts, out=np.zeros_like(self.record), where=self.counts > 0)
        return {"axis": self.axis, "scores": scores, "indices": self.indices.copy(),
                "intervals": self.intervals.copy(), "cover_counts": self.counts.copy(),
                "input_intervals": self.input_intervals.copy(),
                "scored_intervals": self.scored_intervals.copy()}
