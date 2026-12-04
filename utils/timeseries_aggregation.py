"""Place model score rows on the raw-time axis or reduce them per input window."""

from numbers import Integral

import numpy as np
import torch

from utils.collate import collate_custom


class TimeseriesAggregator:
    """Accumulate complete windows using one placement rule in either pass.

    Model scores have shape (batch, raw timesteps). The plan crop slices each
    score row before signed latency shifts it on the series axis.
    """

    def __init__(self, input_window, *, axis="timestep", crop=None, latency_offset=0,
                 reduction=None, require_non_overlap=False, device="cpu", amp=None):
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
        amp = amp or {}
        self.amp_enabled = amp.get("enabled", False)
        dtype = amp.get("dtype", "torch.bfloat16")
        self.amp_dtype = getattr(torch, dtype.removeprefix("torch.")) if isinstance(dtype, str) else dtype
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

    def _score_rows(self, scores):
        left, right = self.crop
        values = scores[:, left:right]
        if torch.is_tensor(values):
            values = values.detach().cpu()
            if values.dtype == torch.bfloat16:
                values = values.float()
            values = values.numpy()
        return values, left + self.latency_offset

    def update_record(self, scores, starts, indices, *, tail_only=False):
        """Consume a batch in chronological order, yielding each affected output slice."""
        scores, offset = self._score_rows(scores)
        for row, start, index in zip(scores, starts, indices, strict=True):
            start, index = int(start), int(index)
            self.input_intervals[index] = (start, start + self.input_window)
            position = start + offset
            a = min(self.series_length, max(0, position))
            b = min(self.series_length, max(0, position + len(row)))
            if tail_only:
                a = min(b, max(a, self._last_scored_end))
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

    @torch.no_grad()
    def update(self, model, batch, *, tail_only=False):
        """Score complete input windows and yield their chronological arrivals."""
        x = batch["ts_org"].to(self.device, dtype=torch.float32).transpose(1, 2).contiguous()
        meta = batch["meta"]
        with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.amp_enabled):
            scores = model.score(x)
        return self.update_record(scores, meta["start_idx"], meta["index"], tail_only=tail_only)

    def iter_updates(self, model, dataloader, *, log=None):
        """Score regular windows, then try the uncovered suffix of an optional final window."""
        dataset = dataloader.dataset
        tail = getattr(dataset, "tail", None)
        self.reset(len(dataset.data), len(dataset) + int(tail is not None))
        for batch in dataloader:
            yield from self.update(model, batch)
        if tail is None or self._last_scored_end == self.series_length:
            return

        # A right-aligned full input preserves model shape and score placement.
        batch = collate_custom([tail])
        try:
            updates = self.update(model, batch, tail_only=True)
        except (ValueError, RuntimeError, AssertionError) as error:
            if log is not None:
                log(f"Warning: could not score final window starting at {tail['meta']['start_idx']}: {error}")
        else:
            yield from updates

    def evaluate_ts(self, model, dataloader, *, log=None):
        """Score a dataset in batches and return the final accumulated state."""
        for _ in self.iter_updates(model, dataloader, log=log):
            pass
        return self.result()

    def result(self):
        """Snapshot scores, original half-open intervals and coverage."""
        scores = np.divide(self.record, self.counts, out=np.zeros_like(self.record), where=self.counts > 0)
        return {"axis": self.axis, "series_length": self.series_length,
                "scores": scores, "indices": self.indices.copy(),
                "intervals": self.intervals.copy(), "cover_counts": self.counts.copy(),
                "input_intervals": self.input_intervals.copy(),
                "scored_intervals": self.scored_intervals.copy()}
