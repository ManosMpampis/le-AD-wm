"""Create complete evaluation windows and map score intervals to raw labels."""

import numpy as np
from torch.utils.data import Dataset


class MappingDataset(Dataset):
    """A read-only chronological view of an already preprocessed series."""

    def __init__(self, dataset, input_window, stride, include_last_window=False, *, defer_tail=False):
        data = dataset if isinstance(dataset, np.ndarray) else dataset.data
        self.data = np.asarray(data)
        if self.data.ndim != 2:
            raise ValueError("evaluation data must have shape (time, channels)")
        targets = getattr(dataset, "targets", None)
        targets = np.empty(0) if targets is None else np.asarray(targets)
        if targets.ndim != 1 or targets.size not in (0, len(self.data)):
            raise ValueError("targets must be empty or contain one label per timestep")
        self.targets = (targets != 0 if targets.size else
                        np.zeros(len(self.data), dtype=bool))
        self.label_counts = np.concatenate(([0], np.cumsum(self.targets)))
        self.input_window = input_window
        last_start = len(self.data) - input_window
        self.starts = list(range(0, last_start + 1, stride))
        self.tail = None
        if include_last_window and self.starts and self.starts[-1] != last_start:
            if defer_tail:
                self.tail = self._window(last_start, len(self.starts))
            else:
                self.starts.append(last_start)

    def __getitem__(self, index):
        return self._window(self.starts[index], index)

    def _window(self, start, index):
        end = start + self.input_window
        return {"ts_org": self.data[start:end],
                "meta": {"start_idx": start, "index": index}}

    def __len__(self):
        return len(self.starts)

    def labels_for(self, intervals, rule="any", threshold=None):
        """Classify each covered half-open interval on the original label axis."""
        starts, ends = intervals.T
        counts = self.label_counts[ends] - self.label_counts[starts]
        if rule == "any":
            return counts > 0
        if rule == "count":
            return counts >= threshold
        return counts >= threshold * (ends - starts)
