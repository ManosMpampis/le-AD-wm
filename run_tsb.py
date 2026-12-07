"""Run a LeWM experiment on each TSB series in the selected directory."""

import re

from run_smd import run_experiments


def find_series(root, data):
    series = sorted(
        path.name for path in root.glob("*.csv")
        if path.is_file() and (data.get("train_end") is not None or re.search(r"_tr_[0-9]+_1st_[0-9]+$", path.stem))
    )
    if not series:
        raise ValueError(f"no TSB series found in {root}; expected CSVs ending _tr_<N>_1st_<M>.csv or data.train_end")
    return [(root, filename) for filename in series]


def main(argv=None):
    return run_experiments("tsb", "TSB-AD-M", find_series, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
