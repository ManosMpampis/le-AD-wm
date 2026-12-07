"""Run a LeWM experiment on each PSM split directory."""

from run_smd import run_experiments


def find_datasets(root, _data):
    directories = [root, *sorted(path for path in root.iterdir() if path.is_dir())]
    datasets = []
    for directory in directories:
        splits = [directory / f"{split}.csv" for split in ("train", "test", "test_label")]
        if not any(path.exists() for path in splits):
            continue
        for path in splits:
            if not path.is_file():
                raise ValueError(f"missing PSM split file {path}")
        datasets.append((directory, None))
    if not datasets:
        raise ValueError(f"no PSM split directories found in {root}")
    return datasets


def main(argv=None):
    return run_experiments("psm", "PSM", find_datasets, __doc__, argv)


if __name__ == "__main__":
    raise SystemExit(main())
