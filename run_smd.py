"""Run a LeWM experiment on each SMD machine."""

import argparse
from pathlib import Path
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from utils.config import DEFAULT_VERSION, load_experiment_config, validate_experiment_name


REPO = Path(__file__).resolve().parent


def find_machines(root, _data):
    machines = sorted(
        path.name for path in (root / "train").glob("machine-*.txt")
        if re.fullmatch(r"machine-[0-9]+-[0-9]+\.txt", path.name) and path.is_file()
    )
    if not machines:
        raise ValueError(f"no SMD machine files found in {root / 'train'}")
    for machine in machines:
        for split in ("test", "test_label"):
            path = root / split / machine
            if not path.is_file():
                raise ValueError(f"missing SMD machine file {path}")
    return [(root, machine) for machine in machines]


def _experiments(config_path, config_dir, dataset):
    if config_path is not None:
        paths = [config_path.expanduser().resolve()]
    else:
        config_dir = config_dir.expanduser().resolve()
        paths = sorted(path for path in config_dir.iterdir()
                       if path.suffix in (".yml", ".yaml") and path.is_file())

    experiments = []
    for path in paths:
        config = load_experiment_config(path)
        data = config.get("data")
        if not isinstance(data, dict) or str(data.get("name", "")).lower() != dataset:
            if config_path is not None:
                raise ValueError(f"{path} must set data.name to {dataset}")
            continue
        phases = config.get("phases")
        if phases is not None and (not isinstance(phases, dict) or not phases):
            raise ValueError(f"{path} must define at least one named phase")
        experiments.append((path, config))
    if not experiments:
        raise ValueError(f"no {dataset.upper()} experiment configs found in {config_dir}")
    return experiments


def _data_root(override, data, folder):
    if override is not None:
        return override.expanduser().resolve()
    if data.get("root") is not None:
        return (REPO / Path(data["root"]).expanduser()).resolve()
    sibling = REPO.parent / "datasets" / folder
    return (sibling if sibling.is_dir() else REPO / "datasets" / folder).resolve()


def _run_series(path, config, root, fname, options, dry_run):
    command = [sys.executable, str(REPO / "lewm_reconstruction.py"), "--config"]
    selection = ["--data-root", str(root)]
    if fname is not None:
        selection.extend(("--fname", fname))
    if dry_run:
        print(shlex.join([*command, str(path), *selection, *options]), flush=True)
        return 0

    data = {**config["data"], "root": str(root)}
    if fname is None:
        data.pop("fname", None)
    else:
        data["fname"] = fname
    with TemporaryDirectory(prefix="lewm-series-") as temporary:
        copy_path = Path(temporary) / path.name
        copy_path.write_text(yaml.safe_dump({**config, "data": data}, sort_keys=False), encoding="utf-8")
        command = [*command, str(copy_path), *selection, *options]
        print(shlex.join(command), flush=True)
        return subprocess.run(command, cwd=REPO).returncode


def run_experiments(dataset, folder, discover, description, argv=None, *, default_config_dir=None):
    """Launch the configured phases once per (data directory, filename) discovered."""
    parser = argparse.ArgumentParser(description=description)
    configs = parser.add_mutually_exclusive_group(required=default_config_dir is None)
    configs.add_argument("--config", type=Path, help="experiment YAML")
    parser.set_defaults(config_dir=default_config_dir)
    if default_config_dir is not None:
        configs.add_argument("--config-dir", type=Path,
                             help="directory of experiment YAML files (default: configs)")
    parser.add_argument("--data-root", type=Path, help=f"dataset directory (overrides data.root for {folder})")
    parser.add_argument("--device", help="override the configured device")
    parser.add_argument("--version", help="override the configured run version")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args(argv)

    options = []
    for flag, value in (("--device", args.device), ("--version", args.version)):
        if value is not None:
            options.extend((flag, value))

    jobs = []
    try:
        for path, config in _experiments(args.config, args.config_dir, dataset):
            data = config["data"]
            root = _data_root(args.data_root, data, folder)
            if not root.is_dir():
                raise ValueError(f"dataset directory does not exist: {root}")
            for series_root, fname in discover(root, data):
                series_options = options
                if fname is None and series_root != root:
                    experiment = validate_experiment_name(config.get("experiment_name"), "experiment_name")
                    version = validate_experiment_name(args.version or config.get("version", DEFAULT_VERSION), "version")
                    output = (Path(config.get("output_root", "results")) / data["name"]
                              / experiment / version / f"{dataset}-{series_root.name}")
                    series_options = [*options, "--output-dir", str(output)]
                jobs.append((path, config, series_root, fname, series_options))
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))

    failures = 0
    for path, config, root, fname, series_options in jobs:
        status = _run_series(path, config, root, fname, series_options, args.dry_run)
        if status:
            failures += 1
            series = root / fname if fname is not None else root
            print(f"{series} / {path.name} exited with status {status}", file=sys.stderr)
    if failures:
        print(f"{failures} of {len(jobs)} runs failed", file=sys.stderr)
    return int(bool(failures))


def main(argv=None):
    return run_experiments("smd", "SMD", find_machines, __doc__, argv, default_config_dir=REPO / "configs")


if __name__ == "__main__":
    raise SystemExit(main())
