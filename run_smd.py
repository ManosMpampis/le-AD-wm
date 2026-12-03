"""Run each SMD experiment config on each individual machine."""

import argparse
from pathlib import Path
import re
import shlex
import subprocess
import sys

from utils.config import load_experiment_config


REPO = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=REPO.parent / "datasets" / "SMD",
                        help="SMD directory containing train, test and test_label (default: ../datasets/SMD)")
    parser.add_argument("--config-dir", type=Path, default=REPO / "configs",
                        help="directory of experiment YAML files (default: configs)")
    parser.add_argument("--device", help="override the device in each config")
    parser.add_argument("--version", help="override the run version in each config")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    args = parser.parse_args()

    root = args.data_root.expanduser().resolve()
    machines = sorted(
        path.name for path in (root / "train").glob("machine-*.txt")
        if re.fullmatch(r"machine-[0-9]+-[0-9]+\.txt", path.name) and path.is_file()
    )
    if not machines:
        parser.error(f"no SMD machine files found in {root / 'train'}")
    for machine in machines:
        for split in ("test", "test_label"):
            path = root / split / machine
            if not path.is_file():
                parser.error(f"missing SMD machine file {path}")

    config_dir = args.config_dir.expanduser().resolve()
    experiments = []
    for path in sorted(config_dir.glob("*")):
        if path.suffix not in (".yml", ".yaml") or not path.is_file():
            continue
        config = load_experiment_config(path)
        data = config.get("data")
        if not isinstance(data, dict) or str(data.get("name", "")).lower() != "smd":
            continue
        phases = config.get("phases")
        if phases is not None and (not isinstance(phases, dict) or len(phases) not in (1, 2)):
            parser.error(f"{path} must define one or two named phases")
        script = "lewm_reconstruction.py" if phases and len(phases) == 2 else "lewm.py"
        experiments.append((path, script))
    if not experiments:
        parser.error(f"no SMD experiment configs found in {config_dir}")

    options = ["--data-root", str(root)]
    for flag, value in (("--device", args.device), ("--version", args.version)):
        if value is not None:
            options.extend((flag, value))

    failures = 0
    for machine in machines:
        for config, script in experiments:
            command = [sys.executable, str(REPO / script), "--config", str(config), "--fname", machine, *options]
            print(shlex.join(command), flush=True)
            if not args.dry_run:
                result = subprocess.run(command, cwd=REPO)
                if result.returncode:
                    failures += 1
                    print(f"{machine} / {config.name} exited with status {result.returncode}", file=sys.stderr)

    if failures:
        print(f"{failures} of {len(machines) * len(experiments)} runs failed", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
