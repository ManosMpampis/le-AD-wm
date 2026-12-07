"""Verify the shared encoder handoff in the four-phase SMD experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import yaml

from check_training_workflow import (
    BEST, FINAL, ROOT, check_training_checkpoints, cli, load, write_config, write_series,
)


def main():
    config = yaml.safe_load((ROOT / "configs/smd_all_lw.yml").read_text())
    config.update(epochs=1, batch_size=8, tensorboard=False, eval_every=0)
    config["data"].update(val_fraction=0.4, stride=64)
    config["evaluator"].update(metrics=["f1_score"])
    config["evaluator"]["artifacts"]["html"] = False
    for phase in config["phases"].values():
        if "data" in phase:
            phase["data"]["stride"] = 64

    with TemporaryDirectory(prefix="lewm-multiphase-") as temporary:
        root = Path(temporary)
        data = root / "data"
        rng = np.random.default_rng(42)
        labels = np.zeros(820, dtype=np.uint8)
        labels[260:300] = labels[-20:] = 1
        test = rng.normal(size=(len(labels), 38))
        test[labels == 1] += 5
        write_series(data, "train", rng.normal(size=(1120, 38)))
        write_series(data, "test", test)
        write_series(data, "test_label", labels)

        output = root / "run"
        config_path = write_config(root / "experiment.yml", config)
        args = ("--config", config_path, "--data-root", data, "--output-dir", output)
        cli("lewm_reconstruction.py", *args)
        source = output / "lw_reconstructor" / BEST
        encoder = {key.removeprefix("encoder."): tensor for key, tensor in load(source)["model"].items()
                   if key.startswith("encoder.")}
        assert encoder
        transfers = {"reconstruction": "encoder", "pre_trained_guided_forecasting": "backbone"}
        for index, name in enumerate(config["phases"]):
            phase = output / name
            check_training_checkpoints(phase, completed=1)
            final = load(phase / FINAL)
            assert final["config"]["phase_index"] == index
            if name in transfers:
                role = transfers[name]
                assert final["inference"][f"{role}_source"] == str(source)
                for key, tensor in encoder.items():
                    torch.testing.assert_close(final["model"][f"{role}.{key}"], tensor, rtol=0, atol=0)
            else:
                assert final["inference"]["encoder_source"] is None
                assert final["inference"]["backbone_source"] is None

        name = "pre_trained_guided_forecasting"
        cli("lewm_reconstruction.py", *args, "--score", "--phase", name)
        artifact = Path("epoch_000001/non_overlap_window/scores.csv")
        phase = output / name
        assert (phase / "evaluation" / artifact).read_bytes() == (phase / "score" / artifact).read_bytes()
    print("Four-phase training, shared encoder transfer, and named checkpoint scoring passed.")


if __name__ == "__main__":
    main()
