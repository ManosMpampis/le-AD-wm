"""Calibrate the selected model and score its saved inference export."""

import argparse
from pathlib import Path

import torch

from models.builders import get_model
from utils.checkpointing import FINAL_CHECKPOINT, Checkpoints
from utils.common_config import get_test_dataset
from utils.evaluation_logging import record_evaluation
from utils.evaluator import Evaluator
from utils.utils import Logger


def resolve_device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA was requested ({name}) but PyTorch cannot access a CUDA device")
    return device


def _evaluate(model, evaluator, test, calibration, directory, epoch, logger, *, report_dir):
    results = evaluator.evaluate(model, test, calibration=calibration, live=True,
                                 output_dir=report_dir, epoch=epoch)
    record_evaluation(directory, logger, results, epoch, calibration, selected=True)
    return results


def final_evaluation(best_path, model, evaluator, train, test, logger, *, save_final=True, evaluate_dir=""):
    selected = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(selected["model"])
    calibration = evaluator.calibrate(model, train)
    final = {key: selected[key] for key in ("epoch", "best", "model", "inference", "config")}
    final.update(kind="inference", calibration=calibration)
    directory = best_path.parent
    results = _evaluate(model, evaluator, test, calibration, directory, selected["epoch"], logger,
                        report_dir=f"{directory}/evaluation{evaluate_dir}")
    if save_final:
        Checkpoints.save(final, directory / FINAL_CHECKPOINT)
    return results


def score_checkpoint(path, *, device=None, output_dir=None, data_root=None):
    path = Path(path).expanduser().resolve()
    final = torch.load(path, map_location="cpu", weights_only=False)
    if final.get("kind") != "inference":
        raise ValueError(f"{path} is not an inference export; use {FINAL_CHECKPOINT}")
    config, metadata = final["config"], final["inference"]
    device = resolve_device(device or config.get("device", "cpu"))
    data = dict(metadata["data"])
    if data_root is not None:
        data["root"] = str(Path(data_root).expanduser().resolve())
    test = get_test_dataset(data, normalization=metadata["normalization"])
    model = get_model(metadata["framework"]).to(device)
    model.load_state_dict(final["model"])
    directory = Path(output_dir).expanduser().resolve() if output_dir else path.parent / "score"
    logger = Logger(config["version"], verbose=3, file_path=directory, use_tensorboard=False, file_name="score")
    try:
        options = {"amp": metadata["framework"].get("amp"), **metadata["evaluator"]}
        evaluator = Evaluator(options, device=device, logger=logger)
        return _evaluate(model, evaluator, test, final["calibration"], directory, final["epoch"], logger,
                         report_dir=directory)
    finally:
        logger.finalize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--device")
    parser.add_argument("--output-dir")
    parser.add_argument("--data-root")
    args = parser.parse_args()
    score_checkpoint(args.checkpoint, device=args.device, output_dir=args.output_dir, data_root=args.data_root)
