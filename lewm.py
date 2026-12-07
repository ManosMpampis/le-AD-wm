"""Train one phase of a time-series experiment."""

import argparse
from pathlib import Path
import random
import shutil

import numpy as np
import torch
import yaml

import Scorer
from models.builders import get_model
from utils.checkpointing import (
    BEST_CHECKPOINT, FINAL_CHECKPOINT, LATEST_CHECKPOINT, Checkpoints, inference_metadata,
)
from utils.common_config import (
    get_criterion, get_dataset, get_optimizer, get_scheduler, get_test_dataset,
    get_train_dataloader, get_val_dataloader,
)
from utils.config import create_config
from utils.evaluator import Evaluator
from utils.trainer import Trainer
from utils.utils import Logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_experiment(args, update_dictionary=None):
    return create_config(
        args.config_env, args.config_exp, args.fname, args.version, update_dictionary,
        output_dir=args.output_dir, data_root=args.data_root,
    )


def _initialize_features(model, config, default_source):
    for role in ("backbone", "encoder"):
        settings = config["framework"].get(role, {})
        if not settings.get("Pretrain", False):
            continue
        source = settings.get("pretrained_from") or default_source
        if source is None:
            raise ValueError(f"{role} requests Pretrain and needs a checkpoint")
        source = Path(source).expanduser().resolve()
        checkpoint = torch.load(source, map_location="cpu", weights_only=False)
        state = checkpoint.get("model", checkpoint)
        source_stage = settings.get("pretrained_stage", role)
        prefix = f"{source_stage}."
        weights = {name[len(prefix):]: tensor for name, tensor in state.items() if name.startswith(prefix)}
        module = getattr(model, role)
        module.load_state_dict(weights if weights else state, strict=True)
        config[f"{role}_source"] = str(source)


def _copy_resume_history(source, directory, checkpoint):
    if source.parent == directory:
        return
    best = source if checkpoint["epoch"] == checkpoint["best"]["epoch"] else source.with_name(BEST_CHECKPOINT)
    shutil.copyfile(best, directory / BEST_CHECKPOINT)
    Checkpoints.save(checkpoint, directory / LATEST_CHECKPOINT)
    for filename in ("train.csv", "validation.csv", "epochs.jsonl", "test_evaluations.jsonl"):
        history = source.parent / filename
        if history.exists() and not (directory / filename).exists():
            shutil.copyfile(history, directory / filename)


def main(args, update_dictionary=None, *, phase_config=None, minimum_window=None,
         phase_source=None, final_evaluation=True):
    """Run one phase and return its best-validation checkpoint path."""
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    scoring = args.score or args.score_checkpoint or args.stage == "score"
    if scoring and args.resume is not None:
        raise ValueError("score and resume must be requested separately")
    if args.score_checkpoint:
        return Scorer.score_checkpoint(args.score_checkpoint, device=args.device,
                                       output_dir=args.output_dir, data_root=args.data_root)

    checkpoint = None
    if args.resume:
        resume_path = Path(args.resume).expanduser().resolve()
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    if phase_config is None:
        if not args.config_exp:
            raise ValueError("training or implicit scoring requires --config")
        experiment = resolve_experiment(args, update_dictionary)
        phases = experiment["phases"]
        requested = args.phase
        if requested is None and checkpoint is not None:
            requested = checkpoint["config"]["phase"]
        if requested is None and args.stage == "pretrain":
            requested = next(iter(phases))
        if requested is None and len(phases) == 1:
            requested = next(iter(phases))
        if requested not in phases:
            raise ValueError(f"select one phase with --phase ({', '.join(phases)}), or use lewm_reconstruction.py")
        phase_config = phases[requested]
        minimum_window = experiment["minimum_window"]

    config = phase_config
    if args.threads is not None:
        config["threads"] = args.threads
    elif config.get("threads") is not None:
        torch.set_num_threads(config["threads"])
    directory = Path(config["dir"])
    if scoring:
        return Scorer.score_checkpoint(directory / FINAL_CHECKPOINT, device=args.device,
                                       data_root=args.data_root)
    if args.resume == "":
        resume_path = directory / LATEST_CHECKPOINT
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
    if checkpoint is not None:
        if checkpoint.get("kind") != "training" or checkpoint["config"]["phase"] != config["phase"]:
            raise ValueError("resume requires a training checkpoint for the same phase")
        if checkpoint["epoch"] > config["epochs"]:
            raise ValueError("configured epochs precede the resume checkpoint's completed epoch")
        for role in ("encoder", "backbone"):
            key = f"{role}_source"
            if key in checkpoint["config"]:
                config[key] = checkpoint["config"][key]
    elif (directory / LATEST_CHECKPOINT).exists():
        raise ValueError(f"existing training run at {directory}; choose a new output or resume")

    device = Scorer.resolve_device(args.device or config.get("device", "cpu"))
    config["device"] = str(device)
    data = config["data"]
    normalization = checkpoint["inference"]["normalization"] if checkpoint is not None else None
    train, validation = get_dataset(data, minimum_window=minimum_window, normalization=normalization)
    data["root"] = str(Path(train.root).expanduser().resolve())
    framework = config["framework"]
    backbone = framework.get("backbone", {})
    input_stage = backbone if backbone.get("name", "identity") != "identity" else framework["encoder"]
    input_stage.setdefault("in_ch", input_stage.pop("in_channels", train.features))
    set_seed(config["seed"])
    model = get_model(framework).to(device)
    if checkpoint is None:
        source = args.pretrained_from or config.get("pretrained_from") or phase_source
        _initialize_features(model, config, source)

    train_loader = get_train_dataloader(config, train)
    val_loader = get_val_dataloader(config, validation)
    criterion = get_criterion(config["criterion"]).to(device)
    optimizer = get_optimizer(config["optimizer"], model)
    scheduler = get_scheduler(config["scheduler"], optimizer, config["epochs"])
    evaluator = test = test_loader =None
    if final_evaluation or config["eval_every"]:
        test = get_test_dataset(data, train)
        test_loader = get_val_dataloader(config, validation)
        evaluator = Evaluator(config["evaluator"], device=device)
        evaluator.check_plans(model, train, test)
    metadata = inference_metadata(config, train, model, evaluator)

    directory.mkdir(parents=True, exist_ok=True)
    if checkpoint is not None:
        _copy_resume_history(resume_path, directory, checkpoint)
    logger = Logger(config["version"], verbose=3, file_path=directory,
                    use_tensorboard=config.get("tensorboard", True), append=checkpoint is not None)
    try:
        with (directory / "config.yml").open("w") as stream:
            yaml.safe_dump(config, stream, sort_keys=False)
        logger.log(f"{config['phase']} | model={framework['name']} | device={device}")
        logger.log(f"Training rows={len(train.data)}, validation rows={len(validation.data)}")
        if metadata["training_split"]["validation_start"] == 0:
            logger.log("The validation split is too short for a window. Validation uses the training series.")
        if evaluator is not None:
            evaluator.logger = logger
        trainer = Trainer(config, model, criterion, optimizer, scheduler, device, logger)
        best = trainer.fit(train_loader, val_loader, inference=metadata, checkpoint=checkpoint,
                           evaluator=evaluator, calibration_data=train, test_data=test, test_loader=test_loader)
        best_path = directory / BEST_CHECKPOINT
        logger.log(f"Selected validation loss={best['validation_loss']:.6f} at epoch {best['epoch']}")
        if final_evaluation:
            Scorer.final_evaluation(best_path, model, evaluator, train, test, logger)
            Scorer.final_evaluation(directory / LATEST_CHECKPOINT, model, evaluator, train, test, logger, save_final=False, evaluate_dir="_latest")
        return best_path
    finally:
        logger.finalize()


def argument_parser(description="LeWM time-series experiments", *, default_config=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", "--config-exp", "--config_exp", dest="config_exp",
                        default=default_config, help="experiment YAML")
    parser.add_argument("--config-env", "--config_env", dest="config_env", help="optional environment YAML")
    parser.add_argument("--fname", help="dataset series filename")
    parser.add_argument("--version", help="experiment run version")
    parser.add_argument("--phase", help="run just this named phase")
    parser.add_argument("--stage", choices=("pretrain", "train", "score"))
    parser.add_argument("--score", action="store_true", help="score the saved inference export")
    parser.add_argument("--score-checkpoint", "--score_checkpoint", help="score an explicit final.pth.tar export")
    parser.add_argument("--resume", nargs="?", const="", help="resume latest or a named training checkpoint")
    parser.add_argument("--pretrained-from", "--pretrained_from", help="external feature checkpoint")
    parser.add_argument("--output-dir", help="experiment run or scoring output directory")
    parser.add_argument("--data-root", help="override the dataset root directory")
    parser.add_argument("--device", help="override the configured device")
    parser.add_argument("--threads", type=int, help="number of PyTorch CPU threads")
    return parser


if __name__ == "__main__":
    main(argument_parser().parse_args())
