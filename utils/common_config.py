"""Factories shared by LeWM pretraining and reconstruction."""
import numpy as np
import torch
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, CosineAnnealingWarmRestarts, MultiStepLR, ConstantLR, SequentialLR

from utils.collate import collate_custom
from losses import ActionForecastingLoss, LeWMLoss, ReconstructionLoss
from data import PSM, SMD, TSB

CRITERION_BUILDERS = {
    "recon_l1": ReconstructionLoss,
    "reconstruction": ReconstructionLoss,
    "lewm": LeWMLoss,
    "lewm_action_forecasting": ActionForecastingLoss,
}

DATASET_BUILDER = {
    "smd": SMD,
    "psm": PSM,
    "tsb": TSB,
}

def get_criterion(p):
    """Build a criterion selected by the steering or reconstruction config."""

    name = p["name"]
    if name not in CRITERION_BUILDERS:
        raise ValueError("Invalid criterion {}".format(name))
    return CRITERION_BUILDERS[name](**{key: value for key, value in p.items() if key != "name"})

def _dataset_options(p):
    options = dict(p)
    name = options.pop("name").lower()
    if name not in DATASET_BUILDER:
        raise ValueError(f"Unknown dataset {name!r}")
    if options.get("fname") == "all":
        raise ValueError("Select one dataset series by filename")
    options.pop("val_fraction", None)
    return DATASET_BUILDER[name], options


def get_dataset(p, *, minimum_window=None, normalization=None):
    builder, options = _dataset_options(p)
    train = builder(**options)
    window = train.wsz
    if minimum_window is not None:
        train.wsz = minimum_window
    validation = builder.validation_split(train, p.get("val_fraction", 0.1), normalization=normalization)
    train.wsz = validation.wsz = window
    return train, validation


def get_test_dataset(p, train_dataset=None, *, normalization=None):
    builder, options = _dataset_options(p)
    if train_dataset is not None:
        return builder.test_split(train_dataset)
    # Saved inference metadata uses lists. StandardScaler expects array statistics.
    return builder(**options, train=False, mean_data=np.asarray(normalization["mean"]),
                   std_data=np.asarray(normalization["scale"]))


def get_train_dataloader(p, dataset):
    return torch.utils.data.DataLoader(
        dataset,
        num_workers=p["num_workers"],
        batch_size=p["batch_size"],
        pin_memory=False,
        collate_fn=collate_custom,
        # A short-series fallback may contain fewer windows than one batch.
        drop_last=len(dataset) >= p["batch_size"],
        shuffle=True,
    )


def get_val_dataloader(p, dataset):
    return torch.utils.data.DataLoader(
        dataset,
        num_workers=p["num_workers"],
        batch_size=p["batch_size"],
        pin_memory=False,
        collate_fn=collate_custom,
        drop_last=False,
        shuffle=False,
    )


def get_optimizer(p, model):
    builders = {"sgd": torch.optim.SGD, "adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    name = p["name"].lower()
    if name not in builders:
        raise ValueError(f"Invalid optimizer {name}")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return builders[name](parameters, **p.get("optimizer_kwargs", {}))


def get_scheduler(p, optimizer, epoch):
    p = {**p.get("scheduler_kwargs", {}), **p}
    scheduler_name = p["name"]
    warmup_epochs = p.get("lr_warmup_epochs", 0)
    if type(warmup_epochs) is not int or not 0 <= warmup_epochs < epoch:
        raise ValueError("lr_warmup_epochs must be an integer between 0 and epochs - 1")
    end_epoch = epoch - warmup_epochs
    if scheduler_name == "cosine":
        eta_min = p.get("lr_eta_min", 0.0)
        scheduler = CosineAnnealingLR(optimizer, T_max=end_epoch, eta_min=eta_min)
    elif scheduler_name == "cosine_restart":
        eta_min = p.get("lr_eta_min", 0.0)
        cycle_period = p["T_period"]
        cycle_period_mul = p.get("T_mul", 1)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=cycle_period, T_mult=cycle_period_mul, eta_min=eta_min)
    elif scheduler_name == "step":
        scheduler = MultiStepLR(optimizer, milestones=p["lr_decay_epochs"], gamma=p["lr_decay_rate"])
    elif scheduler_name == "constant":
        scheduler = ConstantLR(optimizer, factor=1, total_iters=end_epoch)
    elif scheduler_name == "linear":
        scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=end_epoch)
    else:
        raise ValueError("Invalid learning rate schedule {}".format(scheduler_name))
    if not warmup_epochs:
        return scheduler
    warmup = LinearLR(
        optimizer, start_factor=p.get("warmup_start_factor", 0.1),
        end_factor=p.get("warmup_end_factor", 1), total_iters=warmup_epochs,
    )
    return SequentialLR(optimizer, [warmup, scheduler], milestones=[warmup_epochs])
