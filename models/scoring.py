"""Manage model mode during scoring."""

from contextlib import contextmanager

import torch


@contextmanager
def evaluation_mode(model):
    """Temporarily put every submodule in eval mode without discarding mixed modes."""
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training
