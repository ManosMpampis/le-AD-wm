"""Training objectives for the registered LeWM experiments."""

from losses.lewm import LeWMLoss
from losses.reconstruction import ReconL1Loss, ReconstructionLoss, reconstruction_error
from losses.sigreg import SIGReg

__all__ = ["LeWMLoss", "ReconL1Loss", "ReconstructionLoss", "SIGReg", "reconstruction_error"]
