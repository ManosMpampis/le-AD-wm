"""Training objectives for the registered LeWM experiments."""

from losses.lewm import LeWMLoss
from losses.lw_action_forecasting import ActionForecastingLoss
from losses.reconstruction import ReconL1Loss, ReconstructionLoss, reconstruction_error
from losses.sigreg import SIGReg

__all__ = ["ActionForecastingLoss", "LeWMLoss", "ReconL1Loss", "ReconstructionLoss",
           "SIGReg", "reconstruction_error"]
