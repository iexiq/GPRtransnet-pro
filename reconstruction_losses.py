import torch.nn as nn
import torch.nn.functional as F

from basic_function import MSSSIM


class EpsReconstructionLoss(nn.Module):
    """Dielectric reconstruction loss on normalized epsilon maps."""

    def __init__(self):
        super().__init__()
        self.msssim = MSSSIM()

    def forward(self, eps_pred, eps_true):
        loss_eps_mse = F.mse_loss(eps_pred, eps_true)
        loss_eps_msssim = 1.0 - self.msssim(eps_pred, eps_true)
        loss_eps = loss_eps_mse + loss_eps_msssim
        return {
            "loss_eps": loss_eps,
            "loss_eps_mse": loss_eps_mse,
            "loss_eps_msssim": loss_eps_msssim,
        }
