import torch
import torch.nn as nn


class MSEMaskedLoss(nn.Module):
  """Squared error over the features selected by a boolean feature_mask of shape (n_features,)."""

  def __init__(self, reduction: str = 'mean'):
    super().__init__()
    if reduction not in ['mean', 'sum']:
      raise ValueError(f"Reduction type is not correct! Accept only: ['mean', 'sum'] but got {reduction}")

    self.reduction = reduction

  def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor, feature_mask: torch.Tensor) -> torch.Tensor:
    if y_pred.shape != y_true.shape:
      raise ValueError(f"Input Size mismatch got\n y_pred: {y_pred.shape}\ny_true: {y_true.shape}")

    if feature_mask.dtype != torch.bool:
      raise ValueError(f"feature_mask must be boolean but got {feature_mask.dtype}")

    error = (y_pred - y_true)[..., feature_mask] ** 2
    return error.mean() if self.reduction == 'mean' else error.sum()
