"""Train a model on one feature group at a time, in sequence."""
from itertools import chain, islice, repeat

import torch
from torch.utils.data import DataLoader

from data.dataset import _GROUP_KEY_TO_ID


def train_by_phase(
  model: torch.nn.Module,
  loader: DataLoader,
  optimizer: torch.optim.Optimizer,
  masks: torch.Tensor,
  phases: dict[str, int],
  loss_fn: torch.nn.Module,
) -> dict[str, list[float]]:
  # ==== Validate =====
  if not phases:
    raise ValueError("phases must not be empty")

  for name, steps in phases.items():
    if name not in _GROUP_KEY_TO_ID:
      raise ValueError(f"Unknown group {name!r}, expected one of {list(_GROUP_KEY_TO_ID)}")
    if steps <= 0:
      raise ValueError(f"Phase {name!r} needs a positive number of steps, got {steps}")
    if not (masks == _GROUP_KEY_TO_ID[name]).any():
      raise ValueError(f"Phase {name!r} has no features in masks")

  # ==== Train ====
  model.train()
  history = {}
  for name, steps in phases.items():
    # Loss do backpropagation only masked feature
    phase_masks = masks == _GROUP_KEY_TO_ID[name]

    history[name] = _train_phase(model, loader, optimizer, loss_fn, phase_masks, steps)

    print(f"phase {name:<2} | {steps:>5} steps | loss {history[name][0]:.4f} -> {history[name][-1]:.4f}")

  return history


def _train_phase(
  model: torch.nn.Module,
  loader: DataLoader,
  optimizer: torch.optim.Optimizer,
  loss_fn: torch.nn.Module,
  feature_mask: torch.Tensor,
  steps: int,
) -> list[float]:
  # Restart the loader as often as needed (reshuffling each time)
  batches = islice(chain.from_iterable(repeat(loader)), steps)

  losses = []
  for x in batches:
    x = x.to(feature_mask.device) * feature_mask  # silence the other groups
    loss = loss_fn(model(x), x, feature_mask)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())

  return losses
