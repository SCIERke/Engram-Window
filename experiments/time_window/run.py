"""Train an autoencoder on one feature group at a time, in sequence.

Run from the repository root:
    python -m experiments.time_window.run
"""
import torch
from torch.utils.data import DataLoader

from data.dataset import EngramDataset
from experiments.time_window.loss_function import MSEMaskedLoss
from experiments.time_window.train import train_by_phase
from model.model import AutoEncoder


def run(device: str = "cpu") -> dict[str, list[float]]:
  torch.manual_seed(0)

  dataset = EngramDataset(n_samples=1024, n_features=20, p_active=0.1,
                          group_ratio={'A': 0.4, 'B': 0.4})
  loader = DataLoader(dataset, batch_size=64, shuffle=True)
  model = AutoEncoder(input_dim=20, latent_dim=8, output_dim=20, privilege_bias=[False, True]).to(device)
  # Plain SGD: momentum (e.g. Adam) would keep moving weights after their phase ends
  optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

  phases = {'A': 1000,
            'B': 1000,
            'BG': 1000}

  history = train_by_phase(model, loader, optimizer, dataset.masks.to(device), phases, MSEMaskedLoss('mean'))

  assert {name: len(losses) for name, losses in history.items()} == phases
  return history


if __name__ == "__main__":
  run()
