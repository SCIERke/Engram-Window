from torch.utils.data import Dataset
import torch
from data.patterns import generate_patterns
import math

_GROUP_KEY_TO_ID = {
  'A': 0,
  'B': 1,
  'BG': 2
}

_ID_TO_GROUP_KEY = {
  0: 'A',
  1: 'B',
  2: 'BG'
}

def validate_ratio_group(group_ratio: dict[str, float]):
  if any(key not in ['A', 'B'] for key in group_ratio):
    raise ValueError(f"Groups must be A or B (BG is filled automatically) but got {list(group_ratio)}")

  if any(ratio < 0 for ratio in group_ratio.values()):
    raise ValueError(f"Ratios must not be negative but got {group_ratio}")

  total = sum(group_ratio.values())
  if total > 1.0 + 1e-9:
    raise ValueError(f"Ratios must sum to at most 1.0 but got {total}")

class EngramDataset(Dataset):
  """Random binary patterns whose features are split into groups A, B and BG.

  inputs: (n_samples, n_features) patterns
  masks:  (n_features,) group id of each feature, see _ID_TO_GROUP_KEY
  """

  def __init__(self, n_samples: int, n_features: int, p_active: float, group_ratio: dict[str, float]):
    validate_ratio_group(group_ratio)

    # 1e-9 guards against float error, e.g. 100 * 0.29 = 28.999...
    sizes = {group: math.floor(n_features * ratio + 1e-9) for group, ratio in group_ratio.items()}
    # Background group gets every feature that A and B did not take
    sizes['BG'] = n_features - sum(sizes.values())

    masks = []
    inputs = []
    for group, k in sizes.items():
      masks.append(torch.full((k,), _GROUP_KEY_TO_ID[group]))
      inputs.append(generate_patterns(n_samples, k, p_active))

    self.masks = torch.cat(masks, dim=0) # Told us about which index belong to which features like 0 1 2
    self.inputs = torch.cat(inputs, dim=1)

  def __len__(self):
    return len(self.inputs)

  def __getitem__(self, idx):
    return self.inputs[idx]

if __name__ == "__main__":
  dataset = EngramDataset(n_samples=5, n_features=10, p_active=0.1,
                          group_ratio={'A': 0.4, 'B': 0.4})
  print(dataset.masks)
  print(dataset.inputs)

  assert dataset.masks.tolist() == [0] * 4 + [1] * 4 + [2] * 2
  assert dataset.inputs.shape == (5, 10)
  assert len(dataset) == 5 and dataset[0].shape == (10,)
