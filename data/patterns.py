import torch

def generate_patterns(n_samples: int, n_features: int, p_active: float) -> torch.Tensor:
  if not(p_active >= 0 and p_active <= 1):
    raise ValueError(f"p_active must range 0-1 but got {p_active}")

  return (torch.rand(n_samples, n_features) < p_active).float()


# Example Usage
if __name__ == "__main__":
  n_samples = 5
  n_features = 5
  p_active = 0.1

  memory_a = generate_patterns(n_samples=n_samples,
                      n_features=n_features,
                      p_active=p_active)
  memory_b = generate_patterns(n_samples=n_samples,
                    n_features=n_features,
                    p_active=p_active)