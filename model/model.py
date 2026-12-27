import torch
import torch.nn as nn
import torch.nn.functional as F

class AutoEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim:int , output_dim: int, privilege_bias: list[bool]):
        super().__init__()

        if len(privilege_bias) != 2:
           raise ValueError(f"privilege_bias setting must have only 2 elements but got {len(privilege_bias)}")

        self.privilege_bias = privilege_bias

        self.encoder = nn.Linear(input_dim, latent_dim)
        self.decoder = nn.Linear(latent_dim, output_dim)


    def forward(self, x):
        # ReLU gives a layer a privileged basis; without it the layer stays linear
        x = self.encoder(x)
        if self.privilege_bias[0]:
            x = F.relu(x)

        x = self.decoder(x)
        if self.privilege_bias[1]:
            x = F.relu(x)

        return x

if __name__ == "__main__":
    x = torch.rand(64, 10) # (B, N)
    for flags in ([False, False], [True, False], [False, True], [True, True]):
        model = AutoEncoder(input_dim=10, latent_dim=4, output_dim=10, privilege_bias=flags)
        h = model.encoder(x)
        out = model.decoder(F.relu(h) if flags[0] else h)
        expected = F.relu(out) if flags[1] else out
        assert model(x).shape == (64, 10)
        assert torch.equal(model(x), expected)
    print("ok")
