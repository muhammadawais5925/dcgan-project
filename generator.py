import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, latent_dim=100, channels=1, features=64):
        super().__init__()
        self.net = nn.Sequential(
            self._block(latent_dim, features * 8, 4, 1, 0),   # 4x4
            self._block(features * 8, features * 4, 4, 2, 1), # 8x8
            self._block(features * 4, features * 2, 4, 2, 1), # 16x16
            self._block(features * 2, features, 4, 2, 1),     # 32x32
            nn.ConvTranspose2d(features, channels, 4, 2, 1),  # 64x64
            nn.Tanh()
        )

    def _block(self, in_c, out_c, k, s, p):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(True)
        )

    def forward(self, x):
        return self.net(x)
