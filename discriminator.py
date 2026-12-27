import torch
import torch.nn as nn

class Discriminator(nn.Module):
    def __init__(self, channels=1, features=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, features, 4, 2, 1), # 32x32
            nn.LeakyReLU(0.2, inplace=True),
            self._block(features, features * 2, 4, 2, 1),     # 16x16
            self._block(features * 2, features * 4, 4, 2, 1), # 8x8
            self._block(features * 4, features * 8, 4, 2, 1), # 4x4
            nn.Conv2d(features * 8, 1, 4, 1, 0),
            nn.Sigmoid()
        )

    def _block(self, in_c, out_c, k, s, p):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, k, s, p, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.2, inplace=True)
        )

    def forward(self, x):
        return self.net(x).view(-1)
