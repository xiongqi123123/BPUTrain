"""The network: a small ViT for 32x32 colour images, in 64 patches of 4x4. It averages the tokens at the end instead of
reading a class token, which is as good on small images and simpler."""

import torch
from torch import nn


class ViT(nn.Module):
    def __init__(self, width, depth, heads, classes):
        super().__init__()
        self.patch, self.pos = nn.Conv2d(3, width, 4, 4), nn.Parameter(torch.randn(1, 64, width) * 0.02)
        self.blocks = nn.Sequential(*(nn.TransformerEncoderLayer(width, heads, 4 * width, 0.0, "gelu", batch_first=True,
                                                                 norm_first=True) for _ in range(depth)))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, classes)

    def forward(self, x):
        return self.head(self.norm(self.blocks(self.patch(x).flatten(2).transpose(1, 2) + self.pos)).mean(1))


def build(width=192, depth=4, classes=10):
    return ViT(width, depth, width // 64, classes)
