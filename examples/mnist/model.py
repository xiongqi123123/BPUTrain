"""The network: 3 fully connected layers, for 28x28 images as rows of 784 numbers."""

from torch import nn


def build():
    return nn.Sequential(nn.Linear(784, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10))
