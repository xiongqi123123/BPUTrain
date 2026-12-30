"""The network: 3 convolutions with pooling, then 2 fully connected layers, for 32x32 colour images."""

from torch import nn


def build():
    def block(a, b):
        return nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)

    return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), nn.Flatten(),
                         nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, 10))
