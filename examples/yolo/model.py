"""The network: a detector of the size of YOLOv5n. Its backbone sends half of the channels of a stage around the blocks
(CSPNet), pools with three sizes (SPP), and passes features down and up again between maps of 3 sizes (FPN and PANet)."""

import torch
from torch import nn


def conv(a, b, kernel=1, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, kernel, stride, kernel // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Block(nn.Module):
    def __init__(self, a, add):
        super().__init__()
        self.main, self.add = nn.Sequential(conv(a, a), conv(a, a, 3)), add

    def forward(self, x):
        return x + self.main(x) if self.add else self.main(x)


class Stage(nn.Module):
    def __init__(self, a, b, depth, add=True):
        super().__init__()
        self.main = nn.Sequential(conv(a, b // 2), *[Block(b // 2, add) for _ in range(depth)])
        self.around, self.join = conv(a, b // 2), conv(b, b)

    def forward(self, x):
        return self.join(torch.cat([self.main(x), self.around(x)], 1))


class Pool(nn.Module):
    """Maxima of 5, 9 and 13 pixels around: a maximum of 5 of a maximum of 5 is one of 9."""

    def __init__(self, a):
        super().__init__()
        self.into, self.pool, self.out = conv(a, a // 2), nn.MaxPool2d(5, 1, 2), conv(a * 2, a)

    def forward(self, x):
        maps = [self.into(x)]
        for _ in range(3):
            maps.append(self.pool(maps[-1]))
        return self.out(torch.cat(maps, 1))


class Detector(nn.Module):
    """Returns (images, places, 5 + classes), see boxes.py for the places: x, y, w, h, whether there is an object, and its
    class. In evaluation these are numbers from 0 to 1, in training those before the sigmoid."""

    def __init__(self, classes, width=16):
        super().__init__()
        a, b, c, d, e = (width * k for k in (1, 2, 4, 8, 16))
        self.numbers = 5 + classes
        self.small = nn.Sequential(conv(3, a, 3, 2), conv(a, b, 3, 2), Stage(b, b, 1), conv(b, c, 3, 2), Stage(c, c, 2))
        self.middle = nn.Sequential(conv(c, d, 3, 2), Stage(d, d, 3))
        self.large = nn.Sequential(conv(d, e, 3, 2), Stage(e, e, 1), Pool(e), conv(e, d))
        self.up = nn.Upsample(scale_factor=2)
        self.down_middle = nn.Sequential(Stage(e, d, 1, add=False), conv(d, c))
        self.down_small = Stage(d, c, 1, add=False)
        self.half_small, self.up_middle = conv(c, c, 3, 2), Stage(d, d, 1, add=False)
        self.half_middle, self.up_large = conv(d, d, 3, 2), Stage(e, e, 1, add=False)
        self.heads = nn.ModuleList(nn.Conv2d(n, 3 * self.numbers, 1) for n in (c, d, e))
        for head, cells in zip(self.heads, (80, 40, 20)):  # start where most places see nothing: 8 objects in an image
            with torch.no_grad():
                bias = head.bias.view(3, -1)
                bias[:, 4] = -torch.log(torch.tensor(cells * cells / 8 - 1))
                bias[:, 5:] = -torch.log(torch.tensor(classes / 0.6 - 1))

    def forward(self, x):
        small = self.small(x)
        middle = self.middle(small)
        large = self.large(middle)
        middle = self.down_middle(torch.cat([self.up(large), middle], 1))
        small = self.down_small(torch.cat([self.up(middle), small], 1))
        middle = self.up_middle(torch.cat([self.half_small(small), middle], 1))
        large = self.up_large(torch.cat([self.half_middle(middle), large], 1))
        maps = [head(m).flatten(2).transpose(1, 2) for head, m in zip(self.heads, (small, middle, large))]
        out = torch.cat(maps, 1).view(len(x), -1, self.numbers)
        return out if self.training else out.sigmoid()
