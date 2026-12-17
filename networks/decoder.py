"""Decoder of the pixel-wise classification branch."""
import torch
from torch import nn

from .encoder import BasicBlock, conv1x1, conv3x3, init_weights

UP_BLOCKS = [2, 2, 1, 1]   # residual blocks per upsampling stage


class PixelDecoder(nn.Module):
    """U-Net-like decoder with skip connections. Returns the defect probability map (B, 1, H, W).

    levels: encoder levels of the input features, shallow to deep
    channels: channels of each of those features
    """

    def __init__(self, levels, channels, reduction=4):
        super().__init__()
        self.levels = tuple(levels)
        depth = max(self.levels)
        skip_channels = dict(zip(self.levels, channels))

        top = channels[-1]
        base = top // 3             # the deepest twin feature is cat(ref, test, difference)
        width = base // reduction
        self.bottleneck = nn.Sequential(conv1x1(top, base // 2), nn.ReLU(inplace=True),
                                        conv1x1(base // 2, base), nn.ReLU(inplace=True))
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.blocks = nn.ModuleList()
        current = base
        for i, level in enumerate(range(depth - 1, 0, -1)):
            planes = width // 2 ** i
            stage = [BasicBlock(current + skip_channels.get(level, 0), planes)]
            stage += [BasicBlock(planes, planes) for _ in range(1, UP_BLOCKS[i])]
            self.blocks.append(nn.Sequential(*stage))
            current = planes

        out1 = width // 2 ** (depth - 1)
        out2 = width // 2 ** depth
        self.conv1 = conv3x3(current + skip_channels.get(0, 0), out1)
        self.bn1 = nn.BatchNorm2d(out1)
        self.conv2 = conv3x3(out1, out2)
        self.bn2 = nn.BatchNorm2d(out2)
        self.conv3 = conv3x3(out2, 1)
        self.relu = nn.ReLU(inplace=True)
        init_weights(self)

    def forward(self, features):
        skips = list(features[:-1])
        x = self.bottleneck(features[-1])
        for block, level in zip(self.blocks, range(max(self.levels) - 1, 0, -1)):
            x = self.upsample(x)
            if level in self.levels:
                x = torch.cat((skips.pop(), x), dim=1)
            x = block(x)
        x = self.upsample(x)
        if 0 in self.levels:
            x = torch.cat((skips.pop(), x), dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(self.upsample(x))))
        return torch.sigmoid(self.conv3(x))
