"""ResNet18 encoder (from torchvision's ResNet, with reflect padding)."""
from torch import nn

LEVEL_CHANNELS = {0: 64, 1: 64, 2: 128, 3: 256}


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, padding_mode='reflect', bias=False)


def conv1x1(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False)


def init_weights(module):
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(out_channels, out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(conv1x1(in_channels, out_channels, stride),
                                            nn.BatchNorm2d(out_channels))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ResNet18Encoder(nn.Module):
    """Returns the features of the requested levels (0: stem, 1-3: ResNet layers)."""

    def __init__(self, levels):
        super().__init__()
        self.levels = tuple(levels)
        self.channels = [LEVEL_CHANNELS[level] for level in self.levels]

        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, padding_mode='reflect', bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        for level in range(1, max(self.levels) + 1):
            out_channels, stride = LEVEL_CHANNELS[level], 1 if level == 1 else 2
            in_channels = LEVEL_CHANNELS[level - 1]
            setattr(self, f'layer{level}', nn.Sequential(BasicBlock(in_channels, out_channels, stride),
                                                         BasicBlock(out_channels, out_channels)))
        init_weights(self)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        features = [x] if 0 in self.levels else []
        x = self.maxpool(x)
        for level in range(1, max(self.levels) + 1):
            x = getattr(self, f'layer{level}')(x)
            if level in self.levels:
                features.append(x)
        return features
