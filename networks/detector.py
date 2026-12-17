"""Encoder + (co-attention) + pixel-wise classification decoder."""
import torch
from torch import nn

from config import METHODS
from .coattention import COATTENTION
from .decoder import PixelDecoder
from .encoder import ResNet18Encoder


class Detector(nn.Module):
    """Takes a list of images [reference, test]."""

    def __init__(self, method):
        super().__init__()
        spec = METHODS[method]
        self.flow_index = [spec['levels'].index(level) for level in spec['flow_levels']]
        self.encoder = ResNet18Encoder(spec['levels'])
        channels = list(self.encoder.channels)

        self.coattention = None
        if spec['coattention']:
            self.coattention = nn.ModuleList(COATTENTION[spec['coattention']](c) for c in channels)

        channels[-1] *= 3
        self.decoder = PixelDecoder(spec['levels'], channels)

    def features(self, images):
        """Returns (decoder inputs, flow inputs), one feature map per level."""
        ref_features = self.encoder(images[0])
        test_features = self.encoder(images[1])
        differences = []
        for i, (ref, test) in enumerate(zip(ref_features, test_features)):
            differences.append(self.coattention[i](ref, test) if self.coattention else torch.abs(ref - test))

        decoder_inputs = list(differences)
        decoder_inputs[-1] = torch.cat((ref_features[-1], test_features[-1], differences[-1]), dim=1)
        return decoder_inputs, [differences[i] for i in self.flow_index]

    def forward(self, images):
        return self.decoder(self.features(images)[0])
