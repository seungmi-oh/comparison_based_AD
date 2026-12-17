"""Co-attention modules between reference features (ref) and test features (test), both (B, C, H, W).

Both return the fused difference map  relu(conv(cat(|ref - test|, |ref' - test'|))),
where ref' and test' are the features remixed by channel co-attention and spatially aligned.
"""
import torch
import torch.nn.functional as F
from torch import nn


def _remix_channels(features, affinity):
    """Mix the channels of `features` with a (B, C, C) channel affinity matrix."""
    flat = features.flatten(2).transpose(1, 2)                      # (B, HW, C)
    return torch.matmul(flat, affinity).transpose(1, 2).reshape(features.shape)


def _cosine_affinity(a, b):
    """Cosine similarity between every channel of a and every channel of b: (B, C, C)."""
    return F.cosine_similarity(a.unsqueeze(2), b.unsqueeze(1), dim=-1)


class _CoAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(2 * channels, channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)

    def align(self, ref, test):
        raise NotImplementedError

    def forward(self, ref, test):
        aligned_ref, aligned_test = self.align(ref, test)
        diff = torch.abs(ref - test)
        aligned_diff = torch.abs(aligned_ref - aligned_test)
        return self.relu(self.conv(torch.cat((diff, aligned_diff), dim=1)))


class ProjectionCoAttention(_CoAttention):
    """PCA (proposed): affinities and displacements are computed from 1-D row/column projections."""

    def __init__(self, channels, max_shift=1, temperature=0.05):
        super().__init__(channels)
        self.max_shift = max_shift
        self.temperature = temperature

    def align(self, ref, test):
        return self._align_to(test, ref), self._align_to(ref, test)

    def _align_to(self, source, target):
        """Remix the channels of `source` to resemble `target`, then shift it to the best alignment."""
        affinity = (_cosine_affinity(source.mean(3), target.mean(3))
                    + _cosine_affinity(source.mean(2), target.mean(2))) / 2
        remixed = _remix_channels(source, affinity)

        prob_h = self._shift_probabilities(target.mean(3), remixed.mean(3))     # vertical
        prob_w = self._shift_probabilities(target.mean(2), remixed.mean(2))     # horizontal
        joint = prob_h.unsqueeze(2) * prob_w.unsqueeze(1)
        joint = joint / (joint.sum(dim=(1, 2), keepdim=True) + 1e-8)

        shifts = range(-self.max_shift, self.max_shift + 1)
        aligned = 0.0
        for i, dh in enumerate(shifts):
            for j, dw in enumerate(shifts):
                weight = joint[:, i, j].view(-1, 1, 1, 1)
                aligned = aligned + weight * self._shift(self._shift(remixed, dh, dim=2), dw, dim=3)

        # match the channel-wise means to those of the target
        return aligned * (target.mean(dim=(-2, -1), keepdim=True)
                          / (aligned.mean(dim=(-2, -1), keepdim=True) + 1e-8))

    def _shift_probabilities(self, target, source):
        """Soft assignment over the shifts from the similarity of two (B, C, L) projections."""
        length = target.shape[2]
        scores = []
        for d in range(-self.max_shift, self.max_shift + 1):
            # NOTE: as in the code used for the paper, a negative d is scored like d = 0
            # (the padded tail is cut off again), although _shift() does apply it.
            pad = (d, 0) if d > 0 else (0, -d)
            shifted = F.pad(source, pad, mode='replicate')[:, :, :length] if d else source
            a, b = target.flatten(1), shifted.flatten(1)
            similarity = (a * b).sum(1) / ((a.norm(dim=1) + 1e-8) * (b.norm(dim=1) + 1e-8))
            scores.append(similarity)
        return F.softmax(torch.stack(scores, dim=1) / self.temperature, dim=1)

    @staticmethod
    def _shift(x, d, dim):
        """Shift by d pixels along dim (2: height, 3: width), replicating the border."""
        if d == 0:
            return x
        size = x.shape[dim]
        before, after = max(d, 0), max(-d, 0)
        pad = (0, 0, before, after) if dim == 2 else (before, after, 0, 0)
        return F.pad(x, pad, mode='replicate').narrow(dim, after, size)


class CombinedCoAttention(_CoAttention):
    """CCA: channel co-attention at every shift, weighted by its similarity to the target."""

    def align(self, ref, test):
        return self._align_to(test, ref), self._align_to(ref, test)

    @staticmethod
    def _align_to(source, target, radius=1):
        height, width = source.shape[-2:]
        padded = F.pad(source, [radius] * 4, 'replicate')
        flat_target = target.flatten(2)

        aligned = torch.zeros_like(source)
        for y in range(2 * radius + 1):
            for x in range(2 * radius + 1):
                shifted = padded[:, :, y:y + height, x:x + width]
                remixed = _remix_channels(shifted, _cosine_affinity(shifted.flatten(2), flat_target))
                similarity = _global_cosine(remixed, target)
                aligned += similarity * remixed

        # match the channel-wise means to those of the target
        return (aligned * target.mean(dim=(-2, -1), keepdim=True)) / (aligned.mean(dim=(-2, -1), keepdim=True) + 1e-8)


def _global_cosine(a, b):
    """Cosine similarity of two feature maps as whole vectors: (B, 1, 1, 1)."""
    norm_a = a.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
    norm_b = b.flatten(1).norm(dim=1).view(-1, 1, 1, 1)
    return ((a * b) / (norm_a * norm_b + 1e-8)).sum(dim=(1, 2, 3), keepdim=True)


COATTENTION = {'pca': ProjectionCoAttention, 'cca': CombinedCoAttention}
