"""Anomaly score maps, full-chip stitching and pixel-level metrics."""
import os

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import auc, precision_recall_curve

from config import IMAGE_SIZE


@torch.no_grad()
def classification_maps(model, data_loader, device):
    """Defect probabilities (N, H, W) of the classification branch and the ground truth (N, H, W)."""
    model.eval()
    scores, masks = [], []
    for images, mask in data_loader:
        probability = model([x.to(device) for x in images])
        scores.append(probability[:, 0].cpu().numpy())
        masks.append(mask.numpy())
    return np.concatenate(scores), np.concatenate(masks)


@torch.no_grad()
def log_likelihood_maps(model, flows, data_loader, device):
    """One (N, H_l, W_l) log-likelihood tensor per level."""
    model.eval()
    maps = [[] for _ in flows]
    for images, _ in data_loader:
        features = model.features([x.to(device) for x in images])[1]
        for level, (flow, feature) in enumerate(zip(flows, features)):
            flow.eval()
            maps[level].append(flow(feature).double().cpu())
    return [torch.cat(m) for m in maps]


def flow_anomaly_maps(log_likelihoods, train_max):
    """Likelihoods relative to the normal training maximum, upsampled, inverted and averaged over levels."""
    total = 0.0
    for log_likelihood, maximum in zip(log_likelihoods, train_max):
        likelihood = torch.exp(log_likelihood - maximum).unsqueeze(1)
        upsampled = F.interpolate(likelihood, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear',
                                  align_corners=True)[:, 0].numpy()
        total = total + (upsampled.max() - upsampled)
    return total / len(log_likelihoods)


def patch_position(path):
    """'<chip>~..._init_h-<y>_w-<x>.png' -> (chip, y, x)"""
    name = os.path.basename(path).split('.')[0]
    parts = name.split('~')
    h_info, w_info = parts[-1].split('_')[-2:]
    return '~'.join(parts[:-1]), int(h_info.split('-')[-1]), int(w_info.split('-')[-1])


def stitch(patches, paths, chip_size):
    """Put patch maps back onto their chips. Scores of overlapping patches are averaged pairwise,
    ground truth masks are combined with OR. Returns (chips, H, W) in sorted chip order."""
    positions = [patch_position(p) for p in paths]
    chips = sorted({chip for chip, _, _ in positions})
    is_mask = patches.dtype == bool
    full = np.zeros((len(chips), *chip_size), dtype=bool if is_mask else np.float64)
    height, width = patches.shape[-2:]
    for patch, (chip, y, x) in zip(patches, positions):
        region = full[chips.index(chip), y:y + height, x:x + width]
        if is_mask:
            region |= patch
        else:
            region[region != 0] = 0.5 * (region[region != 0] + patch[region != 0])
            region[region == 0] = patch[region == 0]
    return full


def pr_metrics(scores, ground_truth):
    """Pixel-level AUPR, f1-max (both in %) and the threshold that gives f1-max."""
    precision, recall, thresholds = precision_recall_curve(ground_truth.ravel(), scores.ravel())
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total != 0)
    best = int(np.argmax(f1))
    return dict(aupr=100 * auc(recall, precision), f1_max=100 * f1[best],
                threshold=thresholds[min(best, len(thresholds) - 1)], precision=precision, recall=recall)


def combine(classification, flow, w):
    """A = (1 - w) * A_flow + w * A_classification"""
    if w == 0:
        return flow
    if w == 1:
        return classification
    return (1 - w) * flow + w * classification


def search_weight(classification, flow, ground_truth, stages=(6, 6, 5)):
    """Coarse-to-fine grid search of w in [0, 1] maximizing AUPR.

    Each stage searches a window as wide as the previous grid spacing around the best value.
    Returns (best w, [(w, AUPR), ...]).
    """
    truth = ground_truth.ravel()
    difference = classification - flow

    def aupr(w):
        precision, recall, _ = precision_recall_curve(truth, (flow + w * difference).ravel())
        return float(auc(recall, precision))

    low, high = 0.0, 1.0
    history = []
    for stage, n_samples in enumerate(stages):
        results = [(float(w), aupr(float(w))) for w in np.linspace(low, high, n_samples)]
        history += results
        if stage == len(stages) - 1:
            break
        half = (high - low) / (n_samples - 1) / 2.0
        best = max(results, key=lambda r: r[1])[0]
        low, high = best - half, best + half
        if low < 0.0:
            low, high = 0.0, min(1.0, high - low)
        if high > 1.0:
            low, high = max(0.0, low - (high - 1.0)), 1.0

    best_w = round(float(max(history, key=lambda r: r[1])[0]), 3)
    curve = {}
    for w, value in history:
        curve[round(w, 3)] = max(value, curve.get(round(w, 3), value))
    return best_w, sorted(curve.items())
