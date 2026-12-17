"""Figures written by the test command."""
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
from matplotlib import pyplot as plt  # noqa: E402

from config import IMAGE_SIZE, NORM_MEAN, NORM_STD  # noqa: E402
from evaluate import patch_position  # noqa: E402


def pr_curves(results, path):
    """results: {name: output of evaluate.pr_metrics}"""
    plt.figure(figsize=(5, 5))
    for name, result in results.items():
        plt.plot(result['recall'], result['precision'], label=f"{name} (AUPR {result['aupr']:.2f})")
    plt.xlabel('recall')
    plt.ylabel('precision')
    plt.legend()
    plt.savefig(path, dpi=200, bbox_inches='tight')
    plt.close()


def score_histogram(scores, ground_truth, path):
    """Distribution of the scores of defective and normal pixels."""
    scores, truth = scores.ravel(), ground_truth.ravel()
    plt.figure(figsize=(5, 4))
    plt.hist([scores[truth], scores[~truth]], bins=500, range=(0, 1), density=True, histtype='stepfilled',
             alpha=0.3, color=['r', 'g'], label=['defective', 'normal'])
    plt.yscale('symlog')
    plt.legend(frameon=False)
    plt.savefig(path, bbox_inches='tight')
    plt.close()


def patch_figures(test_set, scores, ground_truth, threshold, save_dir, stitched):
    """One figure per test patch, as in the paper experiments, with white margins between the panels:
    reference | test | ground truth | score map | prediction (at the f1-max threshold).
    stitched: scores and ground_truth are whole chips, which are cut back into the patches here.
    Figures are written to <save_dir>/<type of the patch: good or defect>/."""
    chips = sorted({patch_position(p)[0] for p in test_set.paths}) if stitched else None
    maximum = scores.max() or 1.0
    margin = np.full((IMAGE_SIZE, 10, 3), 255, np.uint8)
    for image_type in set(test_set.types):
        os.makedirs(os.path.join(save_dir, image_type), exist_ok=True)
    for index, path in enumerate(test_set.paths):
        if stitched:
            chip, y, x = patch_position(path)
            region = (chips.index(chip), slice(y, y + IMAGE_SIZE), slice(x, x + IMAGE_SIZE))
        else:
            region = index
        score, truth = scores[region], ground_truth[region]
        prediction = score >= threshold

        images = []
        for image in test_set[index][0]:    # undo the normalization
            rgb = image.permute(1, 2, 0).numpy() * NORM_STD + NORM_MEAN
            images.append(cv2.cvtColor(np.uint8(np.clip(255 * rgb, 0, 255).round()), cv2.COLOR_RGB2BGR))
        gray = np.uint8(np.mean([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images], axis=0))
        heat = cv2.applyColorMap(np.uint8(255 * score / maximum), cv2.COLORMAP_JET)
        heat = cv2.addWeighted(heat, 0.7, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), 0.3, 0)
        masks = [cv2.cvtColor(np.uint8(mask) * 255, cv2.COLOR_GRAY2BGR) for mask in (truth, prediction)]
        panels = images + [masks[0], heat, masks[1]]

        figure = np.concatenate([part for panel in panels for part in (panel, margin)][:-1], axis=1)
        name = os.path.splitext(os.path.basename(path))[0]
        cv2.imwrite(os.path.join(save_dir, test_set.types[index], f'{name}.jpg'), figure)
