"""Store synthetic defect sets made from the normal training images.

    python generate_synthetic_defects.py --data chip_side --syn_root /path/to/new_folder

Writes <syn_root>/<dataset>/pair_set/{train,test}/{good,defect}. Stage 1 trains on the train split and
monitors itself on the test split.
"""
import argparse
import os
import random

import cv2
import numpy as np
import torch

from common import dataset_dir, seed_everything
from config import DATA_ROOT, DATASETS, NORM_MEAN, NORM_STD, SYN_ROOT
from data import SyntheticTrainSet

SPLITS = {'train': dict(repeats=2, good_fraction=0.0), 'test': dict(repeats=1, good_fraction=0.5)}


def to_bgr(tensor):
    """Normalized (3, H, W) tensor -> uint8 BGR image."""
    mean, std = torch.tensor(NORM_MEAN).view(3, 1, 1), torch.tensor(NORM_STD).view(3, 1, 1)
    image = ((tensor * std + mean) * 255).type(torch.uint8).numpy().transpose(1, 2, 0)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def mask_to_bgr(mask):
    return np.repeat((mask * 255).type(torch.uint8).numpy().transpose(1, 2, 0), 3, axis=2)


def write(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, image)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', required=True, choices=DATASETS)
    parser.add_argument('--data_root', default=DATA_ROOT)
    parser.add_argument('--syn_root', default=SYN_ROOT)
    parser.add_argument('--seed', type=int, default=221)
    args = parser.parse_args()

    out_dir = os.path.join(dataset_dir(args.syn_root, args.data), 'pair_set')
    for split in SPLITS:
        target = os.path.join(out_dir, split)
        if os.path.isdir(target) and os.listdir(target):
            raise SystemExit(f'{target} already has data - choose another --syn_root')

    seed_everything(args.seed)
    dataset = SyntheticTrainSet(dataset_dir(args.data_root, args.data))
    count = len(dataset)
    order = list(range(count))
    for split, spec in SPLITS.items():
        for repeat in range(1, spec['repeats'] + 1):
            random.shuffle(order)
            n_good = int(count * spec['good_fraction'])
            for i, index in enumerate(order):
                dataset.aug_ratio = 0.0 if i < n_good else 1.0
                images, mask, defective_image = dataset.sample(index)
                name = f'{os.path.basename(dataset.paths[index])[:-4]}_sample{repeat * count + index:04d}.png'
                label = 'defect' if mask.any() else 'good'
                masks = [mask if i == defective_image else mask * 0 for i in range(2)]
                tiles = [to_bgr(x) for x in images] + [mask_to_bgr(m) for m in masks]
                write(os.path.join(out_dir, split, label, name), np.concatenate(tiles, axis=1))
        print(f'{split}: done')


if __name__ == '__main__':
    main()
