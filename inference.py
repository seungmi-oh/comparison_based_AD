"""Test a trained model: classification branch, NF branch and their weighted sum (proposed)."""
import os

import numpy as np

from common import Logger, dataset_dir, device, load_checkpoint, loader, run_dir, seed_everything
from config import DATASETS
from data import ImageFolderSet
from evaluate import (classification_maps, combine, flow_anomaly_maps, log_likelihood_maps, pr_metrics,
                      search_weight, stitch)
from plots import patch_figures, pr_curves, score_histogram
from stage2 import build_flows, load_detector


def test(args):
    seed_everything(args.seed)
    dev = device()
    test_data = args.test_data or args.data     # another dataset for the cross-domain experiments
    out_dir = os.path.join(run_dir(args), f'test_{test_data}')

    model = load_detector(args, dev)
    flows = build_flows(model, args.method, dev)
    states = load_checkpoint(os.path.join(run_dir(args), 'stage2_nf.pt'))['flows']
    for flow, state in zip(flows, states):
        flow.load_state_dict(state)

    # likelihoods are normalized by their maximum over the normal training images of the test dataset
    train_set = ImageFolderSet(dataset_dir(args.data_root, test_data), 'train')
    test_set = ImageFolderSet(dataset_dir(args.data_root, test_data), 'test')
    train_maps = log_likelihood_maps(model, flows, loader(train_set, args, args.batch_size), dev)
    test_maps = log_likelihood_maps(model, flows, loader(test_set, args, args.batch_size), dev)

    nf = flow_anomaly_maps(test_maps, [m.max() for m in train_maps])
    cls, truth = classification_maps(model, loader(test_set, args, args.batch_size), dev)
    cls = cls.astype(np.float64)

    chip_size = DATASETS[test_data]['chip_size']
    if chip_size:
        cls, nf, truth = (stitch(x, test_set.paths, chip_size) for x in (cls, nf, truth))

    os.makedirs(out_dir, exist_ok=True)
    result_file = os.path.join(out_dir, 'results.txt')
    if os.path.exists(result_file):
        os.remove(result_file)
    log = Logger(result_file)

    if args.w is None:
        w, curve = search_weight(cls, nf, truth)
        with open(os.path.join(out_dir, 'w_search.csv'), 'w') as f:
            f.write('w,aupr\n' + ''.join(f'{v},{100 * a}\n' for v, a in curve))
    else:
        w = args.w
    proposed = combine(cls, nf, w)
    results = {'classification': pr_metrics(cls, truth), 'NF': pr_metrics(nf, truth),
               'proposed': pr_metrics(proposed, truth)}

    log(f'{args.method} run{args.run}: trained on {args.data}, tested on {test_data}')
    for name, r in results.items():
        label = f'{name} (w={w})' if name == 'proposed' else name
        log(f'{label:22s} AUPR {r["aupr"]:.2f}  F1-max {r["f1_max"]:.2f}')

    pr_curves(results, os.path.join(out_dir, 'pr_curves.png'))
    score_histogram(proposed, truth, os.path.join(out_dir, 'score_histogram.pdf'))
    if args.save_maps:
        map_dir = os.path.join(out_dir, 'maps')
        threshold = results['proposed']['threshold']
        patch_figures(test_set, proposed, truth, threshold, os.path.join(map_dir, 'patches'), bool(chip_size))
