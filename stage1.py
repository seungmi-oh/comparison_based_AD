"""Stage 1: pixel-wise defect classification."""
import os

import torch
import torch.nn.functional as F

from common import (Logger, cosine_lr, dataset_dir, device, loader, run_dir, save_checkpoint, seed_everything,
                    set_lr)
from config import DATASETS
from data import ImageFolderSet, StoredSyntheticSet, seed_worker
from evaluate import classification_maps, pr_metrics, stitch
from networks import Detector


def train_step(model, optimizer, images, mask):
    """One update with binary cross-entropy against the synthetic defect mask."""
    loss = F.binary_cross_entropy(model(images), mask)
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
    optimizer.step()
    return loss.item()


def validate(model, datasets, args, dev, log):
    """Monitoring only: AUPR of the classification branch on the synthetic and the real test set."""
    for name, (dataset, chip_size) in datasets.items():
        scores, truth = classification_maps(model, loader(dataset, args, args.batch_size), dev)
        if chip_size:
            scores, truth = stitch(scores, dataset.paths, chip_size), stitch(truth, dataset.paths, chip_size)
        log(f'  {name} test AUPR: {pr_metrics(scores, truth)["aupr"]:.2f}')


def train(args):
    seed_everything(args.seed)
    dev = device()
    out_dir = run_dir(args)
    checkpoint = os.path.join(out_dir, 'stage1_classification.pt')
    if os.path.exists(checkpoint) and not args.overwrite:
        raise SystemExit(f'{checkpoint} already exists (use --overwrite, another --run or another --out_root)')
    log = Logger(os.path.join(out_dir, 'train_stage1.log'))
    log(str(vars(args)))

    model = Detector(args.method).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    train_set = StoredSyntheticSet(dataset_dir(args.syn_root, args.data))
    train_loader = loader(train_set, args, args.batch_size, shuffle=True, worker_init_fn=seed_worker)
    validation = {
        'synthetic': (ImageFolderSet(dataset_dir(args.syn_root, args.data), 'test'), None),
        'real': (ImageFolderSet(dataset_dir(args.data_root, args.data), 'test'), DATASETS[args.data]['chip_size']),
    }
    log(f'train {len(train_set)}, ' + ', '.join(f'{k} test {len(v[0])}' for k, v in validation.items()))

    total = args.decoder_epochs + args.epochs
    for epoch in range(total):
        lr = cosine_lr(args.lr, args.lr_decay, epoch, total)
        set_lr(optimizer, lr)
        if epoch == 0:
            model.encoder.requires_grad_(False)
        elif epoch == args.decoder_epochs:
            model.encoder.requires_grad_(True)
        for name, parameter in model.encoder.named_parameters():    # batch norm stays fixed
            if 'bn' in name:
                parameter.requires_grad = False
        model.train()
        model.encoder.eval()

        loss_sum, count = 0.0, 0
        for images, mask in train_loader:
            images = [x.to(dev) for x in images]
            loss = train_step(model, optimizer, images, mask.to(dev))
            loss_sum += loss * len(mask)
            count += len(mask)
        log(f'epoch {epoch + 1}/{total}  loss {loss_sum / count:.4f}  lr {lr:.2e}')

        if (epoch + 1) % args.eval_every == 0 or epoch == total - 1:
            validate(model, validation, args, dev, log)
        save_checkpoint(checkpoint, args, model=model.state_dict())
    log(f'saved {checkpoint}')
