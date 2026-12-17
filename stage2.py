"""Stage 2: train one normalizing flow per level on the features of the frozen encoder (normal data only)."""
import os

import torch
import torch.nn.functional as F

from common import (Logger, cosine_lr, dataset_dir, device, load_checkpoint, loader, run_dir, save_checkpoint,
                    seed_everything, set_lr)
from config import DATASETS, IMAGE_SIZE, METHODS
from data import ImageFolderSet
from evaluate import flow_anomaly_maps, log_likelihood_maps, pr_metrics, stitch
from networks import Detector, NormalizingFlow


def load_detector(args, dev):
    """The detector with its stage-1 weights, frozen."""
    model = Detector(args.method)
    path = os.path.join(run_dir(args), 'stage1_classification.pt')
    model.load_state_dict(load_checkpoint(path)['model'])
    return model.to(dev).eval().requires_grad_(False)


def build_flows(model, method, dev):
    spec = METHODS[method]
    image = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=dev)
    with torch.no_grad():
        features = model.features([image, image])[1]
    return [NormalizingFlow(f.shape[1], spec['flow_blocks'], spec['clamp']).to(dev) for f in features]


def train_step(model, flows, optimizers, images):
    """One update of every flow: maximize log sigmoid of the per-dimension log-likelihood."""
    with torch.no_grad():
        features = model.features(images)[1]
    losses = []
    for flow, optimizer, feature in zip(flows, optimizers, features):
        loss = -F.logsigmoid(flow(feature)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def train(args):
    seed_everything(args.seed)
    dev = device()
    out_dir = run_dir(args)
    checkpoint = os.path.join(out_dir, 'stage2_nf.pt')
    if os.path.exists(checkpoint) and not args.overwrite:
        raise SystemExit(f'{checkpoint} already exists (use --overwrite, another --run or another --out_root)')
    log = Logger(os.path.join(out_dir, 'train_stage2.log'))
    log(str(vars(args)))

    model = load_detector(args, dev)
    flows = build_flows(model, args.method, dev)
    optimizers = [torch.optim.Adam(flow.parameters(), lr=args.lr) for flow in flows]

    data_dir = dataset_dir(args.data_root, args.data)
    train_set = ImageFolderSet(data_dir, 'train')
    test_set = ImageFolderSet(data_dir, 'test')
    train_loader = loader(train_set, args, args.batch_size, shuffle=True)
    log(f'train {len(train_set)}, real test {len(test_set)}')

    for epoch in range(args.epochs):
        lr = cosine_lr(args.lr, args.lr_decay, epoch, args.epochs)
        for flow, optimizer in zip(flows, optimizers):
            set_lr(optimizer, lr)
            flow.train()

        totals, count = [0.0] * len(flows), 0
        for images, _ in train_loader:
            images = [x.to(dev) for x in images]
            losses = train_step(model, flows, optimizers, images)
            totals = [t + loss * len(images[0]) for t, loss in zip(totals, losses)]
            count += len(images[0])
        per_level = '  '.join(f'level{i} {t / count:.4f}' for i, t in enumerate(totals))
        log(f'epoch {epoch + 1}/{args.epochs}  loss {per_level}  lr {lr:.2e}')

        if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
            evaluate_flows(model, flows, train_set, test_set, args, dev, log)
        save_checkpoint(checkpoint, args, flows=[flow.state_dict() for flow in flows])
    log(f'saved {checkpoint}')


def evaluate_flows(model, flows, train_set, test_set, args, dev, log):
    """Monitoring only: AUPR of the NF branch on the real test set."""
    train_maps = log_likelihood_maps(model, flows, loader(train_set, args, args.batch_size), dev)
    test_maps = log_likelihood_maps(model, flows, loader(test_set, args, args.batch_size), dev)
    scores = flow_anomaly_maps(test_maps, [m.max() for m in train_maps])
    truth = torch.stack([test_set[i][1] for i in range(len(test_set))]).numpy()
    chip_size = DATASETS[args.data]['chip_size']
    if chip_size:
        scores, truth = stitch(scores, test_set.paths, chip_size), stitch(truth, test_set.paths, chip_size)
    log(f'  real test AUPR (NF): {pr_metrics(scores, truth)["aupr"]:.2f}')
