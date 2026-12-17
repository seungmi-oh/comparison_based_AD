"""Small helpers shared by training and testing."""
import math
import os
import random
import subprocess

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import DATASETS


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def dataset_dir(root, name):
    return os.path.join(root, DATASETS[name]['path'])


def run_dir(args):
    return os.path.join(args.out_root, args.data, args.method, f'run{args.run}')


def loader(dataset, args, batch_size, shuffle=False, **kwargs):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=args.workers,
                      pin_memory=torch.cuda.is_available(), **kwargs)


def cosine_lr(base_lr, decay, epoch, total_epochs):
    """Cosine decay from base_lr towards base_lr * decay**3."""
    floor = base_lr * decay ** 3
    return floor + (base_lr - floor) * (1 + math.cos(math.pi * epoch / total_epochs)) / 2


def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group['lr'] = lr


class Logger:
    """Prints and appends to a file."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path

    def __call__(self, message=''):
        print(message, flush=True)
        with open(self.path, 'a') as f:
            f.write(f'{message}\n')


def git_commit():
    try:
        return subprocess.check_output(['git', '-c', 'core.fileMode=false', 'describe', '--always', '--dirty'],
                                       cwd=os.path.dirname(os.path.abspath(__file__)), text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def save_checkpoint(path, args, **states):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(states, args=vars(args), commit=git_commit()), path)


def load_checkpoint(path):
    if not os.path.isfile(path):
        raise SystemExit(f'checkpoint not found: {path}')
    return torch.load(path, map_location='cpu')
