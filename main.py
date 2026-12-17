"""Command line entry point.

    python main.py stage1 --method twin_pca --data chip_side     # pixel-wise classification
    python main.py stage2 --method twin_pca --data chip_side     # normalizing flows
    python main.py test   --method twin_pca --data chip_side     # classification, NF and proposed
    python main.py test   --method twin_pca --data chip_side --test_data ball_side    # cross-domain

Hyperparameters default to the paper's values (config.py).
"""
import argparse

from benchmark import benchmark
from config import DATA_ROOT, DATASETS, HPARAMS, METHODS, OUT_ROOT, SEEDS, SYN_ROOT
from inference import test
import stage1
import stage2


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--method', required=True, choices=METHODS)
    common.add_argument('--data', required=True, choices=DATASETS, help='dataset the model is trained on')
    common.add_argument('--run', type=int, default=0, help='repetition index (output folder run<N>)')
    common.add_argument('--seed', type=int, help='default: the seed of the released model (config.SEEDS)')
    common.add_argument('--workers', type=int, default=8)
    common.add_argument('--data_root', default=DATA_ROOT)
    common.add_argument('--syn_root', default=SYN_ROOT, help='stored synthetic sets (stage 1 validation)')
    common.add_argument('--out_root', default=OUT_ROOT)

    for name in ('stage1', 'stage2'):
        sub = commands.add_parser(name, parents=[common])
        sub.add_argument('--batch_size', type=int)
        sub.add_argument('--lr', type=float)
        sub.add_argument('--epochs', type=int)
        sub.add_argument('--lr_decay', type=float)
        sub.add_argument('--eval_every', type=int)
        sub.add_argument('--overwrite', action='store_true', help='replace an existing checkpoint')
        if name == 'stage1':
            sub.add_argument('--decoder_epochs', type=int, help='epochs before the encoder is fine-tuned (Nd)')

    sub = commands.add_parser('test', parents=[common])
    sub.add_argument('--test_data', choices=DATASETS, help='default: --data')
    sub.add_argument('--batch_size', type=int, default=32)
    sub.add_argument('--w', type=float, help='weight of the classification branch (default: grid search)')
    sub.add_argument('--save_maps', action='store_true', help='write input | GT | score map | prediction figures')

    sub = commands.add_parser('benchmark')
    sub.add_argument('--method', required=True, choices=METHODS)
    sub.add_argument('--batch_size', type=int, default=32)
    sub.add_argument('--repeats', type=int, default=20)

    args = parser.parse_args(argv)
    if args.command != 'benchmark' and args.seed is None:
        args.seed = SEEDS[args.method][args.data][1 if args.command == 'stage2' else 0]
    if args.command in ('stage1', 'stage2'):
        defaults = HPARAMS[args.method][args.data][0 if args.command == 'stage1' else 1]
        for key, value in defaults.items():
            if getattr(args, key) is None:
                setattr(args, key, value)
    return args


if __name__ == '__main__':
    args = parse_args()
    {'stage1': stage1.train, 'stage2': stage2.train, 'test': test, 'benchmark': benchmark}[args.command](args)
