"""Datasets, methods and hyperparameters."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # parent of this folder
DATA_ROOT = f'{ROOT}/semi-AD'            # real images
SYN_ROOT = f'{ROOT}/semi-AD_syn'         # stored synthetic defect sets
OUT_ROOT = f'{ROOT}/outputs'

# (stage 1, stage 2) seeds of the released models; used unless --seed is given
SEEDS = {
    'twin_vanilla': {'chip_side': (1759500050, 1762242688), 'ball_side': (1759504405, 1762261244),
                     'wafer': (1760428601, 1762255894)},
    'twin_cca':     {'chip_side': (1759640575, 1762209780), 'ball_side': (1762422485, 1762432222),
                     'wafer': (1760525880, 1762225060)},
    'twin_pca':     {'chip_side': (1762957176, 1762959302), 'ball_side': (1762874732, 1762882470),
                     'wafer': (1762950589, 1762957961)},
}

IMAGE_SIZE = 256
NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]

# path: folder below DATA_ROOT / SYN_ROOT
# chip_size: (height, width) when patch scores are stitched back into full chips before evaluation
DATASETS = {
    'chip_side': dict(path='IC_substrate/chip_side', chip_size=(5036, 4040)),
    'ball_side': dict(path='IC_substrate/ball_side', chip_size=(5036, 4040)),
    'wafer':     dict(path='Wafer/patterned',        chip_size=None),
}

# coattention: None (difference map), 'cca' or 'pca' (projection-based, proposed)
# levels: ResNet18 levels passed to the decoder      flow_levels: levels that get a normalizing flow
# flow_blocks / clamp: number of invertible blocks n and clamping value alpha of each flow
METHODS = {
    'twin_vanilla': dict(coattention=None,  levels=(0, 1), flow_levels=(0,), flow_blocks=3, clamp=1.2),
    'twin_cca':     dict(coattention='cca', levels=(0, 1), flow_levels=(0,), flow_blocks=3, clamp=1.2),
    'twin_pca':     dict(coattention='pca', levels=(0, 1), flow_levels=(0,), flow_blocks=3, clamp=1.2),
}


def _stage1(batch_size, lr, epochs, lr_decay=0.1, eval_every=8, decoder_epochs=0):
    """Pixel-wise classification. decoder_epochs (Nd): epochs before the encoder is fine-tuned."""
    return dict(batch_size=batch_size, lr=lr, epochs=epochs, lr_decay=lr_decay, eval_every=eval_every,
                decoder_epochs=decoder_epochs)


def _stage2(batch_size, lr, epochs, lr_decay=0.1, eval_every=8):
    """Normalizing flows on the frozen encoder."""
    return dict(batch_size=batch_size, lr=lr, epochs=epochs, lr_decay=lr_decay, eval_every=eval_every)


# Supplementary material, Tables V-X: (stage 1, stage 2)
HPARAMS = {
    'twin_vanilla': {
        'chip_side': (_stage1(16, 1e-4, 40), _stage2(16, 5e-5, 16)),
        'ball_side': (_stage1(16, 1e-4, 40), _stage2(32, 1e-4, 16)),
        'wafer':     (_stage1(16, 1e-4, 48), _stage2(32, 1e-5, 4, eval_every=1)),
    },
    'twin_cca': {
        'chip_side': (_stage1(8, 1e-4, 40), _stage2(16, 5e-5, 16)),
        'ball_side': (_stage1(8, 1e-4, 24), _stage2(32, 1e-4, 24)),
        'wafer':     (_stage1(8, 1e-4, 24), _stage2(32, 1e-6, 4, eval_every=1)),
    },
    'twin_pca': {
        'chip_side': (_stage1(8, 1e-4, 40), _stage2(16, 5e-5, 16)),
        'ball_side': (_stage1(8, 1e-4, 24), _stage2(32, 1e-4, 16)),
        # lr decay 0.8 is what the original wafer run used (not stated in the paper)
        'wafer':     (_stage1(8, 5e-5, 30, lr_decay=0.8, eval_every=10), _stage2(32, 1e-5, 4, eval_every=1)),
    },
}
