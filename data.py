"""Image pair folders and synthetic defects.

Layout below a dataset folder (e.g. semi-AD/IC_substrate/chip_side):
    pair_set/{train,test}/<type>/*.png      reference | test | reference mask | test mask, side by side
where <type> is 'good' or a defect type.

The synthetic defect generation is based on the DRAEM project (https://github.com/VitjanZ/DRAEM).
"""
import glob
import os
import random

import cv2
import imgaug
import imgaug.augmenters as iaa
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from config import IMAGE_SIZE, NORM_MEAN, NORM_STD
from perlin import rand_perlin_2d

normalize = T.Normalize(NORM_MEAN, NORM_STD)


def split_pair(image, n_tiles=4):
    """Cut a horizontally or vertically concatenated image into square tiles."""
    height, width = image.shape[:2]
    if width > height:
        return [image[:, i * height:(i + 1) * height] for i in range(n_tiles)]
    return [image[i * width:(i + 1) * width] for i in range(n_tiles)]


class ImageFolderSet(Dataset):
    """Evaluation / normal pairs. Returns (images, mask): [reference, test] normalized tensors and a (H, W) bool."""

    def __init__(self, root, phase):
        image_dir = os.path.join(root, 'pair_set', phase)
        self.paths, self.types = [], []
        for image_type in sorted(os.listdir(image_dir)):
            paths = sorted(glob.glob(os.path.join(image_dir, image_type, '*.png')))
            self.paths += paths
            self.types += [image_type] * len(paths)
        if not self.paths:
            raise FileNotFoundError(f'no images in {image_dir}')

        size = (IMAGE_SIZE, IMAGE_SIZE)
        self.to_image = T.Compose([T.Resize(size, T.InterpolationMode.BILINEAR, antialias=True), T.ToTensor()])
        self.to_mask = T.Compose([T.Resize(size, T.InterpolationMode.NEAREST), T.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = np.array(Image.open(self.paths[index]))
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)

        tiles = split_pair(image)
        images = [normalize(self.to_image(Image.fromarray(t))) for t in tiles[:2]]
        mask1, mask2 = (self.to_mask(Image.fromarray(t)) for t in tiles[2:])
        return images, (torch.abs(mask1 - mask2) > 0).any(0)


class StoredSyntheticSet(Dataset):
    """Stored synthetic pairs. Returns (images, mask): normalized tensors and the soft defect mask (1, H, W)."""

    def __init__(self, root):
        self.paths = sorted(glob.glob(os.path.join(root, 'pair_set', 'train', '*', '*.png')))
        if not self.paths:
            raise FileNotFoundError(f'no synthetic training pairs in {root}')
        size = (IMAGE_SIZE, IMAGE_SIZE)
        self.to_image = T.Compose([T.Resize(size, T.InterpolationMode.BILINEAR, antialias=True), T.ToTensor()])
        self.to_mask = T.Compose([T.Resize(size, T.InterpolationMode.NEAREST), T.ToTensor()])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = np.array(Image.open(self.paths[index]))
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        tiles = split_pair(image)
        images = [normalize(self.to_image(Image.fromarray(t))) for t in tiles[:2]]
        mask1, mask2 = (self.to_mask(Image.fromarray(t)) for t in tiles[2:])
        return images, torch.abs(mask1 - mask2).mean(0, keepdim=True)


class DefectSynthesizer:
    """Pastes a Perlin-shaped defect, textured by another normal image (or black), onto an image."""

    def __init__(self, source_paths, noise_threshold=0.83, confidence=0.5, in_domain=0.97):
        self.source_paths = source_paths
        self.noise_threshold = noise_threshold
        self.confidence = confidence
        self.in_domain = in_domain
        self.color_augmenters = [iaa.GammaContrast((0.5, 2.0), per_channel=True),
                                 iaa.AddToHueAndSaturation((-50, 50), per_channel=True)]
        self.rotate = iaa.Sequential([iaa.Affine(rotate=(-90, 90))])

    def __call__(self, image, aug_ratio):
        """image: (H, W, 3) uint8 RGB. Returns (image float32 in [0, 1], soft mask (H, W, 1) float32)."""
        source_path = ''
        if torch.rand(1).item() > 1 - self.in_domain:
            source_path = self.source_paths[torch.randint(0, len(self.source_paths), (1,)).item()]
        return self.paste(image, source_path, aug_ratio)

    def paste(self, image, source_path, aug_ratio):
        height, width = image.shape[:2]
        chosen = np.random.choice(len(self.color_augmenters), 1, replace=False)[0]
        augment = iaa.Sequential([self.color_augmenters[chosen]])
        image = image.astype(np.float32) / 255.0

        # defect shape: thresholded, rotated Perlin noise
        scale_x = 2 ** (torch.randint(3, 5, (1,)).numpy()[0])
        scale_y = 2 ** (torch.randint(3, 5, (1,)).numpy()[0])
        noise = rand_perlin_2d((height, width), (scale_x, scale_y))
        noise = (noise - np.min(noise)) / (np.max(noise) - np.min(noise) + 1e-8)
        noise = self.rotate(image=noise)
        shape = np.where(noise > self.noise_threshold, 1.0, 0.0).astype(noise.dtype)[..., None]

        # blending weight of the original image (0 inside the defect), blurred at the border
        keep = cv2.dilate(255 - np.uint8(shape * 255), np.ones((3, 3), np.uint8), 2)
        keep_sharp = cv2.GaussianBlur(keep, (5, 5), sigmaX=0.3)
        n_labels, labels, _, _ = cv2.connectedComponentsWithStats(np.uint8(keep_sharp < 255))
        sigma = 0.7 + torch.rand(1).numpy()[0] * 0.3
        keep = np.float32(cv2.GaussianBlur(keep, (5, 5), sigmaX=sigma))[..., None] / 255.0

        # defect texture
        if source_path:
            source = cv2.imread(source_path)
            source = self._one_tile(source, height, width)
            texture = augment(image=cv2.cvtColor(source, cv2.COLOR_BGR2RGB))
        else:
            beta = torch.rand(1).numpy()[0] * 0.8
            texture = np.uint8((1 - noise[..., None]) * shape * beta * 255)
        texture = cv2.GaussianBlur(texture, (5, 5), sigmaX=1)
        if texture.ndim == 2:
            texture = texture[..., None]
        texture = texture.astype(np.float32) / 255.0

        if torch.rand(1).numpy()[0] > aug_ratio or n_labels == 1:
            return image, np.zeros_like(shape, dtype=np.float32)

        mask = self._defect_mask(image, texture, shape, keep, n_labels, labels)
        if np.sum(mask) == 0:
            return image, np.zeros_like(mask)
        synthetic = image * keep + texture * (1 - keep)
        return synthetic * mask + image * (1 - mask), mask

    def _one_tile(self, source, height, width):
        """A source image of a pair file is one of its two images, chosen at random."""
        if source.shape[0] == source.shape[1]:
            return cv2.resize(source, dsize=(width, height))
        if source.shape[1] > source.shape[0]:
            source = cv2.resize(source, dsize=(width * 4, height))
        else:
            source = cv2.resize(source, dsize=(width, height * 4))
        return split_pair(source)[0 if torch.rand(1).numpy()[0] < 0.5 else 1]

    def _defect_mask(self, image, texture, shape, keep, n_labels, labels):
        """Keeps a connected defect region only where the pasted texture differs visibly in intensity."""
        alpha = cv2.GaussianBlur(np.uint8(shape * 255), (5, 5), sigmaX=1)[..., None].astype(np.float32) / 255.0
        gray = [0.2989, 0.5870, 0.1140]
        pasted = texture * alpha
        if pasted.shape[-1] == 1:
            pasted = np.concatenate([pasted] * 3, axis=-1)
        difference = torch.FloatTensor(np.abs(np.dot(image * alpha, gray) - np.dot(pasted, gray)))
        difference[difference == 0] = -100
        contrast = torch.sigmoid(difference * 6)
        contrast[difference == -100] = 0
        contrast = contrast.numpy()

        strength = np.zeros_like(contrast)
        for label in range(1, n_labels):
            region = labels == label
            strength[region] = contrast[region].max()
        mask = strength[..., None] * (1 - keep)
        mask[mask <= self.confidence] = 0
        return mask


class SyntheticTrainSet(Dataset):
    """Normal training pairs with a defect generated on the fly into one of the two images.

    Returns (images, mask): normalized tensors and the soft defect mask (1, H, W).
    """

    def __init__(self, root, aug_ratio=1.0):
        self.aug_ratio = aug_ratio
        self.paths = sorted(glob.glob(os.path.join(root, 'pair_set', 'train', 'good', '*.png')))
        if not self.paths:
            raise FileNotFoundError(f'no normal training images in {root}')
        self.synthesizer = DefectSynthesizer(self.paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        return self.sample(index)[:2]

    def sample(self, index):
        """Like [index], plus which image received the defect."""
        image = cv2.cvtColor(cv2.imread(self.paths[index]), cv2.COLOR_BGR2RGB)
        columns = 4 if image.shape[1] > image.shape[0] else 1
        rows = 4 if image.shape[0] > image.shape[1] else 1
        image = cv2.resize(image, dsize=(IMAGE_SIZE * columns, IMAGE_SIZE * rows))
        images = split_pair(image)[:2]
        defective = 0 if torch.rand(1).numpy()[0] < 0.5 else 1

        tensors = []
        for i, tile in enumerate(images):
            if i == defective:
                synthetic, mask = self.synthesizer(tile, self.aug_ratio)
                tensor = torch.FloatTensor(synthetic.transpose(2, 0, 1).copy())
                mask = torch.FloatTensor(mask.transpose(2, 0, 1).copy())
            else:
                tensor = torch.FloatTensor(tile.transpose(2, 0, 1).copy()) / 255.0
            tensors.append(normalize(tensor))
        return tensors, mask, defective


def seed_worker(worker_id):
    """numpy, random and imgaug would otherwise repeat the same sequence in every worker and epoch."""
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)
    imgaug.seed(seed)
