"""2-D Perlin noise (from the DRAEM project, https://github.com/VitjanZ/DRAEM)."""
import math

import numpy as np


def _fade(t):
    return 6 * t ** 5 - 15 * t ** 4 + 10 * t ** 3


def _lerp(a, b, w):
    return (b - a) * w + a


def rand_perlin_2d(shape, res):
    """Noise of size `shape` with `res` periods per axis, drawn from numpy's global random state."""
    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1
    grid = grid[:shape[0], :shape[1]]

    angles = 2 * math.pi * np.random.rand(res[0] + 1, res[1] + 1)
    gradients = np.stack((np.cos(angles), np.sin(angles)), axis=-1)

    def corner(rows, cols, shift):
        tiles = np.repeat(np.repeat(gradients[rows, cols], d[0], axis=0), d[1], axis=1)
        offset = np.stack((grid[..., 0] + shift[0], grid[..., 1] + shift[1]), axis=-1)
        return (offset * tiles[:shape[0], :shape[1]]).sum(axis=-1)

    head, tail = slice(0, -1), slice(1, None)
    n00 = corner(head, head, (0, 0))
    n10 = corner(tail, head, (-1, 0))
    n01 = corner(head, tail, (0, -1))
    n11 = corner(tail, tail, (-1, -1))
    t = _fade(grid)
    return math.sqrt(2) * _lerp(_lerp(n00, n10, t[..., 0]), _lerp(n01, n11, t[..., 0]), t[..., 1])
