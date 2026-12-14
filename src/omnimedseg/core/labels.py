"""One format for 2D label masks: single-channel uint8 PNGs with values 0 and 255.

Converters write masks as they come from the source: 3-channel, 0/1, 16-bit, coloured per class,
or with JPEG noise around the edges. Every class has its own label folder, so each mask is
binary; this step makes the encoding the same for all 2D datasets. 3D labels (NIfTI) are left
as they are.
"""

import logging
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from omnimedseg.core.workers import worker_count

logger = logging.getLogger(__name__)


def binary_mask(mask: np.ndarray) -> np.ndarray:
    """0/255 uint8 single-channel version of a mask of any channel count, depth or encoding.

    A pixel is foreground if any channel is above half of the mask's maximum, which keeps 0/1 and
    0/255 masks as they are and removes JPEG compression noise from masks saved as JPEG.
    """
    if mask.ndim == 3:
        mask = mask[:, :, :3].max(axis=2)  # ignore an alpha channel
    peak = mask.max()
    if peak == 0:
        return np.zeros(mask.shape, np.uint8)
    return ((mask > peak / 2) * 255).astype(np.uint8)


def _normalize_file(path: str) -> bool:
    """Rewrite one PNG mask in the common format; return True if it changed."""
    mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"cannot read label {path}")
    if mask.ndim == 2 and mask.dtype == np.uint8 and np.isin(np.unique(mask), (0, 255)).all():
        return False
    if not cv2.imwrite(path, binary_mask(mask)):
        raise OSError(f"cannot write label {path}")
    return True


def normalize_2d_labels(dataset: str, converted_path: str) -> int:
    """Normalise all PNG masks under ``converted_path/labels``; return how many files changed."""
    labels_dir = os.path.join(converted_path, 'labels')
    paths = [os.path.join(root, f) for root, _, files in os.walk(labels_dir)
             for f in files if f.lower().endswith('.png')]
    if not paths:
        return 0
    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        changed = sum(executor.map(_normalize_file, paths))
    if changed:
        logger.info(f"{dataset}: converted {changed} of {len(paths)} label masks to single-channel 0/255")
    return changed
