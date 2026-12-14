"""BCN20000 dermoscopy images (Figshare) with the STAPLE consensus lesion masks of Najafzadeh (Zenodo).

The two sources name the same photo differently: masks use ISIC Archive IDs (ISIC_0053453.png), images the
BCN20000 names (BCN_0000000001.jpg). ``converters/bcn20000_masks_pairs.csv`` links them. It was made by
comparing every BCN20000 image with the ISIC Archive thumbnail of every mask ID, and lists the 16,001 images
the mask record documents (nevus, melanoma, basal cell carcinoma, seborrheic keratosis, actinic keratosis,
dermatofibroma, vascular). The archive also holds masks for the rest of BCN20000; those are not used.
"""

from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import csv
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import cv2
import numpy as np
from tqdm import tqdm

import omnimedseg.converters
from omnimedseg.utils.dataset_utils import *

logger = logging.getLogger(__name__)

PAIRS_FILE = os.path.join(os.path.dirname(omnimedseg.converters.__file__), 'bcn20000_masks_pairs.csv')


def load_pairs():
    """[(mask name, image name)] without file extensions, sorted by mask name."""
    with open(PAIRS_FILE, newline='') as f:
        return sorted((row['mask'], row['image']) for row in csv.DictReader(f))


def find_files(folders, extension):
    """{file name without extension: path} for all files with ``extension`` below ``folders``."""
    files = {}
    for folder in folders:
        for root, _, names in os.walk(folder):
            files.update({os.path.splitext(n)[0]: os.path.join(root, n)
                          for n in names if n.lower().endswith(extension) and not n.startswith('.')})
    return files


def _read(path, flags):
    image = cv2.imread(path, flags)
    if image is None:
        raise ValueError(f"BCN20000_MASKS: cannot read {path}")
    return image


def has_lesion(mask_path):
    return bool((_read(mask_path, cv2.IMREAD_GRAYSCALE) > 127).any())


def process_pair(task, converted_path):
    idx, image_path, mask_path = task
    filename = f"{idx:06d}.png"
    image = _read(image_path, cv2.IMREAD_COLOR)
    mask = _read(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"BCN20000_MASKS: {mask_path} is {mask.shape}, its image {image_path} is {image.shape[:2]}")
    cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
    cv2.imwrite(os.path.join(converted_path, 'labels', 'lesion', filename), (mask > 127).astype(np.uint8) * 255)
    return filename, {'image': image_path, 'lesion': mask_path}


def convert_bcn20000_masks():
    base_dir = os.path.join(data_root(), 'Dermoscopy', 'BCN20000_MASKS')
    converted_path = os.path.join(base_dir, 'converted')
    ensure_directories(converted_path, ['lesion'])

    extracted = os.path.join(base_dir, 'extracted')
    masks = find_files([os.path.join(extracted, 'BCN20000-Masks')], '.png')
    images = find_files([os.path.join(extracted, d) for d in ('bcn_20k_train', 'bcn_20k_test')], '.jpg')
    pairs = load_pairs()
    missing = [m for m, i in pairs if m not in masks or i not in images]
    if missing:
        raise FileNotFoundError(f"BCN20000_MASKS: {len(missing)} of {len(pairs)} image/mask pairs are incomplete in "
                                f"{extracted}, e.g. {missing[:3]}")

    with ProcessPoolExecutor(max_workers=worker_count()) as executor:
        usable = list(tqdm(executor.map(has_lesion, [masks[m] for m, _ in pairs], chunksize=64), total=len(pairs),
                           desc="Checking BCN20000 masks"))
        if not all(usable):
            logger.warning(f"BCN20000_MASKS: {usable.count(False)} of {len(pairs)} masks are empty; "
                           "their images are left out")
        pairs = [pair for pair, ok in zip(pairs, usable) if ok]
        tasks = [(idx, images[i], masks[m]) for idx, (m, i) in enumerate(pairs)]
        filename_map = dict(tqdm(executor.map(partial(process_pair, converted_path=converted_path), tasks, chunksize=16),
                                 total=len(tasks), desc="Processing BCN20000_MASKS images"))
    save_mapping(converted_path, filename_map)
