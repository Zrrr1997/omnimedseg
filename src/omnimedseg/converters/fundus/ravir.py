from omnimedseg.core.paths import data_root
import os
import cv2
import numpy as np
from tqdm import tqdm
from omnimedseg.utils.dataset_utils import *

# RAVIR masks store both vessel types in one file: arteries are 128, veins 255.
ARTERY = 128
VEIN = 255


def split_vessels(mask):
    """Return (artery, vein, vessels) binary masks (0/255) from one RAVIR mask."""
    if mask.ndim == 3:
        mask = mask[..., 0]
    values = set(np.unique(mask).tolist()) - {0, ARTERY, VEIN}
    if values:
        raise ValueError(f"unexpected RAVIR mask values {sorted(values)}; expected 0, {ARTERY}, {VEIN}")
    artery = (mask == ARTERY).astype(np.uint8) * 255
    vein = (mask == VEIN).astype(np.uint8) * 255
    return artery, vein, np.maximum(artery, vein)


def convert_ravir():
    converted_path = os.path.join(data_root(), 'Fundus', 'RAVIR', 'converted')
    classes = ['artery', 'vein', 'vessels']
    ensure_directories(converted_path, classes)
    filename_map = {}
    image_dir = os.path.join(data_root(), 'Fundus', 'RAVIR', 'extracted', 'RAVIR Dataset', 'train', 'training_images')
    image_files = sorted(os.path.join(image_dir, f) for f in os.listdir(image_dir))

    # Only the training split has masks; the test images are unlabeled and skipped.
    for idx, file in enumerate(tqdm(image_files, desc="Processing RAVIR images")):
        filename = f"{idx:06d}.png"
        mask_file = file.replace('training_images', 'training_masks')
        mask = cv2.imread(mask_file, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise FileNotFoundError(f"RAVIR mask missing or unreadable: {mask_file}")
        shutil.copy(file, os.path.join(converted_path, 'images', filename))
        for name, m in zip(classes, split_vessels(mask)):
            cv2.imwrite(os.path.join(converted_path, 'labels', name, filename), m)
        filename_map[filename] = {'image': file, **{name: mask_file for name in classes}}
    save_mapping(converted_path, filename_map)
