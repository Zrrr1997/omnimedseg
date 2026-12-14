from omnimedseg.core.paths import data_root
import glob
import os

import cv2
import numpy as np
from tqdm import tqdm

from omnimedseg.utils.dataset_utils import ensure_directories, save_mapping

# COph100 ships the vessel masks only. The fundus photos come from the RIDIRP dataset
# "Retinal Image Dataset of Infants and ROP in One Folder without Images' Captions"
# (figshare 24565819), downloaded alongside as images_stack_without_captions.zip.
IMAGE_FOLDER = 'images_stack_without_captions'
MASK_SUFFIX = '_mask.png'


def convert_coph100():
    converted_path = os.path.join(data_root(), 'Fundus', 'COPH100', 'converted')
    extracted_base = os.path.join(data_root(), 'Fundus', 'COPH100', 'extracted')
    image_dir = os.path.join(extracted_base, IMAGE_FOLDER)
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(
            f"{image_dir} not found: COPH100 needs the RIDIRP fundus images "
            f"({IMAGE_FOLDER}.zip, https://doi.org/10.6084/m9.figshare.24565819). Run the download again."
        )
    ensure_directories(converted_path, ['vessels'])

    # One folder per eye (001, 002-1, ...), each with <image name>_mask.png per examination.
    mask_paths = sorted(glob.glob(os.path.join(extracted_base, '*', '*' + MASK_SUFFIX)))
    filename_map = {}
    idx = 0
    for mask_path in tqdm(mask_paths, desc="Processing COph100 images"):
        image_path = os.path.join(image_dir, os.path.basename(mask_path)[:-len(MASK_SUFFIX)] + '.jpg')
        img = cv2.imread(image_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            print(f"Skipping {mask_path}: image or mask could not be read")
            continue
        filename = f"{idx:06d}.png"
        cv2.imwrite(os.path.join(converted_path, 'images', filename), img)
        cv2.imwrite(os.path.join(converted_path, 'labels', 'vessels', filename), (mask > 0).astype(np.uint8) * 255)
        filename_map[filename] = {'image': image_path, 'vessels': mask_path}
        idx += 1
    save_mapping(converted_path, filename_map)
