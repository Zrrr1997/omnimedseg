from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from omnimedseg.utils.dataset_utils import *

def mask_files(image_file):
    """All masks of an image: <stem>_mask.png plus <stem>_mask_1.png, ... for extra lesions."""
    stem = image_file[:-len('.png')]
    folder = os.path.dirname(image_file)
    prefix = os.path.basename(stem) + '_mask'
    names = [f for f in os.listdir(folder)
             if f.startswith(prefix) and f.endswith('.png')
             and (f == prefix + '.png' or f[len(prefix)] == '_')]
    return sorted(os.path.join(folder, f) for f in names)


def merged_mask(paths):
    """Union of the given mask files as a single-channel 0/255 image."""
    mask = None
    for path in paths:
        m = cv2.imread(path, cv2.IMREAD_GRAYSCALE) > 0
        mask = m if mask is None else mask | m
    return mask.astype(np.uint8) * 255


def process_image(file, converted_path, idx):
    filename = f"{idx:06d}.png"
    image = cv2.imread(file)
    masks = mask_files(file)
    if not masks:
        raise FileNotFoundError(f"BUSI: no mask for {file}")

    cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
    cv2.imwrite(os.path.join(converted_path, 'labels', 'breast_tumor', filename), merged_mask(masks))

    return filename, {
        'image': file,
        'breast_tumor': masks,
    }

def convert_busi():
    converted_path = os.path.join(data_root(), 'Ultrasound', 'BUSI', 'converted')
    ensure_directories(converted_path, ['breast_tumor'])
    filename_map = {}

    extracted_base = os.path.join(data_root(), 'Ultrasound', 'BUSI', 'extracted', 'Dataset_BUSI_with_GT')

    image_files_benign = [os.path.join(extracted_base, 'benign', f) for f in os.listdir(os.path.join(extracted_base, 'benign')) if 'mask' not in f]
    image_files_malignant = [os.path.join(extracted_base, 'malignant', f) for f in os.listdir(os.path.join(extracted_base, 'malignant')) if 'mask' not in f]
    image_files_normal = [os.path.join(extracted_base, 'normal', f) for f in os.listdir(os.path.join(extracted_base, 'normal')) if 'mask' not in f]
    image_files = image_files_benign + image_files_malignant + image_files_normal

    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        futures = {executor.submit(process_image, file, converted_path, idx): idx for idx, file in enumerate(image_files)}
        for future in tqdm(as_completed(futures), total=len(image_files), desc="Processing BUSI images"):
            filename, file_map = future.result()
            filename_map[filename] = file_map

    save_mapping(converted_path, filename_map)
