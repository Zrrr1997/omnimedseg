from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import glob
import os

import cv2
import nibabel as nib
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

from omnimedseg.utils.dataset_utils import ensure_directories, save_mapping

# Task015_RPE1 (1channel.tar): one brightfield channel scaled to [0, 1]; label 1 = nucleus.
# Task019_A549 (3channels.tar): R, G and B as _0000/_0001/_0002, each normalised with the ImageNet
# mean and std; label 1 = nucleus centre, 2 = nucleus border.
TASKS = ('Task015_RPE1', 'Task019_A549')
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _read_slice(path):
    return nib.load(path).get_fdata()[:, :, 0]


def _channel_files(label_file):
    """Image files of a case: imagesXx/<case>_0000.nii.gz, _0001, ... next to labelsXx/<case>.nii.gz."""
    folder = os.path.dirname(label_file).replace(os.sep + 'labels', os.sep + 'images')
    case = os.path.basename(label_file)[:-len('.nii.gz')]
    return sorted(glob.glob(os.path.join(folder, f'{case}_[0-9][0-9][0-9][0-9].nii.gz')))


def process_case(args):
    idx, label_file, converted_path = args
    filename = f"{idx:06d}.png"
    channel_files = _channel_files(label_file)
    if len(channel_files) == 3:
        rgb = np.stack([(_read_slice(f) * s + m) for f, m, s in zip(channel_files, IMAGENET_MEAN, IMAGENET_STD)], axis=-1)
        image = cv2.cvtColor(np.clip(rgb * 255, 0, 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    elif len(channel_files) == 1:
        image = np.clip(_read_slice(channel_files[0]) * 255, 0, 255).round().astype(np.uint8)
    else:
        raise ValueError(f"expected 1 or 3 image channels for {label_file}, found {len(channel_files)}")

    label = _read_slice(label_file)
    cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
    mapping = {'image': channel_files[0] if len(channel_files) == 1 else channel_files}
    masks = {'nucleus': label > 0}
    if len(channel_files) == 3:
        masks.update(nucleus_center=label == 1, nucleus_border=label == 2)
    for name, mask in masks.items():
        cv2.imwrite(os.path.join(converted_path, 'labels', name, filename), mask.astype(np.uint8) * 255)
        mapping[name] = label_file
    return filename, mapping


def convert_brifiseg():
    converted_path = os.path.join(data_root(), 'Microscopy', 'BRIFISEG', 'converted')
    ensure_directories(converted_path, ['nucleus', 'nucleus_border', 'nucleus_center'])
    extracted_base = os.path.join(data_root(), 'Microscopy', 'BRIFISEG', 'extracted')

    label_files = []
    for task in TASKS:
        for split in ('labelsTr', 'labelsTs'):
            label_files += sorted(glob.glob(os.path.join(extracted_base, task, split, '*.nii.gz')))
    if not label_files:
        raise FileNotFoundError(f"no BRIFISEG labels found under {extracted_base}/{{{','.join(TASKS)}}}/labelsTr")

    args_list = [(idx, f, converted_path) for idx, f in enumerate(label_files)]
    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        results = list(tqdm(executor.map(process_case, args_list), total=len(args_list), desc="Processing BRIFISEG images"))
    save_mapping(converted_path, dict(results))
