from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import re
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

from omnimedseg.utils.dataset_utils import *
from omnimedseg.converters.utils_ct import *


def convert_luna():
    converted_path = os.path.join(data_root(), 'CT', 'LUNA', 'converted')
    label_classes = ['left_lung', 'right_lung', 'airways', 'lungs']
    ensure_directories(converted_path, label_classes)

    extracted_base = os.path.join(data_root(), 'CT', 'LUNA', 'extracted')
    # Unzip archives nested inside the downloaded ones (if any), next to where they are.
    for root, _, files in os.walk(extracted_base):
        for zip_file in files:
            if zip_file.endswith('.zip') and not is_unzipped(root, os.path.join(root, zip_file)):
                unzip_file(os.path.join(root, zip_file), extract_to=root)

    # subset0..subset9 hold the CT scans, seg-lungs-LUNA16 the lung masks (same file names).
    image_paths, label_dir = [], None
    for root, _, files in os.walk(extracted_base):
        mhd = sorted(f for f in files if f.endswith('.mhd'))
        if not mhd:
            continue
        if os.path.basename(root) == 'seg-lungs-LUNA16':
            label_dir = root
        elif re.fullmatch(r'subset\d', os.path.basename(root)):
            image_paths += [os.path.join(root, f) for f in mhd]
    if label_dir is None:
        raise FileNotFoundError(f"seg-lungs-LUNA16 not found under {extracted_base}")
    image_paths.sort(key=lambda f: (os.path.basename(os.path.dirname(f)), os.path.basename(f)))

    args_list = [(file, idx, converted_path, label_classes, label_dir) for idx, file in enumerate(image_paths)]

    filename_map = {}
    with ProcessPoolExecutor(max_workers=worker_count()) as executor:
        for filename, data in tqdm(executor.map(process_luna_case, args_list), total=len(args_list), desc="Processing LUNA images"):
            filename_map[filename] = data

    save_mapping(converted_path, filename_map)

def process_luna_case(args):
    file, idx, converted_path, label_classes, label_dir = args
    label_indices = [3, 4, 5]

    filename = f"{idx:06d}.nii.gz"
    convert_mhd_raw_to_nifti(file, os.path.join(converted_path, 'images', filename))
    label_file = os.path.join(label_dir, os.path.basename(file))


    convert_mhd_raw_to_nifti(label_file, os.path.join(converted_path, 'labels', 'temp', filename), label_classes=label_classes, label_indices=label_indices)

    return filename, {
        'image': [file, file.replace('mhd', 'raw')],
        **{cls: [label_file, label_file.replace('mhd', 'zraw')] 
           for cls in ['left_lung', 'right_lung', 'airways', 'lungs']}
    }
