from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import shutil
from omnimedseg.utils.dataset_utils import *
from omnimedseg.converters.utils_ct import *
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm
from functools import partial
from concurrent.futures import ThreadPoolExecutor, as_completed

def find_mask_dir(extracted_base):
    """Folder with the Case_XXXXX.nii.gz masks.

    Mask.7z on Zenodo has the masks at its root, so they land directly in extracted/;
    older copies had them in a Mask/ folder.
    """
    mask_dir = os.path.join(extracted_base, 'Mask')
    return mask_dir if os.path.isdir(mask_dir) else extracted_base


def mask_path(image_path, mask_dir):
    """Case_00001_0000.nii.gz -> <mask_dir>/Case_00001.nii.gz"""
    return os.path.join(mask_dir, os.path.basename(image_path).replace('_0000.nii.gz', '.nii.gz'))


def process_file_abdomen_1k(task, converted_path, label_classes):
    idx, file, label_file = task
    filename = f"{idx:06d}.nii.gz"
    out_image_path = os.path.join(converted_path, 'images', filename)
    if os.path.exists(file):
        shutil.move(file, out_image_path)

    label = sitk.ReadImage(label_file)

    for label_id in np.arange(1, 5):
        label_image = sitk.Equal(label, float(label_id), 0, 1)
        label_image = sitk.Cast(label_image, sitk.sitkUInt8)
        out_file = os.path.join(converted_path, 'labels', label_classes[label_id - 1], filename)
        sitk.WriteImage(label_image, out_file)

    return filename, {
        'image': file,
        **{k: label_file for k in label_classes}
    }

def convert_abdomen_1k():
    print("note: --keep-raw has no effect for ABDOMEN_1K (raw data is too large to keep); "
          "run `omnimedseg extract ABDOMEN_1K` to recreate it")
    converted_path = os.path.join(data_root(), 'CT', 'ABDOMEN_1K', 'converted')
    label_classes = ['liver', 'kidneys', 'spleen', 'pancreas']
    ensure_directories(converted_path, label_classes)

    extracted_base = os.path.join(data_root(), 'CT', 'ABDOMEN_1K', 'extracted')
    mask_dir = find_mask_dir(extracted_base)
    pairs = []
    for i in range(1, 4):
        part = os.path.join(extracted_base, f'AbdomenCT-1K-ImagePart{i}')
        for f in sorted(os.listdir(part)):
            if f.endswith('_0000.nii.gz') and os.path.exists(mask_path(f, mask_dir)):
                pairs.append((os.path.join(part, f), mask_path(f, mask_dir)))

    tasks = [(i, image, mask) for i, (image, mask) in enumerate(pairs)]

    # Use partial to pass static args
    process_fn = partial(process_file_abdomen_1k, converted_path=converted_path, label_classes=label_classes)

    filename_map = {}


    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        futures = [executor.submit(process_fn, task) for task in tasks]
        results = []
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing ABDOMEN_1K images"):
            results.append(future.result())

    for filename, mapping in results:
        filename_map[filename] = mapping

    save_mapping(converted_path, filename_map)
