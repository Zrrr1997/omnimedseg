"""AMOS 2022 is one archive with CT and MRI scans; AMOS_CT and AMOS_MRI each convert their part."""

from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import nibabel as nib
import numpy as np
from tqdm import tqdm

from omnimedseg.utils.dataset_utils import ensure_directories, save_mapping

# Label values from dataset.json (there: "gall bladder", "arota", "postcava", "prostate/uterus").
AMOS_ORGANS = {
    1: 'spleen', 2: 'right_kidney', 3: 'left_kidney', 4: 'gallbladder', 5: 'esophagus', 6: 'liver', 7: 'stomach',
    8: 'aorta', 9: 'inferior_vena_cava', 10: 'pancreas', 11: 'right_adrenal_gland', 12: 'left_adrenal_gland',
    13: 'duodenum', 14: 'bladder', 15: 'prostate_uterus',
}

# The test scans (imagesTs) have no public labels.
SPLITS = {'train': ('imagesTr', 'labelsTr'), 'val': ('imagesVa', 'labelsVa')}


def is_mri(filename):
    """amos_0001 to amos_0500 are CT, higher numbers MRI."""
    return int(filename.split('_')[1].split('.')[0]) > 500


def labeled_scans(amos_dir, mri):
    """[(split, image path, label path)] of one modality, sorted by split and case number."""
    scans = []
    for split, (image_dir, label_dir) in SPLITS.items():
        for name in sorted(os.listdir(os.path.join(amos_dir, image_dir))):
            if not (name.startswith('amos_') and name.endswith('.nii.gz')) or is_mri(name) != mri:
                continue
            label = os.path.join(amos_dir, label_dir, name)
            if not os.path.isfile(label):
                raise FileNotFoundError(f"AMOS: no label for {split} scan {name} ({label})")
            scans.append((split, os.path.join(amos_dir, image_dir, name), label))
    return scans


def convert_scan(task, converted_path):
    """Copy one scan and write one binary mask per organ present in it."""
    idx, image_path, label_path = task
    filename = f"{idx:06d}.nii.gz"
    image, label = nib.load(image_path), nib.load(label_path)
    if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=0.01):
        raise ValueError(f"AMOS: {label_path} is not on the same grid as its scan")
    values = np.asarray(label.dataobj).round().astype(np.int16)
    present = set(np.unique(values).tolist()) - {0}
    unknown = present - set(AMOS_ORGANS)
    if unknown:
        raise ValueError(f"AMOS: unknown label values {sorted(unknown)} in {label_path}")

    shutil.copy(image_path, os.path.join(converted_path, 'images', filename))
    mapping = {'image': image_path}
    for value in sorted(present):
        organ = AMOS_ORGANS[value]
        mask = nib.Nifti1Image((values == value).astype(np.uint8), image.affine)
        nib.save(mask, os.path.join(converted_path, 'labels', organ, filename))
        mapping[organ] = label_path
    return filename, mapping


def convert_amos(dataset, modality, mri):
    base_dir = os.path.join(data_root(), modality, dataset)
    converted_path = os.path.join(base_dir, 'converted')
    ensure_directories(converted_path, list(AMOS_ORGANS.values()))

    scans = labeled_scans(os.path.join(base_dir, 'extracted', 'amos22'), mri)
    tasks = [(idx, image, label) for idx, (_, image, label) in enumerate(scans)]
    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        results = list(tqdm(executor.map(partial(convert_scan, converted_path=converted_path), tasks),
                            total=len(tasks), desc=f"Processing {dataset} scans"))

    splits = {split: [] for split in SPLITS}
    for (split, _, _), (filename, _) in zip(scans, results):
        splits[split].append(filename)
    save_mapping(converted_path, dict(results))
    save_mapping(converted_path, splits, json_fn='split_map')
