"""Chákṣu: 1345 fundus images (Train 1009, Test 336) from three cameras, optic disc and cup
outlined by five experts.

extracted/<Split>/1.0_Original_Fundus_Images/<Camera>/<stem>.<jpg|JPG|png>
extracted/<Split>/3.0_Doctors_Annotations_Binary_OD_OC/Expert <n>/<Camera>/<Cup|Disc>/<stem>.<tif|png>
extracted/<Split>/5.0_OD_OC_Mean_Median_Majority_STAPLE/<Camera>/<Cup|Disc>/Majority/<stem>.<tif|png>

optic_disc / optic_cup are the majority vote of the five experts; optic_*_annotator_<n> are the
individual experts. Images are numbered across both splits (split_map.json records the split).
"""

import os
from concurrent.futures import ThreadPoolExecutor

import cv2
from tqdm import tqdm

from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
from omnimedseg.utils.dataset_utils import ensure_directories, save_mapping

CAMERAS = ('Bosch', 'Forus', 'Remidio')
EXPERTS = range(1, 6)
STRUCTURES = {'Disc': 'optic_disc', 'Cup': 'optic_cup'}


def find_label(folder, stem):
    """The label file for an image stem in ``folder`` (.tif or .png), or None."""
    for ext in ('.tif', '.png', '.TIF', '.PNG'):
        path = os.path.join(folder, stem + ext)
        if os.path.exists(path):
            return path
    return None


def label_sources(split_dir, camera, stem):
    """Map class name -> source mask path for one image (only classes whose file exists)."""
    sources = {}
    for part, name in STRUCTURES.items():
        majority = os.path.join(split_dir, '5.0_OD_OC_Mean_Median_Majority_STAPLE', camera, part, 'Majority')
        path = find_label(majority, stem)
        if path:
            sources[name] = path
        for n in EXPERTS:
            expert = os.path.join(split_dir, '3.0_Doctors_Annotations_Binary_OD_OC', f'Expert {n}', camera, part)
            path = find_label(expert, stem)
            if path:
                sources[f'{name}_annotator_{n}'] = path
    return sources


def _process(task, converted_path):
    idx, image_file, sources = task
    filename = f"{idx:06d}.png"
    image = cv2.imread(image_file)
    if image is None:
        raise ValueError(f"CHAKSU: cannot read {image_file}")
    cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
    for name, path in sources.items():
        mask = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise ValueError(f"CHAKSU: cannot read {path}")
        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(converted_path, 'labels', name, filename), mask)
    return filename, {'image': image_file, **sources}


def convert_chaksu():
    converted_path = os.path.join(data_root(), 'Fundus', 'CHAKSU', 'converted')
    classes = [n for s in STRUCTURES.values() for n in [s] + [f'{s}_annotator_{i}' for i in EXPERTS]]
    ensure_directories(converted_path, classes)
    extracted_base = os.path.join(data_root(), 'Fundus', 'CHAKSU', 'extracted')

    tasks, splits = [], {}
    for split in ('Train', 'Test'):
        split_dir = os.path.join(extracted_base, split)
        for camera in CAMERAS:
            image_dir = os.path.join(split_dir, '1.0_Original_Fundus_Images', camera)
            for f in sorted(os.listdir(image_dir)):
                if not f.lower().endswith(('.jpg', '.png')):
                    continue
                stem = os.path.splitext(f)[0]
                sources = label_sources(split_dir, camera, stem)
                if 'optic_disc' not in sources or 'optic_cup' not in sources:
                    raise FileNotFoundError(f"CHAKSU: no majority masks for {split}/{camera}/{f}")
                splits[len(tasks)] = split.lower()
                tasks.append((len(tasks), os.path.join(image_dir, f), sources))

    filename_map, split_map = {}, {'train': [], 'test': []}
    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        results = executor.map(lambda t: _process(t, converted_path), tasks)
        for (idx, _, _), (filename, mapping) in tqdm(zip(tasks, results), total=len(tasks), desc="Processing CHAKSU images"):
            filename_map[filename] = mapping
            split_map[splits[idx]].append(filename)

    save_mapping(converted_path, filename_map)
    save_mapping(converted_path, split_map, json_fn='split_map')
