from omnimedseg.core.paths import data_root
import os
import cv2
from tqdm import tqdm
from omnimedseg.utils.dataset_utils import *

# Raw image folder -> folder with its vessel segmentations (<stem>_SEG.png).
LABEL_DIRS = {
    '1_HEALTHY YOUNG_RAW_GOOD_QUALITY': '2_HEALTHY YOUNG SEGMENTED',
    '4_HEALTHY OLD RAW_GOOD QUALITY': '5_HEALTHY OLD SEGMENTED',
}


def convert_trend():
    converted_path = os.path.join(data_root(), 'Fundus', 'TREND', 'converted')
    ensure_directories(converted_path, ['vessels'])
    idx = 0
    filename_map = {}
    extracted_base = os.path.join(data_root(), 'Fundus', 'TREND', 'extracted')

    for image_dir, label_dir in LABEL_DIRS.items():
        image_path = os.path.join(extracted_base, image_dir)
        label_path = os.path.join(extracted_base, label_dir)
        for d in (image_path, label_path):
            if not os.path.isdir(d):
                raise FileNotFoundError(f"TREND folder missing: {d} (was its zip downloaded and extracted?)")
        for name in tqdm(sorted(os.listdir(image_path)), desc=f"Processing TREND {image_dir}"):
            image_file = os.path.join(image_path, name)
            label_file = os.path.join(label_path, os.path.splitext(name)[0] + '_SEG.png')
            img = cv2.imread(image_file)
            label = cv2.imread(label_file)
            if img is None:
                raise ValueError(f"cannot read TREND image {image_file}")
            if label is None:
                raise FileNotFoundError(f"TREND mask missing or unreadable: {label_file}")

            filename = f"{idx:06d}.png"
            cv2.imwrite(os.path.join(converted_path, 'images', filename), img)
            cv2.imwrite(os.path.join(converted_path, 'labels', 'vessels', filename), label)
            filename_map[filename] = {'image': image_file, 'vessels': label_file}
            idx += 1
    save_mapping(converted_path, filename_map)
