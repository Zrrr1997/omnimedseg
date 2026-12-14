from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import cv2
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from omnimedseg.utils.dataset_utils import *

def process_file(args):
    idx, file, converted_path = args
    filename = f"{idx:06d}.png"
    image = cv2.imread(file)
    label_file = file.replace('/images/', '/masks/')
    label = cv2.imread(label_file)

    img_path = os.path.join(converted_path, 'images', filename)
    lbl_path = os.path.join(converted_path, 'labels', 'polyp', filename)
    cv2.imwrite(img_path, image)
    cv2.imwrite(lbl_path, label)

    return filename, {'image': file, 'polyp': label_file}

def convert_kvasir_capsule_seg():
    converted_path = os.path.join(data_root(), 'Endoscopy', 'KVASIR_CAPSULE_SEG', 'converted')
    ensure_directories(converted_path, ['polyp'])
    extracted_base = os.path.join(data_root(), 'Endoscopy', 'KVASIR_CAPSULE_SEG', 'extracted', 'KvasirCapsule-SEG', 'images')
    image_files = [os.path.join(extracted_base, f) for f in os.listdir(extracted_base)]

    filename_map = {}
    args_list = [(idx, file, converted_path) for idx, file in enumerate(image_files)]

    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        results = list(tqdm(executor.map(process_file, args_list), total=len(args_list), desc="Processing KVASIR_CAPSULE_SEG images"))

    for filename, mapping in results:
        filename_map[filename] = mapping

    save_mapping(converted_path, filename_map)