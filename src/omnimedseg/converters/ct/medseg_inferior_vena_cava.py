from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from omnimedseg.utils.dataset_utils import *
import SimpleITK as sitk
import numpy as np


def _process_medseg_inferior_vena_cava(args):
    idx, file, converted_path, label_classes = args
    filename = f"{idx:06d}.nii.gz"

    # Copy image
    dst_img = os.path.join(converted_path, 'images', filename)
    shutil.copy(file, dst_img)
    data = {'image': file}

    dst_label = os.path.join(converted_path, 'labels', 'inferior_vena_cava', filename)
    label_file = os.path.join(os.path.dirname(os.path.dirname(file)), 'msk', os.path.basename(file))
    shutil.copy(label_file, dst_label)
    data['inferior_vena_cava'] = label_file

    return filename, data


def convert_medseg_inferior_vena_cava(num_workers=None):
    converted_path = os.path.join(data_root(), 'CT', 'MEDSEG_INFERIOR_VENA_CAVA', 'converted')
    label_classes = ['inferior_vena_cava']
    ensure_directories(converted_path, label_classes)

    extracted_base = os.path.join(data_root(), 'CT', 'MEDSEG_INFERIOR_VENA_CAVA', 'extracted')
    
    image_paths = sorted(os.path.join(extracted_base, 'img', el) for el in os.listdir(os.path.join(extracted_base, 'img')) if el.endswith('.nii.gz'))

    filename_map = {}

    with ThreadPoolExecutor(max_workers=num_workers or worker_count()) as executor:
        futures = [executor.submit(_process_medseg_inferior_vena_cava, (i, file, converted_path, label_classes)) for i, file in enumerate(image_paths)]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing MEDSEG_INFERIOR_VENA_CAVA images"):
            filename, mapping = future.result()
            filename_map[filename] = mapping

    save_mapping(converted_path, filename_map)
