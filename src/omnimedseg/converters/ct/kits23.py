from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import SimpleITK as sitk
from omnimedseg.utils.dataset_utils import *


LABEL_VALUES = {'kidneys': 1, 'kidney_tumor': 2, 'kidney_cyst': 3}


def _process_kits23(args):
    idx, file, converted_path = args
    filename = f"{idx:06d}.nii.gz"

    # Copy image
    dst_img = os.path.join(converted_path, 'images', filename)
    shutil.copy(file, dst_img)

    # Copy label
    label_file = file.replace('imaging.nii.gz', 'segmentation.nii.gz')
    label_img = sitk.ReadImage(label_file)
    # KiTS23 labels: 1 = kidney, 2 = tumor, 3 = cyst
    for label_class, value in LABEL_VALUES.items():
        mask = sitk.Cast(sitk.Equal(label_img, float(value), 0, 1), sitk.sitkUInt8)
        sitk.WriteImage(mask, os.path.join(converted_path, 'labels', label_class, filename))
    return filename, {'image': file, **{label_class: label_file for label_class in LABEL_VALUES}}


def convert_kits23(num_workers=None):
    converted_path = os.path.join(data_root(), 'CT', 'KITS23', 'converted')
    ensure_directories(converted_path, list(LABEL_VALUES))

    extracted_base = os.path.join(data_root(), 'CT', 'KITS23', 'extracted', 'kits23-main', 'dataset')
    image_paths = [os.path.join(extracted_base, f, 'imaging.nii.gz') for f in os.listdir(os.path.join(extracted_base)) if 'case' in f]

    filename_map = {}

    with ThreadPoolExecutor(max_workers=num_workers or worker_count()) as executor:
        futures = [executor.submit(_process_kits23, (i, file, converted_path)) for i, file in enumerate(image_paths)]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing KITS23 images"):
            filename, mapping = future.result()
            filename_map[filename] = mapping

    save_mapping(converted_path, filename_map)
