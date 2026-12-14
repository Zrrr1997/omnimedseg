from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from omnimedseg.utils.dataset_utils import *
import numpy as np
import SimpleITK as sitk

# Label value -> organ name, the same for all three annotators.
ORGANS = {1: "pancreas", 2: "kidneys", 3: "liver"}


def _write_mask(mask, reference, path):
    image = sitk.GetImageFromArray(mask)
    image.CopyInformation(reference)
    sitk.WriteImage(image, path)


def _process_curvas(args):
    idx, file, converted_path = args
    filename = f"{idx:06d}.nii.gz"
    organs = ORGANS

    shutil.copy(file, os.path.join(converted_path, "images", filename))

    # Volumes are large (512 x 512 x ~1000) and the annotations are stored as 32-bit float although
    # they only hold 0-3: read them as uint8 and keep only one annotation plus the three unions in memory.
    unions = {}
    reference = None
    for i in range(1, 4):
        label_file = file.replace("image.nii.gz", f"annotation_{i}.nii.gz")
        reference = sitk.ReadImage(label_file, sitk.sitkUInt8)
        label = sitk.GetArrayViewFromImage(reference)
        for value, name in organs.items():
            mask = (label == value).astype(np.uint8)
            out_dir = os.path.join(converted_path, "labels", f"{name}_annotator_{i}")
            os.makedirs(out_dir, exist_ok=True)
            _write_mask(mask, reference, os.path.join(out_dir, filename))
            if name in unions:
                unions[name] |= mask
            else:
                unions[name] = mask
        del label

    for name, mask in unions.items():
        out_dir = os.path.join(converted_path, "labels", name)
        os.makedirs(out_dir, exist_ok=True)
        _write_mask(mask, reference, os.path.join(out_dir, filename))

    # Build return dictionary
    result = {"image": file}
    for name in organs.values():
        for i in range(1, 4):
            result[f"{name}_annotator_{i}"] = file.replace(
                "image.nii.gz", f"annotation_{i}.nii.gz"
            )
        result[name] = [
            file.replace("image.nii.gz", f"annotation_{i}.nii.gz") for i in range(1, 4)
        ]

    return filename, result


def convert_curvas(num_workers=None):
    converted_path = os.path.join(data_root(), 'CT', 'CURVAS', 'converted')
    label_classes = ['pancreas', 'kidneys', 'liver']
    ensure_directories(converted_path, label_classes)

    for label in label_classes:
        for i in range(1, 4):
            os.makedirs(os.path.join(converted_path, 'labels', f'{label}_annotator_{i}'), exist_ok=True)

    extracted_base = os.path.join(data_root(), 'CT', 'CURVAS', 'extracted', 'training_set')
    image_paths = [os.path.join(extracted_base, f, 'image.nii.gz') for f in sorted(os.listdir(extracted_base))]

    filename_map = {}

    with ThreadPoolExecutor(max_workers=num_workers or worker_count()) as executor:
        futures = [executor.submit(_process_curvas, (i, file, converted_path)) for i, file in enumerate(image_paths)]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing CURVAS images"):
            filename, mapping = future.result()
            filename_map[filename] = mapping

    save_mapping(converted_path, filename_map)
