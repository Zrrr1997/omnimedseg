"""FUMPE: CT angiography of 35 patients with pulmonary embolism masks.

extracted/PATnnn/D0001.dcm ... holds the DICOM series; extracted/label-edited/PATnnn.mat holds
'Mask' with one slice per DICOM file (mask slice k belongs to file k in name order). dcm2niix
does not always keep that order (PAT012 and PAT031 come out reversed), so mask slices are
placed by the z position of their DICOM file.
"""

import glob
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import nibabel as nib
import numpy as np
import pydicom
from scipy.io import loadmat
from tqdm import tqdm

from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
from omnimedseg.utils.dataset_utils import ensure_directories, save_mapping


def slice_order(dicom_files, affine, n_slices):
    """Index of the DICOM file for each slice of the NIfTI volume, matched by z position."""
    file_z = np.array([float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2])
                       for f in dicom_files])
    # NIfTI is RAS and DICOM is LPS: the z (superior) axis has the same sign in both.
    nifti_z = np.array([(affine @ [0, 0, k, 1])[2] for k in range(n_slices)])
    order = np.abs(nifti_z[:, None] - file_z[None, :]).argmin(axis=1)
    if len(set(order.tolist())) != n_slices:
        raise ValueError("FUMPE: could not match NIfTI slices to DICOM files one-to-one")
    return order


def _process_fumpe(args):
    idx, file, converted_path = args
    filename = f"{idx:06d}.nii.gz"

    output_dir = file.replace('/PAT0', '/nii_PAT0')
    os.makedirs(output_dir, exist_ok=True)
    subprocess.run([
        "dcm2niix", "-z", "y", "-o", output_dir, "-f", "%p_%s", file
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    nii_img = [os.path.join(output_dir, el) for el in os.listdir(output_dir) if 'nii.gz' in el][0]
    ref_img = nib.load(nii_img)

    label_file = file.replace('extracted/', 'extracted/label-edited/') + '.mat'
    mask = loadmat(label_file, struct_as_record=False, squeeze_me=True)['Mask'].astype(np.uint8)
    mask = np.rot90(mask, k=3, axes=(0, 1))

    dicom_files = sorted(glob.glob(os.path.join(file, '*.dcm')))
    if mask.shape[2] != len(dicom_files) or mask.shape != ref_img.shape[:3]:
        raise ValueError(f"FUMPE: {label_file} has shape {mask.shape}, but the image has "
                         f"{ref_img.shape} from {len(dicom_files)} DICOM files")
    mask = mask[:, :, slice_order(dicom_files, ref_img.affine, mask.shape[2])]

    shutil.copy(nii_img, os.path.join(converted_path, 'images', filename))
    label = nib.Nifti1Image(mask, affine=ref_img.affine, header=ref_img.header)
    label.set_data_dtype(np.uint8)
    nib.save(label, os.path.join(converted_path, 'labels', 'pulmonary_embolism', filename))

    return filename, {
        'image': file,
        'pulmonary_embolism': label_file
    }


def convert_fumpe(num_workers=None):
    converted_path = os.path.join(data_root(), 'CT', 'FUMPE', 'converted')
    label_classes = ['pulmonary_embolism']
    ensure_directories(converted_path, label_classes)

    extracted_base = os.path.join(data_root(), 'CT', 'FUMPE', 'extracted')
    image_paths = sorted(os.path.join(extracted_base, f) for f in os.listdir(extracted_base)
                         if f.startswith('PAT'))

    filename_map = {}
    with ThreadPoolExecutor(max_workers=num_workers or worker_count()) as executor:
        futures = [executor.submit(_process_fumpe, (i, file, converted_path)) for i, file in enumerate(image_paths)]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing FUMPE images"):
            filename, mapping = future.result()
            filename_map[filename] = mapping

    save_mapping(converted_path, filename_map)
