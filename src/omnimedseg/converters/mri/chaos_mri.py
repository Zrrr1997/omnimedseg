"""CHAOS MRI: 20 patients, each with T1 in-phase, T1 out-phase and T2-SPIR scans (DICOM + PNG masks).

The scan position comes from the DICOM headers (ImagePositionPatient / ImageOrientationPatient). Masks are
one PNG per slice, with the slices in the same order as the DICOM files; both T1 scans share one mask.
"""

from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import numpy as np
import pydicom
import nibabel as nib
import cv2
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from omnimedseg.utils.dataset_utils import *

# Pixel value of each organ in the mask PNGs.
ORGANS = {'liver': 63, 'right_kidney': 126, 'left_kidney': 189, 'spleen': 252}

# (DICOM folder, mask folder) of the three scans of a patient, in output order.
SCANS = [
    (os.path.join('T1DUAL', 'DICOM_anon', 'InPhase'), os.path.join('T1DUAL', 'Ground')),
    (os.path.join('T1DUAL', 'DICOM_anon', 'OutPhase'), os.path.join('T1DUAL', 'Ground')),
    (os.path.join('T2SPIR', 'DICOM_anon'), os.path.join('T2SPIR', 'Ground')),
]


def series_affine(slices):
    """NIfTI affine for voxels indexed (column, row, slice), from the DICOM headers in slice order."""
    row_direction, column_direction = np.array(slices[0].ImageOrientationPatient, dtype=float).reshape(2, 3)
    row_spacing, column_spacing = (float(s) for s in slices[0].PixelSpacing)
    first, last = (np.array(s.ImagePositionPatient, dtype=float) for s in (slices[0], slices[-1]))

    affine = np.eye(4)
    affine[:3, 0] = row_direction * column_spacing
    affine[:3, 1] = column_direction * row_spacing
    # Distance between slice positions, not SliceThickness: there are gaps between the slices.
    affine[:3, 2] = (last - first) / (len(slices) - 1)
    affine[:3, 3] = first
    return np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine  # DICOM is left/posterior, NIfTI right/anterior


def load_series(dicom_folder):
    """Return (volume indexed (column, row, slice), affine)."""
    slices = [pydicom.dcmread(os.path.join(dicom_folder, f)) for f in os.listdir(dicom_folder) if f.endswith('.dcm')]
    if len(slices) < 2:
        raise FileNotFoundError(f"CHAOS_MRI: expected a DICOM series in {dicom_folder}, found {len(slices)} files")
    slices.sort(key=lambda s: int(s.InstanceNumber))
    volume = np.stack([
        s.pixel_array.T * float(getattr(s, 'RescaleSlope', 1)) + float(getattr(s, 'RescaleIntercept', 0))
        for s in slices
    ], axis=2).astype(np.float32)
    return volume, series_affine(slices)


def load_masks(png_folder, shape):
    """Stack the mask PNGs to a volume indexed (column, row, slice); it must have the scan's shape."""
    files = sorted(f for f in os.listdir(png_folder) if f.endswith('.png'))
    volume = np.stack([cv2.imread(os.path.join(png_folder, f), cv2.IMREAD_GRAYSCALE).T for f in files], axis=2)
    if volume.shape != shape:
        raise ValueError(f"CHAOS_MRI: masks in {png_folder} have shape {volume.shape}, the scan has {shape}")
    return volume


def process_scan(task):
    """Convert one scan and its masks; return (filename, mapping)."""
    idx, dicom_folder, png_folder, converted_path = task
    filename = f"{idx:06d}.nii.gz"
    volume, affine = load_series(dicom_folder)
    masks = load_masks(png_folder, volume.shape)

    nib.save(nib.Nifti1Image(volume, affine), os.path.join(converted_path, 'images', filename))
    for organ, value in ORGANS.items():
        mask = (masks == value).astype(np.uint8)
        nib.save(nib.Nifti1Image(mask, affine), os.path.join(converted_path, 'labels', organ, filename))
    return filename, {'image': dicom_folder, **{organ: png_folder for organ in ORGANS}}


def convert_chaos_mri(max_workers=None):
    base_dir = os.path.join(data_root(), 'MRI', 'CHAOS_MRI', 'extracted', 'Train_Sets', 'MR')
    converted_path = os.path.join(data_root(), 'MRI', 'CHAOS_MRI', 'converted')
    ensure_directories(converted_path, list(ORGANS))

    patients = sorted((p for p in os.listdir(base_dir) if p.isdigit()), key=int)
    scans = [(os.path.join(base_dir, p, dicom), os.path.join(base_dir, p, masks))
             for p in patients for dicom, masks in SCANS]
    tasks = [(idx, dicom, masks, converted_path) for idx, (dicom, masks) in enumerate(scans)]

    with ProcessPoolExecutor(max_workers=max_workers or worker_count()) as executor:
        filename_map = dict(tqdm(executor.map(process_scan, tasks), total=len(tasks),
                                 desc="Processing CHAOS_MRI scans"))
    save_mapping(converted_path, filename_map)
