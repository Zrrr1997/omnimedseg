from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
from omnimedseg.utils.dataset_utils import *
from omnimedseg.converters.utils_ct import *
import subprocess
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import SimpleITK as sitk
import numpy as np
import shutil
import json

def convert_colorectal_liver_metastases():
    converted_path = os.path.join(data_root(), 'CT', 'COLORECTAL_LIVER_METASTASES', 'converted')
    ensure_directories(converted_path, LABEL_CLASSES)

    compressed_base = os.path.join(data_root(), 'CT', 'COLORECTAL_LIVER_METASTASES', 'compressed')
    extracted_base = os.path.join(data_root(), 'CT', 'COLORECTAL_LIVER_METASTASES', 'extracted')
    unzip_tcia(extracted_base, compressed_base)
    convert_extracted_dicoms('COLORECTAL_LIVER_METASTASES', extracted_base, converted_path)
    convert_dicom_segs('COLORECTAL_LIVER_METASTASES', converted_path)

    match_and_save_niftis('COLORECTAL_LIVER_METASTASES', converted_path, 'dicom_seg', None)


def convert_dicom_segs(name, converted_path):
    nifti_paths = [os.path.join(converted_path, 'all_niftis', el)
                   for el in os.listdir(os.path.join(converted_path, 'all_niftis'))]

    worker = partial(process_dicom_seg)

    with ProcessPoolExecutor(max_workers=worker_count()) as executor:
        list(tqdm(executor.map(worker, nifti_paths), total=len(nifti_paths),
                  desc=f"Converting {name} DICOM_SEG files"))


# Output order; the index is the N in dicom_seg_N.nii.gz.
LABEL_CLASSES = ['liver', 'liver_remnant', 'liver_vein', 'portal_vein', 'liver_tumor']

# SegmentLabel in the DICOM SEG -> label class. Tumor_1, Tumor_2, ... are merged.
SEGMENT_TO_CLASS = {'liver': 'liver', 'liver remnant': 'liver_remnant',
                    'hepatic': 'liver_vein', 'portal': 'portal_vein'}


def segment_class(segment_label):
    """Return the label class for a DICOM SEG segment label, or None if unknown."""
    key = segment_label.strip().lower()
    if key.startswith('tumor'):
        return 'liver_tumor'
    return SEGMENT_TO_CLASS.get(key)


def read_segment_files(meta_path):
    """Map each segimage2itkimage output file (1.nii.gz, 2.nii.gz, ...) to its segment label."""
    with open(meta_path) as f:
        meta = json.load(f)
    return {f'{i}.nii.gz': attrs[0]['SegmentLabel']
            for i, attrs in enumerate(meta['segmentAttributes'], start=1)}


def process_dicom_seg(path):
    try:
        dcm_files = sorted(el for el in os.listdir(path) if el.endswith('.dcm'))
        if not dcm_files:
            shutil.rmtree(path)
            return None
        dicom_seg_file = os.path.join(path, dcm_files[0])
        img_file = os.path.join(path, sorted(el for el in os.listdir(path) if el.endswith('.nii.gz'))[0])

        seg_dir = os.path.join(path, 'seg_out')
        os.makedirs(seg_dir, exist_ok=True)
        cmd = [
            "segimage2itkimage",
            "--inputDICOM", dicom_seg_file,
            "--outputDirectory", seg_dir,
            "-t", "nii"
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Segments are matched by name, not position: Liver, Liver Remnant, Hepatic, Portal, Tumor_1..N.
        masks = {}
        for fname, segment_label in read_segment_files(os.path.join(seg_dir, 'meta.json')).items():
            label_class = segment_class(segment_label)
            if label_class is None:
                print(f"Skipping unknown segment '{segment_label}' in {dicom_seg_file}")
                continue
            masks.setdefault(label_class, []).append(os.path.join(seg_dir, fname))

        log_file = os.path.join(path, 'log.txt')
        with open(log_file, 'r') as f:
            dicom_source = [el.split('->')[0].rstrip() for el in f.readlines() if dicom_seg_file in el][0]
        with open(log_file, 'a+') as f:
            for idx, label_class in enumerate(LABEL_CLASSES):
                if label_class not in masks:
                    continue
                out = os.path.join(path, f'dicom_seg_{idx}.nii.gz')
                resample_seg_to_image(masks[label_class], img_file, out)
                f.write(f"{dicom_source} -> {out}\n")
        shutil.rmtree(seg_dir)

    except Exception as e:
        print(f"Failed to process DICOM SEG {path}: {e}")
        return None


def resample_seg_to_image(seg_paths, image_path, output_path):
    """
    Resample segmentation NIfTIs to exactly match the shape, spacing, origin, and direction of the image,
    and save their union as one binary mask.

    Args:
        seg_paths (list[str]): Paths to segmentation NIfTIs.
        image_path (str): Path to reference image NIfTI.
        output_path (str): Path to save resampled segmentation.
    """
    img = sitk.ReadImage(image_path)

    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(img)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor)  # preserve labels
    resampler.SetDefaultPixelValue(0)                     # background label
    resampler.SetOutputSpacing(img.GetSpacing())
    resampler.SetSize(img.GetSize())
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())

    seg_binary = None
    for seg_path in seg_paths:
        seg_resampled = resampler.Execute(sitk.ReadImage(seg_path))
        # Any non-zero value; a fixed upper threshold fails for small integer types.
        mask = sitk.Cast(sitk.NotEqual(seg_resampled, 0), sitk.sitkUInt8)
        seg_binary = mask if seg_binary is None else sitk.Or(seg_binary, mask)

    # Save output
    sitk.WriteImage(seg_binary, output_path)

