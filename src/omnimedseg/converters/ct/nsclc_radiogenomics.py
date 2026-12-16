from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
from omnimedseg.utils.dataset_utils import *
from omnimedseg.converters.utils_ct import *
import subprocess
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
import pydicom

from omnimedseg.converters.ct.colorectal_liver_metastases import resample_seg_to_image


def convert_nsclc_radiogenomics():
    converted_path = os.path.join(data_root(), 'CT', 'NSCLC_RADIOGENOMICS', 'converted')
    label_classes = ['lung_tumor']
    ensure_directories(converted_path, label_classes)

    compressed_base = os.path.join(data_root(), 'CT', 'NSCLC_RADIOGENOMICS', 'compressed')
    extracted_base = os.path.join(data_root(), 'CT', 'NSCLC_RADIOGENOMICS', 'extracted')
    unzip_tcia(extracted_base, compressed_base)

    convert_extracted_dicoms('NSCLC_RADIOGENOMICS', extracted_base, converted_path)
    convert_dicom_segs('NSCLC_RADIOGENOMICS', converted_path)

    match_and_save_niftis('NSCLC_RADIOGENOMICS', converted_path, 'dicom_seg', 'lung_tumor')
    reorder_files_and_json_inplace(os.path.join(converted_path, 'images'), os.path.join(converted_path, 'filename_map.json'))
    reorder_files_and_json_inplace(os.path.join(converted_path, 'labels', 'lung_tumor'), None)
def convert_dicom_segs(name, converted_path):
    nifti_paths = [os.path.join(converted_path, 'all_niftis', el)
                   for el in os.listdir(os.path.join(converted_path, 'all_niftis'))]

    worker = partial(process_dicom_seg)

    with ProcessPoolExecutor(max_workers=worker_count()) as executor:
        list(tqdm(executor.map(worker, nifti_paths), total=len(nifti_paths),
                  desc=f"Converting {name} DICOM_SEG files"))


def referenced_image(path, dicom_seg_file):
    """The converted scan the DICOM SEG was drawn on, or None.

    The SEG names its scan by series UID; log.txt maps every converted scan to its DICOM folder,
    which TCIA names after the series UID.
    """
    ds = pydicom.dcmread(dicom_seg_file, stop_before_pixels=True)
    try:
        series_uid = ds.ReferencedSeriesSequence[0].SeriesInstanceUID
    except (AttributeError, IndexError):
        return None
    with open(os.path.join(path, 'log.txt')) as f:
        for line in f:
            source, _, out = line.partition('->')
            out = out.strip()
            if os.path.basename(os.path.normpath(source.strip())) == series_uid and out.endswith('.nii.gz') \
                    and os.path.exists(out):
                return out
    return None


def process_dicom_seg(path):
    try:
        if len([el for el in os.listdir(path) if el.endswith('.dcm')]) == 0:
            shutil.rmtree(path)
            return None
        # Get the DICOM SEG file
        dicom_seg_file = next(
            os.path.join(path, el)
            for el in os.listdir(path)
            if el.endswith('.dcm')
        )

        cmd = [
            "segimage2itkimage",
            "--inputDICOM", dicom_seg_file,
            "--outputDirectory", os.path.dirname(dicom_seg_file),
            "-t", "nii"
        ]

        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        out = os.path.join(path, 'dicom_seg_0.nii.gz')
        if os.path.exists(os.path.join(path, '1.nii.gz')):
            shutil.move(os.path.join(path, '1.nii.gz'), out)
        # Many SEGs cover only the slices with tumor, so they never match their scan's size. Put the
        # mask on the full grid of the scan it was drawn on, and drop the patient's other scans so the
        # mask can only be paired with that one.
        image = referenced_image(path, dicom_seg_file)
        if image is not None and os.path.exists(out):
            resample_seg_to_image([out], image, out)
            for el in os.listdir(path):
                other = os.path.join(path, el)
                if el.endswith('.nii.gz') and other not in (image, out):
                    os.remove(other)
        log_file = os.path.join(path, 'log.txt')
        with open(log_file, 'r') as f:
            dicom_source = [el.split('->')[0].rstrip() for el in f.readlines() if dicom_seg_file in el][0]
        with open(log_file, 'a+') as f:
            f.write(f"{dicom_source} -> {out}\n")

    except Exception as e:
        print(f"Failed to process DICOM SEG {path}: {e}")
        return None
