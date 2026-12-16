from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
from omnimedseg.utils.dataset_utils import *
from omnimedseg.converters.utils_ct import *
import nibabel as nib
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import shutil

def convert_crossmoda():
    converted_path = os.path.join(data_root(), 'MRI', 'CROSSMODA', 'converted')
    label_classes = ['vestibular_schwannoma', 'cochlea']
    ensure_directories(converted_path, label_classes)

    extracted_base = os.path.join(data_root(), 'MRI', 'CROSSMODA', 'extracted')
    compressed_base = os.path.join(data_root(), 'MRI', 'CROSSMODA', 'compressed')
    unzip_tcia(extracted_base, compressed_base)
    convert_extracted_dicoms('CROSSMODA', extracted_base, converted_path)
    convert_rtstructs('CROSSMODA', converted_path, 'CT-SEG')

    match_and_save_niftis_crossmoda()


TUMOR_CLASS = 'vestibular_schwannoma'

# ROI names in the VS-SEG RTSTRUCTs (lower case). 'Men' (a meningioma) and the follow-up volumes
# ('Vol 2y', 'Vol2016', ...) are other structures.
TUMOR_ROIS = {'tv', 'an', 'rt an', 'tvt1', 'tumour', 'tumor'}
COCHLEA_ROIS = {'cochlea'}


def roi_class(mask_file):
    """Label class of an RTSTRUCT mask file (Struct_<ROI name>.nii.gz), or None.

    platipy writes spaces in ROI names as underscores ('Rt AN' -> Struct_Rt_AN.nii.gz).
    """
    roi = os.path.basename(mask_file)[len('Struct_'):-len('.nii.gz')].replace('_', ' ').strip().lower()
    if roi in TUMOR_ROIS:
        return TUMOR_CLASS
    if roi in COCHLEA_ROIS:
        return 'cochlea'
    return None


def process_patient(patient):
    """Scans of one patient with their masks: [(scan, {class: (mask, source)}, scan source)].

    Every RTSTRUCT (one per T1 and one per T2 scan) is paired with the scan it refers to, and all of
    its tumor and cochlea masks are kept.
    """
    log_file = os.path.join(patient, "log.txt")
    if not os.path.exists(log_file):
        return []
    with open(log_file) as f:
        lines = [line.rstrip() for line in f]

    def source_of(path):
        return next((line.split("->")[0] for line in lines if line.split("->")[-1].strip() == path), None)

    scans = {}
    for i in range(2):
        rt_path = os.path.join(patient, f"{i}")
        if not os.path.isdir(rt_path):
            continue
        masks = {}
        for el in sorted(os.listdir(rt_path)):
            label_class = roi_class(el) if el.startswith('Struct_') else None
            if label_class and label_class not in masks:
                masks[label_class] = os.path.join(rt_path, el)
        if not masks:
            continue
        scan = scan_for_mask(patient, rt_path, next(iter(masks.values())))
        if scan is None:
            print(f"{os.path.basename(patient)}/{i}: the scan the RTSTRUCT refers to was not converted")
            continue
        found = scans.setdefault(scan, {})
        for label_class, mask in masks.items():
            found.setdefault(label_class, (mask, source_of(mask)))
    return [(scan, masks, source_of(scan)) for scan, masks in sorted(scans.items())]


def match_and_save_niftis_crossmoda():
    converted_path = os.path.join(data_root(), "MRI", "CROSSMODA", "converted")
    all_patients = os.path.join(converted_path, "all_niftis")
    patients = sorted(os.path.join(all_patients, el) for el in os.listdir(all_patients))

    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        results = list(tqdm(executor.map(process_patient, patients), total=len(patients),
                            desc="Processing patients"))

    # Numbered after all patients are done, in patient order: one file per scan, never shared.
    image_dest = os.path.join(converted_path, "images")
    filename_map = {}
    idx = 0
    for patient_scans in results:
        for scan, masks, scan_source in patient_scans:
            filename = f"{idx:06d}.nii.gz"
            shutil.copy(scan, os.path.join(image_dest, filename))
            entry = {"image": scan_source}
            for label_class, (mask, mask_source) in masks.items():
                shutil.copy(mask, os.path.join(converted_path, "labels", label_class, filename))
                entry[label_class] = mask_source
            filename_map[filename] = entry
            idx += 1

    save_mapping(converted_path, filename_map)
