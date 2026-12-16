from omnimedseg.core.paths import data_root
import os
from omnimedseg.utils.dataset_utils import *
from omnimedseg.converters.utils_ct import *
import nibabel as nib

def convert_cc_tumor_heterogeneity():
    converted_path = os.path.join(data_root(), 'MRI', 'CC_TUMOR_HETEROGENEITY', 'converted')
    label_classes = ['cervical_tumor']
    ensure_directories(converted_path, label_classes)

    extracted_base = os.path.join(data_root(), 'MRI', 'CC_TUMOR_HETEROGENEITY', 'extracted')
    compressed_base = os.path.join(data_root(), 'MRI', 'CC_TUMOR_HETEROGENEITY', 'compressed')
    unzip_tcia(extracted_base, compressed_base)
    convert_extracted_dicoms('CC_TUMOR_HETEROGENEITY', extracted_base, converted_path)
    convert_rtstructs('CC_TUMOR_HETEROGENEITY', converted_path, 'CT-SEG')

    match_and_save_niftis_cc_tumor()


def match_and_save_niftis_cc_tumor():
    converted_path = os.path.join(data_root(), 'MRI', 'CC_TUMOR_HETEROGENEITY', 'converted')

    patients = sorted(os.path.join(converted_path, 'all_niftis', el)
                      for el in os.listdir(os.path.join(converted_path, 'all_niftis')))
    idx = 0
    image_dest = os.path.join(converted_path, 'images')
    filename_map = {}
    unmatched = []
    for patient in patients:
        log_file = os.path.join(patient, 'log.txt')
        if not os.path.exists(log_file):
            continue
        with open(log_file, 'r') as f:
            lines = f.readlines()
        for i in range(3):
            rt_path = os.path.join(patient, f'{i}')
            if not os.path.exists(rt_path):
                continue
            rt_files = [os.path.join(rt_path, el) for el in os.listdir(rt_path) if 'Struct' in el]
            if not rt_files:
                continue
            rt_file = rt_files[0]
            # The scan the RTSTRUCT was drawn on, by series UID; other scans of the same size are not it.
            nii_file = scan_for_mask(patient, rt_path, rt_file)
            if nii_file is None:
                unmatched.append(f"{os.path.basename(patient)}/{i}: the scan the RTSTRUCT refers to was not converted")
                continue

            filename = f"{idx:06d}.nii.gz"
            shutil.copy(nii_file, os.path.join(image_dest, filename))
            shutil.copy(rt_file, os.path.join(converted_path, 'labels', 'cervical_tumor', filename))
            image_source = [el.rstrip().split('->')[0] for el in lines if os.path.basename(nii_file) in el][0]
            label_source = [el.rstrip().split('->')[0] for el in lines if os.path.basename(rt_file) in el][0]

            filename_map[filename] = {'image': image_source, 'cervical_tumor': label_source}
            idx += 1
    report_dropped('CC_TUMOR_HETEROGENEITY', 'image/label matching', unmatched, idx + len(unmatched))
    save_mapping(converted_path, filename_map)
