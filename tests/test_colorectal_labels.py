"""COLORECTAL_LIVER_METASTASES: SEG segments are mapped to label classes by name, not position."""

import json

import numpy as np
import SimpleITK as sitk

from omnimedseg.converters.ct.colorectal_liver_metastases import (
    LABEL_CLASSES, read_segment_files, resample_seg_to_image, segment_class)


def test_segment_names_map_to_classes():
    # Segment order in the TCIA SEG files: Liver, Liver Remnant, Hepatic, Portal, Tumor_1..N
    assert [segment_class(s) for s in ('Liver', 'Liver Remnant', 'Hepatic', 'Portal', 'Tumor_1', 'Tumor_12')] == \
        ['liver', 'liver_remnant', 'liver_vein', 'portal_vein', 'liver_tumor', 'liver_tumor']
    assert segment_class('Something else') is None
    assert set(LABEL_CLASSES) == {'liver', 'liver_remnant', 'liver_vein', 'portal_vein', 'liver_tumor'}


def test_output_files_follow_meta_json(tmp_path):
    meta = {'segmentAttributes': [[{'SegmentLabel': 'Liver', 'labelID': 1}],
                                  [{'SegmentLabel': 'Tumor_1', 'labelID': 1}]]}
    (tmp_path / 'meta.json').write_text(json.dumps(meta))
    assert read_segment_files(str(tmp_path / 'meta.json')) == {'1.nii.gz': 'Liver', '2.nii.gz': 'Tumor_1'}


def test_tumors_are_merged(tmp_path):
    image = sitk.GetImageFromArray(np.zeros((2, 4, 4), np.int16))
    sitk.WriteImage(image, str(tmp_path / 'image.nii.gz'))
    paths = []
    for i, value in enumerate((1, -1)):  # signed values must count too
        arr = np.zeros((2, 4, 4), np.int8)
        arr[i, i, i] = value
        path = str(tmp_path / f'tumor_{i}.nii.gz')
        sitk.WriteImage(sitk.GetImageFromArray(arr), path)
        paths.append(path)
    out = str(tmp_path / 'out.nii.gz')
    resample_seg_to_image(paths, str(tmp_path / 'image.nii.gz'), out)
    mask = sitk.GetArrayFromImage(sitk.ReadImage(out))
    assert mask.sum() == 2 and mask[0, 0, 0] == 1 and mask[1, 1, 1] == 1
