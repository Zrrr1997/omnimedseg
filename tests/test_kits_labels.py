"""KITS23: kidney (1), tumor (2) and cyst (3) are saved as separate classes."""

import numpy as np
import SimpleITK as sitk

from omnimedseg.converters.ct.kits23 import LABEL_VALUES, _process_kits23
from omnimedseg.utils.dataset_utils import ensure_directories


def test_cysts_are_not_tumors(tmp_path):
    case = tmp_path / 'case_00000'
    case.mkdir()
    seg = np.zeros((2, 3, 3), np.uint8)
    seg[0, 0, 0], seg[0, 1, 1], seg[1, 2, 2] = 1, 2, 3
    sitk.WriteImage(sitk.GetImageFromArray(seg), str(case / 'segmentation.nii.gz'))
    sitk.WriteImage(sitk.GetImageFromArray(np.zeros((2, 3, 3), np.int16)), str(case / 'imaging.nii.gz'))
    out = tmp_path / 'converted'
    ensure_directories(str(out), list(LABEL_VALUES))

    _process_kits23((0, str(case / 'imaging.nii.gz'), str(out)))

    read = lambda c: sitk.GetArrayFromImage(sitk.ReadImage(str(out / 'labels' / c / '000000.nii.gz')))
    assert np.argwhere(read('kidneys')).tolist() == [[0, 0, 0]]
    assert np.argwhere(read('kidney_tumor')).tolist() == [[0, 1, 1]]
    assert np.argwhere(read('kidney_cyst')).tolist() == [[1, 2, 2]]
