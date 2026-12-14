"""CHAOS_MRI geometry: scans were mirrored left/right and used SliceThickness as slice distance."""

from types import SimpleNamespace

import cv2
import nibabel as nib
import numpy as np
import pytest

from omnimedseg.converters.mri import chaos_mri


def _slices(n=4):
    return [SimpleNamespace(ImageOrientationPatient=[1, 0, 0, 0, 1, 0], PixelSpacing=[2.0, 1.5], SliceThickness=5.0,
                            ImagePositionPatient=[-100.0, -50.0, 10.0 + 5.5 * i]) for i in range(n)]


def test_affine_uses_dicom_position_and_slice_distance():
    affine = chaos_mri.series_affine(_slices())
    # DICOM columns run to the patient's left and rows to the back, which is L, P in NIfTI terms.
    assert nib.aff2axcodes(affine) == ('L', 'P', 'S')
    assert np.allclose(nib.affines.voxel_sizes(affine), [1.5, 2.0, 5.5])  # 5.5 mm apart, 5 mm thick
    assert np.allclose(affine[:3, 3], [100, 50, 10])


def test_masks_are_indexed_like_the_scan_and_must_match_it(tmp_path):
    for i in range(2):
        mask = np.zeros((3, 4), np.uint8)  # 3 rows, 4 columns
        mask[2, 1] = 63 * (i + 1)
        cv2.imwrite(str(tmp_path / f"IMG-{i}.png"), mask)
    volume = chaos_mri.load_masks(str(tmp_path), (4, 3, 2))
    assert volume[1, 2].tolist() == [63, 126]
    with pytest.raises(ValueError, match="the scan has"):
        chaos_mri.load_masks(str(tmp_path), (4, 3, 5))
