"""FUMPE: mask slices are placed by the z position of their DICOM file."""

import numpy as np
import pytest

from omnimedseg.converters.ct import fumpe


class _DS:
    def __init__(self, z):
        self.ImagePositionPatient = [0.0, 0.0, z]


@pytest.mark.parametrize("file_z, expected", [
    ([0.0, 1.0, 2.0], [0, 1, 2]),      # files bottom to top, like the NIfTI
    ([2.0, 1.0, 0.0], [2, 1, 0]),      # files top to bottom (PAT012, PAT031)
])
def test_slice_order_follows_z(monkeypatch, file_z, expected):
    files = [f"D{i:04d}.dcm" for i in range(len(file_z))]
    monkeypatch.setattr(fumpe.pydicom, "dcmread", lambda f, **kw: _DS(file_z[files.index(f)]))
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    assert fumpe.slice_order(files, affine, 3).tolist() == expected
