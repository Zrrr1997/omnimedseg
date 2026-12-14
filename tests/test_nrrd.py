"""convert_nrrd_nii must place NRRD scans where SimpleITK does (it ignored NRRD's left/posterior axes)."""

import nibabel as nib
import nrrd
import numpy as np
import pytest
import SimpleITK as sitk

from omnimedseg.converters.utils_ct import convert_nrrd_nii


def _volume(direction):
    image = sitk.GetImageFromArray(np.arange(4 * 5 * 6, dtype=np.int16).reshape(4, 5, 6))
    image.SetSpacing((1.0, 2.0, 3.0))
    image.SetOrigin((10.0, 20.0, 30.0))
    image.SetDirection(direction)
    return image


_C, _S = np.cos(0.3), np.sin(0.3)


@pytest.mark.parametrize("direction", [
    (1, 0, 0, 0, 1, 0, 0, 0, 1),
    (_C, -_S, 0, _S, _C, 0, 0, 0, 1),                      # tilted in-plane: axis order matters
    (1, 0, 0, 0, _C, -_S, 0, _S, _C),
])
def test_matches_simpleitk(tmp_path, direction):
    image = _volume(direction)
    sitk.WriteImage(image, str(tmp_path / "a.nrrd"))
    sitk.WriteImage(image, str(tmp_path / "a.nii.gz"))
    ours, expected = convert_nrrd_nii(str(tmp_path / "a.nrrd")), nib.load(tmp_path / "a.nii.gz")
    assert np.allclose(ours.affine, expected.affine, atol=1e-4)
    assert np.array_equal(np.asarray(ours.dataobj), np.asarray(expected.dataobj))


@pytest.mark.parametrize("space, expected", [
    ("left-posterior-superior", [-1, -2, 3]),
    ("LPS", [-1, -2, 3]),
    ("right-anterior-superior", [1, 2, 3]),
    ("left-anterior-superior", [-1, 2, 3]),
])
def test_named_spaces(tmp_path, space, expected):
    path = str(tmp_path / "a.nrrd")
    nrrd.write(path, np.zeros((2, 3, 4), np.uint8),
               {"space": space, "space directions": np.diag([1.0, 2.0, 3.0]), "space origin": np.zeros(3)})
    assert np.allclose(np.diag(convert_nrrd_nii(path).affine)[:3], expected)


def test_without_space_uses_spacings(tmp_path):
    path = str(tmp_path / "a.nrrd")
    nrrd.write(path, np.zeros((2, 3, 4), np.uint8), {"spacings": [1.0, 2.0, 3.0]})
    assert np.allclose(np.diag(convert_nrrd_nii(path).affine)[:3], [-1, -2, 3])


def test_unsupported_input_raises(tmp_path):
    nrrd.write(str(tmp_path / "x.nrrd"), np.zeros((2, 3, 4), np.uint8),
               {"space": "scanner-xyz", "space directions": np.eye(3), "space origin": np.zeros(3)})
    with pytest.raises(ValueError, match="scanner-xyz"):
        convert_nrrd_nii(str(tmp_path / "x.nrrd"))
    nrrd.write(str(tmp_path / "4d.nrrd"), np.zeros((2, 2, 3, 4), np.uint8))
    with pytest.raises(ValueError, match="3D"):
        convert_nrrd_nii(str(tmp_path / "4d.nrrd"))
