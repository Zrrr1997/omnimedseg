"""Shared align step: a mask stored with flipped axes must not end up mirrored on the image."""

import nibabel as nib
import numpy as np

from omnimedseg.converters.utils_ct import align_label_to_image


def _save(path, data, affine):
    nib.save(nib.Nifti1Image(data, affine), str(path))


def _las_and_lps(shape):
    # dcm2niix writes DICOM CT as LAS, platipy writes RTSTRUCT masks as LPS: same grid, rows flipped
    las = np.diag([-0.9, 0.9, 2.0, 1.0])
    las[:3, 3] = [270.0, -360.0, -1250.0]
    lps = las.copy()
    lps[1, 1] = -0.9
    lps[1, 3] = las[1, 3] + 0.9 * (shape[1] - 1)
    return las, lps


def test_rtstruct_mask_keeps_its_world_position(tmp_path):
    shape = (20, 30, 10)
    las, lps = _las_and_lps(shape)
    _save(tmp_path / "img.nii.gz", np.zeros(shape, np.int16), las)
    mask = np.zeros(shape, np.uint8)
    mask[5:8, 2:6, 4:6] = 1  # near the start of the LPS rows = anterior
    _save(tmp_path / "mask.nii.gz", mask, lps)
    world_before = nib.affines.apply_affine(lps, np.argwhere(mask).mean(0))

    align_label_to_image(str(tmp_path / "img.nii.gz"), str(tmp_path / "mask.nii.gz"), str(tmp_path / "out.nii.gz"))

    out = nib.load(str(tmp_path / "out.nii.gz"))
    assert np.allclose(out.affine, las)
    world_after = nib.affines.apply_affine(out.affine, np.argwhere(np.asarray(out.dataobj) > 0.5).mean(0))
    assert np.allclose(world_after, world_before)


def test_mask_on_the_same_grid_is_unchanged(tmp_path):
    shape = (20, 30, 10)
    las, _ = _las_and_lps(shape)
    _save(tmp_path / "img.nii.gz", np.zeros(shape, np.int16), las)
    mask = np.zeros(shape, np.uint8)
    mask[5:8, 2:6, 4:6] = 1
    _save(tmp_path / "mask.nii.gz", mask, las)

    align_label_to_image(str(tmp_path / "img.nii.gz"), str(tmp_path / "mask.nii.gz"), str(tmp_path / "out.nii.gz"))

    assert np.array_equal(np.asarray(nib.load(str(tmp_path / "out.nii.gz")).dataobj) > 0.5, mask > 0)


def test_mask_with_an_unrelated_header_keeps_its_voxel_order(tmp_path):
    # labels whose header does not describe the image grid: the image affine is still forced on them
    shape = (20, 30, 10)
    las, _ = _las_and_lps(shape)
    _save(tmp_path / "img.nii.gz", np.zeros(shape, np.int16), las)
    mask = np.zeros(shape, np.uint8)
    mask[5:8, 2:6, 4:6] = 1
    _save(tmp_path / "mask.nii.gz", mask, np.eye(4))

    align_label_to_image(str(tmp_path / "img.nii.gz"), str(tmp_path / "mask.nii.gz"), str(tmp_path / "out.nii.gz"))

    assert np.array_equal(np.asarray(nib.load(str(tmp_path / "out.nii.gz")).dataobj) > 0.5, mask > 0)
