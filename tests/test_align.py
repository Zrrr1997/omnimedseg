"""Shared align step: a mask stored with flipped axes must not end up mirrored on the image."""

import nibabel as nib
import numpy as np

from omnimedseg.converters.utils_ct import align_all_pairs, align_label_to_image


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


def test_reoriented_masks_are_reported(tmp_path, capsys):
    shape = (20, 30, 10)
    las, lps = _las_and_lps(shape)
    conv = tmp_path / "converted"
    (conv / "images").mkdir(parents=True)
    _save(conv / "images" / "000000.nii.gz", np.zeros(shape, np.int16), las)
    _save(conv / "images" / "000001.nii.gz", np.zeros(shape, np.int16), las)
    mask = np.zeros(shape, np.uint8)
    mask[5:8, 2:6, 4:6] = 1
    for label_class, affine in (("bladder", lps), ("rectum", las)):
        (conv / "labels" / label_class).mkdir(parents=True)
        for f in ("000000.nii.gz", "000001.nii.gz"):
            _save(conv / "labels" / label_class / f, mask, affine)

    successful, failed, _ = align_all_pairs(str(conv), max_workers=1, show_progress=False)

    assert (successful, failed) == (4, 0)
    assert "note: 2 of 4 masks were stored with flipped or swapped axes" in capsys.readouterr().out


def _aligned(tmp_path, mask, mask_affine, image_dtype=np.int16):
    shape = mask.shape
    las, _ = _las_and_lps(shape)
    _save(tmp_path / "img.nii.gz", np.full(shape, -1000, image_dtype), las)
    _save(tmp_path / "mask.nii.gz", mask, las if mask_affine is None else mask_affine)
    align_label_to_image(str(tmp_path / "img.nii.gz"), str(tmp_path / "mask.nii.gz"), str(tmp_path / "out.nii.gz"))
    return nib.load(str(tmp_path / "out.nii.gz"))


def _mask(shape=(20, 30, 10), value=1):
    mask = np.zeros(shape, np.uint8)
    mask[5:8, 2:6, 4:6] = value
    return mask


def test_foreground_is_exactly_one_on_an_integer_scan(tmp_path):
    # int16 scans used to give the mask their data type, so a foreground of 1 came back as 0.9999999998
    mask = _mask()
    out = _aligned(tmp_path, mask, None)
    assert out.get_data_dtype() == np.uint8
    assert np.array_equal(out.get_fdata() == 1, mask == 1)


def test_foreground_is_exactly_one_after_reorienting(tmp_path):
    mask = _mask()
    _, lps = _las_and_lps(mask.shape)
    out = _aligned(tmp_path, mask, lps)
    assert out.get_data_dtype() == np.uint8
    assert set(np.unique(out.get_fdata())) == {0.0, 1.0}
    assert (out.get_fdata() == 1).sum() == mask.sum()


def test_mask_keeps_the_image_geometry(tmp_path):
    mask = _mask()
    out = _aligned(tmp_path, mask, np.eye(4))
    img = nib.load(str(tmp_path / "img.nii.gz"))
    assert np.allclose(out.affine, img.affine)
    assert out.header["qform_code"] == img.header["qform_code"]
    assert out.header["sform_code"] == img.header["sform_code"]


def test_already_scaled_mask_is_repaired(tmp_path):
    # masks converted before the fix hold 0.9999999998: aligning them again gives back 1
    mask = _mask().astype(np.float64) * 0.9999999997671694
    out = _aligned(tmp_path, mask, None)
    assert out.get_data_dtype() == np.uint8
    assert (out.get_fdata() == 1).sum() == (mask > 0).sum()


def test_label_values_above_255_are_kept(tmp_path):
    mask = _mask().astype(np.int16) * 300
    out = _aligned(tmp_path, mask, None)
    assert out.get_data_dtype() == np.int16
    assert set(np.unique(out.get_fdata())) == {0.0, 300.0}


def test_fractional_labels_stay_float(tmp_path):
    mask = _mask().astype(np.float32) * 0.5
    out = _aligned(tmp_path, mask, None)
    assert out.get_data_dtype() == np.float32
    assert set(np.unique(out.get_fdata())) == {0.0, 0.5}
