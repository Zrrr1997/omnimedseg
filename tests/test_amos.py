"""AMOS: one archive, split into CT and MRI by case number; only scans with labels are used."""

import nibabel as nib
import numpy as np
import pytest

from omnimedseg.converters import utils_amos


def _case(amos, images, labels, number, values=(0, 6)):
    affine = np.diag([-1.5, -1.5, 5.0, 1.0])
    data = np.zeros((4, 4, 4), np.int16)
    data.flat[:len(values)] = values
    for folder, array in ((images, np.ones((4, 4, 4), np.int16)), (labels, data)):
        (amos / folder).mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(array, affine), amos / folder / f"amos_{number:04d}.nii.gz")


@pytest.fixture
def amos(tmp_path, monkeypatch):
    monkeypatch.setattr(utils_amos, "data_root", lambda: str(tmp_path))
    root = tmp_path / "CT" / "AMOS_CT" / "extracted" / "amos22"
    _case(root, "imagesTr", "labelsTr", 500, values=(0, 6, 15))
    _case(root, "imagesTr", "labelsTr", 501)
    _case(root, "imagesVa", "labelsVa", 8)
    return root


def test_case_number_decides_modality(amos):
    assert [(s, i[-16:]) for s, i, _ in utils_amos.labeled_scans(str(amos), mri=False)] == [
        ("train", "amos_0500.nii.gz"[-16:]), ("val", "amos_0008.nii.gz"[-16:])]
    assert len(utils_amos.labeled_scans(str(amos), mri=True)) == 1


def test_converted_masks_keep_the_affine_and_skip_absent_organs(amos):
    import json
    utils_amos.convert_amos("AMOS_CT", "CT", mri=False)
    out = amos.parent.parent / "converted"
    mask = nib.load(out / "labels" / "prostate_uterus" / "000000.nii.gz")
    assert np.asarray(mask.dataobj).sum() == 1
    assert np.allclose(mask.affine, np.diag([-1.5, -1.5, 5.0, 1.0]))
    assert not (out / "labels" / "prostate_uterus" / "000001.nii.gz").exists()
    assert json.loads((out / "split_map.json").read_text()) == {"train": ["000000.nii.gz"], "val": ["000001.nii.gz"]}


def test_missing_label_and_unknown_value_raise(amos):
    (amos / "labelsVa" / "amos_0008.nii.gz").unlink()
    with pytest.raises(FileNotFoundError, match="amos_0008"):
        utils_amos.labeled_scans(str(amos), mri=False)
    _case(amos, "imagesVa", "labelsVa", 8, values=(0, 16))
    with pytest.raises(ValueError, match="unknown label values"):
        utils_amos.convert_amos("AMOS_CT", "CT", mri=False)
