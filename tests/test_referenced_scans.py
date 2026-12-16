"""RTSTRUCT masks are paired with the scan they were drawn on (CC_TUMOR_HETEROGENEITY, CROSSMODA)."""

import nibabel as nib
import numpy as np

from omnimedseg.converters.mri.crossmoda import TUMOR_CLASS, process_patient, roi_class
from omnimedseg.converters.mri.qin_prostate import segment_position
from omnimedseg.converters.utils_ct import REFERENCED_SERIES_FILE, referenced_scans, remove_nifti, scan_for_mask


def _nii(path, shape):
    nib.save(nib.Nifti1Image(np.zeros(shape, np.uint8), np.eye(4)), str(path))
    return str(path)


def _patient(tmp_path, scans):
    """Patient folder with scans {name: (series_uid, shape)} and a log.txt mapping them to their series."""
    patient = tmp_path / "P1"
    patient.mkdir()
    lines = []
    for name, (uid, shape) in scans.items():
        lines.append(f"/data/extracted/{uid}/{uid} -> {_nii(patient / name, shape)}")
    (patient / "log.txt").write_text("\n".join(lines) + "\n")
    return patient


def _rtstruct(patient, i, uid, masks):
    rt_path = patient / str(i)
    rt_path.mkdir()
    (rt_path / REFERENCED_SERIES_FILE).write_text(uid)
    for name, shape in masks.items():
        _nii(rt_path / f"Struct_{name}.nii.gz", shape)
    return rt_path


def test_mask_goes_to_the_referenced_scan_not_one_of_the_same_size(tmp_path):
    patient = _patient(tmp_path, {"a.nii.gz": ("1.1", (4, 4, 4)), "b.nii.gz": ("1.2", (4, 4, 4))})
    rt_path = _rtstruct(patient, 0, "1.2", {"TV": (4, 4, 4)})
    assert referenced_scans(str(patient), str(rt_path)) == [str(patient / "b.nii.gz")]
    assert scan_for_mask(str(patient), str(rt_path), str(rt_path / "Struct_TV.nii.gz")) == str(patient / "b.nii.gz")


def test_split_series_part_with_the_mask_size_is_chosen(tmp_path):
    # dcm2niix can write one series as several files (7a, 7b)
    patient = _patient(tmp_path, {"s_7a.nii.gz": ("1.1", (4, 4, 2)), "s_7b.nii.gz": ("1.1", (4, 4, 4))})
    rt_path = _rtstruct(patient, 0, "1.1", {"TV": (4, 4, 4)})
    assert scan_for_mask(str(patient), str(rt_path), str(rt_path / "Struct_TV.nii.gz")) == str(patient / "s_7b.nii.gz")


def test_without_reference_there_is_no_scan(tmp_path):
    patient = _patient(tmp_path, {"a.nii.gz": ("1.1", (4, 4, 4))})
    (patient / "0").mkdir()
    assert referenced_scans(str(patient), str(patient / "0")) == []


def test_crossmoda_roi_names():
    # file names as platipy writes them: spaces become underscores
    for roi in ("TV", "tv", "AN", "an", "Rt_AN", "TvT1", "tumour"):
        assert roi_class(f"Struct_{roi}.nii.gz") == TUMOR_CLASS
    for roi in ("Cochlea", "cochlea"):
        assert roi_class(f"Struct_{roi}.nii.gz") == "cochlea"
    # a meningioma, follow-up volumes and the outline are not classes
    for roi in ("Men", "Vol_2y", "Vol2016", "*Skull", "Cochlea_c"):
        assert roi_class(f"Struct_{roi}.nii.gz") is None


def test_crossmoda_keeps_both_scans_with_all_their_masks(tmp_path):
    patient = _patient(tmp_path, {"t1.nii.gz": ("1.1", (4, 4, 4)), "t2.nii.gz": ("1.2", (4, 4, 6))})
    _rtstruct(patient, 0, "1.2", {"TV": (4, 4, 6), "Cochlea": (4, 4, 6), "*Skull": (4, 4, 6)})
    _rtstruct(patient, 1, "1.1", {"AN": (4, 4, 4), "Vol 2y": (4, 4, 4)})
    scans = process_patient(str(patient))
    assert [(scan.split("/")[-1], sorted(masks)) for scan, masks, _ in scans] == [
        ("t1.nii.gz", [TUMOR_CLASS]), ("t2.nii.gz", ["cochlea", TUMOR_CLASS])]
    assert scans[1][1][TUMOR_CLASS][0].endswith("0/Struct_TV.nii.gz")


def test_crossmoda_rtstruct_without_its_scan_is_skipped(tmp_path):
    patient = _patient(tmp_path, {"t2.nii.gz": ("1.2", (4, 4, 6))})
    _rtstruct(patient, 0, "1.2", {"TV": (4, 4, 6)})
    (patient / "1").mkdir()  # its scan (the T1) is not in the collection: nothing converted
    assert [scan.split("/")[-1] for scan, _, _ in process_patient(str(patient))] == ["t2.nii.gz"]


def test_remove_nifti_without_sidecar(tmp_path):
    scan = _nii(tmp_path / "s.nii.gz", (2, 2, 2))
    remove_nifti(scan)  # no s.json: must not raise
    assert not (tmp_path / "s.nii.gz").exists()
    _nii(tmp_path / "t.nii.gz", (2, 2, 2))
    (tmp_path / "t.json").write_text("{}")
    remove_nifti(str(tmp_path / "t.nii.gz"))
    assert not (tmp_path / "t.json").exists()


def test_qin_prostate_segments_are_named_by_label():
    # T2 SEGs of some patients have no 'Normal' segment: segment 1 is then the peripheral zone
    assert [segment_position(s) for s in ("Normal", "Peripheral zone of the prostate", "Lesion", "Prostate")] == \
        [0, 1, 2, 3]
    assert segment_position("Something else") is None
