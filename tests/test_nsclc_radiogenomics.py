"""NSCLC_RADIOGENOMICS: each SEG is put on the scan it references, even when it covers only a few slices."""

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from omnimedseg.converters.ct.nsclc_radiogenomics import referenced_image, resample_seg_to_image

SEG = "1.2.840.10008.5.1.4.1.1.66.4"


def _seg(path, referenced_series):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SEG
    meta.MediaStorageSOPInstanceUID = "1.2.3"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = pydicom.Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = SEG
    ds.SOPInstanceUID = "1.2.3"
    if referenced_series:
        ref = pydicom.Dataset()
        ref.SeriesInstanceUID = referenced_series
        ds.ReferencedSeriesSequence = [ref]
    ds.is_little_endian, ds.is_implicit_VR = True, False
    ds.save_as(str(path), write_like_original=False)


def test_referenced_scan_is_found_by_series_uid(tmp_path):
    for uid in ("1.1", "1.2"):
        (tmp_path / f"scan_{uid}.nii.gz").write_bytes(b"")
    _seg(tmp_path / "seg.dcm", "1.2")
    (tmp_path / "log.txt").write_text(
        f"/x/extracted/1.1/1.1 -> {tmp_path / 'scan_1.1.nii.gz'}\n"
        f"/x/extracted/1.2/1.2 -> {tmp_path / 'scan_1.2.nii.gz'}\n"
        f"/x/extracted/9.9/9.9 -> {tmp_path / 'seg.dcm'}\n")
    assert referenced_image(str(tmp_path), str(tmp_path / "seg.dcm")) == str(tmp_path / "scan_1.2.nii.gz")


def test_without_reference_no_scan_is_chosen(tmp_path):
    _seg(tmp_path / "seg.dcm", None)
    (tmp_path / "log.txt").write_text("")
    assert referenced_image(str(tmp_path), str(tmp_path / "seg.dcm")) is None


def test_partial_seg_lands_on_the_right_slices(tmp_path):
    # Scan: 10 slices from z=0. SEG: 2 slices from z=4, the second one marked.
    image = sitk.GetImageFromArray(np.zeros((10, 4, 4), np.int16))
    sitk.WriteImage(image, str(tmp_path / "image.nii.gz"))
    arr = np.zeros((2, 4, 4), np.uint8)
    arr[1, 2, 3] = 1
    seg = sitk.GetImageFromArray(arr)
    seg.SetOrigin((0, 0, 4))
    sitk.WriteImage(seg, str(tmp_path / "seg.nii.gz"))
    resample_seg_to_image([str(tmp_path / "seg.nii.gz")], str(tmp_path / "image.nii.gz"), str(tmp_path / "out.nii.gz"))
    out = sitk.GetArrayFromImage(sitk.ReadImage(str(tmp_path / "out.nii.gz")))
    assert out.shape == (10, 4, 4)
    assert out.sum() == 1 and out[5, 2, 3] == 1
