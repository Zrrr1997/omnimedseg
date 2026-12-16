"""Shared DICOM step: SEG/RTSTRUCT copies of one patient must not overwrite each other."""

import pydicom
from pydicom.dataset import FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian

from omnimedseg.converters.utils_ct import find_rtstruct, seg_copy_name

RTSTRUCT = "1.2.840.10008.5.1.4.1.1.481.3"
SEG = "1.2.840.10008.5.1.4.1.1.66.4"


def _dicom(path, sop_class):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = sop_class
    meta.MediaStorageSOPInstanceUID = "1.2.3"
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = pydicom.Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = sop_class
    ds.SOPInstanceUID = "1.2.3"
    ds.is_little_endian, ds.is_implicit_VR = True, False
    ds.save_as(str(path), write_like_original=False)


def test_seg_copies_are_named_after_their_series(tmp_path):
    # TCIA series zips: LICENSE + 00000001.dcm in every series
    names = set()
    for uid in ("1.2.276.0.7230010.3.1.3.1.1", "1.2.276.0.7230010.3.1.3.1.2"):
        series = tmp_path / uid / uid
        series.mkdir(parents=True)
        (series / "LICENSE").write_text("CC BY 4.0")
        (series / "00000001.dcm").write_bytes(b"seg")
        source, name = seg_copy_name(str(series))
        assert source == str(series / "00000001.dcm")  # the DICOM file, not LICENSE
        names.add(name)
    assert names == {"1.2.276.0.7230010.3.1.3.1.1.dcm", "1.2.276.0.7230010.3.1.3.1.2.dcm"}


def test_series_without_dicom_files(tmp_path):
    (tmp_path / "LICENSE").write_text("x")
    assert seg_copy_name(str(tmp_path)) is None


def test_rtstruct_is_found_next_to_a_seg(tmp_path):
    # NSCLC_RADIOMICS: a SEG and an RTSTRUCT in one patient folder, the SEG sorting first
    _dicom(tmp_path / "1.1.dcm", SEG)
    _dicom(tmp_path / "1.2.dcm", RTSTRUCT)
    (tmp_path / "image.nii.gz").write_bytes(b"")
    assert find_rtstruct(str(tmp_path)) == str(tmp_path / "1.2.dcm")


def test_without_rtstruct_the_first_dicom_is_returned(tmp_path):
    _dicom(tmp_path / "2.dcm", SEG)
    _dicom(tmp_path / "1.dcm", SEG)
    assert find_rtstruct(str(tmp_path)) == str(tmp_path / "1.dcm")


def test_folder_without_dicom(tmp_path):
    assert find_rtstruct(str(tmp_path)) is None
