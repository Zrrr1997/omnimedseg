"""Shared DICOM step: SEG/RTSTRUCT copies of one patient must not overwrite each other."""

from omnimedseg.converters.utils_ct import seg_copy_name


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
