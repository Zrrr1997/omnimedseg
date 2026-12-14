"""utils_ct reports the cases it drops instead of hiding them."""

import logging

from omnimedseg.converters import utils_ct


def test_report_dropped_logs_count_and_examples(caplog):
    with caplog.at_level(logging.WARNING):
        dropped = utils_ct.report_dropped("X", "RTSTRUCT conversion", [None, "p1: no RTSTRUCT", None, "p2: boom"], 4)
    assert dropped == ["p1: no RTSTRUCT", "p2: boom"]
    assert "dropped 2 of 4 cases" in caplog.text and "p1: no RTSTRUCT" in caplog.text


def test_report_dropped_is_silent_when_nothing_dropped(caplog):
    with caplog.at_level(logging.WARNING):
        assert utils_ct.report_dropped("X", "step", [None, None], 2) == []
    assert caplog.text == ""


def test_process_rtstruct_explains_missing_files(tmp_path):
    case = tmp_path / "P1"
    case.mkdir()
    assert utils_ct.process_rtstruct(str(case), "Struct") == "P1: no converted image"
    (case / "img.nii.gz").write_bytes(b"")
    assert utils_ct.process_rtstruct(str(case), "Struct") == "P1: no RTSTRUCT"
