"""Pipeline safety: failures are reported, raw data is never lost, partial output never looks finished."""

import json
import os

import pytest

from omnimedseg.core import pipeline
from omnimedseg.core.errors import ConversionError, DownloadError, ManualDownloadRequired, PipelineError


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Run the pipeline inside an empty temporary directory (it resolves 'datasets/' from the CWD)."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _make_raw(workdir, modality="Fundus", name="HRF"):
    extracted = workdir / "datasets" / modality / name / "extracted"
    extracted.mkdir(parents=True)
    (extracted / "image.png").write_bytes(b"not-empty")
    return extracted


# a real 1x1 0/255 PNG: the pipeline decodes 2D label masks after conversion
_PNG = __import__("cv2").imencode(".png", __import__("numpy").full((1, 1), 255, "uint8"))[1].tobytes()


def _write_output(converted, n_images=1, n_labels=1, n_map=None):
    """A minimal converted dataset: images/, labels/<class>/ and filename_map.json."""
    (converted / "images").mkdir(parents=True, exist_ok=True)
    (converted / "labels" / "vessel").mkdir(parents=True, exist_ok=True)
    for i in range(n_images):
        (converted / "images" / f"{i:06d}.png").write_bytes(b"img")
    for i in range(n_labels):
        (converted / "labels" / "vessel" / f"{i:06d}.png").write_bytes(_PNG)
    n_map = n_images if n_map is None else n_map
    (converted / "filename_map.json").write_text(json.dumps({f"{i:06d}.png": {} for i in range(n_map)}))


def test_failing_converter_keeps_raw_data_and_moves_partial_output(workdir, monkeypatch):
    extracted = _make_raw(workdir)
    converted = workdir / "datasets" / "Fundus" / "HRF" / "converted"

    def broken_converter(modality, dataset):
        (converted / "images").mkdir(parents=True)
        (converted / "images" / "000000.png").write_bytes(b"half")
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "convert_dataset", broken_converter)
    with pytest.raises(PipelineError) as exc:
        pipeline.process_datasets(["HRF"], "Fundus", convert=True)

    assert isinstance(exc.value.failures["HRF"], RuntimeError)
    assert extracted.is_dir(), "raw data must survive a failed conversion"
    assert not converted.exists(), "partial output must not look like a finished conversion"
    assert (converted.parent / "converted.failed" / "images" / "000000.png").exists()


def test_missing_converter_keeps_raw_data(workdir):
    extracted = _make_raw(workdir, name="NOT_A_DATASET")
    with pytest.raises(PipelineError) as exc:
        pipeline.process_datasets(["NOT_A_DATASET"], "Fundus", convert=True)
    assert isinstance(exc.value.failures["NOT_A_DATASET"], LookupError)
    assert extracted.is_dir()


def test_successful_conversion_removes_raw_and_stale_failed_output(workdir, monkeypatch):
    extracted = _make_raw(workdir)
    ds = workdir / "datasets" / "Fundus" / "HRF"
    (ds / "converted.failed").mkdir()
    monkeypatch.setattr(pipeline, "convert_dataset", lambda m, d: _write_output(ds / "converted"))

    pipeline.process_datasets(["HRF"], "Fundus", convert=True)
    assert (ds / "converted").is_dir()
    assert not (ds / "converted.failed").exists()
    assert not extracted.exists()


def test_one_failure_does_not_stop_other_datasets(workdir, monkeypatch):
    done = []

    def converter(modality, dataset):
        if dataset == "HRF":
            raise RuntimeError("boom")
        done.append(dataset)
        _write_output(workdir / "datasets" / modality / dataset / "converted")

    _make_raw(workdir, name="HRF")
    _make_raw(workdir, name="STARE")
    monkeypatch.setattr(pipeline, "convert_dataset", converter)
    with pytest.raises(PipelineError) as exc:
        pipeline.process_datasets(["HRF", "STARE"], "Fundus", convert=True, keep_raw_data=True)
    assert list(exc.value.failures) == ["HRF"]
    assert done == ["STARE"]


def test_download_that_produces_nothing_is_an_error(workdir, monkeypatch):
    monkeypatch.setattr(pipeline, "download_dataset", lambda *a, **k: None)
    with pytest.raises(PipelineError) as exc:
        pipeline.process_datasets(["HRF"], "Fundus", download=True)
    assert isinstance(exc.value.failures["HRF"], DownloadError)


def test_empty_download_files_do_not_count(workdir, monkeypatch):
    def fake_download(name, url, modality, **kwargs):
        d = workdir / "datasets" / modality / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "empty.zip").write_bytes(b"")

    monkeypatch.setattr(pipeline, "download_dataset", fake_download)
    with pytest.raises(PipelineError) as exc:
        pipeline.process_datasets(["HRF"], "Fundus", download=True)
    assert isinstance(exc.value.failures["HRF"], DownloadError)


def test_gdown_part_archive_counts_as_downloaded(workdir, monkeypatch):
    def fake_download(name, url, modality, **kwargs):
        d = workdir / "datasets" / modality / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "MSD_SPLEENabc123.part").write_bytes(b"complete tar archive")

    monkeypatch.setattr(pipeline, "download_dataset", fake_download)
    pipeline.process_datasets(["MSD_SPLEEN"], "CT", download=True)


def test_manual_dataset_without_files_explains_what_to_do(workdir, monkeypatch):
    called = []
    monkeypatch.setattr(pipeline, "download_dataset", lambda *a, **k: called.append(a))
    with pytest.raises(PipelineError) as exc:
        pipeline.process_datasets(["BUSI"], "Ultrasound", download=True)
    err = exc.value.failures["BUSI"]
    assert isinstance(err, ManualDownloadRequired)
    assert "datasets/Ultrasound/BUSI/Dataset_BUSI.zip" in str(err)
    assert not called, "manual datasets must not hit the dead URL"


def test_manual_dataset_with_files_is_extracted(workdir, monkeypatch):
    ds = workdir / "datasets" / "Ultrasound" / "BUSI"
    ds.mkdir(parents=True)
    (ds / "Dataset_BUSI.zip").write_bytes(b"zip")
    extracted = []
    monkeypatch.setattr(pipeline, "extract_all_zips", lambda folder, name, **k: extracted.append(name))
    pipeline.process_datasets(["BUSI"], "Ultrasound", download=True)
    assert extracted == ["BUSI"]


def test_download_file_removes_truncated_file(tmp_path, monkeypatch):
    from omnimedseg.downloaders import download_datasets as dd

    class BrokenResponse:
        headers = {"content-type": "application/zip", "content-length": "100"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield b"partial"
            raise ConnectionError("connection reset")

    monkeypatch.setattr(dd.requests, "get", lambda *a, **k: BrokenResponse())
    dest = tmp_path / "file.zip"
    assert dd.download_file("http://example.invalid/file.zip", str(dest), "X") is False
    assert not dest.exists()


@pytest.mark.parametrize("n_images, n_labels", [(0, 0), (3, 0)])
def test_empty_conversion_is_an_error(workdir, monkeypatch, n_images, n_labels):
    """A converter that finds nothing (wrong raw layout) must not be reported as a success."""
    extracted = _make_raw(workdir)
    ds = workdir / "datasets" / "Fundus" / "HRF"
    monkeypatch.setattr(pipeline, "convert_dataset", lambda m, d: _write_output(ds / "converted", n_images, n_labels))
    with pytest.raises(PipelineError) as exc:
        pipeline.process_datasets(["HRF"], "Fundus", convert=True)
    assert isinstance(exc.value.failures["HRF"], ConversionError)
    assert extracted.is_dir(), "raw data must be kept for inspection"
    assert not (ds / "converted").exists()
    assert (ds / "converted.failed").is_dir()


def test_filename_map_mismatch_only_warns(workdir, monkeypatch, caplog):
    _make_raw(workdir)
    ds = workdir / "datasets" / "Fundus" / "HRF"
    monkeypatch.setattr(pipeline, "convert_dataset", lambda m, d: _write_output(ds / "converted", 3, 3, n_map=4))
    pipeline.process_datasets(["HRF"], "Fundus", convert=True)
    assert (ds / "converted").is_dir()
    assert "4 entries for 3 images" in caplog.text


def test_existing_conversion_skips_download(workdir, monkeypatch):
    ds = workdir / "datasets" / "Fundus" / "HRF"
    _write_output(ds / "converted")
    called = []
    monkeypatch.setattr(pipeline, "download_dataset", lambda *a, **k: called.append(a))
    pipeline.process_datasets(["HRF"], "Fundus", download=True)
    assert called == []


def test_checksums_pass_and_mismatch_deletes_file(tmp_path):
    import hashlib
    from omnimedseg.core import pipeline
    from omnimedseg.core.errors import DownloadError

    (tmp_path / "a.zip").write_bytes(b"data")
    good = hashlib.sha256(b"data").hexdigest()
    pipeline._verify_checksums("X", str(tmp_path), {"a.zip": good.upper()})

    with pytest.raises(DownloadError, match="missing.zip"):
        pipeline._verify_checksums("X", str(tmp_path), {"missing.zip": good})

    with pytest.raises(DownloadError, match="checksum mismatch"):
        pipeline._verify_checksums("X", str(tmp_path), {"a.zip": "0" * 64})
    assert not (tmp_path / "a.zip").exists()


def _convert_and_get_killed(ds):
    """Runs in a child process: write one image, then die without any cleanup."""
    import signal

    def converter(modality, dataset):
        (ds / "converted" / "images").mkdir(parents=True)
        (ds / "converted" / "images" / "half.png").write_bytes(_PNG)
        os.kill(os.getpid(), signal.SIGKILL)

    pipeline.convert_dataset = converter
    pipeline.process_datasets(["HRF"], "Fundus", convert=True)


@pytest.mark.parametrize("stages", [{"convert": True}, {"download": True, "convert": True}])
def test_killed_conversion_is_converted_again(workdir, monkeypatch, stages):
    import multiprocessing
    extracted = _make_raw(workdir)
    ds = workdir / "datasets" / "Fundus" / "HRF"
    child = multiprocessing.get_context("fork").Process(target=_convert_and_get_killed, args=(ds,))
    child.start()
    child.join()
    assert child.exitcode == -9
    assert (ds / "converted").is_dir() and (ds / pipeline.INCOMPLETE_MARKER).exists()

    monkeypatch.setattr(pipeline, "download_dataset", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "convert_dataset", lambda m, d: _write_output(ds / "converted"))
    pipeline.process_datasets(["HRF"], "Fundus", keep_raw_data=True, **stages)
    assert [p.name for p in (ds / "converted" / "images").iterdir()] == ["000000.png"]
    assert not (ds / pipeline.INCOMPLETE_MARKER).exists()
    assert extracted.exists()


def test_running_conversion_is_not_touched(workdir, caplog):
    """A marker owned by a live process on this machine (here: the parent) blocks a second run."""
    import socket
    _make_raw(workdir)
    ds = workdir / "datasets" / "Fundus" / "HRF"
    _write_output(ds / "converted")
    marker = ds / pipeline.INCOMPLETE_MARKER
    marker.write_text(json.dumps({"host": socket.gethostname(), "pid": os.getppid()}))
    with pytest.raises(PipelineError):
        pipeline.process_datasets(["HRF"], "Fundus", convert=True)
    assert "HRF is being converted by another process" in caplog.text
    assert marker.exists() and (ds / "converted" / "images" / "000000.png").exists()


def test_marker_is_removed_after_a_failed_conversion_and_is_not_raw_data(workdir, monkeypatch):
    _make_raw(workdir)
    ds = workdir / "datasets" / "Fundus" / "HRF"

    def broken(modality, dataset):
        raise ValueError("boom")

    monkeypatch.setattr(pipeline, "convert_dataset", broken)
    with pytest.raises(PipelineError):
        pipeline.process_datasets(["HRF"], "Fundus", convert=True)
    assert not (ds / pipeline.INCOMPLETE_MARKER).exists()

    from omnimedseg.utils.postprocess_download import is_compressed_file
    only_marker = workdir / "other"
    only_marker.mkdir()
    pipeline._write_marker(str(only_marker))
    assert not pipeline._has_raw_files(str(only_marker))
    assert not is_compressed_file(str(only_marker / pipeline.INCOMPLETE_MARKER))
