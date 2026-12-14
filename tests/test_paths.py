"""Data root resolution."""

import os

import cv2
import numpy as np

# a real 1x1 0/255 PNG: the pipeline decodes 2D label masks after conversion
_PNG = cv2.imencode(".png", np.full((1, 1), 255, np.uint8))[1].tobytes()

from omnimedseg.core import paths


def test_default_is_relative_datasets():
    assert paths.data_root() == "datasets"
    assert paths.dataset_dir("CT", "KITS23") == os.path.join("datasets", "CT", "KITS23")


def test_env_var_overrides_default(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, "/data/omnimedseg")
    assert paths.data_root() == "/data/omnimedseg"


def test_set_data_root_overrides_env_and_exports_it(monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, "/from/env")
    paths.set_data_root("/from/cli")
    assert paths.data_root() == "/from/cli"
    assert os.environ[paths.ENV_VAR] == "/from/cli"  # visible to helper subprocesses (KiTS downloaders)
    paths.set_data_root(None)
    assert paths.data_root() == "datasets"


def test_pipeline_uses_data_root(tmp_path, monkeypatch):
    """Converted output of a (fake) dataset lands under the configured root, not the CWD."""
    from omnimedseg.core import pipeline

    root = tmp_path / "root"
    raw = root / "Fundus" / "HRF" / "extracted"
    raw.mkdir(parents=True)
    (raw / "x.png").write_bytes(b"x")
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    paths.set_data_root(str(root))
    def fake_convert(modality, dataset):
        out = os.path.join(paths.data_root(), modality, dataset, "converted")
        for sub in ("images", os.path.join("labels", "vessel")):
            os.makedirs(os.path.join(out, sub))
            with open(os.path.join(out, sub, "000000.png"), "wb") as f:
                f.write(_PNG)
        with open(os.path.join(out, "filename_map.json"), "w") as f:
            f.write('{"000000.png": {}}')

    monkeypatch.setattr(pipeline, "convert_dataset", fake_convert)
    pipeline.process_datasets(["HRF"], "Fundus", convert=True)
    assert (root / "Fundus" / "HRF" / "converted").is_dir()
    assert not raw.exists()  # raw data removed under the root after success
    assert not (cwd / "datasets").exists()
