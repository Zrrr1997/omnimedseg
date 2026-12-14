"""Offline tests for small 2D converter helpers (RAVIR, PANDENTAL, AIDK, TREND)."""

import json
import os

import cv2
import numpy as np
import pytest

from omnimedseg.converters.fundus import ravir, trend
from omnimedseg.converters.oct import aidk
from omnimedseg.converters.xray import pandental


def test_ravir_splits_artery_and_vein():
    mask = np.array([[0, 128], [255, 0]], dtype=np.uint8)
    artery, vein, vessels = ravir.split_vessels(mask)
    assert artery.tolist() == [[0, 255], [0, 0]]
    assert vein.tolist() == [[0, 0], [255, 0]]
    assert vessels.tolist() == [[0, 255], [255, 0]]


def test_ravir_rejects_unknown_values():
    with pytest.raises(ValueError, match="unexpected RAVIR mask values"):
        ravir.split_vessels(np.array([[0, 64]], dtype=np.uint8))


def test_pandental_crops_taller_mask_from_the_top():
    mask = np.zeros((12, 4), dtype=np.uint8)
    mask[0] = 255
    out = pandental.fit_to_image(mask, (10, 4, 3), "109.png")
    assert out.shape == (10, 4) and out[0].all()


def test_pandental_rejects_smaller_mask():
    with pytest.raises(ValueError, match="smaller than its image"):
        pandental.fit_to_image(np.zeros((8, 4), np.uint8), (10, 4), "x.png")


def test_aidk_overlapping_shapes_stay_255(tmp_path):
    src = tmp_path / "Original_AS-OCT_Images"
    ann = tmp_path / "Experts_Annotations"
    src.mkdir()
    ann.mkdir()
    cv2.imwrite(str(src / "a.bmp"), np.zeros((20, 20, 3), np.uint8))
    square = [[2, 2], [12, 2], [12, 12], [2, 12]]
    shapes = [{"label": "Cornea", "points": square}, {"label": "cornea", "points": square}]
    (ann / "a.json").write_text(json.dumps({"shapes": shapes, "imageHeight": 20, "imageWidth": 20}))
    out = tmp_path / "converted"
    for d in ("images", "labels/cornea", "labels/iris", "labels/lesion"):
        os.makedirs(out / d)
    aidk.convert_single_image_aidk(0, str(src / "a.bmp"), str(out), None)
    cornea = cv2.imread(str(out / "labels/cornea/000000.png"), 0)
    assert set(np.unique(cornea)) == {0, 255}
    assert not cv2.imread(str(out / "labels/lesion/000000.png"), 0).any()


def test_trend_missing_mask_folder_names_it(tmp_path, monkeypatch):
    base = tmp_path / "Fundus" / "TREND" / "extracted"
    (base / "1_HEALTHY YOUNG_RAW_GOOD_QUALITY").mkdir(parents=True)
    monkeypatch.setattr(trend, "data_root", lambda: str(tmp_path))
    with pytest.raises(FileNotFoundError, match="2_HEALTHY YOUNG SEGMENTED"):
        trend.convert_trend()
