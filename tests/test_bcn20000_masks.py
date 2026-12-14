"""BCN20000_MASKS: masks (ISIC IDs) and images (BCN names) are linked by a table, not by file name."""

import json

import cv2
import numpy as np
import pytest

from omnimedseg.converters.dermoscopy import bcn20000_masks as bcn


def test_pairs_table_is_one_to_one():
    pairs = bcn.load_pairs()
    assert len(pairs) == 16001
    assert len({m for m, _ in pairs}) == len({i for _, i in pairs}) == 16001


@pytest.fixture
def raw(tmp_path, monkeypatch):
    monkeypatch.setattr(bcn, "data_root", lambda: str(tmp_path))
    monkeypatch.setattr(bcn, "load_pairs", lambda: [("ISIC_1", "BCN_7"), ("ISIC_2", "BCN_5"), ("ISIC_3", "BCN_6")])
    base = tmp_path / "Dermoscopy" / "BCN20000_MASKS" / "extracted"
    for d in ("BCN20000-Masks", "bcn_20k_train", "bcn_20k_test"):
        (base / d).mkdir(parents=True)
    for name, folder, grey in (("BCN_7", "bcn_20k_train", 70), ("BCN_5", "bcn_20k_test", 50), ("BCN_6", "bcn_20k_test", 60)):
        cv2.imwrite(str(base / folder / f"{name}.jpg"), np.full((8, 8, 3), grey, np.uint8))
    for name, value in (("ISIC_1", 255), ("ISIC_2", 0), ("ISIC_3", 255)):
        cv2.imwrite(str(base / "BCN20000-Masks" / f"{name}.png"), np.full((8, 8), value, np.uint8))
    return base


def test_pairs_by_table_and_leaves_out_empty_masks(raw):
    bcn.convert_bcn20000_masks()
    out = raw.parent / "converted"
    greys = [round(float(cv2.imread(str(p)).mean())) for p in sorted((out / "images").iterdir())]
    assert greys == [70, 60]
    assert len(list((out / "labels" / "lesion").iterdir())) == 2
    assert json.loads((out / "filename_map.json").read_text())["000001.png"]["lesion"].endswith("ISIC_3.png")


def test_missing_image_raises(raw):
    (raw / "bcn_20k_test" / "BCN_6.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 of 3"):
        bcn.convert_bcn20000_masks()
