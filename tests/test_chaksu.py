"""CHAKSU: labels are found by image stem; train and test images get distinct numbers."""

import cv2
import numpy as np

from omnimedseg.converters.fundus import chaksu


def _write(path, value=255):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((4, 4), value, np.uint8))


def test_label_sources_finds_majority_and_experts(tmp_path):
    split = tmp_path / "Test"
    _write(split / "5.0_OD_OC_Mean_Median_Majority_STAPLE/Forus/Disc/Majority/100.tif")
    _write(split / "5.0_OD_OC_Mean_Median_Majority_STAPLE/Forus/Cup/Majority/100.tif")
    _write(split / "3.0_Doctors_Annotations_Binary_OD_OC/Expert 2/Forus/Cup/100.png")
    sources = chaksu.label_sources(str(split), "Forus", "100")
    assert set(sources) == {"optic_disc", "optic_cup", "optic_cup_annotator_2"}
    assert sources["optic_cup_annotator_2"].endswith("Expert 2/Forus/Cup/100.png")


def test_splits_are_numbered_without_overwriting(tmp_path, monkeypatch):
    for split in ("Train", "Test"):
        base = tmp_path / "Fundus/CHAKSU/extracted" / split
        img = base / "1.0_Original_Fundus_Images/Bosch/1.jpg"
        img.parent.mkdir(parents=True)
        cv2.imwrite(str(img), np.zeros((4, 4, 3), np.uint8))
        for part in ("Disc", "Cup"):
            _write(base / f"5.0_OD_OC_Mean_Median_Majority_STAPLE/Bosch/{part}/Majority/1.tif")
        for cam in ("Forus", "Remidio"):
            (base / "1.0_Original_Fundus_Images" / cam).mkdir()
    monkeypatch.setattr(chaksu, "data_root", lambda: str(tmp_path))
    chaksu.convert_chaksu()
    images = sorted(p.name for p in (tmp_path / "Fundus/CHAKSU/converted/images").iterdir())
    assert images == ["000000.png", "000001.png"]
