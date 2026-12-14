"""BUSI: images with several lesions have extra _mask_N.png files that must be merged."""

import cv2
import numpy as np

from omnimedseg.converters.ultrasound import busi


def _write(path, array):
    cv2.imwrite(str(path), array)


def test_extra_masks_are_merged(tmp_path):
    image = np.zeros((8, 8, 3), np.uint8)
    _write(tmp_path / "benign (1).png", image)
    first = np.zeros((8, 8, 3), np.uint8); first[0:2, 0:2] = 255
    second = np.zeros((8, 8, 3), np.uint8); second[5:7, 5:7] = 255
    _write(tmp_path / "benign (1)_mask.png", first)
    _write(tmp_path / "benign (1)_mask_1.png", second)
    # a different image whose name shares the prefix must not be picked up
    _write(tmp_path / "benign (1)0_mask.png", np.full((8, 8, 3), 255, np.uint8))

    masks = busi.mask_files(str(tmp_path / "benign (1).png"))
    assert [p.split('/')[-1] for p in masks] == ["benign (1)_mask.png", "benign (1)_mask_1.png"]

    merged = busi.merged_mask(masks)
    assert merged.ndim == 2 and set(np.unique(merged)) == {0, 255}
    assert (merged > 0).sum() == 8
