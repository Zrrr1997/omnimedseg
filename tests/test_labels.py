"""2D label masks are normalised to single-channel 0/255 PNGs after conversion."""

import cv2
import numpy as np
import pytest

from omnimedseg.core.labels import binary_mask, normalize_2d_labels


@pytest.mark.parametrize("mask", [
    np.array([[0, 1], [1, 0]], np.uint8),                                   # 0/1
    np.array([[0, 255], [255, 0]], np.uint8),                               # 0/255
    np.array([[0, 65535], [65535, 0]], np.uint16),                          # 16-bit
    np.dstack([np.array([[0, 255], [255, 0]], np.uint8)] * 3),              # 3-channel
    np.dstack([np.zeros((2, 2), np.uint8), np.array([[0, 255], [255, 0]], np.uint8), np.zeros((2, 2), np.uint8)]),  # coloured (green)
])
def test_binary_mask_encodings(mask):
    out = binary_mask(mask)
    assert out.dtype == np.uint8 and out.ndim == 2
    assert out.tolist() == [[0, 255], [255, 0]]


def test_jpeg_noise_is_removed():
    mask = np.array([[0, 3, 250], [7, 255, 128]], np.uint8)
    assert binary_mask(mask).tolist() == [[0, 0, 255], [0, 255, 255]]


def test_empty_mask_stays_empty():
    assert binary_mask(np.zeros((3, 3, 3), np.uint8)).tolist() == [[0] * 3] * 3


def test_normalize_rewrites_only_non_conforming_files(tmp_path):
    labels = tmp_path / "labels" / "lesion"
    labels.mkdir(parents=True)
    good = np.array([[0, 255]], np.uint8)
    cv2.imwrite(str(labels / "a.png"), good)
    cv2.imwrite(str(labels / "b.png"), np.dstack([good] * 3))
    cv2.imwrite(str(labels / "c.png"), (good > 0).astype(np.uint8))
    assert normalize_2d_labels("X", str(tmp_path)) == 2
    for name in "abc":
        out = cv2.imread(str(labels / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        assert out.ndim == 2 and out.tolist() == [[0, 255]]
    assert normalize_2d_labels("X", str(tmp_path)) == 0
