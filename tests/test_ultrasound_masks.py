"""HC18 outline filling, including ellipses cut off by the image border."""

import cv2
import numpy as np

from omnimedseg.converters.ultrasound.hc18 import fill_outline


def _outline(center, axes, shape=(100, 120)):
    img = np.zeros(shape, np.uint8)
    cv2.ellipse(img, center, axes, 0, 0, 360, 255, 1)
    return img


def test_closed_outline_is_filled():
    mask = fill_outline(_outline((60, 50), (30, 20)))
    assert mask[50, 60] == 255 and mask[5, 5] == 0
    expected = np.zeros_like(mask); cv2.ellipse(expected, (60, 50), (30, 20), 0, 0, 360, 255, -1)
    assert abs(int((mask > 0).sum()) - int((expected > 0).sum())) < 0.03 * (expected > 0).sum()


def test_outline_cut_off_by_border_is_filled():
    mask = fill_outline(_outline((60, 80), (40, 30)))   # bottom of the ellipse is outside the image
    assert mask[95, 60] == 255 and mask[80, 60] == 255
    assert mask[5, 5] == 0 and mask[95, 5] == 0
