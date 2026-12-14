"""OASBUD: raw RF signals are reconstructed into B-mode images with aligned lesion masks."""

import json

import cv2
import numpy as np
from scipy.io import savemat

from omnimedseg.converters.ultrasound.oasbud import bmode, convert_oasbud


def test_bmode_brightest_echo_is_white_and_range_is_clipped():
    rf = np.zeros((64, 4), np.int16)
    rf[32, :] = 1000  # one strong reflector per line
    image = bmode(rf)
    assert image.dtype == np.uint8 and image.shape == rf.shape
    assert image.max() == 255 and image.min() == 0


def test_convert_writes_two_planes_per_lesion(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    records = np.zeros((1, 2), dtype=[('id', 'O'), ('rf1', 'O'), ('rf2', 'O'), ('roi1', 'O'), ('roi2', 'O'),
                                      ('birads', 'O'), ('class', 'O')])
    for i, lesion in enumerate(('1mm', '1mm')):  # ids are not unique in the real file either
        roi = np.zeros((200, 20), np.uint8)
        roi[80:120, 5:15] = 1
        records[0, i] = (lesion, rng.normal(size=(200, 20)) * 100, rng.normal(size=(200, 20)) * 100, roi, roi, '3', 0)
    extracted = tmp_path / 'Ultrasound' / 'OASBUD' / 'extracted'
    extracted.mkdir(parents=True)
    savemat(str(extracted / 'OASBUD.mat'), {'data': records})
    monkeypatch.setenv('OMNIMEDSEG_DATA_ROOT', str(tmp_path))

    convert_oasbud()

    converted = tmp_path / 'Ultrasound' / 'OASBUD' / 'converted'
    names = sorted(p.name for p in (converted / 'images').iterdir())
    assert names == ['000000.png', '000001.png', '000002.png', '000003.png']
    image = cv2.imread(str(converted / 'images' / '000000.png'), cv2.IMREAD_UNCHANGED)
    mask = cv2.imread(str(converted / 'labels' / 'breast_tumor' / '000000.png'), cv2.IMREAD_UNCHANGED)
    assert image.shape == mask.shape and image.shape[1] == 20 and image.shape[0] < 200  # depth resampled
    assert set(np.unique(mask)) == {0, 255}
    mapping = json.loads((converted / 'filename_map.json').read_text())
    assert len({m['image'] for m in mapping.values()}) == 4  # unique sources despite duplicate ids
