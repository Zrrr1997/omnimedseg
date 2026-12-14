"""OASBUD: Open Access Series of Breast Ultrasonic Data (Piotrzkowska-Wroblewska et al., Med. Phys. 2017).

OASBUD.mat holds raw radio-frequency (RF) echo signals, not images: 100 lesions (52 malignant,
48 benign), each scanned in two perpendicular planes (rf1/rf2) with a lesion ROI per plane
(roi1/roi2); all 200 ROIs are non-empty. Each plane is turned into a B-mode image:

  1. envelope detection: magnitude of the analytic signal (Hilbert transform) along each RF line
  2. log compression to a fixed dynamic range (DYNAMIC_RANGE_DB below the image maximum) -> uint8
  3. resampling to square pixels. RF lines are sampled at 40 MHz (0.01925 mm per sample at
     1540 m/s, two-way) and the 510 lines span the 38 mm aperture of the L14-5/38 probe
     (0.0745 mm per line), so the raw grid is about 3.9x stretched along depth.

Output: converted/images/NNNNNN.png and converted/labels/breast_tumor/NNNNNN.png (0/255).
"""

import os

import cv2
import numpy as np
from scipy.io import loadmat
from scipy.signal import hilbert

from omnimedseg.core.paths import data_root
from omnimedseg.utils.dataset_utils import ensure_directories, save_mapping

DYNAMIC_RANGE_DB = 50
AXIAL_MM_PER_SAMPLE = 1540e3 / (2 * 40e6)  # speed of sound / (2 * sampling rate)
LATERAL_MM_PER_LINE = 38 / 510


def bmode(rf, dynamic_range_db=DYNAMIC_RANGE_DB):
    """RF lines (samples x lines) -> log-compressed uint8 B-mode image of the same shape."""
    envelope = np.abs(hilbert(rf.astype(np.float64), axis=0))
    db = 20 * np.log10(envelope / envelope.max() + 1e-12)
    db = np.clip(db, -dynamic_range_db, 0)
    return np.round((db + dynamic_range_db) / dynamic_range_db * 255).astype(np.uint8)


def square_pixels(image, interpolation):
    """Resample depth so one pixel covers the same distance along depth and width."""
    samples, lines = image.shape
    height = int(round(samples * AXIAL_MM_PER_SAMPLE / LATERAL_MM_PER_LINE))
    return cv2.resize(image, (lines, height), interpolation=interpolation)


def convert_oasbud():
    converted_path = os.path.join(data_root(), 'Ultrasound', 'OASBUD', 'converted')
    ensure_directories(converted_path, ['breast_tumor'])
    mat_file = os.path.join(data_root(), 'Ultrasound', 'OASBUD', 'extracted', 'OASBUD.mat')
    records = loadmat(mat_file)['data'][0]

    filename_map = {}
    idx = 0
    # Sources are identified by record index: the lesion id is not unique (records 23 and 25 are both '30nh').
    for i, record in enumerate(records):
        for plane in (1, 2):
            rf, roi = record[f'rf{plane}'], record[f'roi{plane}']
            filename = f"{idx:06d}.png"
            image = square_pixels(bmode(rf), cv2.INTER_AREA)
            mask = square_pixels((roi > 0).astype(np.uint8) * 255, cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
            cv2.imwrite(os.path.join(converted_path, 'labels', 'breast_tumor', filename), mask)
            filename_map[filename] = {'image': f"{mat_file}:data[{i}].rf{plane}",
                                      'breast_tumor': f"{mat_file}:data[{i}].roi{plane}"}
            idx += 1

    save_mapping(converted_path, filename_map)
