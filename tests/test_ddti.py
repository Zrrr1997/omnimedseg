"""DDTI: marks are matched by image number, regions are merged, truncated svg is recovered."""

import cv2
import numpy as np

from omnimedseg.converters.ultrasound import ddti

SQUARE_A = '{"points": [{"x": 1, "y": 1}, {"x": 4, "y": 1}, {"x": 4, "y": 4}, {"x": 1, "y": 4}], "annotation": {}, "regionType": "freehand"}'
SQUARE_B = '{"points": [{"x": 10, "y": 10}, {"x": 14, "y": 10}, {"x": 14, "y": 14}, {"x": 10, "y": 14}], "annotation": {}, "regionType": "freehand"}'

XML = f"""<?xml version="1.0"?>
<case><number>7</number>
<mark><image>2</image><svg>[{SQUARE_B}]</svg></mark>
<mark><image>1</image><svg>[{SQUARE_A}, {SQUARE_B}]</svg></mark>
<mark><image>3</image><svg></svg></mark>
</case>"""


def test_parse_regions_recovers_truncated_json():
    polygons, recovered = ddti.parse_regions(f'[{SQUARE_A}, {SQUARE_B}]')
    assert not recovered and len(polygons) == 2
    truncated = f'[{SQUARE_A}, {SQUARE_B}]'[:-60]
    polygons, recovered = ddti.parse_regions(truncated)
    assert recovered and len(polygons) == 2 and len(polygons[1]) == 3


def test_marks_are_matched_by_image_number_and_merged(tmp_path):
    (tmp_path / "7.xml").write_text(XML, encoding="utf-8")
    for n in (1, 2, 3):
        cv2.imwrite(str(tmp_path / f"7_{n}.jpg"), np.zeros((20, 20, 3), np.uint8))
    out = tmp_path / "converted"
    (out / "images").mkdir(parents=True)
    (out / "labels" / "thyroid_tumor").mkdir(parents=True)

    # image 1 is stored second in the XML and has both squares
    filename, _, _, recovered = ddti.process_file(str(tmp_path / "7_1.jpg"), str(tmp_path), str(out))
    mask = cv2.imread(str(out / "labels" / "thyroid_tumor" / filename), cv2.IMREAD_GRAYSCALE)
    assert not recovered
    assert mask[2, 2] == 255 and mask[12, 12] == 255

    filename, _, _, _ = ddti.process_file(str(tmp_path / "7_2.jpg"), str(tmp_path), str(out))
    mask = cv2.imread(str(out / "labels" / "thyroid_tumor" / filename), cv2.IMREAD_GRAYSCALE)
    assert mask[2, 2] == 0 and mask[12, 12] == 255

    assert ddti.process_file(str(tmp_path / "7_3.jpg"), str(tmp_path), str(out)) is None
