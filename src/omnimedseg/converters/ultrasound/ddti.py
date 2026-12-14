"""DDTI thyroid ultrasound: <case>.xml holds the nodule outlines for the images <case>_<n>.jpg.

Each <mark> in the XML names the image it belongs to (<image>n</image>); marks are not always
stored in image order. A mark's <svg> is a JSON list of regions, each with a list of points;
images with several regions get the union of all of them. Eight marks in the published archive
are cut off at 2500 characters; their complete points are recovered with a warning.
"""

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import xmltodict
from tqdm import tqdm

from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
from omnimedseg.utils.dataset_utils import contour_to_mask, ensure_directories, save_mapping

logger = logging.getLogger(__name__)

_POINT = re.compile(r'\{\s*"x"\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"y"\s*:\s*(-?\d+(?:\.\d+)?)\s*\}')


def parse_regions(svg):
    """Return the outline polygons of one mark as a list of (N, 2) arrays of x, y.

    Returns (polygons, recovered) where recovered is True if the JSON was malformed (truncated)
    and the polygons were rebuilt from the complete points only.
    """
    try:
        regions = json.loads(svg)
        polygons = [np.array([[p['x'], p['y']] for p in r['points']], dtype=float) for r in regions]
        recovered = False
    except (json.JSONDecodeError, KeyError, TypeError):
        chunks = svg.split('"points"')[1:]
        polygons = [np.array(_POINT.findall(c), dtype=float).reshape(-1, 2) for c in chunks]
        recovered = True
    return [p for p in polygons if len(p) >= 3], recovered


def marks_by_image(xml_path):
    """Map image number -> svg string for every mark in a DDTI case XML."""
    with open(xml_path, 'r', encoding='utf-8') as f:
        case = xmltodict.parse(f.read())['case']
    marks = case.get('mark') or []
    if not isinstance(marks, list):
        marks = [marks]
    return {int(m['image']): m.get('svg') for m in marks}


def process_file(file, extracted_base, converted_path):
    """Convert one image. Returns (filename, image path, xml path, recovered) or None if unannotated."""
    stem = os.path.basename(file)[:-len('.jpg')]
    case, number = stem.split('_')
    label_file = os.path.join(extracted_base, f'{case}.xml')
    svg = marks_by_image(label_file).get(int(number))
    if not svg:
        return None

    polygons, recovered = parse_regions(svg)
    if not polygons:
        raise ValueError(f"DDTI: no usable outline for {file}")

    image = cv2.imread(file)
    if image is None:
        raise ValueError(f"DDTI: cannot read {file}")
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    for polygon in polygons:
        mask |= contour_to_mask(polygon, image.shape)

    filename = f"{stem}.png"
    cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
    cv2.imwrite(os.path.join(converted_path, 'labels', 'thyroid_tumor', filename), mask * 255)
    return filename, file, label_file, recovered


def convert_ddti():
    converted_path = os.path.join(data_root(), 'Ultrasound', 'DDTI', 'converted')
    ensure_directories(converted_path, ['thyroid_tumor'])
    extracted_base = os.path.join(data_root(), 'Ultrasound', 'DDTI', 'extracted')

    image_files = sorted(os.path.join(extracted_base, f) for f in os.listdir(extracted_base) if f.endswith('.jpg'))
    filename_map = {}
    unannotated, recovered = 0, []

    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        results = executor.map(lambda f: process_file(f, extracted_base, converted_path), image_files)
        for result in tqdm(results, total=len(image_files), desc="Processing DDTI images"):
            if result is None:
                unannotated += 1
                continue
            filename, file, label_file, was_recovered = result
            if was_recovered:
                recovered.append(filename)
            filename_map[filename] = {'image': file, 'thyroid_tumor': label_file}

    if unannotated:
        logger.info(f"DDTI: skipped {unannotated} images without an outline")
    if recovered:
        logger.warning(f"DDTI: {len(recovered)} outlines were truncated in the source and rebuilt "
                       f"from their complete points: {', '.join(sorted(recovered))}")
    save_mapping(converted_path, filename_map)
