from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import cv2
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
from omnimedseg.utils.dataset_utils import *

def fill_outline(outline):
    """Fill a head-circumference ellipse outline (0/255) into a 0/255 mask.

    Some outlines run off the image edge and are open, so a contour fill leaves only the line.
    Instead take the 4-connected background region that contains the centre of the ellipse
    fitted to the outline; the image border closes it where the ellipse is cut off.
    """
    ys, xs = np.nonzero(outline)
    (cx, cy), _, _ = cv2.fitEllipse(np.stack([xs, ys], axis=1).astype(np.float32))
    _, regions = cv2.connectedComponents((outline == 0).astype(np.uint8), connectivity=4)
    inside = regions[int(round(cy)), int(round(cx))]
    if inside == 0:
        raise ValueError("HC18: ellipse centre lies on the outline")
    return (((regions == inside) | (outline > 0)) * 255).astype(np.uint8)


def process_image(file, converted_path):
    filename = os.path.basename(file)
    filename = f"{os.path.splitext(filename)[0]}.png"

    image = cv2.imread(file)
    label = cv2.imread(file.replace('.png', '_Annotation.png'))
    label = fill_outline(cv2.cvtColor(label, cv2.COLOR_BGR2GRAY))
    cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
    cv2.imwrite(os.path.join(converted_path, 'labels', 'fetal_head', filename), label)

    return filename, {
        'image': file,
        'fetal_head': file.replace('.png', '_Annotation.png')
    }

def convert_hc18():
    converted_path = os.path.join(data_root(), 'Ultrasound', 'HC18', 'converted')
    ensure_directories(converted_path, ['fetal_head'])
    filename_map = {}
    extracted_base = os.path.join(data_root(), 'Ultrasound', 'HC18', 'extracted', 'training_set')

    image_files = [os.path.join(extracted_base, f) for f in os.listdir(extracted_base) if 'Annotation' not in f]

    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        futures = [executor.submit(process_image, file, converted_path) for file in image_files]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing HC18 images"):
            result = future.result()
            if result:
                filename, mapping = result
                filename_map[filename] = mapping

    save_mapping(converted_path, filename_map)