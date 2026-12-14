from omnimedseg.core.paths import data_root
from omnimedseg.core.workers import worker_count
import os
import cv2
import numpy as np
import tifffile
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from omnimedseg.utils.dataset_utils import ensure_directories, save_mapping

# The masks contain low-level noise (values around 10) besides the polyp (255).
MASK_THRESHOLD = 127


def process_file(args):
    image_file, label_file, idx, converted_path = args
    filename = f"{idx:06d}.png"
    # tifffile, not OpenCV: these TIFFs have a wrong photometric tag and OpenCV reads them as greyscale.
    image = cv2.cvtColor(tifffile.imread(image_file), cv2.COLOR_RGB2BGR)
    label = (tifffile.imread(label_file) > MASK_THRESHOLD).astype(np.uint8) * 255
    cv2.imwrite(os.path.join(converted_path, 'images', filename), image)
    cv2.imwrite(os.path.join(converted_path, 'labels', 'polyp', filename), label)
    return filename, image_file, label_file


def convert_cvc_clinicdb():
    converted_path = os.path.join(data_root(), 'Endoscopy', 'CVC_CLINICDB', 'converted')
    ensure_directories(converted_path, ['polyp'])
    base = os.path.join(data_root(), 'Endoscopy', 'CVC_CLINICDB', 'extracted', 'CVC-ClinicDB')
    image_dir, label_dir = os.path.join(base, 'Original'), os.path.join(base, 'Ground Truth')
    # Frames are numbered 1.tif ... 612.tif; the mask has the same name.
    names = sorted((f for f in os.listdir(image_dir) if f.endswith('.tif')), key=lambda f: int(os.path.splitext(f)[0]))
    args_list = [(os.path.join(image_dir, f), os.path.join(label_dir, f), idx, converted_path)
                 for idx, f in enumerate(names)]

    with ThreadPoolExecutor(max_workers=worker_count()) as executor:
        results = list(tqdm(executor.map(process_file, args_list), total=len(args_list), desc="Processing CVC_CLINICDB images"))

    filename_map = {filename: {'image': image_file, 'polyp': label_file} for filename, image_file, label_file in results}
    save_mapping(converted_path, filename_map)
