"""Pipeline logic for dataset processing.

This module orchestrates the entire dataset processing workflow:
download, extraction, conversion, and validation.
"""

from omnimedseg.core.paths import data_root
import hashlib
import os
import shutil
import socket
import logging
from typing import Dict, List

from omnimedseg.core.cards import get_card
import json

from omnimedseg.core.errors import ConversionError, DownloadError, ManualDownloadRequired, PipelineError
from omnimedseg.core.labels import normalize_2d_labels
from omnimedseg.converters.registry import convert_dataset
from omnimedseg.downloaders.download_datasets import download_dataset, extract_all_zips
from omnimedseg.utils.dataset_utils import check_filename_map, remove_raw_data, filter_empty_labels

logger = logging.getLogger(__name__)

# Sub-folders of a dataset directory that are pipeline output, not downloaded raw data.
_OUTPUT_DIRS = {"converted", "converted.failed"}

# File that exists next to ``converted`` while a conversion runs. If the process is killed it stays
# behind and marks the output as unfinished. (Not "converted.partial": extraction takes any file with
# ".part" in its name for an archive.)
INCOMPLETE_MARKER = "converted.incomplete"


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _write_marker(dataset_dir: str) -> str:
    path = os.path.join(dataset_dir, INCOMPLETE_MARKER)
    with open(path, 'w') as f:
        json.dump({"host": socket.gethostname(), "pid": os.getpid()}, f)
    return path


def _discard_interrupted(dataset: str, dataset_dir: str) -> None:
    """Move the output of a killed conversion to ``converted.failed`` so that it is converted again.

    Raises ConversionError if the conversion is still running in another process on this machine.
    Processes on other machines cannot be checked; their marker counts as interrupted.
    """
    marker = os.path.join(dataset_dir, INCOMPLETE_MARKER)
    if not os.path.exists(marker):
        return
    try:
        with open(marker) as f:
            owner = json.load(f)
        host, pid = owner["host"], int(owner["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        host, pid = None, None  # killed while writing the marker
    if host == socket.gethostname() and pid != os.getpid() and _process_alive(pid):
        raise ConversionError(
            f"{dataset} is being converted by another process (PID {pid}). Wait for it to finish; "
            f"if that process is not omnimedseg, delete {marker}"
        )
    converted_path = os.path.join(dataset_dir, 'converted')
    if os.path.exists(converted_path):
        failed_path = os.path.join(dataset_dir, 'converted.failed')
        shutil.rmtree(failed_path, ignore_errors=True)
        os.rename(converted_path, failed_path)
        logger.warning(f"the last conversion of {dataset} was interrupted; "
                       f"its output was moved to {failed_path} and it will be converted again")
    os.remove(marker)


def _has_raw_files(dataset_dir: str) -> bool:
    """True if ``dataset_dir`` holds at least one non-empty downloaded file (outside pipeline output).

    Note: ``*.part`` files count — gdown leaves complete archives under a ``.part`` name when its
    output path is a directory (e.g. MSD_SPLEEN), and extraction detects them by content.
    """
    if not os.path.isdir(dataset_dir):
        return False
    for root, dirs, files in os.walk(dataset_dir):
        if root == dataset_dir:
            dirs[:] = [d for d in dirs if d not in _OUTPUT_DIRS]
            files = [f for f in files if f != INCOMPLETE_MARKER]
        for f in files:
            if os.path.getsize(os.path.join(root, f)) > 0:
                return True
    return False


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _verify_checksums(dataset: str, dataset_dir: str, expected: Dict[str, str]) -> None:
    """Check downloaded files against the card's sha256 values; delete and fail on a mismatch."""
    for filename, sha in expected.items():
        path = os.path.join(dataset_dir, filename)
        if not os.path.isfile(path):
            raise DownloadError(f"{dataset}: expected file {filename} was not downloaded to {dataset_dir}")
        actual = _sha256(path)
        if actual != sha.lower():
            os.remove(path)
            raise DownloadError(
                f"{dataset}: checksum mismatch for {filename} (expected {sha}, got {actual}); "
                f"the file was deleted"
            )
        logger.info(f"{dataset}: checksum of {filename} OK")


def _download(dataset: str, modality: str, filter_pattern, new_folder: bool) -> None:
    dataset_dir = os.path.join(data_root(), modality, dataset)
    card = get_card(dataset)
    _discard_interrupted(dataset, dataset_dir)

    if card.download.method == "manual":
        if _has_raw_files(dataset_dir):
            logger.info(f"{dataset} is a manual download; using the files in {dataset_dir}")
            _verify_checksums(dataset, dataset_dir, card.download.sha256)
            extract_all_zips(dataset_dir, dataset, filter_pattern=filter_pattern, new_folder=new_folder)
            return
        raise ManualDownloadRequired(
            f"{dataset} cannot be downloaded automatically. {card.download.instructions} "
            f"(with the current data root, the folder is: {os.path.abspath(dataset_dir)})"
        )

    if os.path.isdir(os.path.join(dataset_dir, 'converted')):
        logger.info(f"{dataset} is already converted; skipping download")
        return

    logger.info(f"Downloading {dataset}")
    download_dataset(
        dataset,
        card.download.url_arg,
        modality,
        filter_pattern=filter_pattern,
        new_folder=new_folder
    )
    if not _has_raw_files(dataset_dir):
        if os.path.isdir(os.path.join(dataset_dir, 'converted')):
            logger.warning(f"no raw files for {dataset}, but a converted version exists; continuing")
            return
        raise DownloadError(
            f"Download of {dataset} produced no files in {dataset_dir}. "
            f"Check the log above; the source URL may have changed: {', '.join(card.download.urls)}"
        )
    _verify_checksums(dataset, dataset_dir, card.download.sha256)


def _check_converted(dataset: str, converted_path: str) -> None:
    """Raise ConversionError if the output has no images or no labels; warn about a mismatched filename map."""
    images_dir = os.path.join(converted_path, 'images')
    labels_dir = os.path.join(converted_path, 'labels')
    n_images = len(os.listdir(images_dir)) if os.path.isdir(images_dir) else 0
    if n_images == 0:
        raise ConversionError(f"conversion of {dataset} produced no images in {images_dir}; "
                              "the raw data layout may not match what the converter expects")
    label_counts = {d: len(os.listdir(os.path.join(labels_dir, d)))
                    for d in (os.listdir(labels_dir) if os.path.isdir(labels_dir) else [])
                    if os.path.isdir(os.path.join(labels_dir, d))}
    if not any(label_counts.values()):
        raise ConversionError(f"conversion of {dataset} produced {n_images} images but no label files in {labels_dir}")

    map_path = os.path.join(converted_path, 'filename_map.json')
    try:
        with open(map_path) as f:
            n_map = len(json.load(f))
    except (OSError, ValueError):
        logger.warning(f"{dataset}: missing or unreadable {map_path}")
        return
    if n_map != n_images:
        logger.warning(f"{dataset}: filename_map.json has {n_map} entries for {n_images} images")


def _convert(dataset: str, modality: str, filter_pattern, new_folder: bool,
             force_convert: bool, keep_raw_data: bool) -> None:
    dataset_dir = os.path.join(data_root(), modality, dataset)
    converted_path = os.path.join(dataset_dir, 'converted')
    failed_path = os.path.join(dataset_dir, 'converted.failed')

    _discard_interrupted(dataset, dataset_dir)
    if os.path.exists(converted_path) and not force_convert:
        logger.info(f"{dataset} is already converted (use --force to convert again)")
        return

    # Ensure raw data exists before conversion
    extracted_path = os.path.join(dataset_dir, 'extracted')
    compressed_path = os.path.join(dataset_dir, 'compressed')
    if not os.path.exists(extracted_path) and not os.path.exists(compressed_path):
        logger.info(f"Extracting {dataset}")
        extract_all_zips(dataset_dir, dataset, filter_pattern=filter_pattern, new_folder=new_folder)

    os.makedirs(dataset_dir, exist_ok=True)
    marker = _write_marker(dataset_dir)
    try:
        convert_dataset(modality, dataset)
        normalize_2d_labels(dataset, converted_path)
        _check_converted(dataset, converted_path)
    except BaseException:
        # Never leave half-written output where it looks like a finished conversion.
        if os.path.exists(converted_path):
            shutil.rmtree(failed_path, ignore_errors=True)
            os.rename(converted_path, failed_path)
            logger.error(f"conversion of {dataset} failed; partial output moved to {failed_path}")
        os.remove(marker)
        raise

    os.remove(marker)
    shutil.rmtree(failed_path, ignore_errors=True)
    if not keep_raw_data:
        remove_raw_data(dataset, modality)


def process_datasets(
    dataset_names: List[str],
    modality: str,
    download: bool = False,
    convert: bool = False,
    extract: bool = False,
    delete_raw_data: bool = False,
    force_convert: bool = False,
    keep_raw_data: bool = False,
    filter_empty: bool = False,
    check_integrity: bool = False
) -> None:
    """
    Process one or more datasets.

    Each dataset is processed independently: a failure is logged and the remaining
    datasets still run. Raw data is only removed after a successful conversion.

    Args:
        dataset_names: List of dataset names to process
        modality: Modality name (e.g., 'Fundus', 'CT')
        download: Whether to download the dataset
        convert: Whether to convert the dataset
        extract: Whether to extract the dataset
        delete_raw_data: Whether to delete raw data after processing
        force_convert: Whether to force conversion even if already converted
        keep_raw_data: Whether to keep raw data after conversion
        filter_empty: Whether to filter out samples with empty labels
        check_integrity: Whether to check dataset integrity

    Raises:
        PipelineError: If one or more datasets failed (after all datasets were attempted)
        KeyboardInterrupt: If user interrupts the process
    """
    failures: Dict[str, BaseException] = {}

    for dataset in dataset_names:
        dataset_dir = os.path.join(data_root(), modality, dataset)
        logger.info(f"\n{dataset} (modality: {modality})")
        try:
            card = get_card(dataset)
            filter_pattern = list(card.extract.filter_patterns) or None
            new_folder = card.extract.new_folder

            # 1. Download
            if download:
                _download(dataset, modality, filter_pattern, new_folder)

            # 2. Extract
            if extract:
                logger.info(f"Extracting {dataset}")
                extract_all_zips(dataset_dir, dataset, filter_pattern=filter_pattern, new_folder=new_folder)

            # 3. Convert
            if convert:
                _convert(dataset, modality, filter_pattern, new_folder, force_convert, keep_raw_data)

            # 4. Delete raw data
            if delete_raw_data:
                logger.info(f"Deleting raw data of {dataset}")
                remove_raw_data(dataset, modality)

            # 5. Filter empty labels
            if filter_empty:
                logger.info(f"Removing samples with empty labels from {dataset}")
                filter_empty_labels(dataset, modality)

            # 6. Check integrity
            if check_integrity:
                extracted_path = os.path.join(dataset_dir, 'extracted')
                if not os.path.exists(extracted_path):
                    logger.warning(
                        f"{dataset} is not extracted; run `omnimedseg extract {dataset}` first"
                    )
                else:
                    logger.info(f"Verifying {dataset}")
                    check_filename_map(dataset, modality)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            logger.error(f"{dataset} failed: {e}")
            failures[dataset] = e
            continue

        logger.info(f"Done: {dataset}")

    if failures:
        raise PipelineError(failures)
