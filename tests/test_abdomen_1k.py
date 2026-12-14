"""ABDOMEN_1K: masks are found whether Mask.7z extracts to extracted/ or extracted/Mask/."""

from omnimedseg.converters.ct.abdomen_1k import find_mask_dir, mask_path


def test_masks_at_extracted_root(tmp_path):
    # Current Mask.7z on Zenodo: Case_XXXXX.nii.gz at the archive root
    (tmp_path / 'Case_00001.nii.gz').write_bytes(b'')
    mask_dir = find_mask_dir(str(tmp_path))
    assert mask_dir == str(tmp_path)
    assert mask_path('AbdomenCT-1K-ImagePart1/Case_00001_0000.nii.gz', mask_dir) == str(tmp_path / 'Case_00001.nii.gz')


def test_masks_in_mask_folder(tmp_path):
    (tmp_path / 'Mask').mkdir()
    assert find_mask_dir(str(tmp_path)) == str(tmp_path / 'Mask')
