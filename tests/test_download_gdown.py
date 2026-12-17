"""Google Drive single files must land in the dataset folder under their own name, not as "<name>XXXX.part"."""

import os

import gdown

from omnimedseg.downloaders.download_datasets import download_gdown


def test_file_download_uses_its_own_name_inside_the_dataset_folder(tmp_path, monkeypatch):
    calls = []

    def fake_download(url, output=None, **kwargs):
        calls.append(output)
        # gdown: a path ending in a separator is a folder and gets the file's own name
        assert output.endswith(os.sep)
        target = os.path.join(output, "WORD-V0.1.0.zip")
        open(target, "wb").close()
        return target

    monkeypatch.setattr(gdown, "download", fake_download)
    dest = tmp_path / "CT" / "WORD"
    dest.mkdir(parents=True)

    download_gdown("https://drive.google.com/file/d/abc/view", str(dest), "WORD")

    assert calls == [str(dest) + os.sep]
    assert sorted(os.listdir(dest)) == ["WORD-V0.1.0.zip"]


def test_folder_download_is_unchanged(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(gdown, "download_folder", lambda id, output, **kw: calls.append((id, output)))

    download_gdown("https://drive.google.com/drive/folders/16uL9n84SrMt7IiQFzTUQNaJ9TbHJ8DhW", str(tmp_path), "POLYP_GEN")

    assert calls == [("16uL9n84SrMt7IiQFzTUQNaJ9TbHJ8DhW", str(tmp_path))]
