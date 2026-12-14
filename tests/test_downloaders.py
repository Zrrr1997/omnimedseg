"""Offline tests for URL handling in the download handlers (no network access)."""

from urllib.parse import urlparse

import pytest

from omnimedseg.downloaders import download_datasets as dd


@pytest.mark.parametrize("url, expected", [
    ("https://zenodo.org/records/3723295/files/subset0.zip?download=1", "subset0.zip"),
    ("https://zenodo.org/records/1/files/VESSEL12_01-05.tar.bz2?download=1", "VESSEL12_01-05.tar.bz2"),
    ("https://zenodo.org/records/1/files/My%20File.zip?download=1", "My File.zip"),
    ("https://example.org/data/", "data"),
])
def test_url_filename(url, expected):
    assert dd.url_filename(url) == expected


def test_unique_filenames_keeps_extension():
    assert dd.unique_filenames(["a.zip", "b.zip", "a.zip", "a.zip"]) == ["a.zip", "b.zip", "a_1.zip", "a_2.zip"]


def _article(url):
    m = dd.FigshareHandler._ARTICLE_RE.search(urlparse(url).path)
    return m.groups() if m else None


@pytest.mark.parametrize("url, expected", [
    ("https://figshare.com/ndownloader/articles/28001450/versions/20", ("28001450", "20")),
    ("https://figshare.com/ndownloader/articles/19644636/1", ("19644636", "1")),
    ("https://figshare.com/ndownloader/articles/15180192", ("15180192", None)),
    ("https://figshare.com/articles/dataset/PAPILA/14798004", ("14798004", None)),
    ("https://rdr.ucl.ac.uk/articles/dataset/Fetoscopy_Placenta_Dataset/30536171", ("30536171", None)),
    ("https://doi.org/10.6084/m9.figshare/27061084", ("27061084", None)),
    ("https://figshare.com/articles/figure/FIVES_A_Fundus_Image_Dataset/19688169/1", ("19688169", "1")),
])
def test_figshare_article_and_version(url, expected):
    assert _article(url) == expected


def test_figshare_file_url():
    path = urlparse("https://figshare.com/ndownloader/files/5011837?private_link=abc").path
    assert dd.FigshareHandler._FILE_RE.search(path).group(1) == "5011837"


def test_github_archive_url_saved_as_repo_branch(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(dd, "download_file", lambda url, dest, name, **kw: calls.append((url, dest)) or True)
    url = "https://github.com/uwm-bigdata/wound-segmentation/archive/refs/heads/master.zip"
    dd.GithubHandler("FUSC_2021", [url], str(tmp_path)).process()
    assert calls == [(url, str(tmp_path / "wound-segmentation-master.zip"))]


def test_github_plain_repo_falls_back_to_master(tmp_path, monkeypatch):
    calls = []

    def fake_download(url, dest, name, **kw):
        calls.append(url)
        return url.endswith("master.zip")

    monkeypatch.setattr(dd, "download_file", fake_download)
    dd.GithubHandler("X", "https://github.com/user/repo", str(tmp_path)).process()
    assert calls == ["https://github.com/user/repo/archive/refs/heads/main.zip",
                     "https://github.com/user/repo/archive/refs/heads/master.zip"]


def test_mixed_url_lists_forward_other_sources(tmp_path, monkeypatch):
    """A Zenodo list with a GitHub URL (ULS) passes the GitHub URL on instead of fetching it with wget."""
    forwarded, wget = [], []
    monkeypatch.setattr(dd, "download_dataset", lambda name, urls, **kw: forwarded.append(urls))
    monkeypatch.setattr(dd.subprocess, "run", lambda cmd, **kw: wget.append(cmd[-1]) or type("R", (), {"returncode": 1})())
    urls = ["https://zenodo.org/records/1/files/a.zip?download=1", "https://github.com/u/r/archive/refs/heads/main.zip"]
    dd.ZenodoHandler("ULS", urls, str(tmp_path), modality="CT").process()
    assert wget == [urls[0]]
    assert forwarded == [[urls[1]]]
