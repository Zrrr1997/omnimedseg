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
    with pytest.raises(dd.DownloadError, match="a.zip"):  # the fake wget fails
        dd.ZenodoHandler("ULS", urls, str(tmp_path), modality="CT").process()
    assert wget == [urls[0]]
    assert forwarded == [[urls[1]]]


def test_zenodo_failed_file_raises_after_trying_the_rest(tmp_path, monkeypatch):
    """One failed file stops the pipeline (TREND converted with a zip missing); the others still download."""
    def fake_wget(cmd, **kw):
        out = cmd[cmd.index("-O") + 1]
        ok = "good" in out
        if ok:
            open(out, "wb").write(b"zip")
        return type("R", (), {"returncode": 0 if ok else 8})()
    monkeypatch.setattr(dd.subprocess, "run", fake_wget)
    urls = ["https://zenodo.org/records/1/files/bad.zip?download=1",
            "https://zenodo.org/records/1/files/good.zip?download=1"]
    with pytest.raises(dd.DownloadError, match="1 Zenodo download.*bad.zip"):
        dd.ZenodoHandler("TREND", urls, str(tmp_path)).process()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["good.zip"]


class _Cut:
    """A response whose stream breaks after the first chunk."""
    status_code, headers = 200, {"content-length": "10"}
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def raise_for_status(self): pass
    def iter_content(self, chunk_size):
        yield b"part"
        raise ConnectionError("Response ended prematurely")


def test_dataverse_failed_download_raises_and_removes_partial_file(tmp_path, monkeypatch):
    monkeypatch.setattr(dd.requests, "get", lambda url, **kw: _Cut())
    url = "https://dataverse.harvard.edu/api/access/datafile/123"
    with pytest.raises(dd.DownloadError, match="1 Dataverse download"):
        dd.DataverseHandler("HAM_10000", [url], str(tmp_path)).process()
    assert list(tmp_path.iterdir()) == []


class _Resp:
    def __init__(self, status, chunks=(b"zipdata",), fail=False):
        self.status_code, self._chunks, self._fail = status, chunks, fail

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, chunk_size):
        yield from self._chunks
        if self._fail:
            raise ConnectionError("connection reset")


def test_tcia_retries_then_reports_missing_series(tmp_path, monkeypatch):
    attempts = {}

    def fake_get(url, params, **kw):
        uid = params["SeriesInstanceUID"]
        attempts[uid] = attempts.get(uid, 0) + 1
        if uid == "1.2.flaky" and attempts[uid] == 1:
            return _Resp(200, fail=True)          # interrupted mid-stream, works on retry
        if uid == "1.2.gone":
            return _Resp(404)
        return _Resp(200)

    monkeypatch.setattr(dd.requests, "get", fake_get)
    handler = dd.TCIASeriesHandler("X", "https://www.cancerimagingarchive.net/collection/x", str(tmp_path))
    with pytest.raises(dd.DownloadError, match="1 of 3"):
        handler._download_series(["1.2.ok", "1.2.flaky", "1.2.gone"])

    comp = tmp_path / "compressed"
    assert (comp / "1.2.ok" / "1.2.ok.zip").exists()
    assert (comp / "1.2.flaky" / "1.2.flaky.zip").exists()
    assert not (comp / "1.2.gone" / "1.2.gone.zip").exists()
    assert not list(comp.rglob("*.incomplete")), "no partial files may be left behind"
    assert attempts["1.2.gone"] == 1 + dd.TCIASeriesHandler.RETRIES


def test_tcia_manifest_skips_header_lines():
    manifest = [
        "downloadServerUrl=https://nbia.cancerimagingarchive.net/nbia-download/servlet/DownloadServlet\n",
        "includeAnnotation=true\n",
        "databasketId=manifest-1614264588831.tcia\n",
        "manifestVersion=3.0\n",
        "ListOfSeriesToDownload=\n",
        "1.3.6.1.4.1.14519.5.2.1.276713191985085470550882085972104754161\n",
        "1.3.6.1.4.1.14519.5.2.1.43394638547031237271853527848743247298\n",
    ]
    assert dd.TCIASeriesHandler._parse_manifest(manifest) == [
        "1.3.6.1.4.1.14519.5.2.1.276713191985085470550882085972104754161",
        "1.3.6.1.4.1.14519.5.2.1.43394638547031237271853527848743247298",
    ]


def test_tcia_few_missing_series_only_warn(tmp_path, monkeypatch, caplog):
    uids = [f"1.2.{i}" for i in range(40)]
    monkeypatch.setattr(dd.requests, "get",
                        lambda url, params, **kw: _Resp(400 if params["SeriesInstanceUID"] in ("1.2.7", "1.2.9") else 200))
    handler = dd.TCIASeriesHandler("X", "https://www.cancerimagingarchive.net/collection/x", str(tmp_path))
    handler._download_series(uids)  # 2 of 40 = 5%: no error
    assert "2 of 40 TCIA series of X could not be downloaded" in caplog.text
    assert (tmp_path / "missing_series.txt").read_text().split() == ["1.2.7", "1.2.9"]


def test_office_documents_are_not_extracted(tmp_path):
    import zipfile
    from omnimedseg.utils.postprocess_download import is_compressed_file
    for name in ("data summary.xlsx", "images.zip"):
        with zipfile.ZipFile(tmp_path / name, "w") as z:
            z.writestr("x.txt", "x")
    assert not is_compressed_file(str(tmp_path / "data summary.xlsx"))
    assert is_compressed_file(str(tmp_path / "images.zip"))


def test_figshare_direct_links_use_ndownloader_host():
    assert dd.FigshareHandler._direct_url("https://figshare.com/ndownloader/files/43152757") == \
        "https://ndownloader.figshare.com/files/43152757"
    assert dd.FigshareHandler._direct_url("https://figshare.com/ndownloader/files/5011837?private_link=abc") == \
        "https://ndownloader.figshare.com/files/5011837?private_link=abc"


def test_figshare_failed_download_raises(tmp_path, monkeypatch):
    class _Html:
        status_code, headers = 202, {"content-type": "text/html"}
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(dd.requests, "get", lambda url, **kw: _Html())
    with pytest.raises(dd.DownloadError, match="1 Figshare download"):
        dd.FigshareHandler("X", "https://figshare.com/ndownloader/files/1", str(tmp_path)).process()


def test_datasetninja_archive_link_is_read_from_the_page():
    from omnimedseg.downloaders.download_datasets import datasetninja_tar_url
    link = ('https://assets.supervisely.com/remote/eyJsaW5rIjogInMzOi8vc3VwZXJ2aXNlbHk=?'
            'response-content-disposition=attachment%3B%20filename%3D%22nevus-DatasetNinja.tar%22')
    page = f'<a href="{link}">Download</a> ... [link]({link})\\n\\nAs ...'
    assert datasetninja_tar_url(page) == link
    assert datasetninja_tar_url('<html>no archive here</html>') is None


@pytest.mark.parametrize("url, expected", [
    ("https://cecas.clemson.edu/~ahoover/stare/probing/stare-images.tar", True),
    ("https://datasets.simula.no/downloads/kvasir-seg.zip", True),
    ("https://zenodo.org/records/1/files/a.zip?download=1", False),
    ("https://evil.example/cecas.clemson.edu/a.zip", False),
])
def test_ssl_verification_is_skipped_only_for_listed_hosts(url, expected):
    assert dd.skips_ssl_verification(url) is expected


def test_generic_download_failure_raises(tmp_path, monkeypatch):
    seen = {}

    def fake_download(url, dest_path, name, user_agent=None, verify_ssl=True, part=''):
        seen['verify_ssl'] = verify_ssl
        return None

    monkeypatch.setattr(dd, "download_file", fake_download)
    with pytest.raises(dd.DownloadError):
        dd.SourceDispatcher._generic_download(
            "STARE", "https://cecas.clemson.edu/~ahoover/stare/probing/labels-ah.tar",
            str(tmp_path), "other", None, False)
    assert seen['verify_ssl'] is False



def test_archived_urls_are_plain_downloads():
    url = "https://web.archive.org/web/20220325234500id_/https://researchdata.kingston.ac.uk/96/1/CHASEDB1.zip"
    assert dd.get_source(url) == "custom"


class _DataverseFile:
    """A complete response for datafile/<id>, named by its Content-Disposition header."""
    def __init__(self, url):
        self.headers = {"content-length": "4",
                        "content-disposition": f"attachment; filename*=UTF-8''part_{url[-1]}.zip"}
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def raise_for_status(self): pass
    def iter_content(self, chunk_size): yield b"data"


def test_dataverse_names_files_from_the_response_and_resumes(tmp_path, monkeypatch):
    """datafile links end in an id; a truncated or missing file is fetched even if others exist."""
    monkeypatch.setattr(dd.requests, "get", lambda url, **kw: _DataverseFile(url))
    (tmp_path / "part_1.zip").write_bytes(b"done")
    (tmp_path / "part_2.zip").write_bytes(b"cu")
    urls = [f"https://dataverse.harvard.edu/api/access/datafile/{i}" for i in (1, 2, 3)]
    dd.DataverseHandler("HAM_10000", urls, str(tmp_path)).process()
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == {
        "part_1.zip": b"done", "part_2.zip": b"data", "part_3.zip": b"data"}


def test_images_with_a_zip_signature_are_not_archives(tmp_path):
    """ISIC_0032149.jpg (HAM_10000) contains bytes that zipfile takes for an archive."""
    import zipfile
    from omnimedseg.utils.postprocess_download import is_compressed_file
    photo = tmp_path / "ISIC_0032149.JPG"
    photo.write_bytes(b"\xff\xd8 pixels " + b"PK\x05\x06" + b"\x00" * 18)
    assert zipfile.is_zipfile(photo)
    assert not is_compressed_file(str(photo))
