import zipfile

import pytest
import requests

from fidopt import corpus, fetch, lint


class Reply:
    def __init__(self, content=b"", headers=None):
        self.content, self.status_code, self.headers = content, 206, headers or {}

    def raise_for_status(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_range_cut_off_mid_read_is_read_again(monkeypatch):
    """A body that breaks off, or comes short, is asked again; the bytes then read are those asked."""
    answers = iter([Reply(headers={"Content-Range": "bytes 0-0/10"}), requests.exceptions.ChunkedEncodingError("cut"),
                    Reply(b"01"), Reply(b"0123")])

    class Session:
        def get(self, *args, **kwargs):
            answer = next(answers)
            if isinstance(answer, Exception):
                raise answer
            return answer
    monkeypatch.setattr(fetch, "_session", Session)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)
    remote = fetch.Remote("https://example.org/a.zip")
    buffer = bytearray(4)
    assert remote.readinto(buffer) == 4 and bytes(buffer) == b"0123" and remote.position == 4


def test_a_tcia_series_cut_off_mid_download_is_downloaded_again(monkeypatch, tmp_path):
    """A download that breaks off is started again, and the series is the archive the second one brings."""
    import io
    import zipfile
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as files:
        files.writestr("1.dcm", b"dicom")

    class Download(Reply):
        def __init__(self, cut):
            super().__init__(archive.getvalue())
            self.cut = cut

        def iter_content(self, size):
            if self.cut:
                raise requests.exceptions.ChunkedEncodingError("cut")
            yield self.content
    answers = iter([Download(True), Download(False)])

    class Session:
        def get(self, *args, **kwargs):
            return next(answers)
    monkeypatch.setattr(fetch, "_session", Session)
    monkeypatch.setattr(fetch.time, "sleep", lambda seconds: None)
    folder = fetch.tcia_series(tmp_path, "1.2.3")
    assert (folder / "1.dcm").read_bytes() == b"dicom" and not (tmp_path / "1.2.3.zip").exists()


def test_a_download_is_kept_once_its_md5_is_the_one_published(monkeypatch, tmp_path):
    """A download whose MD5 differs leaves nothing behind; a file already there is not fetched again, but checked."""
    import hashlib

    import pytest
    fetched = []
    monkeypatch.setattr(fetch, "_download", lambda url, out: (fetched.append(url), out.write_bytes(b"data")))
    path = fetch.idc_file(tmp_path, "series/1.dcm", hashlib.md5(b"data").hexdigest())
    assert path.read_bytes() == b"data" and fetched == [fetch.IDC + "series/1.dcm"]
    with pytest.raises(OSError, match="example.org"):
        fetch.download_file(tmp_path / "other", "https://example.org/other", "0" * 32)
    assert not list(tmp_path.glob("other*"))
    with pytest.raises(OSError, match="1.dcm"):
        fetch.download_file(path, "https://example.org/again", "0" * 32)
    assert path.exists() and len(fetched) == 2


def test_a_prepare_script_makes_the_pool_or_the_cases_asked(tmp_path, monkeypatch):
    """--pool: a folder a case of the provider, and the end; else the cases named, by default the descriptor's."""
    (tmp_path / "dataset.json").write_text('{"cases": ["a"], "development": ["b"]}')
    script, out = str(tmp_path / "prepare.py"), tmp_path / "out"
    monkeypatch.setattr("sys.argv", [script, "--pool", str(out)])
    with pytest.raises(SystemExit) as end:
        fetch.pool(["a", "b", "c"])
    assert end.value.code is None and sorted(p.name for p in out.iterdir()) == ["a", "b", "c"]
    monkeypatch.setattr("sys.argv", [script, "raw", str(out)])
    fetch.pool(["d"])
    assert list(fetch.wanted()) == [("a", out / "a"), ("b", out / "b")] and not (out / "d").exists()
    monkeypatch.setattr("sys.argv", [script, "raw", str(out), "e"])
    assert list(fetch.wanted()) == [("e", out / "e")] and (out / "e").is_dir()
    (tmp_path / "dataset.json").write_text('{"cases": ["a"]}')  # drawn without development cases
    monkeypatch.setattr("sys.argv", [script, "raw", str(out)])
    assert list(fetch.wanted()) == [("a", out / "a")]


def test_an_archive_of_another_size_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as archive:
        archive.writestr("x", "1")
    size = (tmp_path / "a.zip").stat().st_size
    assert fetch.open_zip(tmp_path / "a.zip", size=size).read("x") == b"1"
    with pytest.raises(SystemExit, match="not the archive pinned"):
        fetch.open_zip(tmp_path / "a.zip", size=size + 1)


def test_a_prepare_script_reuses_a_siblings(tmp_path, monkeypatch):
    (tmp_path / "A").mkdir()
    (tmp_path / "A" / "prepare.py").write_text("def twice(x):\n    return 2 * x\n")
    monkeypatch.setattr(corpus, "folder", lambda dataset: tmp_path / dataset)
    assert corpus.sibling("A").twice(2) == 4 and corpus.sibling("A") is corpus.sibling("A")
    assert lint.OTHER.findall('corpus.sibling("A").twice') == [("A", "")]  # fidopt lint names a sibling that does not exist
