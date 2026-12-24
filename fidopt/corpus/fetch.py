"""What the prepare.py scripts share to read their sources: a file at a URL that zipfile and tarfile read by HTTP range
requests, so that only the members asked for are downloaded, a series from TCIA and a file of the Imaging Data Commons. A script imports it from
fidopt, installed beside it:

    from fidopt.corpus.fetch import open_zip, pool, wanted

A URL needs requests; a local file, the standard library only.
"""
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

TCIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
IDC = "https://idc-open-data.s3.amazonaws.com/"
READS = 6  # how many times a range or a download is read before giving up, waiting 1, 2, 4, 8, 16 s between


def _session():
    """A requests session that tries a request ten times, waiting longer each time or as long as the server asks
    (Zenodo answers 429 now and then)."""
    import requests
    from urllib3.util import Retry
    retry = Retry(10, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET", "HEAD"],
                  respect_retry_after_header=True)
    session = requests.Session()
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
    return session


class Remote(io.RawIOBase):
    """A file at a URL that zipfile and tarfile can seek in: each read is one HTTP range request of the bytes asked.
    With expires, the URL answers with a signed link to the file (Location), asked again once older than that many
    seconds."""

    def __init__(self, url: str, expires: float | None = None):
        self.url, self.expires, self.position, self.session = url, expires, 0, _session()
        self.link, self.since = url, -float("inf")  # the link read, and when it was asked
        with self.session.get(self._link(), headers={"Range": "bytes=0-0"}, stream=True, timeout=300) as reply:
            reply.raise_for_status()
            if reply.status_code != 206:
                raise OSError(f"{url}: the server does not answer range requests")
            self.size = int(reply.headers["Content-Range"].rpartition("/")[2])

    def _link(self) -> str:
        if self.expires and time.monotonic() - self.since > self.expires:
            with self.session.get(self.url, allow_redirects=False, stream=True, timeout=300) as reply:
                reply.raise_for_status()
                self.link, self.since = reply.headers.get("Location", self.url), time.monotonic()
        return self.link

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        n = min(len(buffer), self.size - self.position)
        if n <= 0:
            return 0
        import requests
        for attempt in range(READS):  # the session retries a request; a body cut off mid-read is asked again here
            try:
                reply = self.session.get(self._link(), headers={"Range": f"bytes={self.position}-{self.position + n - 1}"}, timeout=300)
                reply.raise_for_status()
                if len(reply.content) == n:
                    break
                error = OSError(f"{self.url}: {len(reply.content)} bytes for {n} at {self.position}")
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError) as cut:
                error = cut
            if attempt + 1 < READS:
                time.sleep(2 ** attempt)
        else:
            raise error
        buffer[:n] = reply.content
        self.position += n
        return n


def _url(where: str | Path) -> bool:
    return str(where).startswith(("http://", "https://"))


def _download(url: str, out: Path) -> None:
    """The body at url, written to out; started again where it breaks off mid-read (the session retries a request,
    not a body)."""
    import requests
    for attempt in range(READS):
        try:
            with _session().get(url, stream=True, timeout=600) as reply, out.open("wb") as file:
                reply.raise_for_status()
                for chunk in reply.iter_content(1 << 24):
                    file.write(chunk)
            return
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if attempt + 1 == READS:
                raise
            time.sleep(2 ** attempt)


def download_file(path: Path, url: str, md5: str) -> Path:
    """Fetch a non-seekable source archive once and check its published MD5, a file already there too."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = not path.exists()
    read = path.with_name(path.name + ".part") if fresh else path
    if fresh:
        _download(url, read)
    with read.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != md5:
            if fresh:
                read.unlink()
            raise OSError(f"{url if fresh else path}: MD5 differs from published source")
    if fresh:
        read.replace(path)
    return path


def pool(cases) -> None:
    """What ``prepare.py --pool OUT`` asks: an empty folder for each of ``cases``, all the provider holds, and the end."""
    if sys.argv[1] == "--pool":
        for case in cases:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        sys.exit()


def wanted():
    """Each case ``prepare.py RAW OUT [CASE ...]`` asks for, with its folder made in OUT: those named, else the
    descriptor's test and development cases."""
    info = json.loads(Path(sys.argv[0]).with_name("dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info.get("development", []):
        folder = Path(sys.argv[2]) / case
        folder.mkdir(parents=True, exist_ok=True)
        yield case, folder


def open_zip(where: str | Path, expires: float | None = None, size: int | None = None) -> zipfile.ZipFile:
    """The zip at a local path, or at a URL (see Remote); refused when it is not of the ``size`` pinned, in bytes."""
    archive = zipfile.ZipFile(io.BufferedReader(Remote(str(where), expires), 1 << 16) if _url(where) else where)
    if size is not None and archive.fp.seek(0, io.SEEK_END) != size:
        raise SystemExit(f"{where} is not the archive pinned ({size} bytes)")
    return archive


def open_tar(where: str | Path) -> tarfile.TarFile:
    """The tar at a local path, or at a URL (see Remote): tarfile reads its headers one after the other."""
    if _url(where):
        return tarfile.open(fileobj=io.BufferedReader(Remote(str(where)), 1 << 16), mode="r:")
    return tarfile.open(where)


def idc_file(raw: Path, key: str, md5: str) -> Path:
    """raw/<key>, a file of the Imaging Data Commons' public bucket (``key``: its series' crdc UUID, a slash, the file),
    read without an account and checked against its MD5 (download_file)."""
    return download_file(raw / key, IDC + key, md5)


def tcia_series(raw: Path, uid: str, api: str = TCIA) -> Path:
    """raw/<uid>, the series of that UID from TCIA's NBIA API (``api``: another instance for collections served apart,
    NLST's), which needs no account: its zip is written to raw/<uid>.zip, unpacked and deleted. A folder already there is
    taken as it is."""
    folder, archive, part = raw / uid, raw / f"{uid}.zip", raw / f"{uid}.part"  # not with_suffix: a UID's last dotted group is no suffix
    if not folder.exists():
        raw.mkdir(parents=True, exist_ok=True)
        _download(f"{api}getImage?SeriesInstanceUID={uid}", archive)
        shutil.rmtree(part, ignore_errors=True)
        with zipfile.ZipFile(archive) as files:
            files.extractall(part)
        part.rename(folder)
        archive.unlink()
    return folder
