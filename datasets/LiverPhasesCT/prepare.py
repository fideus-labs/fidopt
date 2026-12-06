"""PLC-CECT: one folder a patient, from the dataset's archive CECT.tar (version 4 of doi:10.57760/sciencedb.12207 on
Science Data Bank, 42 GB; patient_data.csv beside it lists the files).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is read at its URL, pinned in source.json with its size and ETag, or from RAW/CECT.tar when it is there. It
holds ct_files/, liver_mask_files/ and mask_files/, one file a patient and a phase: P (plain), C1
(arterial), C2 (venous), C3 (delayed). The arterial and delayed files of each patient go to OUT/<patient>/ under the
dataset's own names without the patient's ID: P0059_ct_C1.nii.gz -> ct_C1.nii.gz, P0059-livermask_C1.nii.gz ->
livermask_C1.nii.gz, P0059_mask_C1.nii.gz -> mask_C1.nii.gz. They are copied byte for byte but for two changes of
type that keep every value: some CT files hold one grey value in three channels (an RGB NIfTI; in P0116 and P0165
coloured text outside the body differs between them) and keep the first, and the lesion masks read as floats (0.0
and 1.0) are written as integers. Each file written is checked against the SHA-256 source.json pins for the
descriptor's cases; another patient's member, against the CRC-32 and length that end its gzip stream. Needs requests
and SimpleITK.

Seven patients with cancer are not cases, which the descriptor's draw leaves out: the C3 files of P0030, P0052 and
P0069 are their C2 files and those of P0065 its P files, voxel for voxel (the CT and both masks: no delayed phase), and
the liver masks of P0112, P0175 and P0193 are empty on every phase (no truth). Every mask of the archive was read once
to find them. The pool is the patients patient_data.csv gives a cancer type (HCC, ICC or CHCC; CN marks the 83
controls, which have no lesion mask), less those seven: 271. patient_data.csv is read from the record, its SHA-256
pinned below.

The server sent about 0.5 MB/s a connection and, after some 600 requests, answered 429 (too many requests) for a
while (October 2026): the whole archive takes a day. From its URL, the script reads the tar's headers one by one with
HTTP range requests (the CT files come first, in no order), waits whenever the server asks, and writes the list of
files to RAW/CECT_members.tsv as it goes, so that a second run starts where the first stopped. The end of the archive,
where the small mask files are, comes in one go, then the CT files it needs, two connections at once (more made a server block the whole network, 2026-10-14);
a 403 stops the script, never retried.
"""
import csv
import gzip
import hashlib
import io
import json
import re
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
import SimpleITK as sitk

HERE = Path(__file__).parent
PIN = json.loads((HERE / "source.json").read_text())
MANIFEST = "https://china.scidb.cn/download?fileId=e0af91f0f91a3c20b3a8779f7dc03352"  # patient_data.csv
MANIFEST_SHA256 = "8cd4eb9405a3987c35d7ba4e92893c474f20b6a2791ab23bac2c47ef5532b185"
LEFT_OUT = {"P0030", "P0052", "P0065", "P0069", "P0112", "P0175", "P0193"}  # patients with cancer, not cases (above)
session = requests.Session()
if sys.argv[1] == "--pool":
    response = session.get(MANIFEST, timeout=600)
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != MANIFEST_SHA256:
        raise SystemExit("patient_data.csv: not the file pinned")
    for row in csv.DictReader(io.StringIO(response.content.decode("utf-8-sig"))):
        if row["cancer_type"] != "CN" and row["patient_id"] not in LEFT_OUT:
            (Path(sys.argv[2]) / row["patient_id"]).mkdir(parents=True, exist_ok=True)
    sys.exit()

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((HERE / "dataset.json").read_text())
PATIENTS = set(sys.argv[3:] or info["cases"] + info["development"])
SOURCE = str(RAW / "CECT.tar") if (RAW / "CECT.tar").exists() else PIN["url"]
REMOTE = SOURCE.startswith("http")
NAME = re.compile(r"(?:ct|liver_mask|mask)_files/(P\d{4})[_-]((?:ct|livermask|mask)_(?:C1|C3)\.nii\.gz)")
INDEX = RAW / "CECT_members.tsv"
tail = (None, b"")  # (offset, bytes): the end of the archive once fetched


def fetch(offset: int, size: int) -> bytes:
    for attempt in range(300):
        try:
            response = session.get(SOURCE, headers={"Range": f"bytes={offset}-{offset + size - 1}", "If-Match": PIN["etag"]}, timeout=600)
            if response.status_code in (403, 412):
                raise SystemExit(f"{SOURCE}: pinned archive changed or access refused ({response.status_code})")
            if response.status_code == 429:
                time.sleep(120)
                continue
            if response.headers.get("ETag") != PIN["etag"]:
                raise SystemExit(f"{SOURCE}: pinned archive changed")
            if response.status_code == 206 and response.headers.get("Content-Range") == f"bytes {offset}-{offset + size - 1}/{PIN['size']}" and len(response.content) == size:
                return response.content
            raise OSError(f"{SOURCE}: invalid range response ({response.status_code})")
        except requests.RequestException:
            busy = False
        time.sleep(120 if busy else 10)
    raise SystemExit(f"bytes {offset} to {offset + size} could not be read")


def read(offset: int, size: int) -> bytes:
    if tail[0] is not None and offset >= tail[0]:
        return tail[1][offset - tail[0]:offset - tail[0] + size]
    if REMOTE:
        return fetch(offset, size)
    with open(SOURCE, "rb") as archive:
        archive.seek(offset)
        return archive.read(size)


def in_parallel(offset: int, size: int, parts: int = 2) -> bytes:
    chunk = -(-size // parts)
    with ThreadPoolExecutor(parts) as pool:
        return b"".join(pool.map(lambda o: fetch(o, min(chunk, offset + size - o)), range(offset, offset + size, chunk)))


OUT.mkdir(parents=True, exist_ok=True)
RAW.mkdir(parents=True, exist_ok=True)
members = [(n, int(o), int(s)) for n, o, s in (line.split("\t") for line in INDEX.read_text().splitlines())] if INDEX.exists() else []
offset = members[-1][1] + -(-members[-1][2] // 512) * 512 if members else 0
if REMOTE:
    response = session.head(SOURCE, timeout=600)
    response.raise_for_status()
    if (int(response.headers["Content-Length"]), response.headers.get("ETag")) != (PIN["size"], PIN["etag"]):
        raise SystemExit(f"{SOURCE}: pinned archive changed")
else:
    if Path(SOURCE).stat().st_size != PIN["size"]:
        raise SystemExit(f"{SOURCE}: pinned archive size changed")
end = PIN["size"]
with open(INDEX, "a") as index:
    while offset < end:
        header = read(offset, 512)
        if header == bytes(512):  # the end of the archive
            break
        member = tarfile.TarInfo.frombuf(header, "utf-8", "surrogateescape")
        if REMOTE and tail[0] is None and not member.name.startswith("ct_files"):  # past the CT files: the masks
            tail = (offset, in_parallel(offset, end - offset))
        members.append((member.name, offset + 512, member.size))
        index.write(f"{member.name}\t{offset + 512}\t{member.size}\n")
        index.flush()
        offset += 512 + -(-member.size // 512) * 512
if hashlib.sha256(INDEX.read_bytes()).hexdigest() != PIN["index_sha256"]:
    raise SystemExit(f"{INDEX}: tar member index differs from pinned archive")


def write(item) -> None:
    path, start, size = item
    expected = PIN["files"].get(path.parent.name, {}).get(path.name)  # pinned for the descriptor's cases
    if not path.exists():
        part = path.with_name("." + path.name)  # renamed once complete
        path.parent.mkdir(exist_ok=True)
        data = read(start, size)
        if expected is None:
            gzip.decompress(data)  # raises unless the CRC-32 and length of the gzip trailer match
        part.write_bytes(data)
        image = sitk.ReadImage(str(part))
        if image.GetNumberOfComponentsPerPixel() > 1:  # a CT of the ICC patients: one grey value in three channels
            sitk.WriteImage(sitk.VectorIndexSelectionCast(image, 0), str(part), True)
        elif image.GetPixelID() == sitk.sitkFloat32:  # a lesion mask read as 0.0 and 1.0
            sitk.WriteImage(sitk.Cast(image, sitk.sitkUInt8), str(part), True)
        if expected and hashlib.sha256(part.read_bytes()).hexdigest() != expected:
            part.unlink()
            raise OSError(f"{path}: prepared bytes differ from pinned source")
        part.rename(path)
    elif expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise OSError(f"{path}: cached bytes differ from pinned source")
    print(path.parent.name, path.name, flush=True)


wanted = [(OUT / m[1] / m[2], start, size) for name, start, size in members if (m := NAME.fullmatch(name)) and m[1] in PATIENTS]
with ThreadPoolExecutor(2 if REMOTE else 1) as pool:
    list(pool.map(write, wanted))
for patient in sorted(PATIENTS):
    if len(list((OUT / patient).glob("*.nii.gz"))) != 6:
        print(f"{patient}: not the six files of a patient with cancer")
