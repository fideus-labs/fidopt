"""Allen Institute label-free prediction data (Ounkomol et al., Nature Methods 2018): one folder a field of view of live
hiPS cells expressing mEGFP-tagged lamin B1, the 3D bright-field image (the source) and the lamin B1 fluorescence
(the target) of one acquisition, from the authors' archive lamin_b1.tar.gz (downloads.allencell.org, Allen Institute
for Cell Science terms of use, no account).

    python prepare.py --pool OUT              one empty folder a field of view, for fidopt draw
    python prepare.py --pin RAW [CASE ...]    the cases' CZI files streamed out of the archive into RAW, pinned in source.json
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

The fields of view are the 80 of the authors' file list for this structure (data/csvs/lamin_b1.csv of
github.com/AllenCellModeling/pytorch_fnet, branch release_1, at the commit pinned), named after their CZI file. The
archive is gzip, so it is read as one stream, checked against the ETag and size pinned; each case's CZI is kept in
RAW and checked against the SHA-256 source.json pins for the descriptor's cases (another case's is checked only as
part of that archive).

Each CZI (Zeiss spinning disk, 100x objective) holds one z-stack of several channels; the file list names, for each
file, the bright-field channel and the target channel, and prepare.py checks them against the file's own metadata
(Brightfield contrast; EGFP fluorophore). For each case:

- brightfield.nii.gz, the source: the transmitted-light bright-field stack, uint16 as delivered;
- lamin.nii.gz, the target: the EGFP stack of the same acquisition, uint16 as delivered;
- mask.nii.gz: the whole field.

The voxel size is the CZI's scaling (Distance X, Y, Z), in micrometres written as if millimetres. Needs SimpleITK,
numpy, requests, czifile and imagecodecs (czifile 2026.8.16 and imagecodecs 2026.8.16 were used).
"""
import csv
import hashlib
import io
import json
import sys
import tarfile
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

ARCHIVE = ("https://s3-us-west-2.amazonaws.com/downloads.allencell.org/publication-data/label-free-prediction/lamin_b1.tar.gz",
           '"dee5cd2c4854e89cfd965f60a2593a1c-1324"', 22208784318)
FILES = ("https://raw.githubusercontent.com/AllenCellModeling/pytorch_fnet/e1f51f50a641af048f76d71c9ce03a740ab33195/data/csvs/lamin_b1.csv",
         "38d0a3182277c8b9d8e727773e40202703ca6c18b3dfe4aa66a851e039503aba")
here = Path(__file__).parent
SOURCE = here / "source.json"


def fields() -> dict:
    """The authors' file list: case -> (archive member, source channel, target channel)."""
    data = urllib.request.urlopen(FILES[0], timeout=300).read()
    if hashlib.sha256(data).hexdigest() != FILES[1]:
        raise SystemExit("lamin_b1.csv: not the file pinned")
    rows = csv.DictReader(io.StringIO(data.decode()))
    return {Path(r["path_czi"]).stem: (r["path_czi"].removeprefix("data/"), int(r["channel_signal"]), int(r["channel_target"])) for r in rows}


def names(args: list[str]) -> list[str]:
    info = json.loads((here / "dataset.json").read_text())
    return args or info["cases"] + info["development"]


def stream(raw: Path, members: dict) -> dict:
    """The members asked for (member -> case) written to RAW/<case>.czi from one pass over the archive: case -> sha256."""
    reply = _session().get(ARCHIVE[0], stream=True, timeout=600)
    reply.raise_for_status()
    if reply.headers["ETag"] != ARCHIVE[1] or int(reply.headers["Content-Length"]) != ARCHIVE[2]:
        raise SystemExit("lamin_b1.tar.gz is not the archive pinned")
    reply.raw.decode_content = False
    found = {}
    with tarfile.open(fileobj=reply.raw, mode="r|gz") as archive:
        for member in archive:
            if member.name in members:
                case = members[member.name]
                digest, part = hashlib.sha256(), raw / f"{case}.part"
                with archive.extractfile(member) as source, part.open("wb") as out:
                    while chunk := source.read(1 << 24):
                        out.write(chunk), digest.update(chunk)
                part.rename(raw / f"{case}.czi")
                found[case] = digest.hexdigest()
                print(case, "streamed", flush=True)
                if len(found) == len(members):
                    break
    return found


def channel(root: ET.Element, index: int, tag: str) -> set:
    """What the metadata says of a channel under that tag, wherever it describes the channel."""
    return {c.findtext(tag) for c in root.iter("Channel") if c.get("Id") == f"Channel:{index}"} - {None}


if sys.argv[1] == "--pool":
    for case in fields():
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
elif sys.argv[1] == "--pin":
    raw, table = Path(sys.argv[2]), fields()
    raw.mkdir(parents=True, exist_ok=True)
    cases = names(sys.argv[3:])
    found = stream(raw, {table[case][0]: case for case in cases})
    pins = json.loads(SOURCE.read_text()) if SOURCE.exists() else {}
    pins.update({case: {"member": table[case][0], "sha256": found[case]} for case in cases})
    SOURCE.write_text(json.dumps(dict(sorted(pins.items())), indent=1) + "\n")
else:
    import czifile
    raw, out, pins, table = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(SOURCE.read_text()), fields()
    missing = {table[case][0]: case for case in names(sys.argv[3:]) if not (raw / f"{case}.czi").exists()}
    if missing:
        stream(raw, missing)
    for case in names(sys.argv[3:]):
        path = raw / f"{case}.czi"
        with path.open("rb") as f:
            if case in pins and hashlib.file_digest(f, "sha256").hexdigest() != pins[case]["sha256"]:
                raise SystemExit(f"{case}: not the file pinned")
        with czifile.CziFile(path) as czi:
            root = ET.fromstring(czi.metadata())
            (scene,) = czi.scenes.values()
            assert scene.dims == ("C", "Z", "Y", "X"), (case, scene.dims)
            stack = scene.asarray()
        _, signal, target = table[case]
        assert "Brightfield" in channel(root, signal, "ContrastMethod") and "EGFP" in channel(root, target, "Fluor"), case
        spacing = {d.get("Id"): float(d.findtext("Value")) * 1e6 for d in root.iter("Distance") if d.get("Id") in ("X", "Y", "Z")}
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for index, name in ((signal, "brightfield"), (target, "lamin")):
            image = sitk.GetImageFromArray(np.ascontiguousarray(stack[index]))
            image.SetSpacing((spacing["X"], spacing["Y"], spacing["Z"]))
            sitk.WriteImage(image, str(folder / f"{name}.nii.gz"), True)
        mask = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
        mask.CopyInformation(image)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        print(case, stack.shape, {k: round(v, 4) for k, v in spacing.items()}, flush=True)
