"""LNDb, the Lung Nodule Database (zenodo.org/records/8348419, version 4): one folder a CT of its training set, the CT
and one radiologist's segmentation of its lung nodules.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a training CT (LNDb-0001 ...). The record's files are read in place by HTTP range requests, so that only the
CTs asked for are downloaded (66 to 209 MB a CT of the 24 GB), nothing to RAW. Three kinds are read: trainset_csv.zip
(trainNodules.csv: each radiologist's findings, nodule or not), masks.rar (each radiologist's findings on the CT's
grid, masks/LNDb-XXXX_radR.mhd and .raw, a voxel holding the ID of the finding it belongs to) and data0.rar to
data5.rar (the 236 training CTs, LNDb-XXXX.mhd and .raw). The archives are RAR 4, read with libarchive-c on
libarchive 3, which checks each file's CRC. The 58 test CTs (testdata0.rar, testdata1.rar) come without masks and are
not read.

The pool is the 209 training CTs in which a radiologist painted a nodule: those that trainNodules.csv gives a nodule,
less the three whose nodules are all one-voxel centres in masks.rar (CENTRES).

The radiologists, numbered 1 to 3 within each CT, painted each nodule of 3 mm or more with a brush, and marked a
nodule under 3 mm or a non-nodule by one voxel at its centre. For each case:
- image.nii.gz is the CT as delivered: its voxels (Hounsfield units, 16 bits), spacing, origin and axes;
- labels.nii.gz, the truth, is 1 on the nodules painted by the CT's first radiologist, in the dataset's numbering,
  who painted any: the findings trainNodules.csv calls nodules that hold more than one voxel;
- rad<R>.nii.gz is the same map for each other radiologist R of the CT, empty if R painted none. They are not part of
  the cases: they measure the truth's own spread (the descriptor's notes).
The masks share the CT's grid (checked); nothing else is changed. Needs libarchive-c, SimpleITK, numpy and requests.
"""
import csv
import io
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote, open_zip

RECORD = "https://zenodo.org/api/records/8348419/files"
GRID = ("DimSize", "ElementSpacing", "Offset", "TransformMatrix")
CENTRES = {"LNDb-0138", "LNDb-0234", "LNDb-0235"}  # a nodule in trainNodules.csv, but one voxel in masks.rar


def where(name: str) -> str:
    return f"{RECORD}/{name}/content"


def members(name: str):
    """The entries of one of the record's RAR archives, read in place, libarchive seeking over the entries that are
    skipped."""
    return libarchive.stream_reader(Remote(where(name)), block_size=1 << 20)


def header(text: bytes) -> dict:
    return dict(line.split(" = ", 1) for line in text.decode().splitlines() if " = " in line)


with open_zip(where("trainset_csv.zip")) as archive:
    rows = list(csv.DictReader(io.TextIOWrapper(archive.open("trainNodules.csv"))))
nodules = {(f"LNDb-{int(r['LNDbID']):04d}", int(r["RadID"]), int(r["FindingID"])) for r in rows if r["Nodule"] == "1"}
if sys.argv[1] == "--pool":
    for case in {case for case, _, _ in nodules} - CENTRES:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

import libarchive

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
wanted = set(sys.argv[3:] or info["cases"] + info["development"])

# Each radiologist's painted nodules: the flat indices of their voxels, and the grid of the mask's header.
painted, grids, headers = {}, {}, {}
with members("masks.rar") as entries:
    for entry in entries:
        match = re.fullmatch(r"masks/(LNDb-\d{4})_rad(\d)\.(mhd|raw)", entry.pathname)
        if not match or match[1] not in wanted:
            continue
        case, rad, data = match[1], int(match[2]), b"".join(entry.get_blocks())
        if match[3] == "mhd":
            headers[case, rad] = header(data)
            continue
        fields = headers[case, rad]
        assert (fields["ElementType"], fields["BinaryDataByteOrderMSB"], fields["CompressedData"]) == ("MET_UCHAR", "False", "False"), fields
        voxels = np.frombuffer(data, np.uint8)
        counts = np.bincount(voxels)
        ids = [i for i in range(1, len(counts)) if counts[i] > 1 and (case, rad, i) in nodules]  # one voxel: a centre
        painted[case, rad] = np.flatnonzero(np.isin(voxels, ids)) if ids else np.array([], np.int64)
        grids[case, rad] = [fields[k] for k in GRID]

cases = sorted({case for case, rad in painted if len(painted[case, rad])})
assert wanted <= set(cases), sorted(wanted - set(cases))

out.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=out) as scratch:
    for archive in [f"data{i}.rar" for i in range(6)]:
        with members(archive) as entries:
            for entry in entries:
                match = re.fullmatch(r"(LNDb-\d{4})\.(mhd|raw)", entry.pathname)
                if not match or match[1] not in wanted:
                    continue
                with open(f"{scratch}/{entry.pathname}", "wb") as stream:
                    for block in entry.get_blocks():
                        stream.write(block)
                case = match[1]
                mhd, raw = Path(f"{scratch}/{case}.mhd"), Path(f"{scratch}/{case}.raw")
                if not (mhd.exists() and raw.exists()):
                    continue  # the other file of the CT is further on
                fields = header(mhd.read_bytes())
                assert fields["ElementDataFile"] == raw.name, fields
                ct = sitk.ReadImage(str(mhd))
                readers = sorted(rad for c, rad in painted if c == case)
                for rad in readers:  # the masks' grid is the CT's
                    assert grids[case, rad][0] == fields["DimSize"], (case, rad)
                    assert all(np.allclose(np.array(a.split(), float), np.array(fields[k].split(), float), atol=1e-6)
                               for a, k in zip(grids[case, rad][1:], GRID[1:])), (case, rad)
                truth = next(rad for rad in readers if len(painted[case, rad]))
                (out / case).mkdir(exist_ok=True)
                sitk.WriteImage(ct, str(out / case / "image.nii.gz"), True)
                for rad in readers:
                    array = np.zeros(ct.GetNumberOfPixels(), np.uint8)
                    array[painted[case, rad]] = 1
                    labels = sitk.GetImageFromArray(array.reshape(ct.GetSize()[::-1]))
                    labels.CopyInformation(ct)
                    sitk.WriteImage(labels, str(out / case / ("labels.nii.gz" if rad == truth else f"rad{rad}.nii.gz")), True)
                values = sitk.GetArrayViewFromImage(ct)
                print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), f"HU {values.min()}..{values.max()}",
                      f"truth rad{truth}", {f"rad{rad}": int(len(painted[case, rad])) for rad in readers}, flush=True)
                mhd.unlink(), raw.unlink()
                wanted.discard(case)
assert not wanted, f"not found in the archives: {sorted(wanted)}"
