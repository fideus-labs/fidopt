"""A Paired Head CT-MRI Dataset for Cross-Modality Image Synthesis (Zenodo record 17486320, v1, CC BY-NC 4.0): one
folder a patient, the contrast-enhanced T1-weighted MR and the CT, both on the one 0.5 mm grid the provider put them on.

    python prepare.py --pool OUT              one empty folder a patient (120), for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the patients named, by default the descriptor's test and development cases

The record holds one zip a population (pituitary-tumor, meningioma, vestibular-schwannoma, cerebrovascular-disease),
each with a folder a patient, sub-01 to sub-60 or sub-20: CT-BRAIN.nii.gz (soft kernel), CT-BONE.nii.gz (sharp
kernel), CE-T1W.nii.gz (3D MPRAGE after contrast, on the CT's grid) and, for the pituitary tumours, NCE-T1W.nii.gz
(before contrast). A case is <population>-<sub>. Only CE-T1W and CT-BRAIN are read: each member in one range request,
checked against its CRC, kept in RAW under its path in the zip. For each case:

- mr.nii.gz, the source: CE-T1W.nii.gz as delivered (float, 0 where the MR did not reach).
- ct.nii.gz, the target: CT-BRAIN.nii.gz as delivered, in Hounsfield units (-1024 outside the scan).
- mask.nii.gz: the head. The CT above -500 HU, its largest connected part, the holes of each axial slice filled (the
  sinuses, the airways), inside the MR's reach (above 0).

Needs SimpleITK, numpy and requests.
"""
import io
import json
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

RECORD = "https://zenodo.org/records/17486320/files/{}.zip"
SIZE = {"pituitary-tumor": 26706558487, "meningioma": 4517987493, "vestibular-schwannoma": 4457768009,
        "cerebrovascular-disease": 4376630363}  # bytes, as the record lists them for version 1
_zips = {}


def archive(population: str) -> tuple[Remote, zipfile.ZipFile]:
    if population not in _zips:
        remote = Remote(RECORD.format(population))
        assert remote.size == SIZE[population], f"{population}.zip is not version 1's"
        _zips[population] = remote, zipfile.ZipFile(io.BufferedReader(remote, 1 << 16))
    return _zips[population]


def patients() -> list[str]:
    out = set()
    for population in SIZE:
        for name in archive(population)[1].namelist():
            parts = name.split("/")
            if parts[0] == population and len(parts) == 3 and parts[2] == "CE-T1W.nii.gz":
                out.add(f"{population}-{parts[1]}")
    return sorted(out)


def member(raw: Path, population: str, path: str) -> sitk.Image:
    target = raw / path
    if not target.exists():
        remote, zf = archive(population)
        info = zf.getinfo(path)
        remote.seek(info.header_offset)
        n, m = struct.unpack("<HH", remote.read(30)[26:])
        remote.seek(info.header_offset + 30 + n + m)
        data = remote.read(info.compress_size)
        data = zlib.decompress(data, -15) if info.compress_type == zipfile.ZIP_DEFLATED else data
        assert len(data) == info.file_size and zlib.crc32(data) == info.CRC, path
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        part.write_bytes(data)
        part.rename(target)
    return sitk.ReadImage(str(target))


def head(ct: sitk.Image, mr: sitk.Image) -> sitk.Image:
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(ct > -500), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(ct)
    return sitk.Cast(filled * (mr > 0), sitk.sitkUInt8)


if sys.argv[1] == "--pool":
    for patient in patients():
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    population, sub = case.rsplit("-sub-", 1)
    mr, ct = (member(raw, population, f"{population}/sub-{sub}/{name}.nii.gz") for name in ("CE-T1W", "CT-BRAIN"))
    assert mr.GetSize() == ct.GetSize(), case
    assert np.allclose(mr.GetSpacing(), ct.GetSpacing()) and np.allclose(mr.GetOrigin(), ct.GetOrigin(), atol=1e-3), case
    assert np.allclose(mr.GetDirection(), ct.GetDirection(), atol=1e-5), case
    mr.CopyInformation(ct)
    mask = head(ct, mr)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for item, file in ((mr, "mr"), (ct, "ct"), (mask, "mask")):
        sitk.WriteImage(item, str(folder / f"{file}.nii.gz"), True)
    inside = sitk.GetArrayViewFromImage(mask) > 0
    values = sitk.GetArrayViewFromImage(ct)
    print(case, ct.GetSize(), [round(s, 3) for s in ct.GetSpacing()], f"mask {inside.sum() * np.prod(ct.GetSpacing()) / 1e6:.2f} L,",
          f"ct median {np.median(values[inside]):.0f} HU, ct min {values.min():.0f}", flush=True)
