"""TopCoW 2024, MR angiography to CT angiography: one folder a patient, from the training release
(TopCoW2024_Data_Release.zip of zenodo.org/records/15692630, 10,512,833,650 bytes, md5
d248a932166316c6c906644b22296d6c), read by HTTP ranges: only the members of the cases asked for are fetched, each
checked against the size and CRC-32 pinned in source.json for the descriptor's cases, against the archive's own CRC-32
for any other.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --register RAW CASE ...   how transforms/<case>.tfm was made (not to run again, see below)
    python prepare.py --check RAW CASE ...      the vessel labels' Dice through the transform kept

RAW keeps the members fetched (a member already there is not fetched again). A case is named topcow_<patient id>, as
the release numbers its patients; the pool is the release's 125 labelled training patients (imagesTr), from the
archive's member list. In each case folder of OUT, both on the MRA's grid:

- MRA.nii.gz: the time-of-flight MR angiography (topcow_mr_<id>_0000.nii.gz) as delivered, byte for byte.
- CTA.nii.gz: the CT angiography of the same patient (topcow_ct_<id>_0000.nii.gz), brought onto the MRA's grid
  through transforms/<case>.tfm in one linear resampling, -1024 past its own grid, rounded to whole Hounsfield units
  (int16).
- mask.nii.gz: the head where both images hold data: the resampled CTA above -500 HU, its largest connected part,
  the holes of each axial slice filled, inside the CTA's own grid.

The release registers nothing: the two are separate examinations on separate scanners, their frames up to 1.5 m
apart. transforms/<case>.tfm maps a point of the MRA to the point of the CTA that shows it (ITK's convention), one
rigid transform: --register computes it as fidopt computes an "elastix-rigid" start (fidopt.build: elastix on Mattes
mutual information inside each image's body, on images reduced to at most 512 voxels an axis, from a few starts, the
best kept), from the intensities alone, no vessel label used. It is not run again by a build: a second run need not
give the same digits. A case of the pool with no transform kept (none of the descriptor's) is registered so when it
is prepared.

--check reads the release's circle-of-Willis labels of both images (cow_seg_labelsTr), drawn by people, carries the
CTA's through the transform kept (nearest neighbour), and prints the Dice of each class both hold and their mean,
with and without the internal carotids, which the two images do not label over the same length. Needs numpy, scipy
and SimpleITK, and requests; --register, and a case with no transform kept, also the repository's fidopt.
"""
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_fill_holes

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).resolve().parent
PIN = json.loads((HERE / "source.json").read_text())
MEMBERS = {"MRA": "imagesTr/topcow_mr_{}_0000.nii.gz", "CTA": "imagesTr/topcow_ct_{}_0000.nii.gz",
           "MRA_cow": "cow_seg_labelsTr/topcow_mr_{}.nii.gz", "CTA_cow": "cow_seg_labelsTr/topcow_ct_{}.nii.gz"}
_archive = None


def archive():
    global _archive
    if _archive is None:
        _archive = open_zip(PIN["archive"]["url"])
        if _archive.fp.raw.size != PIN["archive"]["size"]:
            raise OSError("The archive's size differs from the pinned release")
    return _archive


def fetch(raw: Path, case: str, kind: str) -> Path:
    """One member of the release for a case, fetched once into RAW and checked against its pinned size and CRC-32, or
    the archive's own for a case source.json does not pin."""
    name = "TopCoW2024_Data_Release/" + MEMBERS[kind].format(case.split("_")[1])
    path = raw / name
    if name in PIN["members"]:
        size, crc = PIN["members"][name]
    else:
        member = archive().getinfo(name)
        size, crc = member.file_size, member.CRC
    if not path.exists():
        member = archive().getinfo(name)
        if (member.file_size, member.CRC) != (size, crc):
            raise OSError(f"{name}: the member differs from source.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(archive().read(name))  # zipfile checks the CRC-32
        part.rename(path)
    if path.stat().st_size != size or zlib.crc32(path.read_bytes()) != crc:
        raise OSError(f"{path}: differs from source.json")
    return path


def head(ct: sitk.Image, inside: sitk.Image) -> sitk.Image:
    """The resampled CTA above -500 HU inside its own grid, its largest part, each axial slice's holes filled."""
    mask = sitk.RelabelComponent(sitk.ConnectedComponent((ct > -500) & inside), sortByObjectSize=True) == 1
    filled = sitk.GetImageFromArray(np.stack([binary_fill_holes(s) for s in sitk.GetArrayViewFromImage(mask) > 0]).astype(np.uint8))
    filled.CopyInformation(mask)
    return filled & inside


def onto(image: sitk.Image, grid: sitk.Image, transform: sitk.Transform, how=sitk.sitkLinear, default=-1024.0) -> sitk.Image:
    return sitk.Resample(image, grid, transform, how, default, image.GetPixelID() if how == sitk.sitkNearestNeighbor else sitk.sitkFloat32)


def register(raw: Path, case: str) -> sitk.Transform:
    from fidopt.build import _elastix_alignment
    return _elastix_alignment(fetch(raw, case, "MRA"), fetch(raw, case, "CTA"), "elastix-rigid", ["mr", "ct"])


def prepare(raw: Path, out: Path, case: str) -> None:
    path = fetch(raw, case, "MRA")
    mra, cta = sitk.ReadImage(str(path)), sitk.ReadImage(str(fetch(raw, case, "CTA")), sitk.sitkFloat32)
    kept = HERE / "transforms" / f"{case}.tfm"
    transform = sitk.ReadTransform(str(kept)) if kept.exists() else register(raw, case)
    ones = sitk.Image(cta.GetSize(), sitk.sitkUInt8) + 1
    ones.CopyInformation(cta)
    target = onto(cta, mra, transform)
    mask = head(target, onto(ones, mra, transform, sitk.sitkNearestNeighbor, 0))
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "MRA.nii.gz").write_bytes(path.read_bytes())
    sitk.WriteImage(sitk.Cast(sitk.Round(target), sitk.sitkInt16), str(folder / "CTA.nii.gz"), True)
    sitk.WriteImage(sitk.Cast(mask, sitk.sitkUInt8), str(folder / "mask.nii.gz"), True)
    inside = sitk.GetArrayViewFromImage(target)[sitk.GetArrayViewFromImage(mask) > 0]
    print(case, f"mask {inside.size * np.prod(mra.GetSpacing()) / 1e6:.2f} L, CTA in it: median {np.median(inside):.0f} HU", flush=True)


def check(raw: Path, case: str) -> None:
    mra, cta = sitk.ReadImage(str(fetch(raw, case, "MRA_cow"))), sitk.ReadImage(str(fetch(raw, case, "CTA_cow")))
    fixed = sitk.GetArrayFromImage(mra)
    moving = sitk.GetArrayFromImage(onto(cta, mra, sitk.ReadTransform(str(HERE / "transforms" / f"{case}.tfm")), sitk.sitkNearestNeighbor, 0))
    dice = {int(k): 2 * ((fixed == k) & (moving == k)).sum() / ((fixed == k).sum() + (moving == k).sum())
            for k in set(np.unique(fixed)) & set(np.unique(moving)) - {0}}
    without = [v for k, v in dice.items() if k not in (4, 6)]  # 4, 6: the internal carotids
    print(case, f"mean Dice {np.mean(without):.3f} over {len(without)} classes, {np.mean(list(dice.values())):.3f} with the carotids", flush=True)


if __name__ == "__main__":
    info = json.loads((HERE / "dataset.json").read_text())
    if sys.argv[1] == "--pool":
        for item in archive().namelist():
            if match := re.fullmatch(r"TopCoW2024_Data_Release/imagesTr/topcow_mr_(\d{3})_0000\.nii\.gz", item):
                (Path(sys.argv[2]) / f"topcow_{match[1]}").mkdir(parents=True, exist_ok=True)
    elif sys.argv[1] == "--register":
        (HERE / "transforms").mkdir(exist_ok=True)
        for case in sys.argv[3:]:
            transform = register(Path(sys.argv[2]), case)
            sitk.WriteTransform(transform, str(HERE / "transforms" / f"{case}.tfm"))
            print(case, np.round(transform.GetParameters(), 4).tolist(), flush=True)
    elif sys.argv[1] == "--check":
        for case in sys.argv[3:]:
            check(Path(sys.argv[2]), case)
    else:
        for case in sys.argv[3:] or info["cases"] + info["development"]:
            prepare(Path(sys.argv[1]), Path(sys.argv[2]), case)
