"""Brain/MINDS marmoset MRI NA216 and eNA91 (datasets.brainminds.jp/brainminds/MRI-NA216 at the commit below,
CC BY 4.0): one folder an animal, its in vivo and its ex vivo T2-weighted image with the provider's 52-region label
map of each.

    python prepare.py --pool OUT          one empty folder a case, for fidopt draw
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

RAW keeps the files as downloaded, under the repository's own paths; a file already there is not fetched again. The
repository is a git-annex one: a path at raw/commit/<commit> answers the annexed file's key, which names its size and
MD5, and media/commit/<commit> the file itself, checked against that key. Needs SimpleITK, numpy and requests.

A case is an animal that has the four files: the ex vivo file names give the in vivo number (T2WI_ex004_i031.nii.gz
is animal 031 of invivo/), so the case is named i031__ex004. 28 animals have them; one is left out (MIRRORED).

- fixed.nii.gz, moving.nii.gz: invivo/i_T2WI and exvivo/e_T2WI, as delivered.
- fixed_labels.nii.gz: invivo/i_Label052, on its image's grid as delivered, written as 8-bit integers.
- moving_labels.nii.gz: exvivo/e_Label052. The provider gives it on a larger grid than its image: it is placed by its
  position in the world, each image voxel taking the nearest of the map's (the labelled volume may not change by more
  than 5%), and its hemisphere numbers are swapped (k <-> k + 52), for the reason below.

Left and right. One legend (Label052.txt, the same file in both folders) numbers the left regions 1 to 52 and the
right ones 53 to 104. Under the files' own headers the in vivo maps hold 1 to 52 on the animal's left and the ex vivo
maps hold them on its right, in every animal and in the provider's two standard brains (NA216, eNA91). The two images
of an animal do agree under their headers: an affine refined on mutual information from a rotation ends better than
from a reflection in 20 of the 21 animals tried. So the ex vivo numbers are the ones swapped here, and a number then
names the same hemisphere in both maps, the left one being the left of the in vivo header (the scan of the living
animal, whose position in the scanner is known; a dissected brain has none). Nothing in the provider's pages says
which side is the animal's true left: the names say left and right as the in vivo files do.

MIRRORED: in i134__ex022 the reflection wins, and clearly (mutual information 0.68 against 0.52): its ex vivo image
is the mirror of its in vivo one under the headers, so no rotation pairs them. It is not in the pool.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

COMMIT = "712ba782ab0dbd51c60f85a0bd43e6fa221c5f05"
LISTING = f"https://datasets.brainminds.jp/api/v1/repos/brainminds/MRI-NA216/contents/{{}}?ref={COMMIT}"
FILE = f"https://datasets.brainminds.jp/brainminds/MRI-NA216/{{}}/commit/{COMMIT}/{{}}"
MIRRORED = {"i134__ex022"}
HALF = 52  # regions a hemisphere: k on the left, k + 52 on the right


def names(folder: str) -> set[str]:
    return {entry["name"] for entry in requests.get(LISTING.format(folder), timeout=300).json()}


def pool() -> dict[str, dict[str, str]]:
    """{case: its four files}, for the animals that have them all."""
    held = {folder: names(folder) for folder in ("exvivo/e_Label052", "exvivo/e_T2WI", "invivo/i_Label052", "invivo/i_T2WI")}
    out = {}
    for name in sorted(held["exvivo/e_Label052"]):
        if found := re.fullmatch(r"Label052_(ex\d+)_i(\d+)\.nii\.gz", name):
            ex, number = found.groups()
            files = {"fixed": f"invivo/i_T2WI/T2WI_{number}.nii.gz", "fixed_labels": f"invivo/i_Label052/Label052_{number}.nii.gz",
                     "moving": f"exvivo/e_T2WI/T2WI_{ex}_i{number}.nii.gz", "moving_labels": f"exvivo/e_Label052/{name}"}
            if all(Path(path).name in held[str(Path(path).parent)] for path in files.values()) and f"i{number}__{ex}" not in MIRRORED:
                out[f"i{number}__{ex}"] = files
    return out


def fetch(raw: Path, path: str) -> Path:
    """raw/<path>, the repository's file, its size and MD5 those of its annex key."""
    target = raw / path
    size, md5 = re.search(r"MD5E-s(\d+)--([0-9a-f]{32})", requests.get(FILE.format("raw", path), timeout=300).text).groups()
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        remote = Remote(FILE.format("media", path))
        part = target.with_name(target.name + ".part")
        part.write_bytes(remote.read(remote.size))
        part.rename(target)
    if target.stat().st_size != int(size) or hashlib.md5(target.read_bytes()).hexdigest() != md5:
        raise SystemExit(f"{path}: not the file of its annex key")
    return target


def sides_x(labels: sitk.Image) -> tuple[float, float]:
    """The mean LPS x, in mm, of the voxels numbered as the left regions, and of those numbered as the right ones."""
    values = sitk.GetArrayViewFromImage(labels)
    index = np.argwhere(values > 0)[::50]
    x = np.array([labels.TransformIndexToPhysicalPoint(i[::-1].tolist())[0] for i in index])
    left = values[tuple(index.T)] <= HALF
    return float(x[left].mean()), float(x[~left].mean())


def whole(path: Path) -> sitk.Image:
    """A label map stored as floats, as 8-bit integers once every value is a whole number from 0 to 104."""
    labels = sitk.ReadImage(str(path))
    values = sitk.GetArrayViewFromImage(labels)
    if not (np.array_equal(values, np.round(values)) and values.min() == 0 and values.max() <= 2 * HALF):
        raise SystemExit(f"{path.name}: values other than 0 to {2 * HALF}")
    return sitk.Cast(labels, sitk.sitkUInt8)


if sys.argv[1] == "--pool":
    for case in pool():
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out, cases = Path(sys.argv[1]), Path(sys.argv[2]), pool()
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder, files = out / case, {key: fetch(raw, path) for key, path in cases[case].items()}
    folder.mkdir(parents=True, exist_ok=True)
    said = []
    for side in ("fixed", "moving"):
        (folder / f"{side}.nii.gz").write_bytes(files[side].read_bytes())
        image, labels = sitk.ReadImage(str(files[side])), whole(files[f"{side}_labels"])
        ml = np.count_nonzero(sitk.GetArrayViewFromImage(labels)) * np.prod(labels.GetSpacing())
        if side == "moving":  # onto its image's grid, then its hemisphere numbers swapped
            labels = sitk.Resample(labels, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            values = sitk.GetArrayFromImage(labels)
            swapped = sitk.GetImageFromArray(np.where(values == 0, 0, (values + HALF - 1) % (2 * HALF) + 1).astype(np.uint8))
            swapped.CopyInformation(labels)
            labels = swapped
        elif not all(np.allclose(a, b, atol=1e-4) for a, b in ((labels.GetSize(), image.GetSize()), (labels.GetSpacing(), image.GetSpacing()),
                                                               (labels.GetOrigin(), image.GetOrigin()), (labels.GetDirection(), image.GetDirection()))):
            raise SystemExit(f"{case}: the in vivo label map is not on its image's grid")
        kept = np.count_nonzero(sitk.GetArrayViewFromImage(labels)) * np.prod(labels.GetSpacing()) / ml
        left, right = sides_x(labels)
        if not 0.95 < kept < 1.05 or left <= right:
            raise SystemExit(f"{case}: {side} labels, {kept:.3f} of the labelled volume kept, left regions at x = {left:.1f} mm, right ones at {right:.1f} mm")
        sitk.WriteImage(labels, str(folder / f"{side}_labels.nii.gz"), True)
        said.append(f"{side} {image.GetSize()} at {np.round(image.GetSpacing(), 3).tolist()} mm, {len(np.unique(sitk.GetArrayViewFromImage(labels))) - 1} regions, "
                    f"left at {left:+.1f} and right at {right:+.1f} mm, {kept:.3f} of the labelled volume kept")
    print(case, *said, sep="\n  ", flush=True)
