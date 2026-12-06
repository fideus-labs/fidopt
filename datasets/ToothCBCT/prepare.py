"""STS-3D-Tooth: one folder a pair of patients, from the 22 labelled dental CBCT crops of STS-Tooth (Wang et al.,
Scientific Data 2025; zenodo.org/records/10597292, the archive's folder SD-Tooth/STS-3D-Tooth/ROI/Labeled).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the teeth by number

That folder is read from the Hugging Face copy of the archive's 3D part (huggingface.co/datasets/MedOtter/STS-3D-Tooth,
ROI/Labeled, revision 2d1fdf3; the archive is one zip cut into 15 parts, 32 GB), not gated, no account: its 44 files are
the archive's byte for byte, their sizes and CRC-32 matching the archive's central directory (checked on 2026-10-11). A
crop's image and mask are downloaded once to RAW/Image/ROI_L_<nnn>.nii.gz and RAW/Mask/ROI_L_<nnn>.nii.gz and checked
against the SHA-256 the repository's tree gives at that revision. The pool is the 11 pairs below. Needs SimpleITK, numpy
and requests.

Each crop is one patient's scan of part of the jaws, 80 x 80 x 60 mm (40 x 40 x 60 mm for ROI_L_009 and ROI_L_017),
on 512 x 512 x 400 voxels. Most hold the teeth of one side, upper and lower; three hold teeth of both sides: the
whole arch (ROI_L_008, ROI_L_019) or the front teeth (ROI_L_017). The side (SIDES) was read from the course of the
teeth in the image: along one side the arch runs forward towards the midline, so the teeth's x and y in the world
(LPS) frame correlate negatively on the right side (-0.58 to -0.88) and positively on the left (+0.65 to +0.87;
ROI_L_001, a few molars, +0.25). TotalSegmentator's tooth numbers give the same side on every crop (its majority on
the two that hold molars only, ROI_L_007 and ROI_L_009). A pair joins two crops of one side, so that the two show the
same teeth and no image is mirrored: the crops of a side are put in the order of sha256("2026:ToothCBCT:ROI_L_<nnn>")
and paired two by two in that order, the first fixed; so are the three of both sides; the two left over (ROI_L_019,
of both sides, and ROI_L_006, of the right side) make the eleventh pair. A case is named <fixed>_<moving> by the
crops' numbers. Each crop enters one pair only.

The image is copied as it is (fixed_CBCT.nii.gz, moving_CBCT.nii.gz). Of the mask only label 1, the teeth (every
tooth one label), is kept (fixed_teeth.nii.gz, moving_teeth.nii.gz). Its other values are no anatomy: on 12 masks the
top slice painted whole (2, or 4 on ROI_L_001), on ROI_L_017 the edge row and column of every slice (2, where its
image holds 2 too). Label 1 itself is painted over slices 217 and 218 of ROI_L_001 (every voxel) and over slice 225
of ROI_L_017 (36,386 voxels of soft tissue and air): there it keeps only what is teeth in the nearest slice below or
above (PAINTED; no other slice of the 22 masks holds more than 2,100 voxels outside the teeth of both its neighbours).
The specks of the masks (up to 14,863 components under 1 mm3, about 1 % of the teeth at most) are kept.

The network's labels are TotalSegmentator's (task teeth, open, Apache-2.0 weights) on each image, made by its KonfAI app
through ../segment.py at its CHAINED_REVISION (fixed_labels.nii.gz, moving_labels.nii.gz). The task crops the image to
the teeth another task finds, so this step needs the KonfAI release after 1.8.8. --labels keeps its 32 teeth, each
renumbered to its FDI number (its labels 11 to 42 are the teeth 11 to 18, 21 to 28, 31 to 38 and 41 to 48), and drops
the rest (jaw bones, canals, sinuses, pharynx, pulps, crowns, bridges, implants): fixed_fdi.nii.gz and
moving_fdi.nii.gz. It then writes one landmark pair a tooth that both images hold with at least 0.05 cm3, in the order
of the FDI numbers: the centroid of its voxels in mm (LPS), fixed_landmarks.csv and moving_landmarks.csv. A smaller
piece is a tooth cut by the field or stray voxels (a lower incisor is about 0.2 cm3). Last, each image's teeth and
numbered teeth are cut to the other image's round field (the circle inscribed in its slices; outside it lies -1000, or
the constant 2 above), carried through the case's starting transform, alignment/<case>.tfm, which fidopt build computes
from the images alone: so that the two maps hold only teeth that both scans show. A case whose transform is not there
yet is left uncut: build it once, run --labels again, and build again (the transform is kept).
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

REVISION = "2d1fdf36e225261de5d60830579c0ca16fd499f5"
REPO = "datasets/MedOtter/STS-3D-Tooth"
SIDES = {"right": ["002", "003", "004", "005", "006", "012", "014", "015", "022"],
         "left": ["001", "007", "009", "010", "011", "013", "016", "018", "020", "021"],
         "both": ["008", "017", "019"]}
PAINTED = {"001": [217, 218], "017": [225]}  # slices (z index) where label 1 is painted beyond the teeth
FDI = {k: 10 * (1 + (k - 11) // 8) + 1 + (k - 11) % 8 for k in range(11, 43)}  # task teeth's label -> FDI number


def field_of_view(path: Path) -> sitk.Image:
    """The scan's round field on an image's grid: the circle inscribed in each slice."""
    reader = sitk.ImageFileReader()
    reader.SetFileName(str(path))
    reader.ReadImageInformation()
    nx, ny, nz = reader.GetSize()
    j, i = np.mgrid[0:ny, 0:nx]
    disc = np.hypot(i - (nx - 1) / 2, j - (ny - 1) / 2) <= nx / 2
    field = sitk.GetImageFromArray(np.repeat(disc[None].astype(np.uint8), nz, 0))
    field.SetOrigin(reader.GetOrigin()), field.SetSpacing(reader.GetSpacing()), field.SetDirection(reader.GetDirection())
    return field


if sys.argv[1] == "--labels":
    import segment
    out, cases = segment.labels(Path(__file__).resolve().parent, "teeth",
                                {"fixed": "fixed_CBCT.nii.gz", "moving": "moving_CBCT.nii.gz"}, revision=segment.CHAINED_REVISION)
    for case in cases:
        folder, centres = out / case, []
        for side in ("fixed", "moving"):
            labels = sitk.ReadImage(str(folder / f"{side}_labels.nii.gz"))
            teeth = sitk.Cast(sitk.ChangeLabel(labels, {k: FDI.get(k, 0) for k in range(1, 78)}), sitk.sitkUInt8)
            sitk.WriteImage(teeth, str(folder / f"{side}_fdi.nii.gz"), True)
            shapes = sitk.LabelShapeStatisticsImageFilter()
            shapes.Execute(teeth)
            centres.append({k: shapes.GetCentroid(k) for k in shapes.GetLabels() if shapes.GetPhysicalSize(k) >= 50})
        both = sorted(centres[0].keys() & centres[1].keys())
        for side, points in zip(("fixed", "moving"), centres):
            np.savetxt(folder / f"{side}_landmarks.csv", np.array([points[k] for k in both]), fmt="%.17g", delimiter=",")
        start = Path(__file__).with_name("alignment") / f"{case}.tfm"
        if not start.exists():
            print(case, "teeth:", both, "| not cut: no starting transform yet", flush=True)
            continue
        transform = sitk.ReadTransform(str(start))
        cut = []
        for side, other, through in (("fixed", "moving", transform), ("moving", "fixed", transform.GetInverse())):
            for name in (f"{side}_teeth.nii.gz", f"{side}_fdi.nii.gz"):
                labels = sitk.ReadImage(str(folder / name))
                inside = sitk.Resample(field_of_view(folder / f"{other}_CBCT.nii.gz"), labels, through, sitk.sitkNearestNeighbor, 0)
                kept = sitk.Mask(labels, inside)
                if name.endswith("teeth.nii.gz"):
                    total = sitk.GetArrayViewFromImage(labels).astype(bool).sum()
                    cut.append(f"{side} {100 * (1 - sitk.GetArrayViewFromImage(kept).astype(bool).sum() / total):.0f} %")
                sitk.WriteImage(kept, str(folder / name), True)
        print(case, "teeth:", both, "| teeth cut to the other field:", ", ".join(cut), flush=True)
    sys.exit()


def order(crops: list[str]) -> list[str]:
    return sorted(crops, key=lambda crop: hashlib.sha256(f"2026:ToothCBCT:ROI_L_{crop}".encode()).hexdigest())


def tree() -> dict[str, str]:
    """The SHA-256 of each file of ROI/Labeled at REVISION, by its path there (Image/ROI_L_001.nii.gz)."""
    reply = _session().get(f"https://huggingface.co/api/{REPO}/tree/{REVISION}/ROI/Labeled?recursive=true", timeout=300)
    reply.raise_for_status()
    return {x["path"].removeprefix("ROI/Labeled/"): x["lfs"]["oid"] for x in reply.json() if x["type"] == "file"}


def fetch(raw: Path, member: str, files: dict[str, str]) -> Path:
    """RAW/<member>, downloaded once, checked against its SHA-256."""
    path = raw / member
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part, url = path.with_name(path.name + ".part"), f"https://huggingface.co/{REPO}/resolve/{REVISION}/ROI/Labeled/{member}"
        with _session().get(url, stream=True, timeout=600) as reply, part.open("wb") as out:
            reply.raise_for_status()
            for chunk in reply.iter_content(1 << 22):
                out.write(chunk)
        part.replace(path)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != files[member]:
            raise OSError(f"{path}: not the file pinned")
    return path


def teeth(mask: sitk.Image, painted: list[int]) -> sitk.Image:
    """Label 1; on a painted slice, only what is teeth in the nearest unpainted slice below or above."""
    array = sitk.GetArrayFromImage(mask) == 1  # z, y, x
    for z in painted:
        below = max(k for k in range(z) if k not in painted)
        above = min(k for k in range(z + 1, len(array)) if k not in painted)
        array[z] &= array[below] | array[above]
    out = sitk.GetImageFromArray(array.astype(np.uint8))
    out.CopyInformation(mask)
    return out


pairs, left_over = [], []
for crops in SIDES.values():
    crops = order(crops)
    pairs += zip(crops[::2], crops[1::2])
    left_over += crops[len(crops) // 2 * 2:]
pairs.append(tuple(order(left_over)))
pairs = {f"{fixed}_{moving}": (fixed, moving) for fixed, moving in pairs}
if sys.argv[1] == "--pool":
    for name in pairs:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
files = tree()
for name in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    for side, crop in zip(("fixed", "moving"), pairs[name]):
        shutil.copyfile(fetch(raw, f"Image/ROI_L_{crop}.nii.gz", files), folder / f"{side}_CBCT.nii.gz")
        mask = sitk.ReadImage(str(fetch(raw, f"Mask/ROI_L_{crop}.nii.gz", files)))
        sitk.WriteImage(teeth(mask, PAINTED.get(crop, [])), str(folder / f"{side}_teeth.nii.gz"), True)
    print(name, flush=True)
