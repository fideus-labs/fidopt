"""QUADRA_HC test-retest whole-body CT: one folder a subject, from the Zenodo archive (QUADRA_HC.zip of
zenodo.org/records/16686025, 20,184,928,484 bytes, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Sixteen files a subject are read from the archive by HTTP ranges into RAW, under the archive's own names (a file
already in RAW is not downloaded again), about 255 MB a subject, the two CTs nearly all of it; no PET file ever is:

    QUADRA_HC/Imaging Data/<s>/<session>/<s>_<session>_CT-AC.nii.gz                    the low-dose CT
    QUADRA_HC/Imaging Data/<s>/<session>/Segmentations/<s>_<session>_<group>.nii.gz    MOOSE's label files

<session> is Test and Retest, <group> one of GROUPS. The subjects are the descriptor's test and development
subjects, or the ones named (QUADRA_HC_008); the pool is every subject of the archive with a Test and a Retest CT,
listed from its members. Each is one healthy volunteer scanned twice on a Siemens Biograph Vision Quadra, weeks
apart. The Test CT is the fixed image, the Retest CT the moving one. In each case folder of OUT:

- fixed_CT.nii.gz, moving_CT.nii.gz: the CT in Hounsfield units as 16-bit integers (the files store whole numbers
  from -1024 to 3071 as 32-bit floats: checked here), cut to the box of what is denser than -500 HU (the body, the
  table and the head rest: the largest connected piece) and MARGIN voxels around it; the voxels kept and their
  positions are untouched.
- fixed_labels.nii.gz, moving_labels.nii.gz: MOOSE's seven files of anatomical structures put into one map, cut like
  the CT, each structure numbered by its file's first id here (GROUPS) plus its id in the file minus one, which are
  the descriptor's truth.labels (checked here on the highest id of each file). Where two files claim a voxel (under
  1% of a file's voxels) the file first in GROUPS keeps it.

Left out: Body-Composition (skeletal muscle, subcutaneous and visceral fat in a slab at the third lumbar vertebra:
its ends are where the tool cuts, not anatomy) and the PET. The pair is not moved here: fidopt build aligns it
(dataset.json, "alignment"). No subject is dropped. Needs SimpleITK and numpy, and requests.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).resolve().parent
URL = "https://zenodo.org/api/records/16686025/files/QUADRA_HC.zip/content"
SIZE = 20184928484
MARGIN = 10
# MOOSE's file -> (the id here of its structure 1, how many structures it names)
GROUPS = {"Organs": (1, 19), "Cardiac": (20, 13), "Digestive": (33, 4), "Muscles": (37, 10), "Peripheral-Bones": (47, 31),
          "Ribs": (78, 27), "Vertebrae": (105, 28)}


def member(subject: str, session: str, kind: str) -> str:
    folder = f"QUADRA_HC/Imaging Data/{subject}/{session}/"
    return folder + (f"{subject}_{session}_CT-AC.nii.gz" if kind == "CT" else f"Segmentations/{subject}_{session}_{kind}.nii.gz")


def pinned():
    archive = open_zip(URL)
    if archive.fp.raw.size != SIZE:
        raise SystemExit("QUADRA_HC.zip is not the archive pinned")
    return archive


def fetch(raw: Path, names: list[str]) -> None:
    missing = [n for n in names if not (raw / n).exists()]
    if missing:
        archive = pinned()
        for name in missing:
            (raw / name).parent.mkdir(parents=True, exist_ok=True)
            part = raw / (name + ".part")
            with archive.open(name) as stream, open(part, "wb") as target:
                shutil.copyfileobj(stream, target, 1 << 24)
            part.rename(raw / name)


def prepare(raw: Path, out: Path, subjects: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    assert max(first + count - 1 for first, count in GROUPS.values()) == max(map(int, info["truth"]["labels"])) == len(info["truth"]["labels"])
    for subject in subjects or info["cases"] + info["development"]:
        folder = out / subject
        folder.mkdir(parents=True, exist_ok=True)
        for side, session in (("fixed", "Test"), ("moving", "Retest")):
            fetch(raw, [member(subject, session, kind) for kind in ("CT", *GROUPS)])
            ct = sitk.ReadImage(str(raw / member(subject, session, "CT")))
            values = sitk.GetArrayFromImage(ct)
            assert (values == np.rint(values)).all() and values.min() >= -1024 and values.max() <= 3071, (subject, session)
            labels = np.zeros(values.shape, np.uint8)
            for group, (first, count) in GROUPS.items():
                image = sitk.ReadImage(str(raw / member(subject, session, group)))
                assert image.GetSize() == ct.GetSize() and np.allclose(image.GetOrigin(), ct.GetOrigin(), atol=1e-3) and \
                    np.allclose(image.GetSpacing(), ct.GetSpacing(), atol=1e-4) and np.allclose(image.GetDirection(), ct.GetDirection(), atol=1e-5), (subject, session, group)
                ids = sitk.GetArrayFromImage(image)
                assert ids.max() <= count, (subject, session, group, ids.max())
                free = (ids > 0) & (labels == 0)
                labels[free] = ids[free] + (first - 1)
            dense = sitk.RelabelComponent(sitk.ConnectedComponent(ct > -500)) == 1
            shape = sitk.LabelShapeStatisticsImageFilter()
            shape.Execute(dense)
            start, size = np.split(np.array(shape.GetBoundingBox(1)), 2)
            lo, hi = np.maximum(start - MARGIN, 0), np.minimum(start + size + MARGIN, ct.GetSize())
            for name, array in ((f"{side}_CT", values.astype(np.int16)), (f"{side}_labels", labels)):
                image = sitk.GetImageFromArray(array)
                image.CopyInformation(ct)
                sitk.WriteImage(image[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], str(folder / f"{name}.nii.gz"), True)
            print(subject, session, f"box {lo.tolist()} to {hi.tolist()} of {list(ct.GetSize())}", len(np.unique(labels)) - 1, "structures", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        names = set(pinned().namelist())
        for subject in {n.split("/")[2] for n in names if n.startswith("QUADRA_HC/Imaging Data/")}:
            if all(member(subject, session, "CT") in names for session in ("Test", "Retest")):
                (Path(sys.argv[2]) / subject).mkdir(parents=True, exist_ok=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
