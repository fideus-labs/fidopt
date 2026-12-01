"""TrackRAD2025 (huggingface.co/datasets/LMUK-RADONC-PHYS-RES/TrackRAD2025 at the revision below, CC BY-NC 4.0): one
folder a patient, two frames of the sagittal cine MR sequence with the tracking target drawn on each.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW keeps the provider's files under their own paths; a file already there is not fetched again. Needs SimpleITK, numpy
and requests.

A patient's <patient>_frames.mha and <patient>_labels.mha hold the sequence and the target mask of each frame, as a
3D image whose first axis counts the frames (checked: <patient>_first_label.mha is that axis's first slice). Some
frames carry no mask and are not used.

- fixed.nii.gz, fixed_labels.nii.gz: the first frame that has a mask.
- moving.nii.gz, moving_labels.nii.gz: the frame whose target lies farthest from the fixed one's, centre of mass to
  centre of mass (the earliest when several do). The choice reads the masks only, never a method's result: it is the
  widest motion of the target the sequence holds, most often the other end of the breathing cycle.

The pool holds the patients of the provider's three labelled sets whose target moves by MOTION mm or more between those
two frames: 19 of the 30 of the final-testing set, 36 of the 50 of the training set, 4 of the 8 of the pre-testing
set. In the others the target stays where it is (breath held, or a site that does not breathe): their two frames
overlap at 0.8 or more before any registration, at 1.00 for one, and a registration has nothing to recover. This too
reads the masks only: each patient's <patient>_labels.mha (under 100 kB), kept in a scratch folder in OUT until the
pool is listed.

Orientation. The provider's header gives it: an identity direction in ITK's frame, so the two axes of a frame run to
the patient's back and to the head, and the anatomy agrees on the twenty patients built (spine on the side of the
larger first coordinate, lungs above the liver along the second). A frame is written with its rows reversed, so that
a viewer that draws the rows downwards shows the patient upright, the front on the left: pixel (i, j) of a frame is
the provider's (i, last - j), and its coordinates are in mm to the back and to the feet. Nothing else changes: the
provider's 1 mm pixels and 16-bit values stay.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import requests
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

REVISION = "7ba07235c3d0ed3f0c37045aaa94cff019ef83cc"
REPOSITORY = "https://huggingface.co/{}datasets/LMUK-RADONC-PHYS-RES/TrackRAD2025/{}/" + REVISION + "/{}"
MOTION = 5  # mm the target must move for its patient to enter the pool
SETS = {"testing": "trackrad2025_labeled_testing_data", "training": "trackrad2025_labeled_training_data",
        "pre-testing": "trackrad2025_labeled_pre-testing_data"}


def patients(part: str) -> list[str]:
    listing = requests.get(REPOSITORY.format("api/", "tree", SETS[part]), timeout=300).json()
    return sorted(Path(entry["path"]).name for entry in listing if entry["type"] == "directory")


def fetch(raw: Path, path: str) -> sitk.Image:
    target = raw / path
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        remote = Remote(REPOSITORY.format("", "resolve", path))
        part = target.with_name(target.name + ".part")
        part.write_bytes(remote.read(remote.size))
        part.rename(target)
    return sitk.ReadImage(str(target))


def frame(volume: sitk.Image, index: int) -> sitk.Image:
    """Frame ``index`` as a 2D image, rows reversed (see Orientation)."""
    values = sitk.GetArrayViewFromImage(volume)[:, :, index]  # rows along the provider's third axis, towards the head
    out = sitk.GetImageFromArray(np.ascontiguousarray(values[::-1]))
    (_, dy, dz), (_, y0, z0) = volume.GetSpacing(), volume.GetOrigin()
    out.SetSpacing((dy, dz))
    out.SetOrigin((y0, -(z0 + (values.shape[0] - 1) * dz)))
    return out


def pair(labels: sitk.Image) -> tuple[dict[str, int], float, int]:
    """The two frames of a patient, how far the target moves between them (mm), and how many frames have a mask."""
    target = sitk.GetArrayViewFromImage(labels)
    drawn = np.flatnonzero(target.any(axis=(0, 1)))
    centres = np.array([np.argwhere(target[:, :, t]).mean(0) * labels.GetSpacing()[:0:-1] for t in drawn])  # mm
    away = np.linalg.norm(centres - centres[0], axis=1)
    return {"fixed": int(drawn[0]), "moving": int(drawn[away.argmax()])}, float(away.max()), len(drawn)


if sys.argv[1] == "--pool":
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".labels") as scratch:
        for part, folder in SETS.items():
            for patient in patients(part):
                if pair(fetch(Path(scratch), f"{folder}/{patient}/targets/{patient}_labels.mha"))[1] >= MOTION:
                    (out / patient).mkdir(exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
where = {patient: folder for part, folder in SETS.items() for patient in patients(part)}
for case in sys.argv[3:] or info["cases"] + info["development"]:
    root = f"{where[case]}/{case}"
    frames, labels, first = (fetch(raw, f"{root}/{name}.mha") for name in (f"images/{case}_frames", f"targets/{case}_labels", f"targets/{case}_first_label"))
    target = sitk.GetArrayViewFromImage(labels)
    assert frames.GetSize() == labels.GetSize() and frames.GetDirection() == labels.GetDirection() == tuple(np.eye(3).ravel()), case
    assert set(np.unique(target)) <= {0, 1} and np.array_equal(target[:, :, :1], sitk.GetArrayViewFromImage(first)), case
    chosen, away, drawn = pair(labels)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    for side, index in chosen.items():
        sitk.WriteImage(frame(frames, index), str(folder / f"{side}.nii.gz"), True)
        sitk.WriteImage(frame(labels, index), str(folder / f"{side}_labels.nii.gz"), True)
    a, b = (target[:, :, t] > 0 for t in chosen.values())
    print(case, frames.GetSize()[1:], f"{frames.GetSpacing()[1]:g} mm,", f"{drawn} of {frames.GetSize()[0]} frames with a mask,",
          f"frames {chosen['fixed']} and {chosen['moving']}, the target {away:.1f} mm away, Dice {2 * (a & b).sum() / (a.sum() + b.sum()):.2f}", flush=True)
