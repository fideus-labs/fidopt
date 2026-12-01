"""Monash vis-fPET-fMRI (OpenNeuro ds003382), T1w to FDG-PET: one folder a subject, from the dataset's snapshot 1.5.0
on OpenNeuro (CC0), read file by file without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Three files a subject are downloaded into RAW, under the snapshot's own names (a file already in RAW is not downloaded
again; the dynamic PET, 0.7 GB a subject, and the list-mode data never are):

    sub-XX/anat/sub-XX_run-001_T1w.nii.gz                                    the T1w (MPRAGE, 1 mm), defaced
    sub-XX/pet/sub-XX_task-checkerboard_trc-18FFDG_rec-acstat_run-001_pet.nii.gz and .json
                                                     the attenuation-corrected static PET of the whole acquisition, Bq/mL

A case is a subject (sub-02); the pool is the snapshot's ten subjects (participants.tsv), listed from transforms/,
which holds one for each. Each is one session on one Siemens Biograph mMR, a PET/MR scanner that acquires both at
once: both NIfTI headers place the images in the scanner's frame. The head moves between the T1w, a snapshot in the
first 20 minutes, and the static PET, a mean over 90 to 95 minutes: transforms/<case>.tfm holds the rigid correction
the corpus computed once for that. In each case folder of OUT, all three on the T1w's grid:

- T1w.nii.gz: the T1w as delivered, byte for byte.
- PET.nii.gz: the static PET brought onto the T1w's grid through transforms/<case>.tfm, in one resampling by linear
  interpolation, 0 past its own grid; float32, in Bq/mL as delivered (the sidecar's units, checked here, like its
  single frame from the start of the acquisition).
- mask.nii.gz: the head where both images hold data: the T1w above a twentieth of its 99th percentile, its largest
  connected part, the holes of each slice of its third axis (axial) filled, where the T1w is not 0 (the provider set
  the face it removed to 0; the PET keeps it) and where the PET's nearest voxel through the transform is not 0.

A transform maps a point of the T1w to the point of the PET that shows it (ITK's convention): a rigid (Euler)
transform about the centre of the head mask. The corpus found it by registering the PET, brought onto the T1w's grid
in the scanner's frame by linear interpolation (the native PET's own space, so that its transform is the native
PET's), to the T1w, started from the scanner's frame (the identity), on Mattes mutual information (64 bins, a quarter
of the mask's voxels drawn with seed 2026) inside the head mask written here with the PET held in the scanner's
frame, over three levels (the images shrunk 4, 2 and 1 times and smoothed by 4, 2 and 1 mm), by regular-step gradient
descent (SimpleITK 2.5). Here the native PET is resampled once, through the transform. The registration is not run
again: a second run need not give the same digits.

No subject is dropped. Needs SimpleITK and numpy, and requests to read the files.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
SNAPSHOT = "https://openneuro.org/crn/datasets/ds003382/snapshots/1.5.0/files/"


def fetch(raw: Path, relative: str) -> Path:
    path = raw / relative
    if not path.exists():
        remote = Remote(SNAPSHOT + relative.replace("/", ":"))  # OpenNeuro names a file by its path, ':' for '/'
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(remote.read(remote.size))
        part.rename(path)
    return path


def head(image: sitk.Image) -> sitk.Image:
    level = float(np.percentile(sitk.GetArrayViewFromImage(image), 99)) / 20
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(image > level), sortByObjectSize=True) == 1
    slices = sitk.GetArrayFromImage(mask)  # one slice a row of the third axis; the grid is oblique, so not through JoinSeries
    filled = sitk.GetImageFromArray(np.stack([sitk.GetArrayFromImage(sitk.BinaryFillhole(sitk.GetImageFromArray(s))) for s in slices]))
    filled.CopyInformation(mask)
    return filled


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        pet_name = f"{name}/pet/{name}_task-checkerboard_trc-18FFDG_rec-acstat_run-001_pet"
        t1w_path, pet_path = fetch(raw, f"{name}/anat/{name}_run-001_T1w.nii.gz"), fetch(raw, f"{pet_name}.nii.gz")
        sidecar = json.loads(fetch(raw, f"{pet_name}.json").read_text())
        assert sidecar["Units"] == "Bq/ml" and sidecar["FrameTimesStart"] == [0] and len(sidecar["FrameDuration"]) == 1, name
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(t1w_path, folder / "T1w.nii.gz")
        t1w, pet = sitk.ReadImage(str(t1w_path), sitk.sitkFloat32), sitk.ReadImage(str(pet_path), sitk.sitkFloat32)
        transform = sitk.ReadTransform(str(HERE / "transforms" / f"{name}.tfm"))
        moved = sitk.Resample(pet, t1w, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        held = sitk.Resample(sitk.Cast(pet != 0, sitk.sitkUInt8), t1w, transform, sitk.sitkNearestNeighbor, 0)
        mask = sitk.Cast(head(t1w) & (t1w != 0) & held, sitk.sitkUInt8)
        sitk.WriteImage(moved, str(folder / "PET.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(moved)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, f"PET {pet.GetSize()} of {np.round(pet.GetSpacing(), 2).tolist()} mm, mask {inside.size * np.prod(t1w.GetSpacing()) / 1e6:.2f} L, "
              f"Bq/mL in it: median {np.median(inside):.0f}, 99.9th percentile {np.percentile(inside, 99.9):.0f}, max {inside.max():.0f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for transform in (HERE / "transforms").glob("*.tfm"):
            (Path(sys.argv[2]) / transform.stem).mkdir(parents=True, exist_ok=True)
        sys.exit()
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
