"""Paired 3T and 7T T1w MRI (UNC, Chen et al. 2023), 3T T1w to 7T T1w: one folder a subject, from the figshare record
of the dataset (item 23706033, version 2, in collection 6485272: doi.org/10.6084/m9.figshare.c.6485272, CC0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The record's dataset.zip (4,532,847,420 bytes, md5 dc0dc715a87f5227b3364ef577bf6c1a,
https://ndownloader.figshare.com/files/41605158, no account) holds, for each of the ten subjects, sub-01 to sub-10, the
pool, the defaced images of the 3T session (ses-1) and of the 7T session (ses-2) as dcm2niix converted them (Nifti/),
and the provider's alignment (Aligned/): the FSL FLIRT matrix of each image to the 7T T1w, and the images resampled
onto the 7T T1w's grid.
Three members a subject are read by HTTP ranges into RAW, under the archive's own names (a member already in RAW is
not read again, so RAW may also be the unpacked archive); the archive's size is checked against the one pinned (the MD5
is figshare's, not checked) and zipfile checks each member's CRC:

    dataset/Nifti/sub-XX/ses-1/anat/sub-XX_ses-1_T1w_defaced.nii.gz    the 3T T1w (MPRAGE, 0.8 mm)
    dataset/Nifti/sub-XX/ses-2/anat/sub-XX_ses-2_T1w_defaced.nii.gz    the 7T T1w (MP2RAGE, its denoised UNI image, 0.65 mm)
    dataset/Aligned/invol2refvol_sub-XX_3Tt1w_7Tt1w.txt                the FLIRT matrix of the first to the second

The cases are the descriptor's, or the ones named. In each case folder of OUT, all three on the 3T T1w's grid:

- T1w_3T.nii.gz: the 3T T1w as delivered, byte for byte.
- T1w_7T.nii.gz: the 7T T1w through the provider's FLIRT matrix, read the other way than the provider's own resampling
  (the 3T T1w onto the 7T grid, Aligned/sub-XX/ses-1/anat/sub-XX_ses-1_T1w_defaced_registered.nii.gz): at each voxel of
  the 3T grid, the 7T T1w by linear interpolation at the point the matrix sends it to, 0 past its field; float32. The
  matrix maps FSL coordinates (millimetres along the voxel axes, the first axis reversed when the header's determinant
  is positive) of the 3T image to the 7T image's; each header's voxel-to-world matrix turns it into a map of world
  points. Resampling the 3T T1w onto the 7T grid with it gives the provider's registered image back (sub-01:
  correlation 0.99999994 where both are nonzero, a median difference of 0.02 on values of a few hundred).
- mask.nii.gz: the head inside both fields: the 3T T1w above a twentieth of its 99th percentile (above 99.9% of its
  background's noise on the ten subjects), its largest connected part, the holes of each slice of its third axis
  filled (an air space open to the outside in a slice, an ear canal or the mouth, stays out of that slice), where the
  7T T1w holds data: inside its field and outside its defaced face (not 0), that region shrunk by one 7T voxel so that
  no voxel of the mask reads the 7T's zeros by interpolation.

No subject is dropped. Needs SimpleITK and numpy, and requests to read the archive.
"""
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

HERE = Path(__file__).resolve().parent
ARCHIVE, SIZE = "https://ndownloader.figshare.com/files/41605158", 4532847420


def members(subject: str) -> dict[str, str]:
    return {"3T": f"dataset/Nifti/{subject}/ses-1/anat/{subject}_ses-1_T1w_defaced.nii.gz",
            "7T": f"dataset/Nifti/{subject}/ses-2/anat/{subject}_ses-2_T1w_defaced.nii.gz",
            "flirt": f"dataset/Aligned/invol2refvol_{subject}_3Tt1w_7Tt1w.txt"}


def dataset():
    archive = open_zip(ARCHIVE, expires=5)  # figshare's signed links last 10 s
    if archive.fp.raw.size != SIZE:
        raise SystemExit(f"{ARCHIVE} is not the archive pinned")
    return archive


def fetch(raw: Path, names: list[str]) -> None:
    missing = [m for name in names for m in members(name).values() if not (raw / m).exists()]
    if missing:
        archive = dataset()
        for member in missing:
            part = raw / f"{member}.part"
            part.parent.mkdir(parents=True, exist_ok=True)
            part.write_bytes(archive.read(member))
            part.rename(raw / member)


def fsl(image: sitk.Image) -> np.ndarray:
    """A voxel index to FSL's coordinates of it (4 x 4): millimetres along the voxel axes, the first axis reversed when
    the voxel-to-world matrix has a positive determinant."""
    size, spacing = image.GetSize(), image.GetSpacing()
    out = np.diag([*spacing, 1.0])
    if np.linalg.det(np.reshape(image.GetDirection(), (3, 3))) > 0:
        out[0, 0], out[0, 3] = -spacing[0], (size[0] - 1) * spacing[0]
    return out


def world(image: sitk.Image) -> np.ndarray:
    """A voxel index to its point in the world (ITK's LPS), 4 x 4."""
    out = np.eye(4)
    out[:3, :3] = np.reshape(image.GetDirection(), (3, 3)) @ np.diag(image.GetSpacing())
    out[:3, 3] = image.GetOrigin()
    return out


def flirt(matrix: np.ndarray, moving: sitk.Image, reference: sitk.Image) -> sitk.AffineTransform:
    """FLIRT's matrix of the moving image to the reference as the map of a world point of the first to the second."""
    m = world(reference) @ np.linalg.inv(fsl(reference)) @ matrix @ fsl(moving) @ np.linalg.inv(world(moving))
    transform = sitk.AffineTransform(3)
    transform.SetMatrix(m[:3, :3].ravel().tolist())
    transform.SetTranslation(m[:3, 3].tolist())
    return transform


def head(image: sitk.Image) -> sitk.Image:
    level = float(np.percentile(sitk.GetArrayViewFromImage(image), 99)) / 20
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(image > level), sortByObjectSize=True) == 1
    slices = sitk.GetArrayFromImage(mask)  # one slice a row of the third axis; the grid is oblique, so not through JoinSeries
    filled = sitk.GetImageFromArray(np.stack([sitk.GetArrayFromImage(sitk.BinaryFillhole(sitk.GetImageFromArray(s))) for s in slices]))
    filled.CopyInformation(mask)
    return filled


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    names = names or info["cases"] + info["development"]
    fetch(raw, names)
    for name in names:
        files, folder = {k: raw / v for k, v in members(name).items()}, out / name
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files["3T"], folder / "T1w_3T.nii.gz")
        source, target = (sitk.ReadImage(str(files[k]), sitk.sitkFloat32) for k in ("3T", "7T"))
        transform = flirt(np.loadtxt(files["flirt"]), source, target)
        moved = sitk.Resample(target, source, transform, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        held = sitk.BinaryErode(target != 0, [1, 1, 1], sitk.sitkBox)
        held = sitk.Resample(held, source, transform, sitk.sitkNearestNeighbor, 0)
        mask = sitk.Cast(head(source) & held, sitk.sitkUInt8)
        sitk.WriteImage(moved, str(folder / "T1w_7T.nii.gz"), True)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(moved)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, f"mask {inside.size * np.prod(source.GetSpacing()) / 1e6:.2f} L, 7T T1w in it: median {np.median(inside):.0f}, "
              f"max {inside.max():.0f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for member in dataset().namelist():
            if match := re.fullmatch(r"dataset/Nifti/(sub-\d+)/ses-1/anat/sub-\d+_ses-1_T1w_defaced\.nii\.gz", member):
                (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
