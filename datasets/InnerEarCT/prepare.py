"""Human Inner Ear Anatomy: one folder a pair of specimens, from the record's files (zenodo.org/records/8277158,
<n>.hdf5, one a specimen).

    python prepare.py FOLDER OUT [PAIR ...]

FOLDER holds the specimens' files: all of them, or those of the pairs named (PAIR as the descriptor names a case,
<fixed>_<moving>). Uses h5py, numpy and SimpleITK.

Each file holds the volume CT of one temporal bone (raw/raw-0: 512 x 512 x 405 voxels of 0.0986 mm, Hounsfield
units, with its NRRD header as the dataset's attributes), the manual label of the inner ear's fluid space on the same
grid (label/label-0: 1 cochlea, 2 vestibule, 3 semicircular canals), and three landmarks (landmark/landmark-0 to -2:
the helicotrema, the oval window, the round window) in mm along the LPS axes. They are written as they are:
<side>_CT.nii.gz (in 16 bits, which hold every value), <side>_labels.nii.gz and <side>_landmarks.csv (one x,y,z row a
point, in that order). The grid is the header's, read as NRRD defines it (one row of "space directions" an axis). The
files also give each landmark in voxels: those agree with the mm positions only through the transposed matrix, so the
mm positions, the ones 3D Slicer recorded, are used.

42.hdf5 has no header: its grid is given the spacing all the other files carry (0.0986328125 mm), the identity
direction, and the origin its three landmarks give, which the file holds in voxels and in mm (about 0.1 mm off at
most, from the voxel positions' rounding).

The pairs: the 43 specimens (1 to 44, the record has no 33) in the order of sha256("2026:InnerEarCT:<nn>"), paired
two by two in that order; the last, 24, is left over.

The side: the record does not say which ear a specimen is; its anatomy does. Take the plane through the three
landmarks, oriented by (oval window - helicotrema) x (round window - helicotrema): the vestibule lies on one side of
it in a right ear and on the other side in a left ear, since a mirror changes the sign of that distance and a turn
does not. When the two specimens of a pair differ, the moving one is mirrored (its arrays reversed along their first
axis, its landmarks reflected through the same plane), so that a rigid transform can align the pair. All 43 files
give a distance of 1.3 to 2.1 mm, never near zero: negative for 39 (right ears), positive for 12, 18, 22 and 38 (left
ears; how the scanner frame confirms it is in the descriptor's notes).
"""
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

SPECIMENS = [f"{n:02d}" for n in range(1, 45) if n != 33]
ORDER = sorted(SPECIMENS, key=lambda s: hashlib.sha256(f"2026:InnerEarCT:{s}".encode()).hexdigest())
PAIRS = {f"{a}_{b}": (a, b) for a, b in zip(ORDER[::2], ORDER[1::2])}
NAMES = ("CochleaTop", "OvalWindow", "RoundWindow")


def image(array: np.ndarray, spacing, origin, direction) -> sitk.Image:
    out = sitk.GetImageFromArray(np.ascontiguousarray(array.transpose(2, 1, 0)))  # the file's arrays are [i, j, k]
    out.SetSpacing(spacing), out.SetOrigin(origin), out.SetDirection(direction)
    return out


def read(path: Path) -> tuple[sitk.Image, sitk.Image, np.ndarray]:
    with h5py.File(path, "r") as f:
        raw, header = f["raw/raw-0"][()], f["raw/raw-0"].attrs
        labels = f["label/label-0"][()]
        marks = [f[f"landmark/landmark-{k}"].attrs for k in range(3)]
        assert [m["label"] for m in marks] == list(NAMES) and all(m["coordsys"] == "LPS" for m in marks), path
        points = np.array([m["xyz_position"] for m in marks], float)
        if "space directions" in header:
            rows = np.array(header["space directions"], float)
            spacing, origin = np.linalg.norm(rows, axis=1), np.array(header["space origin"], float)
            direction = (rows / spacing[:, None]).T
        else:  # 42.hdf5
            spacing, direction = np.full(3, 0.0986328125), np.eye(3)
            origin = np.mean(points - spacing * np.array([m["ijk_position"] for m in marks], float), 0)
    assert -2**15 <= raw.min() and raw.max() < 2**15, path
    geometry = (spacing.tolist(), origin.tolist(), direction.ravel().tolist())
    return image(raw.astype(np.int16), *geometry), image(labels, *geometry), points


def side(labels: sitk.Image, points: np.ndarray) -> float:
    """Signed distance in mm from the plane of the three landmarks to the centre of the vestibule."""
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(labels)
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    return float(normal @ (np.array(shapes.GetCentroid(2)) - points[0]) / np.linalg.norm(normal))


def mirror(ct: sitk.Image, labels: sitk.Image, points: np.ndarray):
    """The arrays reversed along their first axis, on the same grid, and the landmarks reflected through the same plane."""
    def flip(volume: sitk.Image) -> sitk.Image:
        out = sitk.GetImageFromArray(sitk.GetArrayViewFromImage(volume)[:, :, ::-1].copy())
        out.CopyInformation(volume)
        return out

    def reflect(point: np.ndarray) -> tuple:
        i, j, k = ct.TransformPhysicalPointToContinuousIndex(point.tolist())
        return ct.TransformContinuousIndexToPhysicalPoint((ct.GetSize()[0] - 1 - i, j, k))
    return flip(ct), flip(labels), np.array([reflect(p) for p in points])


folder, out = Path(sys.argv[1]), Path(sys.argv[2])
for pair in sys.argv[3:] or PAIRS:
    fixed, moving = (read(folder / f"{int(s)}.hdf5") for s in PAIRS[pair])
    f_side, m_side = side(*fixed[1:]), side(*moving[1:])
    if np.sign(f_side) != np.sign(m_side):
        moving = mirror(*moving)
        assert np.sign(side(*moving[1:])) == np.sign(f_side)
    target = out / pair
    target.mkdir(parents=True, exist_ok=True)
    for name, (ct, labels, points) in (("fixed", fixed), ("moving", moving)):
        sitk.WriteImage(ct, str(target / f"{name}_CT.nii.gz"), True)
        sitk.WriteImage(labels, str(target / f"{name}_labels.nii.gz"), True)
        np.savetxt(target / f"{name}_landmarks.csv", points, fmt="%.17g", delimiter=",")
    print(pair, f"side {f_side:+.2f} {m_side:+.2f} mm", "moving mirrored" if np.sign(f_side) != np.sign(m_side) else "", flush=True)
