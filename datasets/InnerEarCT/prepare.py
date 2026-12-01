"""Human Inner Ear Anatomy: one folder a pair of specimens, from the record's files (zenodo.org/records/8277159,
version 1.0, <n>.hdf5, one a specimen).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a pair, <fixed>_<moving>; the pool is the 21 pairs below. The file of each specimen of the pairs named
(531 MB) is downloaded whole to RAW/<n>.hdf5 when it is not there, and checked against the MD5 the record gives. Uses
h5py, numpy, SimpleITK and requests.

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
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

URL = "https://zenodo.org/api/records/8277159/files/{}.hdf5/content"
MD5 = {1: "3c5fa93c3ddd037adf48b6f10d631ea6", 2: "cf7efa47cae021d24ee941ed1bd2bf33",
       3: "2a2c8b1fb3db2e78534907991c10d424", 4: "5dadbebf3c66f67d12d5b549c08d8edf",
       5: "129600fde174fb5828cb068467374c36", 6: "32fc95df7c1ecc31e32ac2548120d541",
       7: "bcda04c0b287acc2694334d30e0e6bc8", 8: "82e3eb7e6730356964320cca59caaba0",
       9: "cc1106022c72c5070732a9fd48f0fca9", 10: "eace13aabed7359baf0cefa24aa21d62",
       11: "3fa9b9973096a98b2132af225a31e85e", 12: "ead1d73648e2961d71805ba7d5d6d094",
       13: "dcc79a51c234134b9f55f911729378de", 14: "dad5a5cb51c0addbf31a6a45880f5e6c",
       15: "df5cdfa46fbe0a22aeec93a9294aaad7", 16: "3d5faf889a955d4219f3497d6185620e",
       17: "5968094eddd0ec6f8f1bee162a75af8f", 18: "f731af4bfa230a38b1b91c2268eb9c3a",
       19: "61b006d2289e6345279b66dd4c62d065", 20: "5cf4910a5fdada81c6ff32189b871df4",
       21: "d53904d1acdbdba259a946276f47107a", 22: "54f8960a9835864c3f51c2f7f40f4777",
       23: "85ab1e0dc053278a198a23cbe824e32f", 24: "2329f724befbac34f67acbc7cf40c82c",
       25: "4560a4067c821840382f28d114ff8853", 26: "5913378131fd5cf2a7253b1c15e5c5e0",
       27: "56046fb0aa2a8ad8fae86201771dd77c", 28: "0ab142e537b4b572ed46bbb45c0415ce",
       29: "e0fcc85dbf0a0eb209d3a3ebba7ae349", 30: "0caf0cfa11fdf9693af6e6e20abfee57",
       31: "2cd5cd2bae7fb69c45e29fadadb0e4c8", 32: "be8dd12f084448bd0c5261da8edc50c1",
       34: "abc09fc1d7f60c1e810f82ba558ba12c", 35: "652476011033ccfe181291e338fbf998",
       36: "616e21189052b5f8c2c299927e079915", 37: "2a22ff74511752bcbfb9325baac95a04",
       38: "dacc0e606d64ad87483a84d922e5a6f5", 39: "bb8ca0d258f5cf3f7b375061207ff084",
       40: "4f986da8561a1a1c25f710ebdc72c0cd", 41: "09c84961ec6c0744da9c187f11179b04",
       42: "228bad3d7ffa34d3183501d466dc97c0", 43: "909613fddcd6d47d1f2b3f24c4043ef4",
       44: "3707bcc9c326de090a4d7cc855d971d5"}  # each file's, as the record gives it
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


if sys.argv[1] == "--pool":
    for pair in PAIRS:
        (Path(sys.argv[2]) / pair).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for pair in sys.argv[3:] or info["cases"] + info["development"]:
    fixed, moving = (read(download_file(raw / f"{int(s)}.hdf5", URL.format(int(s)), MD5[int(s)])) for s in PAIRS[pair])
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
