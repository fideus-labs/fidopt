"""ThoraxCBCT (Learn2Reg 2023): one folder a pair, a patient's CBCT (fixed) and planning CT (moving), from the task's
two archives on the organisers' cloud, shared without an account and read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the development pairs' labels

ThoraxCBCT.zip (July 2023, 3,186,180,707 bytes, cloud.imi.uni-luebeck.de/s/L5Z3j7WzqCkADAb, linked from
learn2reg.grand-challenge.org/Datasets/) holds the images on the board's 1 mm grid (390 x 280 x 300) and the training
pairs' keypoints. ThoraxCBCT_OncoRegRelease_06_12_23.zip (December 2023, 962,333,879 bytes,
cloud.imi.uni-luebeck.de/s/xQPEy4sDDnHsmNg, linked from the VoxelMorph++ example of github.com/MDL-UzL/OncoReg) adds
the validation pairs' labels, trunk masks and manual landmarks, on a 1.5 mm grid (256 x 192 x 192). It is
../L2R_AbdomenCTCT/prepare.py, the Learn2Reg reader, run on this task with its own write().

A patient has a planning CT (_0000) and two CBCTs (_0001 at the start of therapy, _0002 at its end), so two pairs.
The test cases are the JSON's six validation pairs (patients 0011 to 0013), named 0011_0001_0011_0000; the
development pairs are the training patients' 22 (0000 to 0010), named ThoraxCBCT_0000_0001; the pool is these 28.
Each case gets its two images from the July archive, copied byte for byte, and:
- a development pair, its keypoints (keypoints01Tr or keypoints02Tr, voxel indices from 0), copied byte for byte.
  Its labels are TotalSegmentator's (task total), which neither archive holds: the third line makes them through
  ../segment.py, its KonfAI app (a test pair keeps its own), writes their lung lobes as the masks, then puts them into
  the challenge's ids (totalsegmentator_ids.json): the lobes become the lungs (3), the vertebrae and the ribs one label
  (4), the other structures the challenge scores keep their own id, and every other structure becomes 0;
- a test case, the December truth put back on the 1 mm grid, index for index (each 1 mm voxel takes the 1.5 mm
  voxel whose centre is nearest in index space): the masks (0/1), the labels (8 bits) with their ids recovered
  (each map numbers its labels from 1 in the board's order, IDS, but the labels it lacks, MISSING), and the landmarks
  (landmarks01Tr or landmarks02Tr), each index scaled by the ratio of the two grids' sizes and written with 6
  decimals.
Nothing goes to RAW. Needs numpy, SimpleITK and requests.
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

READER = Path(__file__).resolve().parents[1] / "L2R_AbdomenCTCT" / "prepare.py"  # the Learn2Reg reader
spec = importlib.util.spec_from_file_location("l2r", READER)
l2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l2r)

DECEMBER = (l2r.CLOUD + "xQPEy4sDDnHsmNg", 962333879, "Release_06_12_23")
TOTAL = {int(k): v for k, v in json.loads(Path(__file__).with_name("totalsegmentator_ids.json").read_text())["ids"].items()}
IDS = [1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15]  # the board's 15 but the inferior vena cava (2) and the carina (13)
MISSING = {"ThoraxCBCT_0011_0002": {10, 11}, "ThoraxCBCT_0013_0001": {10, 11}, "ThoraxCBCT_0013_0002": {10, 11},
           "ThoraxCBCT_0012_0000": {15}}  # the clavicles, the spinal cord
december = None


def resized(array: np.ndarray, shape) -> np.ndarray:
    """``array`` on ``shape``, each voxel the one whose centre is nearest in index space."""
    index = [np.minimum(((np.arange(n) + 0.5) * (m / n)).astype(int), m - 1) for n, m in zip(shape, array.shape)]
    return array[np.ix_(*index)]


def read(member: str, folder: Path) -> sitk.Image:
    """A NIfTI member of the December archive."""
    path = folder / ".december.nii.gz"
    l2r.copy(december, f"{DECEMBER[2]}/{member}", path)
    image = sitk.ReadImage(str(path))
    os.remove(path)
    return image


def truth(scan: str, pair: str, layout: dict, side: str, folder: Path) -> None:
    """The December truth of ``scan`` on the grid of its image in ``folder``; ``pair``: 01 or 02, the landmark set."""
    global december
    if december is None:
        december = l2r.open_zip(DECEMBER[0])
        if december.fp.raw.size != DECEMBER[1]:
            raise SystemExit("ThoraxCBCT_OncoRegRelease_06_12_23.zip is not the archive pinned")
    image = sitk.ReadImage(str(folder / layout[side]))
    shape = sitk.GetArrayViewFromImage(image).shape
    ids = np.array([0] + [i for i in IDS if i not in MISSING.get(scan, ())], np.uint8)
    for kind, source, values in (("mask", "masksTr", lambda a: a != 0),
                                 ("labels", "labelsTr", lambda a: ids[a.astype(int)])):
        array = sitk.GetArrayFromImage(read(f"{source}/{scan}.nii.gz", folder))
        out = sitk.GetImageFromArray(values(resized(array, shape)).astype(np.uint8))
        out.CopyInformation(image)
        sitk.WriteImage(out, str(folder / layout[f"{side}_{kind}"]), True)
        coarse = array.shape
    points = folder / layout[f"{side}_landmarks"]
    l2r.copy(december, f"{DECEMBER[2]}/landmarks{pair}Tr/{scan}.csv", points)
    scale = np.array(shape[::-1]) / np.array(coarse[::-1])  # x, y, z
    np.savetxt(points, np.loadtxt(points, delimiter=",", ndmin=2) * scale, fmt="%.6f", delimiter=",")


def renumber(folder: Path) -> None:
    """A development pair's TotalSegmentator maps in the challenge's ids, their lobes as its masks; a pair that has its
    masks (a test pair, or one done before) is left as it is."""
    for side in ("fixed", "moving"):
        if (folder / f"{side}_mask.nii.gz").exists():
            continue
        image = sitk.ReadImage(str(folder / f"{side}_labels.nii.gz"))
        labels = sitk.GetArrayFromImage(image)
        table = np.zeros(max(int(labels.max()), *TOTAL) + 1, np.uint16)
        table[list(TOTAL)] = list(TOTAL.values())
        lobes = ((labels >= 10) & (labels <= 14)).astype(np.uint8)
        for name, array in ((f"{side}_mask.nii.gz", lobes), (f"{side}_labels.nii.gz", table[labels])):  # 16 bits, as made
            out = sitk.GetImageFromArray(array)
            out.CopyInformation(image)
            sitk.WriteImage(out, str(folder / name), True)


def write(files, layout: dict, fixed: str, moving: str, validation: bool, folder: Path) -> None:
    for side, scan in (("fixed", fixed), ("moving", moving)):
        l2r.copy(files, f"ThoraxCBCT/imagesTr/{scan}.nii.gz", folder / layout[side])
        if validation:
            truth(scan, fixed[-2:], layout, side, folder)
        else:
            l2r.copy(files, f"ThoraxCBCT/keypoints{fixed[-2:]}Tr/{scan}.csv", folder / layout[f"{side}_landmarks"])


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        from segment import labels  # the reader put ../ on the path
        out, cases = labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed.nii.gz", "moving": "moving.nii.gz"})
        for case in cases:
            renumber(out / case)
    else:
        l2r.standard("L2R_ThoraxCBCT", write)
