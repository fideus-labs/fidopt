"""Medical Segmentation Decathlon, Task03 Liver (medicaldecathlon.com, CC BY-SA 4.0): one folder a case, from
Task03_Liver.tar on the decathlon's AWS mirror, which needs no account
(https://msd-for-monai.s3-us-west-2.amazonaws.com/Task03_Liver.tar, 28,925,891,584 bytes).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

It is ../MSD_Spleen/prepare.py, the decathlon's reader, run on this task: only the training cases have labels, a case
is a training case as the task names it (liver_1, liver_130), the pool is the training cases but those left out below,
OUT/<case>/image.nii.gz and labels.nii.gz are its files of imagesTr/ and labelsTr/ copied byte for byte, and from the
mirror only the tar's headers and the members asked for are read, by HTTP ranges, nothing to RAW. Needs requests.

The task's scans are those of the LiTS challenge, which other collections reuse. Left out, so that no scan is in two
datasets of the corpus and none comes without its geometry:
- the 20 scans CTORG holds (CT-ORG is LiTS's training scans and nine others): its test cases case_0, 2, 6, 7, 8, 10,
  12, 13, 15 are liver_0, 2, 6, 7, 8, 10, 12, 13, 15, its case_18 is liver_21, and its development cases case_24, 25,
  48, 63, 69, 75, 97, 99, 114, 122 are the liver_N of the same number. Each has the slice count and pixel size of its
  twin and one slice of it, 11 to 16 slices from the feet, equal voxel for voxel (to 0.03 HU, CT-ORG's 16-bit
  scaling). CT-ORG's numbers are not always the decathlon's: liver_18 (845 slices) is not case_18 (437 slices).
- liver_28 to liver_47, the 20 scans of 3D-IRCADb-01 (IRCAD, Strasbourg) as LiTS took them in: their slice counts are
  those of IRCAD's patients 1 to 20 in order and their headers give 1 mm in every direction, the scanner's pixel size
  and slice spacing lost, so that no distance or volume can be read on them. IRCAD's page also puts them under
  CC BY-NC-ND 4.0. CTORG leaves out the same 20.
"""
import importlib.util
from pathlib import Path

CTORG = {0, 2, 6, 7, 8, 10, 12, 13, 15, 21, 24, 25, 48, 63, 69, 75, 97, 99, 114, 122}
IRCAD = set(range(28, 48))

spec = importlib.util.spec_from_file_location("msd", Path(__file__).resolve().parents[1] / "MSD_Spleen" / "prepare.py")
msd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msd)
msd.TASKS["MSD_Liver"] = ("Task03_Liver", 28925891584)
msd.LEFT_OUT["MSD_Liver"] = {f"liver_{n}" for n in CTORG | IRCAD}

if __name__ == "__main__":
    msd.standard("MSD_Liver")
