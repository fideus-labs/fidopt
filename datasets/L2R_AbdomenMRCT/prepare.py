"""Learn2Reg 2021 AbdomenMRCT: one folder a patient, its abdominal MR (fixed) and CT (moving), from the task's archive
on the organisers' cloud, shared without an account and read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is AbdomenMRCT.zip (release 1.1, 1,916,666,413 bytes, cloud.imi.uni-luebeck.de/s/yiQZfo43YBBg7zL, linked
from learn2reg.grand-challenge.org/Datasets/). It is ../L2R_AbdomenCTCT/prepare.py, the Learn2Reg reader, run on this
task. A case is one of the eight patients of imagesTr with both an MR (_0000) and a CT (_0001): the test cases are the
JSON's three validation pairs, 0006_0000_0006_0001 to 0008_0000_0008_0001, and the development pairs the five others,
case_0001 to case_0005; the pool is these eight. OUT/<case>/ gets the two images (imagesTr), their ROI masks
(masksTr) and their four organ labels (labelsTr), copied byte for byte under the layout's names; nothing goes to RAW.
Needs requests.
"""
import importlib.util
from pathlib import Path

READER = Path(__file__).resolve().parents[1] / "L2R_AbdomenCTCT" / "prepare.py"  # the Learn2Reg reader
spec = importlib.util.spec_from_file_location("l2r", READER)
l2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l2r)

if __name__ == "__main__":
    l2r.standard("L2R_AbdomenMRCT")
