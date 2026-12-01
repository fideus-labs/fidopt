"""Learn2Reg 2020 Task 4, HippocampusMR: one folder a pair of hippocampus MR crops of two people, from the task's
archive on the organisers' cloud, shared without an account and read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is HippocampusMR.zip (release 1.1, 56,436,269 bytes, cloud.imi.uni-luebeck.de/s/gPN6bzJ4xf7HzG8, linked
from learn2reg.grand-challenge.org/Datasets/). It is ../L2R_AbdomenCTCT/prepare.py, the Learn2Reg reader, run on this
task. A case is a pair of imagesTr, named <fixed>_<moving> (0201_0000_0260_0000): the test cases are the JSON's 60
validation pairs, the development pairs join the 200 training images in no validation pair (0001 to 0200), put in the
order of sha256("2026:L2R_HippocampusMR:<number>") and paired two by two. The pool is the 60 validation pairs and the
100 pairs of that order. OUT/<case>/ gets the two images (imagesTr) and their labels (labelsTr), copied byte for byte;
nothing goes to RAW. Needs requests.
"""
import importlib.util
from pathlib import Path

READER = Path(__file__).resolve().parents[1] / "L2R_AbdomenCTCT" / "prepare.py"  # the Learn2Reg reader
spec = importlib.util.spec_from_file_location("l2r", READER)
l2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l2r)

if __name__ == "__main__":
    l2r.standard("L2R_HippocampusMR")
