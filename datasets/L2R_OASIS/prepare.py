"""Learn2Reg 2021 OASIS: one folder a pair of brain MR of two subjects, from the task's archive on the organisers'
cloud, shared without an account and read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is OASIS.zip (release 1.1, 1,444,971,437 bytes, cloud.imi.uni-luebeck.de/s/xcZrLSQYtK68em8, linked from
learn2reg.grand-challenge.org/Datasets/). It is ../L2R_AbdomenCTCT/prepare.py, the Learn2Reg reader, run on this task.
A case is a pair of imagesTr, named <fixed>_<moving> (0395_0000_0396_0000): the test cases are the JSON's 19
validation pairs (subjects 0395 to 0414), the development pairs join the 394 training subjects in no validation pair,
put in the order of sha256("2026:L2R_OASIS:<subject>") and paired two by two. The pool is the 19 validation pairs and
the 197 pairs of that order. OUT/<case>/ gets the two images (imagesTr), their brain masks (masksTr) and their 35
labels (labelsTr), copied byte for byte; nothing goes to RAW. Needs requests.
"""
import importlib.util
from pathlib import Path

READER = Path(__file__).resolve().parents[1] / "L2R_AbdomenCTCT" / "prepare.py"  # the Learn2Reg reader
spec = importlib.util.spec_from_file_location("l2r", READER)
l2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l2r)

if __name__ == "__main__":
    l2r.standard("L2R_OASIS")
