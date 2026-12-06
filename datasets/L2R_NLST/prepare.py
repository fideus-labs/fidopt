"""NLST (Learn2Reg 2022-23): one folder an NLST participant, the baseline CT (fixed, _0000) and the follow-up CT
(moving, _0001), from the task's archive on the organisers' cloud, shared without an account and read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is NLST2023.zip (11,711,484,071 bytes, cloud.imi.uni-luebeck.de/s/pERQBNyEFNLY8gR, linked from
learn2reg.grand-challenge.org/Datasets/). It is ../L2R_AbdomenCTCT/prepare.py, the Learn2Reg reader, run on this task.
A case is a participant of imagesTr, named 0101_0000_0101_0001: the test cases are the JSON's ten validation pairs
(0101 to 0110), the development cases the other training pairs; the pool is the 209 pairs of 0001 to 0110 and
0200 to 0299 but 0033, the "faulty case" the task's changelog removed, whose files imagesTr still holds. OUT/<case>/
gets the two images (imagesTr), their lung masks (masksTr) and their corrField keypoints (keypointsTr, voxel indices
from 0), copied byte for byte; nothing goes to RAW. Needs requests.
"""
import importlib.util
from pathlib import Path

READER = Path(__file__).resolve().parents[1] / "L2R_AbdomenCTCT" / "prepare.py"  # the Learn2Reg reader
spec = importlib.util.spec_from_file_location("l2r", READER)
l2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l2r)

if __name__ == "__main__":
    l2r.standard("L2R_NLST")
