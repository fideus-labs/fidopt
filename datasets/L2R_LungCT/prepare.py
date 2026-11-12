"""Learn2Reg 2021 LungCT: one folder a patient, its exhale CT (fixed, _0000) and inhale CT (moving, _0001), from the
task's archive on the organisers' cloud, shared without an account and read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive is LungCT.zip (558,599,705 bytes, cloud.imi.uni-luebeck.de/s/o7LyCbJCie8fQ3B, linked from
learn2reg.grand-challenge.org/Datasets/). It is ../L2R_AbdomenCTCT/prepare.py, the Learn2Reg reader, run on this task.
A case is a patient of imagesTr, named 0001_0000_0001_0001: the test cases are the JSON's three validation pairs (0001
to 0003), the development pairs the training pairs 0004 to 0020; the pool is these 20. OUT/<case>/ gets the two
images (imagesTr), their lung masks (masksTr) and their points, copied byte for byte: a test case's manual landmarks
(landmarksTr), a development pair's corrField keypoints (keypointsTr), each a voxel index from 0. Nothing goes to RAW.
Needs requests.
"""
import importlib.util
from pathlib import Path

READER = Path(__file__).resolve().parents[1] / "L2R_AbdomenCTCT" / "prepare.py"  # the Learn2Reg reader
spec = importlib.util.spec_from_file_location("l2r", READER)
l2r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(l2r)

if __name__ == "__main__":
    l2r.standard("L2R_LungCT")
