"""SynthRAD2025_MRCT: one folder a patient, from SynthRAD2025's Task 1 training archive, synthRAD2025_Task1_Train.zip
(zenodo.org/records/15373853, 14,846,718,591 bytes, CC BY-NC 4.0), read by HTTP ranges; see ../synthrad.py.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the labels

The pool is the archive's 357 abdomen and thorax patients, listed from its members. A case holds ct.mha (fixed), mr.mha
(moving) and mask.mha, copied byte for byte; nothing is written to RAW. The labels, fixed_labels.nii.gz and
moving_labels.nii.gz, are MRSegmentator's on each image, through its KonfAI app, VBoussot/MRSegmentator-KonfAI, from
which the recorded test labels came: the third line makes them with ../segment.py, at the revision pinned below. Needs
requests.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthrad import main_2025

APP = "VBoussot/MRSegmentator-KonfAI"
REVISION = "ca53bd95d4213406b1089350519167cc93646c12"

if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        from segment import labels
        labels(Path(__file__).parent, "MRSegmentator", {"fixed": "ct.mha", "moving": "mr.mha"}, APP, REVISION)
    else:
        main_2025(Path(__file__).parent, "Task1", "mr", "AB|TH")
