"""SynthRAD2025_CBCTCT: one folder a patient, from SynthRAD2025's Task 2 training archive, synthRAD2025_Task2_Train.zip
(zenodo.org/records/15373853, 11,978,062,547 bytes, CC BY-NC 4.0), read by HTTP ranges; see ../synthrad.py.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the labels

The pool is the archive's 514 abdomen and thorax patients, listed from its members. A case holds ct.mha (fixed),
cbct.mha (moving) and mask.mha, copied byte for byte; nothing is written to RAW. The labels, fixed_labels.nii.gz and
moving_labels.nii.gz, are TotalSegmentator's (task total) on each image: the third line makes them with ../segment.py,
its KonfAI app at a pinned revision. Needs requests.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthrad import labels, main_2025

if __name__ == "__main__":
    here = Path(__file__).parent
    if sys.argv[1] == "--labels":
        labels(here, "cbct", ".mha")
    else:
        main_2025(here, "Task2", "cbct", "AB|TH")
