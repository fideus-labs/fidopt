"""SynthRAD2025_HN_CBCTCT_Syn: one folder a patient, from a copy of SynthRAD2025's Task 2 training archive, synthRAD2025_Task2_Train.zip,
which the organisers give after registration on synthrad2025.grand-challenge.org; see ../synthrad.py.

    python prepare.py ARCHIVE OUT [CASE ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthrad import main_2025

if __name__ == "__main__":
    main_2025(Path(__file__).parent, "Task2", "cbct")
