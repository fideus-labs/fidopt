"""SynthRAD_BrainCBCTCT: one folder a patient, from SynthRAD2023's Task2.zip (zenodo.org/records/7260705); see ../synthrad.py.

    python prepare.py OUT [CASE ...]
    TOTALSEG/venv/bin/python prepare.py --labels KONFAI_APPS OUT [CASE ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthrad import main

if __name__ == "__main__":
    main(Path(__file__).parent, "Task2", "cbct")
