"""Pelvic CT/MRI corresponding landmarks (LUMC), MRI group: one folder a patient, its first MRI and its CT, from the
study's archive on 4TU.ResearchData (no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py, the prostate taken out

It is ../PelvisLandmarksCT/prepare.py, the study's reader, run on this group: the pool is the MRI group's patients but
P05, whose CT is P05's full-bladder CT of the CT group, so P06 to P09; the files, landmarks and checks are that
script's (its docstring says which). Needs pydicom, SimpleITK and requests.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("pelvis", Path(__file__).resolve().parents[1] / "PelvisLandmarksCT" / "prepare.py")
pelvis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pelvis)

if __name__ == "__main__":
    pelvis.standard("PelvisLandmarksMRCT")
