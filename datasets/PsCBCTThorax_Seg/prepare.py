"""Pseudo-CBCT of the LCTSC patients (zenodo.org/records/5035494, CC BY 4.0; the CTs and contours are LCTSC's,
doi.org/10.7937/K9/TCIA.2017.3R3FVZ08, CC BY 3.0), for segmentation: one folder a patient.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

It is ../PsCBCTThorax/prepare.py, the deposit's reader, run on this dataset: a case is a patient (Train-S1-004), the
pool is the 16 LCTSC Train patients no other dataset holds (the deposit's 60 but the patients of LCTSC's pairs, which
hold PsCBCTThorax's), and each folder gets that script's files (its docstring says which and how), of which this
dataset reads the simulated CBCT (pcbct.nii.gz) and LCTSC's four contours as one label map (labels.nii.gz) with its
ignore region (ignore.nii.gz). Needs SimpleITK, numpy and requests.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("pscbct", Path(__file__).resolve().parents[1] / "PsCBCTThorax" / "prepare.py")
pscbct = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pscbct)

if __name__ == "__main__":
    pscbct.standard("PsCBCTThorax_Seg")
