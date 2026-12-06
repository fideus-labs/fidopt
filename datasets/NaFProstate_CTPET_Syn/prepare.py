"""NaF PROSTATE, CT to sodium fluoride PET: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2015.ISOQTHKO).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW receives the CT and PET series from the NBIA API, which needs no account (CC BY 3.0), one folder a series. The pool
is the collection's nine patients, all of them test cases. SERIES names each case's two series, of the patient's first
study date: the attenuation-corrected whole-body PET ('[WB_CTAC] Total Body', the longest) and the low-dose CT of its
study and frame of reference reconstructed over the 600 mm field ('LD CT 600FOV'). NaF-PROSTATE-01-0001 has no
whole-body pass, only three passes over the trunk starting 9, 34 and 57 minutes after the injection: the last is taken.
On NaF-PROSTATE-01-0008 the 600 mm CT misses five slices, so its complete reconstruction over 450 mm
('LD CT 450FOV') of the same acquisition is taken. In each case folder of OUT, all three on the PET's grid, as ../ACRIN6668_CTPET_Syn/prepare.py makes them (its
prepare, with ../AutoPET_CTPET_Syn/prepare.py's suv_factor and body):

- CT.nii.gz: the CT brought onto the PET's grid by a cubic B-spline, -1024 outside the CT, rounded to whole Hounsfield
  units.
- SUV.nii.gz: the PET in body-weight SUV, the dose decayed from the injection to the start of the series; float32.
  The headers of the first three patients name fluorodeoxyglucose, a protocol default (the others sodium fluoride): the collection is 18F-NaF only, and
  the images show the skeleton's uptake. Both are fluorine-18, so the decay is the same.
- mask.nii.gz: the body where both images hold data: the CT above -500 HU and the air it encloses in the body (the
  lungs and airways), opened by one voxel in the slice, its largest component, each slice's holes filled, minus the
  voxels where the PET reads exactly 0.

Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

SERIES = {  # case: (PET series, CT series)
    "NaF-PROSTATE-01-0001": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.844327206783472014556699062757",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.261945230427010055188145090112"),
    "NaF-PROSTATE-01-0002": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.265931187830569899225838858602",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.180939212666828226315421361244"),
    "NaF-PROSTATE-01-0003": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.201120922012486701893031013041",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.211130497407880565144503891466"),
    "NaF-PROSTATE-01-0004": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.217902319027658643799487329378",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.614436921315809125477561439833"),
    "NaF-PROSTATE-01-0005": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.957861465835055571170737383528",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.563967701187837120476589437431"),
    "NaF-PROSTATE-01-0006": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.195232556077286992315168222154",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.286720305614386480923984766133"),
    "NaF-PROSTATE-01-0007": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.461707041824558816614471076790",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.615465692471693289679593635363"),
    "NaF-PROSTATE-01-0008": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.238542615699174762930517810348",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.199771869027068430365235721591"),
    "NaF-PROSTATE-01-0009": ("1.3.6.1.4.1.14519.5.2.1.9823.8001.238104662897683913907716754435",
                             "1.3.6.1.4.1.14519.5.2.1.9823.8001.696221438008189853082638334614"),
}

if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in SERIES:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        sys.exit()
    spec = importlib.util.spec_from_file_location("acrin_prepare", HERE.parent / "ACRIN6668_CTPET_Syn" / "prepare.py")
    acrin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(acrin)
    info = json.loads((HERE / "dataset.json").read_text())
    acrin.prepare(SERIES, Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
