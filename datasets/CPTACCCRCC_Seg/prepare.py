"""CPTAC-CCRCC-Tumor-Annotations: one folder a patient, from TCIA (doi.org/10.7937/SKQ4-QX48 on the images of
doi.org/10.7937/K9/TCIA.2018.OBLAMN27, both CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The annotations are RT structure sets, one a lesion and a series, named after the organ the lesion lies in ("RIGHT
KIDNEY - 1", "LIVER - 2"), listed with the series each was drawn on in TCIA's metadata report (REPORT).

A case is a patient: the CT series that holds a contour of the primary tumour (a lesion named after the right or the
left kidney), at the time point before treatment, in the earliest such examination, the series with the most images,
then the highest series number. The pool is every patient with one, but those the corpus holds elsewhere (LEFT_OUT).
The annotators drew at most five target lesions a scan and two an organ: the metastases and nodes are not all drawn, so
only the kidneys' lesions are written.

- image.nii.gz: the series as read, a CT in Hounsfield units (16 bits), axial, its slices evenly spaced.
- labels.nii.gz, on that grid: 1 in the kidneys' target lesions, 0 elsewhere.

CPTACPDALesions/prepare.py does the work (the series from the NBIA API, the contours filled on their slices) and
says how. Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
from pathlib import Path

REPORT = "https://www.cancerimagingarchive.net/wp-content/uploads/Metadata_Report_CPTAC_CCRCC_2025_10_20-1.csv"
LEFT_OUT = {"C3L-00800": "TotalSegMR's test image s0042 is this patient's MR series 'AXIAL LAVA BH 5 MIN'",
            "C3L-00609": "LiverSegmentsMR's test image QqIPw7GVi8YiXjfX is this patient's MR series 'Cor LAVA ARC PRE THRU KIDNEYS AND AORTA FROM SAG'"}

spec = importlib.util.spec_from_file_location("cptac_prepare", Path(__file__).resolve().parents[1] / "CPTACPDALesions" / "prepare.py")
cptac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cptac)

if __name__ == "__main__":
    cptac.main("CPTAC-CCRCC", REPORT, ("RIGHT KIDNEY", "LEFT KIDNEY"), "CT", LEFT_OUT)
