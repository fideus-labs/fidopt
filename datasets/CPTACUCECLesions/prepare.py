"""CPTAC-UCEC-Tumor-Annotations: one folder a patient, from TCIA (doi.org/10.7937/89M3-KQ43 on the images of
doi.org/10.7937/K9/TCIA.2018.3R3JUISW, both CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The annotations are RT structure sets, one a lesion and a series, named after the organ the lesion lies in ("UTERUS -
1", "ILIAC CHAIN NODE - 1"), listed with the series each was drawn on in TCIA's metadata report (REPORT).

A case is a patient: the MR series (T1-weighted after contrast, by the annotation protocol) that holds a contour of
the primary tumour (a lesion named after the uterus), at the time point before treatment, in the earliest such
examination, the series with the most images, then the highest series number: of a dynamic acquisition, the last
phase. The annotators drew at most five target lesions a scan and two an organ: the nodes and metastases are not all
drawn, so only the uterus' lesions are written.

- image.nii.gz: the series as read, the scanner's values on its own grid.
- labels.nii.gz, on that grid: 1 in the uterus' target lesions, 0 elsewhere.

CPTACPDALesions/prepare.py does the work (the series from the NBIA API, the contours filled on their slices) and
says how. Needs pydicom, SimpleITK, numpy and requests.
"""
import importlib.util
from pathlib import Path

REPORT = "https://www.cancerimagingarchive.net/wp-content/uploads/Metadata_Report_CPTAC_UCEC_2025-10-20.csv"

spec = importlib.util.spec_from_file_location("cptac_prepare", Path(__file__).resolve().parents[1] / "CPTACPDALesions" / "prepare.py")
cptac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cptac)

if __name__ == "__main__":
    cptac.main("CPTAC-UCEC", REPORT, ("UTERUS",), "MR")
