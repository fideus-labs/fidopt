"""CT Lymph Nodes, abdomen: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2015.AQIIDCNM, CC BY 3.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

It is ../CTLymphNodes_Mediastinum/prepare.py, the collection's reader, run on this dataset: a case is a patient
(ABD_LYMPH_004), the pool is the 61 ABD_LYMPH_* patients whose scan is not also in the collection under a MED_LYMPH_*
name (TWINS there: those are CTLymphNodes_Mediastinum's cases only), and each folder gets image.nii.gz, the CT in
Hounsfield units, and labels.nii.gz, the traced nodes (that script's docstring says how). Needs pydicom, SimpleITK,
numpy and requests.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("lymph", Path(__file__).resolve().parents[1] / "CTLymphNodes_Mediastinum" / "prepare.py")
lymph = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lymph)

if __name__ == "__main__":
    lymph.standard("CTLymphNodes_Abdomen")
