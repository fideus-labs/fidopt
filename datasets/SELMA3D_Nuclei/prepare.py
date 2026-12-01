"""SELMA3D 2024's annotated training patches (BioImage Archive S-BIAD1196), cell nuclei of the human brain: one folder a patch.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

It is ../SELMA3D_Vessels/prepare.py, the reader of the four SELMA3D structures, run on this one: the pool is every patch
of the deposit's folder shannel_cells, a case is patch_<k>, and the files, checks and conversions are that script's (its
docstring says which). Needs SimpleITK, numpy and requests.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("selma3d", Path(__file__).resolve().parents[1] / "SELMA3D_Vessels" / "prepare.py")
selma3d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selma3d)

if __name__ == "__main__":
    selma3d.standard("SELMA3D_Nuclei")
