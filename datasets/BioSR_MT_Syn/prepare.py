"""BioSR (figshare 13264793, version 9), microtubules: one folder a cell of Microtubules.zip, its wide-field image at
the lowest signal level and the linear SIM image of the same field, 2D.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

It is ../BioSR_Actin_Syn/prepare.py, the reader of the four BioSR structures, run on this one: a case is a cell,
mt_036 for Cell_036, the pool is the cells mt_001 to mt_050, and the files and checks are that script's (its
docstring says which). Needs SimpleITK, numpy, scipy and requests.
"""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("biosr", Path(__file__).resolve().parents[1] / "BioSR_Actin_Syn" / "prepare.py")
biosr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(biosr)

if __name__ == "__main__":
    biosr.standard("BioSR_MT_Syn")
