"""SynthRAD_BrainCBCTCT: one folder a patient, from SynthRAD2023's Task2.zip (zenodo.org/records/7260705), read by HTTP
ranges; see ../synthrad.py.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the labels

The pool is the archive's 180 brain patients, listed from its members. Nothing is written to RAW.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip
from synthrad import ARCHIVES, labels, prepare

if __name__ == "__main__":
    here = Path(__file__).parent
    if sys.argv[1] == "--pool":
        url, size = ARCHIVES["Task2"]
        archive = open_zip(url)
        if archive.fp.raw.size != size:
            raise SystemExit("Task2.zip is not the archive pinned")
        for item in archive.namelist():
            if match := re.fullmatch(r"Task2/brain/(\w+)/cbct\.nii\.gz", item):
                (Path(sys.argv[2]) / f"brain_{match[1]}").mkdir(parents=True, exist_ok=True)
    elif sys.argv[1] == "--labels":
        labels(here, "cbct")
    else:
        prepare(here, "Task2", "cbct", Path(sys.argv[2]), sys.argv[3:])
