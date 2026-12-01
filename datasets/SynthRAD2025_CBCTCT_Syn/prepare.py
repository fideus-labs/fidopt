"""SynthRAD2025_CBCTCT_Syn: one folder a patient, from SynthRAD2025's Task 2 training archive,
synthRAD2025_Task2_Train.zip (zenodo.org/records/15373853, 11,978,062,547 bytes, CC BY-NC 4.0), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the archive's 514 abdomen and thorax patients, listed from its members. A case <region>_<id> is one patient:
its CT, its CBCT and the challenge's body mask, copied byte for byte from the archive (ct.mha, cbct.mha, mask.mha);
zipfile checks each member's CRC. Nothing is written to RAW. Needs requests.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/15373853/files/synthRAD2025_Task2_Train.zip/content"
SIZE = 11978062547
FOLDER = "synthRAD2025_Task2_Train/Task2/"

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("synthRAD2025_Task2_Train.zip is not the archive pinned")
if sys.argv[1] == "--pool":
    for item in archive.namelist():
        if match := re.fullmatch(rf"{FOLDER}(AB|TH)/(\w+)/ct\.mha", item):
            (Path(sys.argv[2]) / f"{match[1]}_{match[2]}").mkdir(parents=True, exist_ok=True)
    sys.exit()
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
out = Path(sys.argv[2])
for case in sys.argv[3:] or info["cases"] + info["development"]:
    region, patient = case.split("_")
    (out / case).mkdir(parents=True, exist_ok=True)
    for file in ("ct", "cbct", "mask"):
        (out / case / f"{file}.mha").write_bytes(archive.read(f"{FOLDER}{region}/{patient}/{file}.mha"))
    print(case, flush=True)
