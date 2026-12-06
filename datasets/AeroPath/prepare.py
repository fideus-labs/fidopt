"""AeroPath: one folder a CT, from the dataset's archive (AeroPath.zip, 5,044,147,240 bytes, md5
3fd5106c175c85d60eaece220f5dfd87, on zenodo.org/records/10069289).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A CASE is the number of the dataset's folder, 1 to 27, and keeps it as its name; the pool is the 27. Only the files of
the cases asked are read out of the archive (HTTP range requests, 70 to 270 MB a case), not the 5 GB, nothing is
written to RAW, and zipfile checks each one's CRC-32.

Two files of a case are copied byte for byte: <n>_CT_HR.nii.gz as image.nii.gz (Hounsfield units) and
<n>_CT_HR_label_airways.nii.gz, the airway tree (0 and 1), as labels.nii.gz. On the 20 cases built, each airway mask
holds only 0 and 1 and lies on its CT's grid exactly as ITK reads the two. The lung masks
(<n>_CT_HR_label_lungs.nii.gz) are left out: nothing says how they were made (the descriptor's notes). Needs
requests.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/api/records/10069289/files/AeroPath.zip/content"
SIZE = 5044147240

archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("AeroPath.zip is not the archive pinned")
if sys.argv[1] == "--pool":
    for name in archive.namelist():
        if name.endswith("_CT_HR.nii.gz"):
            (Path(sys.argv[2]) / name.split("/")[1]).mkdir(parents=True, exist_ok=True)
    sys.exit()

out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    (out / case).mkdir(parents=True, exist_ok=True)
    for name, target in (("", "image.nii.gz"), ("_label_airways", "labels.nii.gz")):
        member = f"AeroPath/{case}/{case}_CT_HR{name}.nii.gz"
        with archive.open(member) as stream, open(out / case / target, "wb") as copy:
            shutil.copyfileobj(stream, copy, 1 << 24)
    print(case, flush=True)
