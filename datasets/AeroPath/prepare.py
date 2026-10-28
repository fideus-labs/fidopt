"""AeroPath: one folder a CT, from the dataset's archive (AeroPath.zip, 5.0 GB, md5 3fd5106c175c85d60eaece220f5dfd87, on
zenodo.org/records/10069289):

    python prepare.py AeroPath.zip OUT [CASE ...]
    python prepare.py https://zenodo.org/records/10069289/files/AeroPath.zip OUT [CASE ...]
    python prepare.py FOLDER OUT [CASE ...]

A CASE is the number of the dataset's folder, 1 to 27, and keeps it as its name; by default the descriptor's test and
development cases. From the URL only their files are read out of the archive (HTTP range requests, 70 to 270 MB a
case), not the 5 GB. FOLDER holds the case folders 1 to 27: the archive unpacked (its AeroPath folder), or data/ of
the copy on Hugging Face (huggingface.co/datasets/andreped/AeroPath, revision 6d0f831), the same files and faster to
download: the 60 files of the 20 cases built match the archive's sizes and CRC-32.

Two files of a case are copied byte for byte: <n>_CT_HR.nii.gz as image.nii.gz (Hounsfield units) and
<n>_CT_HR_label_airways.nii.gz, the airway tree (0 and 1), as labels.nii.gz. On the 20 cases built, each airway mask
holds only 0 and 1 and lies on its CT's grid exactly as ITK reads the two. The lung masks
(<n>_CT_HR_label_lungs.nii.gz) are left out: nothing says how they were made (the descriptor's notes). Standard
library only, and requests for the URL.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

source, out = sys.argv[1], Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
if Path(source).is_dir():  # the case folders, unpacked
    member = lambda name: open(Path(source) / name, "rb")
else:
    archive = open_zip(source)
    member = lambda name: archive.open(f"AeroPath/{name}")
for case in sys.argv[3:] or info["cases"] + info["development"]:
    (out / case).mkdir(parents=True, exist_ok=True)
    for name, target in (("", "image.nii.gz"), ("_label_airways", "labels.nii.gz")):
        with member(f"{case}/{case}_CT_HR{name}.nii.gz") as stream, open(out / case / target, "wb") as copy:
            shutil.copyfileobj(stream, copy, 1 << 24)
    print(case, flush=True)
