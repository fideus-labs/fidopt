"""ISLES 2022: one folder a case, from the training set (ISLES-2022.zip of zenodo.org/records/7153326).

    python prepare.py ISLES-2022.zip OUT [CASE ...]

The archive (1.7 GB), or its URL (https://zenodo.org/api/records/7153326/files/ISLES-2022.zip/content), from which
only the cases asked for are read (all 250 by default). A case is named as the dataset names its patient,
strokecase0001 to strokecase0250, without the "sub-" of BIDS. Uses the standard library, and requests for the URL.

The image is the diffusion-weighted image at b=1000 (dwi.nii.gz) and the label map the dataset's mask of the stroke
lesions, 1 inside, on the grid of that image (msk.nii.gz), both copied as they are. The ADC map and the FLAIR, which
the annotators also read, the scanners' JSON files and the snapshots are left out: a case holds one image. No case is
dropped. Three (strokecase0150, strokecase0151, strokecase0170) have an empty mask, no infarct having been found:
they are prepared like the others, and the draw leaves them out (dataset.json).
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

FILES = {"dwi.nii.gz": "ISLES-2022/sub-{0}/ses-0001/dwi/sub-{0}_ses-0001_dwi.nii.gz",
         "msk.nii.gz": "ISLES-2022/derivatives/sub-{0}/ses-0001/sub-{0}_ses-0001_msk.nii.gz"}

source, out = sys.argv[1], Path(sys.argv[2])
archive = open_zip(source)
cases = sys.argv[3:] or sorted({name.split("/")[1][len("sub-"):] for name in archive.namelist() if name.startswith("ISLES-2022/sub-")})
for case in cases:
    (out / case).mkdir(parents=True, exist_ok=True)
    for name, member in FILES.items():
        with archive.open(member.format(case)) as stream, open(out / case / name, "wb") as target:
            shutil.copyfileobj(stream, target, 1 << 24)
    print(case, flush=True)
