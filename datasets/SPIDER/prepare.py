"""SPIDER: one folder a study, from the dataset's two archives (images.zip and masks.zip of zenodo.org/records/10159290).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archives (source.json: their URLs and sizes) are read in place by HTTP range requests, nothing to RAW: only the
studies asked for are downloaded, not the 3.7 GB of images. The studies are the ones named, any of the pool, by
default the descriptor's test and development cases. zipfile checks each file against the CRC-32 its archive records,
and source.json pins the sha256 of the test and development studies' files, checked too.

A study's sagittal T1 is the fixed image and its sagittal T2 the moving one (the T2 SPACE of some studies is not
used); each series' mask, same name in masks/, is its labels, on that series' grid. Every study that has both series
is a case: 190 of the 218, each with a mask on each series; the 28 others have no second image (20 a T2 only, 6 a T1
only, 2 a T2 SPACE only). The pool is the 190, listed from the images archive's members. The files are copied as
they are, renamed:
<study>_t1.mha -> fixed_T1.mha and fixed_labels.mha, <study>_t2.mha -> moving_T2.mha and moving_labels.mha.
Standard library only, and requests.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

PIN = json.loads((Path(__file__).parent / 'source.json').read_text())
images, masks = open_zip(PIN['images']['url']), open_zip(PIN['masks']['url'])
for source, kind in ((images, 'images'), (masks, 'masks')):
    if source.fp.raw.size != PIN[kind]['size']:
        raise OSError(f'{kind}: provider archive size changed')
if sys.argv[1] == '--pool':
    members = set(images.namelist())
    for member in members:
        study = member.removeprefix('images/').removesuffix('_t1.mha')
        if member == f'images/{study}_t1.mha' and f'images/{study}_t2.mha' in members:
            (Path(sys.argv[2]) / study).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for study in sys.argv[3:] or info["cases"] + info["development"]:
    folder = out / study
    folder.mkdir(parents=True, exist_ok=True)
    for source, member, name in ((images, "images/{}_t1.mha", "fixed_T1.mha"), (images, "images/{}_t2.mha", "moving_T2.mha"),
                                 (masks, "masks/{}_t1.mha", "fixed_labels.mha"), (masks, "masks/{}_t2.mha", "moving_labels.mha")):
        key = member.format(study)
        with source.open(key) as data, open(folder / name, "wb") as target:
            shutil.copyfileobj(data, target, 1 << 24)  # zipfile checks the CRC-32 once the member is read
        pin = PIN['members'].get(key)  # the test and development studies' files
        if pin and hashlib.sha256((folder / name).read_bytes()).hexdigest() != pin['sha256']:
            (folder / name).unlink()
            raise OSError(f'{key}: source bytes differ from the pinned Zenodo file')
    print(study, flush=True)
