"""SPIDER: one folder a study, from the dataset's two archives (images.zip and masks.zip of zenodo.org/records/10159290).

    python prepare.py IMAGES MASKS OUT [<study> ...]

IMAGES and MASKS are the archives, or their links (https://zenodo.org/api/records/10159290/files/images.zip/content
and .../masks.zip/content), which are then read in place by HTTP range requests: only the studies asked for are
downloaded, not the 3.7 GB of images. The studies are the descriptor's test and development cases, or the ones named.

A study's sagittal T1 is the fixed image and its sagittal T2 the moving one (the T2 SPACE of some studies is not
used); each series' mask, same name in masks/, is its labels, on that series' grid. Every study that has both series
is a case: 190 of the 218, each with a mask on each series; the 28 others have no second image (20 a T2 only, 6 a T1
only, 2 a T2 SPACE only). The files are copied as they are, renamed:
<study>_t1.mha -> fixed_T1.mha and fixed_labels.mha, <study>_t2.mha -> moving_T2.mha and moving_labels.mha.
Standard library only, and requests for the links.
"""
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

PIN = json.loads((Path(__file__).parent / 'source.json').read_text())
for arg, kind in ((sys.argv[1], 'images'), (sys.argv[2], 'masks')):
    if arg.startswith(('http://', 'https://')) and arg != PIN[kind]['url']:
        raise SystemExit(f'{arg}: not the pinned provider URL')
images, masks, out = open_zip(sys.argv[1]), open_zip(sys.argv[2]), Path(sys.argv[3])
for source, kind in ((images, 'images'), (masks, 'masks')):
    size = getattr(getattr(source.fp, 'raw', None), 'size', None)
    if size is not None and size != PIN[kind]['size']:
        raise OSError(f'{kind}: provider archive size changed')
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for study in sys.argv[4:] or info["cases"] + info["development"]:
    if study not in info["cases"] + info["development"]:
        raise SystemExit(f'{study}: not a reserved study')
    folder = out / study
    folder.mkdir(parents=True, exist_ok=True)
    for source, member, name in ((images, "images/{}_t1.mha", "fixed_T1.mha"), (images, "images/{}_t2.mha", "moving_T2.mha"),
                                 (masks, "masks/{}_t1.mha", "fixed_labels.mha"), (masks, "masks/{}_t2.mha", "moving_labels.mha")):
        key = member.format(study)
        with source.open(key) as data, open(folder / name, "wb") as target:
            shutil.copyfileobj(data, target, 1 << 24)
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != PIN['members'][key]['sha256']:
            (folder / name).unlink()
            raise OSError(f'{key}: source bytes differ from the pinned Zenodo file')
    print(study, flush=True)
