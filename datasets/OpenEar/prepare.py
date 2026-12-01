"""OpenEar (zenodo.org/records/1473724, CC BY 4.0): one folder a pair of temporal-bone specimens, the registered CBCT
of each and, on it, the structures both specimens hold whole, as one label map.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a pair FIXED__MOVING of specimens. The pool is the descriptor's three pairs: a specimen is in one pair only,
within OpenEar_Seg's test and development specimens, so GAMMA, its third development specimen, is in none, and BETA has
no registered CBCT. The deposit holds one zip a specimen (ALPHA.zip ... THETA.zip, 4 to 14 GB). Two members of each are
read, by HTTP range requests, into a temporary folder in RAW: the CBCT of the full, unembedded specimen in
05_Registred_Slicer_Volumes (ALPHA has none: its only CBCT, of the specimen cut for embedding) and the Slicer
segmentation 06_Segmentation/Segmentation.seg.nrrd, one binary component a structure, named, on its own box and grid
(DELTA's at half the CBCT's spacing). The CBCT is kept as delivered; each kept component is sampled onto it by nearest
neighbour through the two files' physical headers, the provider's registration.

- fixed.nii.gz, moving.nii.gz: the two CBCTs.
- fixed_labels.nii.gz, moving_labels.nii.gz: the structures dataset.json lists, numbered as it numbers them. The temporal
  bone and sinus and dura are never kept (see the notes). A structure that touches a face of its segmentation box in
  either specimen is cut there: it is left out of both maps of the pair (DELTA's vestibulocochlear nerve, so in
  DELTA__ZETA). A voxel two kept structures claim is left at 0.

Needs SimpleITK, numpy and requests.
"""
import hashlib
import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

# OpenEar_Seg's reader of the Slicer segmentation, a slice at a time into one bit a component
spec = importlib.util.spec_from_file_location("openear_seg", Path(__file__).resolve().parents[1] / "OpenEar_Seg" / "prepare.py")
seg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(seg)

DEPOSIT = "https://zenodo.org/api/records/1473724/files/{}.zip/content"
SCANS = r"05_Registred_Slicer_Volumes/CBCT_(Unembedded|UNEMBEDDED|UNEMBEDDED_Delta|Alpha)\.nrrd"
SEGMENTATION = "06_Segmentation/Segmentation.seg.nrrd"
# the structure each spelling of a segment's name stands for (its letters, lower case)
NAMES = {
    "scala_tympani": ("scalatympani",), "scala_vestibuli": ("scalavestibuli",), "malleus": ("malleus",),
    "incus": ("incus",), "stapes": ("stapes",),
    "vestibulocochlear_nerve": ("cochleovestibularnerve", "vestibucochlearnerve", "vestibulcochlearnerve", "cochleovest"),
    "facial_nerve": ("facialnerve",), "chorda_tympani": ("chorda", "chordatympani"),
    "tympanic_membrane": ("tympanicdrum", "tympanicmembrane"),
}

here = Path(__file__).parent
info = json.loads((here / "dataset.json").read_text())
pairs = info["cases"] + info["development"]
if sys.argv[1] == "--pool":
    for pair in pairs:
        (Path(sys.argv[2]) / pair).mkdir(parents=True, exist_ok=True)
    sys.exit()

kept = {name: int(k) for k, name in info["truth"]["labels"].items()}
checksums = json.loads((here / "source_checksums.json").read_text())  # {"<SPECIMEN>.zip/<member>": sha256}


def member(specimen: str, archive, name: str, folder: Path) -> Path:
    """The member written to folder, read 16 MB a range request (a 300 MB one breaks now and then), and checked."""
    path = folder / f"{specimen}_{name.rpartition('/')[2]}"
    for attempt in range(3):
        try:
            digest = hashlib.sha256()
            with archive.open(name) as source, open(path, "wb") as file:
                while chunk := source.read(1 << 24):
                    digest.update(chunk), file.write(chunk)
            break
        except OSError:
            if attempt == 2:
                raise
    assert digest.hexdigest() == checksums[f"{specimen}.zip/{name}"], f"{specimen} {name}: the deposit changed"
    return path


def specimen(name: str) -> tuple[sitk.Image, dict[str, np.ndarray], set[str]]:
    """The CBCT, each kept structure's mask on it, and the structures that touch a face of their segmentation box."""
    archive = open_zip(DEPOSIT.format(name))
    scan, = [m for m in archive.namelist() if re.fullmatch(SCANS, m)]
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as folder:
        image = sitk.ReadImage(str(member(name, archive, scan, Path(folder))))
        bits, names = seg.components(member(name, archive, SEGMENTATION, Path(folder)))
    faces = [np.take(sitk.GetArrayViewFromImage(bits), i, axis) for axis in range(3) for i in (0, -1)]
    bits = sitk.GetArrayFromImage(sitk.Resample(bits, image, sitk.Transform(), sitk.sitkNearestNeighbor, 0))
    masks, cut = {}, set()
    for k, segment in enumerate(names):
        letters = re.sub("[^a-z]", "", segment.lower())
        structure = next((s for s, spellings in NAMES.items() if letters in spellings), None)
        if structure not in kept:
            continue
        assert structure not in masks, f"{name}: two segments for {structure}"
        if any((face >> k & 1).any() for face in faces):
            cut.add(structure)
        masks[structure] = (bits >> k & 1) > 0
        assert masks[structure].any(), f"{name}: {structure} empty"
    assert set(masks) == set(kept), f"{name} lacks {set(kept) - set(masks)}"
    print(name, scan.rpartition("/")[2], image.GetSize(), "cut by the box:", sorted(cut) or "none", flush=True)
    return image, masks, cut


sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(4)
Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
for pair in sys.argv[3:] or pairs:
    assert pair in pairs, f"unknown pair {pair}"
    folder = Path(sys.argv[2]) / pair
    folder.mkdir(parents=True, exist_ok=True)
    sides = [specimen(name) for name in pair.split("__")]
    whole = set(kept) - sides[0][2] - sides[1][2]
    for side, (image, masks, _) in zip(("fixed", "moving"), sides):
        labels, claimed = np.zeros(image.GetSize()[::-1], np.uint8), np.zeros(image.GetSize()[::-1], np.uint8)
        for structure in whole:
            labels[masks[structure]] = kept[structure]
            claimed += masks[structure]
        labels[claimed > 1] = 0
        out = sitk.GetImageFromArray(labels)
        out.CopyInformation(image)
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        sitk.WriteImage(out, str(folder / f"{side}_labels.nii.gz"), True)
        print(pair, side, f"{int((claimed > 1).sum())} voxels claimed twice,", {s: int(masks[s].sum()) for s in sorted(whole)}, flush=True)
    del sides
