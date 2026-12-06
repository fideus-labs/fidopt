"""UCSD-BMETS-Longitudinal: one folder a patient, from TCIA (doi.org/10.7937/5ejb-9g94).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the brain structures, by ../segment.py

RAW holds the dataset's examination folders (BMETSnnnn_YY/BMETSnnnn_YY-<sequence>.nii.gz), put there by hand from the
collection's Aspera package ("Download" on the collection page: an IBM Aspera public link, no account, which Aspera
Connect or IBM's free ascp fetches, one file at a time if need be). Only the T1c and the segmentation of the first two
timepoints are read. A patient's pair is its first timepoint (fixed) and its second (moving). The pool is the 300
patients with a second timepoint, every one of them, listed by the collection's MRI metadata table (METADATA). The files
are copied as they are: the provider already registered every series to the first timepoint's T1c and resampled it onto
that image's grid, so the two images and their segmentations share one grid. The segmentations (fixed_seg, moving_seg)
are the other label set "lesion", shown and never ranked.

The brain structures that complete the labels (fixed_labels, moving_labels) are SynthSeg's segmentation of each T1c:
FreeSurfer 7.4.1's mri_synthseg --robust --parc, as the KonfAI app SynthSeg of fideus-labs/fidopt-segmentation runs it
(../segment.py, no crop), its subcortical structures and the Desikan-Killiany cortical regions at 1 mm, put back on the
image's grid by nearest neighbour. The T1c is first cropped to the skull-stripped brain (its voxels above 0). Where the
dataset's own segmentation of that date marks tumour, oedema or a resection cavity (its labels 1 to 4), the labels are
set to 0: the classes of a healthy brain mean nothing there, and that tissue changes between the two dates. FastSurfer
was tried first and left most of the cortex unlabelled on several T1c (BMETS0049 at its first date: 61 ml of cortex).
"""
import json
import shutil
import sys
import urllib.request
from pathlib import Path

METADATA = "https://www.cancerimagingarchive.net/wp-content/uploads/UCSD-BMETS-Longitudinal_TCIA_MRImetadata.tsv"

if sys.argv[1] == "--labels":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from segment import synthseg_labels
    synthseg_labels(Path(__file__).parent, "t1c.nii.gz", "seg.nii.gz")
    sys.exit()
if sys.argv[1] == "--pool":
    with urllib.request.urlopen(urllib.request.Request(METADATA, headers={"User-Agent": "prepare.py"}), timeout=600) as reply:
        studies = [line.split("\t")[0] for line in reply.read().decode("utf-8-sig").splitlines()]
    for study in studies:
        if study.startswith("BMETS") and study.endswith("_02"):
            (Path(sys.argv[2]) / study[:9]).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    files = {f"{side}_{sequence}.nii.gz": raw / f"{patient}_{timepoint}" / f"{patient}_{timepoint}-{sequence}.nii.gz"
             for side, timepoint in (("fixed", "01"), ("moving", "02")) for sequence in ("t1c", "seg")}
    for source in files.values():
        if not source.exists():
            raise SystemExit(f"{patient}: put {source.relative_to(raw)}, from the collection's Aspera package, in RAW")
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        shutil.copyfile(source, folder / name)
    print(patient, flush=True)
