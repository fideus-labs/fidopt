"""BCBM-RadioGenomics: one folder a patient, the post-contrast T1 of the first radiosurgery and its metastases, from
TCIA (doi.org/10.7937/rrse-w278).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the collection's 165 patients, BCBM-RadioGenomics-0 to BCBM-RadioGenomics-188 with gaps, as its clinical
table lists them (BCBM-RadioGenomics-Clinical-data_v01_20250321v2.xlsx, on the collection's page).

RAW holds study folders of the collection's NIfTI package, version 1 (Images and Segmentations, CC BY 4.0): an IBM
Aspera faspex public link, no account, to one package of 5.36 GB, BCBM-RadioGenomics_Images_Masks_Dec2024/
BCBM-RadioGenomics-<patient>-<session>/, which IBM's aspera-cli receives one study folder a call (ascli faspex5
packages receive --url=<link> 985 /BCBM-RadioGenomics_Images_Masks_Dec2024/BCBM-RadioGenomics-<n>-0 --to-folder=RAW);
single files are symbolic links the server will not send. A study holds <study>_image_ss_n4.nii.gz, the
skull-stripped, bias-corrected post-contrast T1, and one <study>_mask_<name>.nii.gz a structure contoured for the
treatment, named freely by the clinicians.

A case is a patient's first study, <n>-0. Its files are checked against the digest below (SHA-256 of the sorted lines
"<file> <SHA-256>"), pinned for the descriptor's cases.

- image.nii.gz: the image byte for byte.
- labels.nii.gz: 1 wherever a metastasis mask is not 0, on the image's grid. Every mask is a metastasis except the
  organs at risk, which ORGANS names (brainstem, optic nerves and chiasm, cochleae, orbits, lenses, pituitary stalk).
  A study whose names include a resection cavity, a planning target or a name that may be an organ or a lesion (a bare
  "pons", "cerebellum", "vermis", "thalamus"...) is held out by the descriptor, as is one whose masks nest; the script
  checks none of them reaches it.

Needs SimpleITK and numpy.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

ORGANS = re.compile(r"(?i)^(brain_?stem|bst|bs|medulla|optic.*|opt-.*|.*opt-n.*|r-optic|chiasm|cochlea|orbit_[lr]|lens_[lr]|pit-stalk)$")
HELD = re.compile(r"(?i)cav|bed|surg|resect|^plan|ptv|tgt|^(pons|rpons|rt-pons|cerebell?(um|ar)?\d*|lt-thalamus|left-thalamus|"
                  r"r-hiccpocampus|corpus-callosum|pineal-region|an|leftvent|rlatvent|ltocchorn|s?u?p?vermis|lvermis)$")
DIGESTS = {
    0: "09c56193d6a5ba2d", 1: "489870e9b244be37", 17: "762376a12f255812", 18: "e4113d4c567ca977", 37: "80e141c39f469ced",
    57: "7e002fc0ecf13de8", 58: "8103338307051386", 65: "a6f729dff70c3e00", 67: "f209f48920cbe770", 69: "8c8f164fb587a4cc",
    72: "6f828e78440c0bed", 77: "46c6da76f95def72", 103: "696b4ad5a2bf1e7e", 114: "9e6f7313672de6df", 122: "bd134b506399df47",
    127: "fd0b69d02f2fa743", 130: "fbc1a6860ab8fb24", 145: "c91f993405694291", 147: "c5b2a69c23fc1f91", 155: "b1bfe28d32cf62f6",
    157: "71bddfcf8867b78c", 158: "7234eba2a5cc91ca", 173: "ff4be183c21e6801", 175: "06ce67e7281102a5", 188: "76c2481b59aefb3b",
}
# the numbers below 189 no patient of the collection has
MISSING = {2, 6, 23, 36, 50, 53, 56, 75, 78, 100, 111, 123, 137, 138, 141, 146, 148, 150, 153, 162, 168, 170, 180, 187}

if sys.argv[1] == "--pool":
    for n in sorted(set(range(189)) - MISSING):
        (Path(sys.argv[2]) / f"BCBM-RadioGenomics-{n}").mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
for case in sys.argv[3:] or info["cases"] + info["development"]:
    study = raw / f"{case}-0"
    files = sorted(p.name for p in study.iterdir())
    lines = "".join(f"{n} {hashlib.sha256((study / n).read_bytes()).hexdigest()}\n" for n in files)
    assert hashlib.sha256(lines.encode()).hexdigest()[:16] == DIGESTS[int(case.split("-")[-1])], f"{case}: not the study pinned"
    image = sitk.ReadImage(str(study / f"{case}-0_image_ss_n4.nii.gz"))
    masks = {re.fullmatch(rf"{case}-0_mask_(.+)\.nii\.gz", n)[1]: study / n for n in files if "_mask_" in n}
    assert not [m for m in masks if HELD.search(m)], f"{case}: a name the descriptor holds out"
    lesions = []
    for name, path in masks.items():
        mask = sitk.ReadImage(str(path))
        assert mask.IsSameImageGeometryAs(image), f"{case}: {name} is not on the image's grid"
        if not ORGANS.match(name):
            lesions.append(sitk.GetArrayFromImage(mask) > 0)
    for a in range(len(lesions)):  # nested contours (a lesion and a larger region drawn round it) are held out
        for b in range(a):
            assert (lesions[a] & lesions[b]).sum() <= 0.1 * min(lesions[a].sum(), lesions[b].sum()), f"{case}: masks nest"
    labels = sitk.GetImageFromArray(np.any(lesions, axis=0).astype(np.uint8))
    labels.CopyInformation(image)
    (out / case).mkdir(parents=True, exist_ok=True)
    (out / case / "image.nii.gz").write_bytes((study / f"{case}-0_image_ss_n4.nii.gz").read_bytes())
    sitk.WriteImage(labels, str(out / case / "labels.nii.gz"), True)
    print(case, len(lesions), "metastases", f"{sitk.GetArrayViewFromImage(labels).sum() * np.prod(image.GetSpacing()) / 1000:.2f} mL", flush=True)
