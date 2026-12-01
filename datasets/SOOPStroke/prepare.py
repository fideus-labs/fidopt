"""Stroke Outcome Optimization Project (OpenNeuro ds004889, version 1.1.2): one folder a patient, read file by file
from OpenNeuro's public S3 bucket (https://s3.amazonaws.com/openneuro.org/ds004889/), without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a patient, named as the dataset names it (sub-110). The pool, listed from the bucket, is 1,437 patients:
the 1,451 with a mask of the acute lesion
(derivatives/lesion_masks/sub-<n>/dwi/sub-<n>_space-TRACE_desc-lesionAcute_mask.nii.gz) less two whose ADC map is not
on its trace image's grid (sub-235 and sub-1233) and, since 2026-10-19, twelve who may be a subject of the corpus's
ChronicStrokeT2 (MAYBE_IN_ARC). A case's three files are downloaded to RAW/<case>/ (trace.nii.gz, adc.nii.gz,
mask.nii.gz). Uses the standard library, numpy and SimpleITK.

image.nii holds the two diffusion images of the patient as one image of two components a voxel, in the order of
"channels": the trace-weighted image at b=1000 (dwi/sub-<n>_rec-TRACE_dwi.nii.gz), then the ADC map
(dwi/sub-<n>_rec-ADC_dwi.nii.gz). Both come as 16-bit integers in a 4D file of one volume, on one grid, which the
script checks; the ADC carries a scale in its header (Philips' slope), which reading applies, so the two are written
as 32-bit floats, the trace image's integers exactly, under the trace image's header. image.nii is written
uncompressed: fidopt build compresses it the same way every time. lesion.nii.gz is the mask of the acute lesion,
written 1 inside (15 of the 1,451 masks store their lesion as 2 or 3) under the trace image's header: the mask is a
3D file on the same voxels.

Left out: the T1 and the FLAIR, which lie on other grids; the masks of the chronic lesions (desc-lesionChronic, 203
patients) and the combined masks (desc-lesion); the five patients who have a chronic mask only (sub-11, sub-251,
sub-1311, sub-1613, sub-1724).
"""
import json
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

BUCKET = "https://s3.amazonaws.com/openneuro.org/"
MASKS = "ds004889/derivatives/lesion_masks/"
LEFT_OUT = {"sub-235", "sub-1233"}  # the ADC map is not on the trace image's grid
# patients who may be a ChronicStrokeT2 subject: left-sided lesion, compatible demographics, date and volume, and a lesion
# in the same region of the head (2026-10-19, when the test set grew; the descriptor's notes)
MAYBE_IN_ARC = {"sub-28", "sub-289", "sub-356", "sub-466", "sub-755", "sub-848", "sub-975", "sub-1154", "sub-1189", "sub-1360", "sub-1519", "sub-1571"}


def pool() -> list[str]:
    """The patients with a mask of the acute lesion: the bucket's listing, 1,000 keys a page."""
    found, token = set(), None
    while True:
        query = {"list-type": "2", "prefix": MASKS, **({"continuation-token": token} if token else {})}
        with urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(query)}", timeout=120) as answer:
            page = answer.read().decode()
        found.update(key.split("/")[3] for key in re.findall(r"<Key>([^<]+)</Key>", page) if "desc-lesionAcute_" in key)
        token = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", page)
        if not token:
            return sorted(found - LEFT_OUT - MAYBE_IN_ARC, key=lambda name: int(name[4:]))
        token = token.group(1)


def volume(path: Path) -> sitk.Image:
    """The file's one volume as a 3D image."""
    image = sitk.ReadImage(str(path))
    return image[:, :, :, 0] if image.GetDimension() == 4 else image


if sys.argv[1] == "--pool":
    for name in pool():
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
cases = sys.argv[3:] or info["cases"] + info["development"]
if set(cases) & LEFT_OUT:
    raise SystemExit(f"left out (see the docstring): {sorted(set(cases) & LEFT_OUT)}")
for case in cases:
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    (raw / case).mkdir(parents=True, exist_ok=True)
    files = {"trace": f"ds004889/{case}/dwi/{case}_rec-TRACE_dwi.nii.gz", "adc": f"ds004889/{case}/dwi/{case}_rec-ADC_dwi.nii.gz",
             "mask": f"{MASKS}{case}/dwi/{case}_space-TRACE_desc-lesionAcute_mask.nii.gz"}
    for name, key in files.items():
        urllib.request.urlretrieve(BUCKET + key, raw / case / f"{name}.nii.gz")
    trace, adc, mask = (volume(raw / case / f"{name}.nii.gz") for name in files)
    for name, other in (("ADC map", adc), ("mask", mask)):
        assert other.GetSize() == trace.GetSize() and np.allclose(other.GetOrigin(), trace.GetOrigin(), atol=0.01) and \
            np.allclose(other.GetSpacing(), trace.GetSpacing(), atol=1e-3) and \
            np.allclose(other.GetDirection(), trace.GetDirection(), atol=1e-3), f"{case}: the {name} is not on the trace image's grid"
    image = sitk.Compose([sitk.Cast(trace, sitk.sitkFloat32), sitk.Cast(adc, sitk.sitkFloat32)])
    image.CopyInformation(trace)
    sitk.WriteImage(image, str(folder / "image.nii"))
    lesion = sitk.Cast(mask != 0, sitk.sitkUInt8)
    assert sitk.GetArrayViewFromImage(lesion).any(), f"{case}: an empty mask"
    lesion.CopyInformation(trace)
    sitk.WriteImage(lesion, str(folder / "lesion.nii.gz"), True)
    print(case, flush=True)
