"""Vestibular-Schwannoma-MC-RC2: one folder a patient, from TCIA (doi.org/10.7937/bq0z-xa62).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the collection's NIfTI files, VS_MC_RC2_<nnn>_<date>_T1C.nii.gz and ..._T1C_seg.nii.gz, at any depth, put
there by hand: a case's T1C files and their masks are enough. "Download" on the collection page (Images and
Segmentations, 6 GB, version 1 of 2025-11-05) is an IBM Aspera faspex public link, no account, which Aspera Connect,
IBM's free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5 packages receive --url=<link>
1175 <path> ... --to-folder=RAW, the paths being /Vestibular-Schwannoma-MC-RC2_Oct2025/<file>).

A case is a patient: the contrast-enhanced T1 of the first examination, by its date, that has a tumour mask, and that
mask. The pool is the 185 patients with such an examination: those with a T1C in the collection's metadata table
(METADATA, 186 of its 190), less VS_MC_RC2_106, whose T1C has no mask in the package. In each patient folder of OUT:

- T1C.nii.gz: the provider's file, copied byte for byte (64-bit floats, reoriented and defaced by the provider).
- labels.nii.gz: the mask, 1 the tumour, 0 elsewhere, as 8-bit integers under the image's header. It must hold 0 and
  1 only and lie on the image's grid voxel for voxel, or the script stops.

Needs SimpleITK and numpy.
"""
import csv
import io
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

METADATA = "https://www.cancerimagingarchive.net/wp-content/uploads/VS-MC-RC2_Metadata_Oct2025.tsv"
NO_MASK = {"VS_MC_RC2_106"}  # a T1C in the table, no tumour mask in the package

if sys.argv[1] == "--pool":
    with urllib.request.urlopen(urllib.request.Request(METADATA, headers={"User-Agent": "prepare.py"}), timeout=600) as reply:
        rows = csv.DictReader(io.StringIO(reply.read().decode("utf-8-sig")), delimiter="\t")
        patients = {row["Patient_ID"] for row in rows if row["Scan_Type"] == "T1C"} - NO_MASK
    for name in patients:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
first = {}  # patient -> its first T1C that has a mask; the names sort by date
for path in sorted(raw.rglob("VS_MC_RC2_*_T1C.nii.gz"), key=lambda p: p.name):
    match = re.fullmatch(r"(VS_MC_RC2_\d+)_\d{4}-\d\d-\d\d_T1C\.nii\.gz", path.name)
    if match and path.with_name(path.name.replace("_T1C.", "_T1C_seg.")).exists():
        first.setdefault(match[1], path)
for name in sys.argv[3:] or info["cases"] + info["development"]:
    if name not in first:
        raise SystemExit(f"{name}: put its {name}_<date>_T1C.nii.gz and _T1C_seg.nii.gz, from the Aspera package, in RAW")
    path = first[name]
    image, mask = sitk.ReadImage(str(path)), sitk.ReadImage(str(path.with_name(path.name.replace("_T1C.", "_T1C_seg."))))
    spacing = np.array(image.GetSpacing())
    assert mask.GetSize() == image.GetSize() and np.allclose(mask.GetSpacing(), spacing, rtol=1e-3) \
        and np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-3) \
        and np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=0.05 * spacing.min()), f"{path.name}: the mask is not on the image's grid"
    values = sitk.GetArrayFromImage(mask)
    assert set(np.unique(values)) == {0, 1}, f"{path.name}: mask values {np.unique(values)}"
    labels = sitk.GetImageFromArray(values.astype(np.uint8))
    labels.CopyInformation(image)
    (out / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / name / "T1C.nii.gz")
    sitk.WriteImage(labels, str(out / name / "labels.nii.gz"), True)
    print(name, path.name[14:24], image.GetSize(), np.round(spacing, 3).tolist(), f"{int(values.sum()) * spacing.prod() / 1000:.3f} ml", flush=True)
