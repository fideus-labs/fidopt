"""UCSD-VS-Longitudinal, the tumour at the first examination: one folder a patient, from TCIA (doi.org/10.7937/wefa-cp23).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW holds the collection's NIfTI files, VS_nnnn_01_t1postIAC.nii.gz and VS_nnnn_01_seg_t1postIAC.nii.gz, at any depth,
put there by hand: "Download" on the collection page is an IBM Aspera faspex public link, no account, which Aspera
Connect, IBM's free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5 packages receive
--url=<link> 1285 <path> ... --to-folder=RAW, the paths being /UCSD-VS-Longitudinal/VS_nnnn_01/<file>).

A case is a patient's dedicated post-contrast T1 of the internal auditory canals at the first examination
(VS_nnnn_01_t1postIAC.nii.gz) and the provider's tumour mask drawn on it (VS_nnnn_01_seg_t1postIAC.nii.gz). The pool is
the 157 patients whose first examination has that T1, as the collection's clinical table lists them (CLINICAL); the
package holds its mask beside each. In each patient folder of OUT:

- t1postIAC.nii.gz: the provider's file, copied byte for byte (converted with dcm2niix and defaced by the provider).
- labels.nii.gz: the mask, 1 the tumour, 0 elsewhere, as 8-bit integers under the image's header. It must hold 0 and
  1 only and lie on the image's grid voxel for voxel, or the script stops.

Needs SimpleITK and numpy.
"""
import csv
import io
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

CLINICAL = "https://www.cancerimagingarchive.net/wp-content/uploads/UCSD-VS-Longitudinal_clinical_information-2.tsv"

if sys.argv[1] == "--pool":
    with urllib.request.urlopen(urllib.request.Request(CLINICAL, headers={"User-Agent": "prepare.py"}), timeout=600) as reply:
        rows = csv.DictReader(io.StringIO(reply.read().decode("utf-8-sig")), delimiter="\t")
        patients = {row["ID"][:7] for row in rows if row["ID"].endswith("_01") and row["Has T1postIAC"] == "True"}
    for name in patients:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
files = {p.name: p for p in raw.rglob("VS_*_01_*t1postIAC.nii.gz")}
for name in sys.argv[3:] or info["cases"] + info["development"]:
    path, seg = files.get(f"{name}_01_t1postIAC.nii.gz"), files.get(f"{name}_01_seg_t1postIAC.nii.gz")
    if not (path and seg):
        raise SystemExit(f"{name}: put its {name}_01_t1postIAC.nii.gz and _01_seg_t1postIAC.nii.gz, from the Aspera package, in RAW")
    image, mask = sitk.ReadImage(str(path)), sitk.ReadImage(str(seg))
    spacing = np.array(image.GetSpacing())
    assert mask.GetSize() == image.GetSize() and np.allclose(mask.GetSpacing(), spacing, rtol=1e-3) \
        and np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-3) \
        and np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=0.05 * spacing.min()), f"{seg.name}: the mask is not on the image's grid"
    values = sitk.GetArrayFromImage(mask)
    assert set(np.unique(values)) == {0, 1}, f"{seg.name}: mask values {np.unique(values)}"
    labels = sitk.GetImageFromArray(values.astype(np.uint8))
    labels.CopyInformation(image)
    (out / name).mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, out / name / "t1postIAC.nii.gz")
    sitk.WriteImage(labels, str(out / name / "labels.nii.gz"), True)
    print(name, image.GetSize(), np.round(spacing, 3).tolist(), image.GetPixelIDTypeAsString(), f"{int(values.sum()) * spacing.prod() / 1000:.3f} ml", flush=True)
