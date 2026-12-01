"""READ-PE (Pixel-level annotated dataset of CT images of acute pulmonary embolism): one folder a CT pulmonary
angiography, from the authors' figshare item 22345240 (version 1, CC0), one zip of 5,123,532,863 bytes (figshare's MD5
9fa6755a0c5f832ef8817bcd4ea949f6, not checked: the zip is read by ranges, its size and each member's CRC are), no account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The zip is read by HTTP ranges, only the members asked for, nothing to RAW; the pool is its 40 exams. Its size is
checked against the one pinned and zipfile checks each member's CRC. An exam <nn>GE (GE Revolution) or <nn>TS (Toshiba
Aquilion) gets:

- image.nii.gz: its DICOM slices (CT scans (DICOM files)/<GE|TOSHIBA> (DICOM files)/<exam>/), read as
  ../ACRIN6668_CTPET_Syn/prepare.py reads a series (the grid from the slices' own positions, each slice within 0.1 mm
  of the even grid), in whole Hounsfield units, 16 bits signed.
- labels.nii.gz: Ground truth (pixel level segmentation - NiFTI files)/<GE|TOSHIBA> (NiFTI files)/<exam>.nii.gz, the
  emboli, 1, drawn on the image's voxels: of the image's size, origin and axes, its slice spacing rounded by its
  conversion (0.801 mm for the DICOM's 0.800), so it is given the image's geometry, voxel for voxel.

Needs SimpleITK, numpy, pydicom and requests.
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fetch import open_zip

ARCHIVE = ("https://ndownloader.figshare.com/files/39758290", 5123532863)
ROOT = "Files Pixel-level annotated dataset of computed tomography images of acute pulmonary embolism/"
VENDOR = {"GE": "GE", "TS": "TOSHIBA"}
EXAMS = [f"{n:02d}{v}" for v in VENDOR for n in range(1, 21)]

if sys.argv[1] == "--pool":
    for exam in EXAMS:
        (Path(sys.argv[2]) / exam).mkdir(parents=True, exist_ok=True)
    sys.exit()

spec = importlib.util.spec_from_file_location("acrin_prepare", HERE.parent / "ACRIN6668_CTPET_Syn" / "prepare.py")
acrin = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acrin)
archive = open_zip(ARCHIVE[0], expires=5)  # figshare answers with a signed link that expires after 10 s
if archive.fp.raw.size != ARCHIVE[1]:
    raise SystemExit("the archive is not the one pinned")
members = archive.namelist()
out = Path(sys.argv[2])
info = json.loads((HERE / "dataset.json").read_text())
for name in sys.argv[3:] or info["cases"] + info["development"]:
    vendor = VENDOR[name[2:]]
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    slices = [m for m in members if m.startswith(f"{ROOT}CT scans (DICOM files)/{vendor} (DICOM files)/{name}/") and not m.endswith("/")]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        for k, member in enumerate(slices):
            Path(tmp, f"{k:05d}.dcm").write_bytes(archive.read(member))
        image = acrin.read(Path(tmp))
    image = sitk.Cast(sitk.Round(image), sitk.sitkInt16)
    (folder / "mask.nii.gz").write_bytes(archive.read(f"{ROOT}Ground truth (pixel level segmentation - NiFTI files)/{vendor} (NiFTI files)/{name}.nii.gz"))
    emboli = sitk.ReadImage(str(folder / "mask.nii.gz"))
    (folder / "mask.nii.gz").unlink()
    same = emboli.GetSize() == image.GetSize() and np.allclose(emboli.GetOrigin(), image.GetOrigin(), atol=0.5) and \
        np.allclose(emboli.GetDirection(), image.GetDirection(), atol=1e-3) and np.allclose(emboli.GetSpacing(), image.GetSpacing(), rtol=2e-3)
    values = set(np.unique(sitk.GetArrayViewFromImage(emboli)).tolist())
    if not same or not values <= {0, 1}:
        raise SystemExit(f"{name}: the mask is not on the image's voxels or holds {sorted(values)}")
    labels = sitk.Cast(emboli, sitk.sitkUInt8)
    labels.CopyInformation(image)  # the same voxels; the NIfTI's slice spacing is rounded (0.801 for 0.800 mm)
    sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(name, image.GetSize(), np.round(image.GetSpacing(), 3), int(sitk.GetArrayViewFromImage(labels).sum()), "embolus voxels", flush=True)
