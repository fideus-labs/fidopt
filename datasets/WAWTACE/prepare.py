"""WAW-TACE (zenodo.org/records/12741586, CC BY 4.0): one folder a patient, the CT its tumour masks were drawn on and
the masks as one label map.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The deposit holds 854 CTs of 233 patients, one a phase (<patient>_<phase>_scan.nii.gz in four zips of 10 to 13 GB:
0 before contrast, 1 late arterial, 2 portal venous, 3 delayed), and 377 tumour masks, one a tumour
(<patient>_<phase>_<n>_tumor_seg.nrrd in a zip of 2 MB), all of a patient on one phase. A case is that CT, named as
the deposit names it (527_1): only its member is read from the zips, by HTTP range requests (14 to 214 MB, 51 MB as
a rule), and its masks from the mask zip the same way; nothing is written to RAW, and zipfile checks each member's
CRC-32. The pool is the 233 patients' CTs that hold their masks, from the mask zip's member list.

- image.nii.gz: the deposit's file as delivered, in Hounsfield units.
- labels.nii.gz: 1 where any of the patient's masks is not 0, on the CT's grid. Most masks are on that grid voxel for
  voxel; one that is not (27_1_1, drawn on a coronal reformat with slices 5 mm apart; 27_1_0 and 27_1_2, a slice
  more or less than the CT) is placed by its position in the world, each CT voxel taking the nearest of the mask's.
  Two files hold two segments (121_1_0, 65_2_0): both are tumour. 63_1_0.nrrd, a second copy of 63_1_0_tumor_seg.nrrd,
  is not read.

Needs SimpleITK, numpy and requests.
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

DEPOSIT = "https://zenodo.org/api/records/12741586/files/{}/content"
MASKS = "tumor_masks_wawtace_v1_08_05_2024.zip"
SCANS = [f"ct_scans_{k}_4_wawtace_09_05_24.zip" for k in (1, 2, 3, 4)]


def read(content: bytes, suffix: str) -> sitk.Image:
    with tempfile.NamedTemporaryFile(suffix=suffix) as file:
        file.write(content), file.flush()
        return sitk.ReadImage(file.name)


def same_grid(a: sitk.Image, b: sitk.Image) -> bool:
    return a.GetSize() == b.GetSize() and np.allclose(a.GetOrigin(), b.GetOrigin(), atol=1e-2) and \
        np.allclose(a.GetSpacing(), b.GetSpacing(), atol=1e-4) and np.allclose(a.GetDirection(), b.GetDirection(), atol=1e-4)


masks = open_zip(DEPOSIT.format(MASKS))
drawn = {}  # case: its masks' members
for member in sorted(masks.namelist()):
    if found := re.fullmatch(r".*/(\d+_\d)_\d+_tumor_seg\.nrrd", member):
        drawn.setdefault(found[1], []).append(member)
assert len(drawn) == len({case.split("_")[0] for case in drawn}) == 233, "the deposit changed"

if sys.argv[1] == "--pool":
    for case in drawn:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

info = json.loads((Path(__file__).parent / "dataset.json").read_text())
scans = {}  # member: the zip that holds it
for name in SCANS:
    archive = open_zip(DEPOSIT.format(name))
    scans.update({member: archive for member in archive.namelist()})
for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = Path(sys.argv[2]) / case
    folder.mkdir(parents=True, exist_ok=True)
    member = f"{case.split('_')[0]}/{case}_scan.nii.gz"
    (folder / "image.nii.gz").write_bytes(scans[member].read(member))
    ct = sitk.ReadImage(str(folder / "image.nii.gz"))
    tumour, moved = np.zeros(ct.GetSize()[::-1], bool), []
    for member in drawn[case]:
        mask = read(masks.read(member), ".nrrd") > 0
        ml = np.count_nonzero(sitk.GetArrayViewFromImage(mask)) * np.prod(mask.GetSpacing()) / 1000
        if not same_grid(mask, ct):
            mask = sitk.Resample(mask, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
            placed = np.count_nonzero(sitk.GetArrayViewFromImage(mask)) * np.prod(ct.GetSpacing()) / 1000
            moved.append(f"{Path(member).name}: {ml:.2f} mL, {placed:.2f} mL once on the CT's grid")
        tumour |= sitk.GetArrayViewFromImage(mask) > 0
    labels = sitk.GetImageFromArray(tumour.astype(np.uint8))
    labels.CopyInformation(ct)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    print(case, ct.GetSize(), np.round(ct.GetSpacing(), 3).tolist(), sitk.GetPixelIDValueAsString(ct.GetPixelID()), f"{len(drawn[case])} masks,",
          f"{tumour.sum() * np.prod(ct.GetSpacing()) / 1000:.1f} mL", moved or "", flush=True)
