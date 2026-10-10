"""PDDCA: one folder a pair of patients, from the three archives of version 1.4.1 (imagenglab.com/newsite/pddca/).

    python prepare.py FOLDER OUT      FOLDER holds the 0522c*/ folders of PDDCA-1.4.1_part1.zip, _part2.zip, _part3.zip

The pair is the CT of two patients, each on its own grid, with the manual contours of nine organs at risk and
the five manual bony landmarks. Only the 33 patients with landmarks are used, each in one pair only. They are put in
the order of sha256("2026:PDDCA:<patient>") and paired two by two in that order; the last one is left over. The
33 landmark files are needed to form the pairs; a pair whose images are not in FOLDER is skipped.

- img.nrrd is copied as it is (CT in Hounsfield units, stored as floats).
- The nine contours, one 0/1 file each on the image's grid, are merged into one label map numbered in the order of
  their file names: 1 BrainStem, 2 Chiasm, 3 Mandible, 4 OpticNerve_L, 5 OpticNerve_R, 6 Parotid_L, 7 Parotid_R,
  8 Submandibular_L, 9 Submandibular_R. A missing contour leaves its number out. Where two contours share a voxel
  (a few voxels a patient), the higher number keeps it.
- The landmarks are 3D Slicer's, in RAS: the first two coordinates are negated to give them in LPS, one x,y,z row a
  point in the order chin, mand_r, mand_l, odont_proc, occ_bone. That they are in RAS is checked here for every
  patient: the chin and the two condyles must fall on bone.

Needs SimpleITK and numpy.
"""
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

STRUCTURES = ("BrainStem", "Chiasm", "Mandible", "OpticNerve_L", "OpticNerve_R", "Parotid_L", "Parotid_R",
              "Submandibular_L", "Submandibular_R")
LANDMARKS = ("chin", "mand_r", "mand_l", "odont_proc", "occ_bone")

source, out = Path(sys.argv[1]), Path(sys.argv[2])


def landmarks(patient: Path, image: sitk.Image) -> np.ndarray:
    rows = {row[11]: row for row in (line.split(",") for line in next(patient.glob("Landmarks_*.fcsv")).read_text().splitlines()
                                     if not line.startswith("#"))}
    points = np.array([[-float(rows[k][1]), -float(rows[k][2]), float(rows[k][3])] for k in LANDMARKS])
    if min(image[image.TransformPhysicalPointToIndex(p.tolist())] for p in points[:3]) < 150:
        raise SystemExit(f"{patient.name}: the chin and the condyles are not on bone")
    return points


def labels(patient: Path, image: sitk.Image) -> sitk.Image:
    merged = np.zeros(image.GetSize()[::-1], np.uint8)
    for number, name in enumerate(STRUCTURES, 1):
        path = patient / "structures" / f"{name}.nrrd"
        if path.exists():
            contour = sitk.ReadImage(str(path))
            if contour.GetSize() != image.GetSize():
                raise SystemExit(f"{patient.name}: {name} is not on the image's grid")
            merged[sitk.GetArrayViewFromImage(contour) > 0] = number
    result = sitk.GetImageFromArray(merged)
    result.CopyInformation(image)
    return result


patients = sorted((p for p in source.glob("0522c*") if any(p.glob("Landmarks_*.fcsv"))),
                  key=lambda p: hashlib.sha256(f"2026:PDDCA:{p.name}".encode()).hexdigest())
if len(patients) != 33:  # the pairs depend on all of them
    raise SystemExit(f"{len(patients)} patients with landmarks, not 33: extract the three archives whole")
for fixed, moving in zip(patients[::2], patients[1::2]):
    folder = out / f"{fixed.name}_{moving.name}"
    if not (fixed / "img.nrrd").exists() or not (moving / "img.nrrd").exists():
        continue  # a pair whose images were not fetched
    folder.mkdir(parents=True, exist_ok=True)
    for side, patient in (("fixed", fixed), ("moving", moving)):
        image = sitk.ReadImage(str(patient / "img.nrrd"))
        np.savetxt(folder / f"{side}_landmarks.csv", landmarks(patient, image), fmt="%.6f", delimiter=",")
        sitk.WriteImage(labels(patient, image), str(folder / f"{side}_labels.nrrd"), True)
        shutil.copyfile(patient / "img.nrrd", folder / f"{side}_img.nrrd")
    print(folder.name, flush=True)
