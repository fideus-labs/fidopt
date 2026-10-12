"""Pelvic CT/MRI corresponding landmarks (LUMC): one folder a pair for PelvisLandmarksCT and PelvisLandmarksMRCT, from
the study's archive on 4TU.ResearchData (doi.org/10.4121/b49aadc1-e435-4d67-a7d2-460d9ed02558.v1,
data-archive-interobserver-variability-of-landmarks.zip, 1.3 GB, md5 d8c37dff88e136bea98aa9ee1772f665, no account).

    unzip data-archive-interobserver-variability-of-landmarks.zip -x '__MACOSX/*' -d ARCHIVE
    python prepare.py ARCHIVE OUT        (pydicom, SimpleITK)

It writes OUT/<dataset>/<case>/: the two images as their DICOM series read (CT in Hounsfield units, MR as delivered),
and the landmark pairs, one row a landmark: its name, then x, y, z in mm in its image's own DICOM (LPS) frame.

A case is a patient, named as in the study's tables (P01 to P09; keys/<group>/patient_key.csv gives each one's folder,
where data/patient_data.csv numbers folders 17 and 18 the other way round). The fixed image is the study's reference
scan, the full-bladder CT of the CT group or the first MRI of the MRI group: its landmarks are the reference points,
the POINT structures of its annotations.dcm. The moving image is the scan the observers annotated, the empty-bladder CT
or the CT: its landmark is the geometric median of the observers' placements, the points named <landmark>_<observer>
in its annotations.dcm, the study's own consensus (process_data.py). The study's exclusions are applied
(EXCLUDED_LANDMARKS of its read_data.py, copied below): single placements it left out, and landmarks it left out on a
patient. A landmark enters a pair when the reference scan has it and at least one placement is left.

Left out, so that no image is in two cases: the MRI group's MRI-MRI pairs, whose fixed image is the MRI of its MRI-CT
pair (and where no registration leaves 3.9 to 4.3 mm, only 2.4 to 2.7 times the truth's own error), and P05's MRI-CT
pair, whose CT is the full-bladder CT of P05's CT-CT pair (the same series, stored twice): there 13 observers placed its
points, 6 here.
"""
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

SETTINGS = {  # dataset: group, fixed folder, moving folder, the study's mode, file names, patients left out
    "PelvisLandmarksCT": ("ct", "full", "empty", "ct-ct", "fixed_CT.nii.gz", "moving_CT.nii.gz", ()),
    "PelvisLandmarksMRCT": ("mri", "mri1", "ct", "mri-ct", "fixed_MR.nii.gz", "moving_CT.nii.gz", (5,)),
}
# read_data.py's EXCLUDED_LANDMARKS: (mode, landmark, observer or None, patient or None)
EXCLUDED = [
    ("ct-ct", "b_v_comm_left", 11, 1), ("ct-ct", "umbilicus", None, 2), ("ct-ct", "b_aorta", None, 2),
    ("ct-ct", "b_aorta", None, 5), ("ct-ct", "uterus_top", 7, None), ("ct-ct", "uterus_top", 9, None),
    ("ct-ct", "uterus_top", 11, None), ("mri-ct", "ac_right", 17, 5), ("mri-ct", "rotundum_left", 17, 5),
    ("mri-mri", "fh_right", None, 5), ("mri-ct", "fh_right", None, 5), ("mri-mri", "fh_left", None, 5),
    ("mri-ct", "fh_left", None, 5), ("mri-ct", "s3s4", 17, 6), ("mri-ct", "s2s3", 15, 5), ("mri-ct", "s2s3", 5, 8),
    ("mri-ct", "s3s4", 5, 8), ("mri-ct", "s2s3", 5, 9), ("mri-ct", "s3s4", 5, 9), ("mri-ct", "s1s2", None, 8),
    ("mri-mri", "s2s3", None, 8),
]


def table(path: Path) -> list[list[str]]:
    return [line.strip().split(",") for line in path.read_text().splitlines()[1:] if line.strip()]


def points(path: Path) -> list[tuple[str, np.ndarray]]:
    """(name, x y z) of the POINT structures of an RTSTRUCT, names as the study reads them."""
    rtstruct = pydicom.dcmread(path)
    names = {r.ROINumber: r.ROIName.lower().replace("-", "_").replace("uretus", "uterus") for r in rtstruct.StructureSetROISequence}
    return [(names[roi.ReferencedROINumber], np.array(contour.ContourData, float)) for roi in rtstruct.ROIContourSequence
            for contour in getattr(roi, "ContourSequence", []) if contour.ContourGeometricType == "POINT"]


def geometric_median(x: np.ndarray) -> np.ndarray:
    """The point closest to all the placements in summed distance (Weiszfeld's iteration)."""
    m = x.mean(0)
    for _ in range(10000):
        w = 1 / np.maximum(np.linalg.norm(x - m, axis=1), 1e-12)
        new = (x * w[:, None]).sum(0) / w.sum()
        if np.linalg.norm(new - m) < 1e-10:
            break
        m = new
    return new


def excluded(mode: str, landmark: str, observer: int, patient: int) -> bool:
    return any(m == mode and k == landmark and o in (None, observer) and p in (None, patient) for m, k, o, p in EXCLUDED)


archive, out = Path(sys.argv[1]), Path(sys.argv[2])
for dataset, (group, fixed_folder, moving_folder, mode, fixed_name, moving_name, left_out) in SETTINGS.items():
    legend = [row[1] for row in table(archive / "data" / group / "landmark_legend.csv")]
    observers = {abbreviation: int(number) for number, abbreviation in table(archive / "keys" / group / "participant_key.csv")}
    for patient, folder in sorted((int(p), f) for p, f in table(archive / "keys" / group / "patient_key.csv")):
        if patient in left_out:
            continue
        source, case = archive / "images" / group / folder, out / dataset / f"P{patient:02d}"
        reference = {name: x for name, x in points(source / fixed_folder / "annotations.dcm") if name in legend}
        placements = {}
        for name, x in points(source / moving_folder / "annotations.dcm"):
            landmark, _, observer = name.rpartition("_")  # names without an observer's suffix are not placements
            if landmark in legend and observer in observers and not excluded(mode, landmark, observers[observer], patient):
                placements.setdefault(landmark, []).append(x)
        kept = [k for k in legend if k in reference and k in placements]
        case.mkdir(parents=True, exist_ok=True)
        for folder_name, file_name in ((fixed_folder, fixed_name), (moving_folder, moving_name)):
            series = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(source / folder_name))
            sitk.WriteImage(sitk.ReadImage(series), str(case / file_name), True)
        for side, rows in (("fixed", [reference[k] for k in kept]), ("moving", [geometric_median(np.array(placements[k])) for k in kept])):
            (case / f"{side}_landmarks.csv").write_text("".join(f"{k},{x:.6f},{y:.6f},{z:.6f}\n" for k, (x, y, z) in zip(kept, rows)))
        print(dataset, case.name, len(kept), "landmarks", flush=True)
