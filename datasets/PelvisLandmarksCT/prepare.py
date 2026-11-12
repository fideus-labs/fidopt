"""Pelvic CT/MRI corresponding landmarks (LUMC): one folder a pair for PelvisLandmarksCT and PelvisLandmarksMRCT, from
the study's archive on 4TU.ResearchData (doi.org/10.4121/b49aadc1-e435-4d67-a7d2-460d9ed02558.v1,
data-archive-interobserver-variability-of-landmarks.zip, 1,293,951,063 bytes, no account).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py, the prostate taken out

The archive is read by HTTP ranges: the tables and a case's two image folders are unpacked into RAW under their names in
it (a member already there is not read again), and zipfile checks each one's CRC. It writes OUT/<case>/: the two images
as their DICOM series read (CT in Hounsfield units, MR as delivered), and the landmark pairs, one row a landmark: its
name, then x, y, z in mm in its image's own DICOM (LPS) frame. Needs pydicom, SimpleITK and requests.

A case is a patient, named as in the study's tables (P01 to P09; keys/<group>/patient_key.csv gives each one's folder,
where data/patient_data.csv numbers folders 17 and 18 the other way round): P01 to P05, the CT group, are this dataset's
and its pool; P06 to P09, of the MRI group, are PelvisLandmarksMRCT's, whose prepare.py runs standard() on it, and a
case of either builds when named. The fixed image is the study's
reference scan, the full-bladder CT of the CT group or the first MRI of the MRI group: its landmarks are the reference
points, the POINT structures of its annotations.dcm. The moving image is the scan the observers annotated, the
empty-bladder CT or the CT: its landmark is the geometric median of the observers' placements, the points named
<landmark>_<observer> in its annotations.dcm, the study's own consensus (process_data.py). The study's exclusions are
applied (EXCLUDED_LANDMARKS of its read_data.py, copied below): single placements it left out, and landmarks it left out
on a patient. A landmark enters a pair when the reference scan has it and at least one placement is left.

Left out, so that no image is in two cases: the MRI group's MRI-MRI pairs, whose fixed image is the MRI of its MRI-CT
pair (and where no registration leaves 3.9 to 4.3 mm, only 2.4 to 2.7 times the truth's own error), and P05's MRI-CT
pair, whose CT is the full-bladder CT of P05's CT-CT pair (the same series, stored twice): there 13 observers placed its
points, 6 here.

The labels, a secondary truth graded automatic, are then made on both images of each case by the third line, through
../segment.py, TotalSegmentator's KonfAI app (task total on a CT pair; total_mr on the MR and total on the CT of an
MR-CT pair, reduced to total_mr's ids), and the network's prostate, which these women do not have, is taken out.

The starting alignments (elastix translation for the CT pairs, ANTs rigid for the MR-CT pairs, computed by fidopt build
from the intensities) are transforms of CC BY-NC-ND images: they are kept on the reference machine, not in the
repository. With PELVIS_CT_ALIGNMENT or PELVIS_MRCT_ALIGNMENT naming that dataset's folder, each case's <case>.tfm is
checked against its sha256 in ALIGNMENT and copied into ../<dataset>/alignment/ (ignored by git), where the build reads it.
"""
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

ARCHIVE = "https://data.4tu.nl/file/b49aadc1-e435-4d67-a7d2-460d9ed02558/6674f142-623a-4658-aabf-a267507c1d0a"
SIZE = 1293951063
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
ALIGNMENT = {  # dataset: the variable naming its folder, then <case>.tfm's sha256, the starts the build computed
    "PelvisLandmarksCT": ("PELVIS_CT_ALIGNMENT", {
        "P01": "9c68782667f48dde0fffb341f1d73737ce2233687c7e8da840ccc04f6f06b7b5",
        "P02": "8679479a27855c1ab24f28ad758d9edc0f9e06ec15a730373b174b7330e85eba",
        "P03": "b2af0f60567d3b97c048e36c0348dd458ab06a9028c206e26f16e24604c44853",
        "P04": "624b968a5674af589284f4d991b5249078cd694a38aa6beae0896449e79da395",
        "P05": "2d7b7853ee0f3e0947b9548a7a05de7e84e04dba348fb4412bead94147cd65b3",
    }),
    "PelvisLandmarksMRCT": ("PELVIS_MRCT_ALIGNMENT", {
        "P06": "be18c52befaf5bf867f312b0548bdaa87db439035eeef44e97e99d7af9f3a7cb",
        "P07": "fd762cbb91618e7dfff5145d65fe44fb016be688e2bea875cabc9238a00e1e71",
        "P08": "4a458546f06bc20a1c13add497eaf6e7baf4a1213ed8a2646c2a8873c4bc6a44",
        "P09": "cec3aff8a313412a2fb04f79dea1b87e99f309e6cb42dc4b521dc09336e1f889",
    }),
}
DATASETS = Path(__file__).resolve().parents[1]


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


def unpack(archive, raw: Path, prefixes: tuple[str, ...]) -> None:
    """The archive's members under these prefixes, into RAW under their names."""
    for item in archive.infolist():
        path = raw / item.filename
        if item.filename.startswith(prefixes) and not item.is_dir() and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            with archive.open(item) as source, open(part, "wb") as target:
                shutil.copyfileobj(source, target, 1 << 24)
            part.replace(path)


def excluded(mode: str, landmark: str, observer: int, patient: int) -> bool:
    return any(m == mode and k == landmark and o in (None, observer) and p in (None, patient) for m, k, o, p in EXCLUDED)


# dataset: the tasks (fixed,moving), the prostate's id in the maps (total's; total_mr's, which both maps of a pair take)
LABELS = {"PelvisLandmarksCT": ("total", 22), "PelvisLandmarksMRCT": ("total_mr,total", 17)}


def standard(dataset: str) -> None:
    """The docstring's two lines on PelvisLandmarksCT or PelvisLandmarksMRCT, sys.argv after the script: the pool is the
    dataset's group less its patients left out, the cases by default its descriptor's; a case of either builds when named."""
    if sys.argv[1] == "--labels":
        from segment import labels
        tasks, prostate = LABELS[dataset]
        out, cases = labels(DATASETS / dataset, tasks, {"fixed": SETTINGS[dataset][4], "moving": SETTINGS[dataset][5]})
        for case in cases:
            for side in ("fixed", "moving"):
                path = str(out / case / f"{side}_labels.nii.gz")
                sitk.WriteImage(sitk.ChangeLabel(sitk.ReadImage(path), {prostate: 0}), path, True)
        return
    zipped = open_zip(ARCHIVE)
    if zipped.fp.raw.size != SIZE:
        raise SystemExit("data-archive-interobserver-variability-of-landmarks.zip is not the archive pinned")
    if sys.argv[1] == "--pool":
        group, left_out = SETTINGS[dataset][0], SETTINGS[dataset][6]
        for row in zipped.read(f"keys/{group}/patient_key.csv").decode().split()[1:]:
            if int(row.split(",")[0]) not in left_out:
                (Path(sys.argv[2]) / f"P{int(row.split(',')[0]):02d}").mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((DATASETS / dataset / "dataset.json").read_text())
    names = set(sys.argv[3:] or info["cases"] + info["development"])
    for built, (group, fixed_folder, moving_folder, mode, fixed_name, moving_name, left_out) in SETTINGS.items():
        unpack(zipped, raw, (f"data/{group}/landmark_legend.csv", f"keys/{group}/"))
        legend = [row[1] for row in table(raw / "data" / group / "landmark_legend.csv")]
        observers = {abbreviation: int(number) for number, abbreviation in table(raw / "keys" / group / "participant_key.csv")}
        for patient, folder in sorted((int(p), f) for p, f in table(raw / "keys" / group / "patient_key.csv")):
            if patient in left_out or f"P{patient:02d}" not in names:
                continue
            names.remove(f"P{patient:02d}")
            unpack(zipped, raw, (f"images/{group}/{folder}/{fixed_folder}/", f"images/{group}/{folder}/{moving_folder}/"))
            source, case = raw / "images" / group / folder, out / f"P{patient:02d}"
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
            variable, pinned = ALIGNMENT[built]
            if os.environ.get(variable):
                data = (Path(os.environ[variable]) / f"{case.name}.tfm").read_bytes()
                if hashlib.sha256(data).hexdigest() != pinned[case.name]:
                    raise SystemExit(f"{built}/{case.name}: not the alignment pinned")
                (DATASETS / built / "alignment").mkdir(exist_ok=True)
                (DATASETS / built / "alignment" / f"{case.name}.tfm").write_bytes(data)
            print(built, case.name, len(kept), "landmarks", flush=True)
    if names:
        raise SystemExit(f"not a case of the study: {sorted(names)}")


if __name__ == "__main__":
    standard("PelvisLandmarksCT")
