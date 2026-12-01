"""PDDCA: one folder a pair of patients, from the three archives of version 1.4.1 (imagenglab.com/newsite/pddca/).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pair is the CT of two patients, each on its own grid, with the manual contours of nine organs at risk and
the five manual bony landmarks. Only the 33 patients with landmarks are used, each in one pair only. They are put in
the order of sha256("2026:PDDCA:<patient>") and paired two by two in that order; the last one is left over. The
33 landmark filenames in source.json define the pool, the 16 pairs. The members of the asked patients are read from the
three versioned ZIPs by HTTP ranges into RAW, under their names in the archives (a member already in RAW is not read
again); the pinned member sizes and CRCs of source.json are checked before reading remote members and against every
file of RAW used.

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
import json
import shutil
import sys
import zlib
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

STRUCTURES = ("BrainStem", "Chiasm", "Mandible", "OpticNerve_L", "OpticNerve_R", "Parotid_L", "Parotid_R",
              "Submandibular_L", "Submandibular_R")
LANDMARKS = ("chin", "mand_r", "mand_l", "odont_proc", "occ_bone")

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
            if (contour.GetSize() != image.GetSize() or
                not np.allclose(contour.GetOrigin(), image.GetOrigin(), atol=1e-4, rtol=0) or
                not np.allclose(contour.GetSpacing(), image.GetSpacing(), atol=1e-5, rtol=0) or
                not np.allclose(contour.GetDirection(), image.GetDirection(), atol=1e-6, rtol=0)):
                raise SystemExit(f"{patient.name}: {name} is not on the image's grid")
            merged[sitk.GetArrayViewFromImage(contour) > 0] = number
    result = sitk.GetImageFromArray(merged)
    result.CopyInformation(image)
    return result


def checked(path, member):
    crc = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            crc = zlib.crc32(chunk, crc)
    if path.stat().st_size != member["size"] or crc != member["crc32"]:
        raise ValueError(f"{path}: not the pinned version 1.4.1 member")


def main():
    manifest = json.loads(Path(__file__).with_name("source.json").read_text())
    members = [m for archive in manifest["archives"] for m in archive["members"]]
    patients = sorted({m["name"].split("/")[0] for m in members if "/Landmarks_" in m["name"]},
                      key=lambda p: hashlib.sha256(f"2026:PDDCA:{p}".encode()).hexdigest())
    assert len(patients) == 33
    pairs = {f"{a}_{b}": (a, b) for a, b in zip(patients[::2], patients[1::2])}
    if sys.argv[1] == "--pool":
        for case in pairs:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    wanted = sys.argv[3:] or info["cases"] + info["development"]
    if not set(wanted) <= pairs.keys():
        raise ValueError("case outside the pinned patient pairs")
    selected = {p for case in wanted for p in pairs[case]}
    for archive in manifest["archives"]:
        needed = [m for m in archive["members"] if m["name"].split("/")[0] in selected and
                  (m["name"].endswith("/img.nrrd") or "/structures/" in m["name"] or "/Landmarks_" in m["name"])]
        missing = [m for m in needed if not (source / m["name"]).is_file()]
        if missing:
            with open_zip(archive["url"]) as files:
                for member in needed:
                    actual = files.getinfo(member["name"])
                    if (actual.file_size, actual.CRC) != (member["size"], member["crc32"]):
                        raise ValueError(f"{archive['url']}: version 1.4.1 changed")
                for member in missing:
                    path = source / member["name"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    part = path.with_name(path.name + ".part")
                    with files.open(member["name"]) as src, part.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    checked(part, member)
                    part.replace(path)
        for member in needed:
            checked(source / member["name"], member)
    pinned = {m["name"] for m in members}
    for subject in selected:
        patient = source / subject
        consumed = [*patient.glob("Landmarks_*.fcsv"),
                    *(patient / "structures" / f"{name}.nrrd" for name in STRUCTURES)]
        extras = [str(p.relative_to(source)) for p in consumed if p.exists() and str(p.relative_to(source)) not in pinned]
        if extras:
            raise ValueError(f"unversioned truth files: {extras}")
    for case in wanted:
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for side, subject in zip(("fixed", "moving"), pairs[case]):
            patient = source / subject
            image = sitk.ReadImage(str(patient / "img.nrrd"))
            np.savetxt(folder / f"{side}_landmarks.csv", landmarks(patient, image), fmt="%.6f", delimiter=",")
            sitk.WriteImage(labels(patient, image), str(folder / f"{side}_labels.nrrd"), True)
            shutil.copyfile(patient / "img.nrrd", folder / f"{side}_img.nrrd")
        print(case, flush=True)


if __name__ == "__main__":
    main()
