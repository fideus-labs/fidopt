"""Weekly ADC maps on the MR-Linac, head and neck: one folder a patient, from the figshare archive
(DWI_Kinetics_anonymized_redo_output_RTSrenamed.zip of doi.org/10.6084/m9.figshare.22766783, 238,797,076 bytes, md5
136c1cc07c589c7ef39f47111b7a170b, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The zip is read from its URL (https://ndownloader.figshare.com/files/42320160), without an account, by HTTP range
requests: only the patients asked for, nothing kept in RAW. Its size is checked against the one pinned (the MD5 is
figshare's, not checked) and zipfile checks each member's CRC. The pool is the archive's 30 patients but 2241361130
(below). Needs pydicom, SimpleITK, numpy and requests.

The archive holds, for each patient, one folder a session named by its (shifted) date: the ADC map as DICOM slices
(ADCmap/) and one RT structure set whose file name starts with the session (BL, W1 to W6, PostRT). The baseline
session is the fixed image, the third week of radiotherapy the moving one, or the nearest week the patient has (the
second, else the fourth: WEEKS).

- fixed_ADC.nii.gz, moving_ADC.nii.gz: the ADC maps, the slices' stored values (16-bit, no rescaling in the files)
  laid on a grid taken from the slices themselves: sorted by their own positions along the slice normal, their spacing
  checked even (ITK is not asked for the geometry), a slice file stored twice counted once.
- fixed_GTV.nii.gz, moving_GTV.nii.gz: the contours filled slice by slice at the voxel centres, 1 the primary tumour
  (GTV_P_BL on the baseline image, the residual primary GTV_P_RD on the weekly one), 2 the involved nodes (every
  GTV_N<i> of the session together): the other label set "tumour", shown and never ranked. Where the two overlap the
  primary tumour is kept. A contour point is taken to the nearest slice (each contour lies on one slice plane, checked).
- fixed_landmarks.csv, moving_landmarks.csv: one row a structure both sessions hold, in mm (LPS): the centroid of the
  filled voxels of the primary tumour (GTV_P_BL, GTV_P_RD), then of each node by its name (GTV_N1 to GTV_N4).

Left out: GTV_P_BL of the weekly sets (the baseline contour the provider carried there with its own deformable
registration: a registration's output, not a truth) and GTV_P_RS (GTV_P_BL minus GTV_P_RD, derived from it). A
patient with no structure on both sessions is skipped with a message (2241361130: no residual primary contour from
the third week on and no node).
"""
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL, SIZE = "https://ndownloader.figshare.com/files/42320160", 238797076
SKIPPED = {"2241361130"}  # no structure on both sessions: no case
WEEKS = ("W3", "W2", "W4")  # the moving session, in order of preference
PRIMARY = {"fixed": "GTV_P_BL", "moving": "GTV_P_RD"}


def volume(archive, members: list[str]) -> sitk.Image:
    """The slices as one image on the grid their own positions give."""
    slices = {}
    for member in members:
        s = pydicom.dcmread(io.BytesIO(archive.read(member)))
        slices[s.SOPInstanceUID] = s  # the same slice under two file names is one slice
    first = next(iter(slices.values()))
    row, column = np.array(first.ImageOrientationPatient, float).reshape(2, 3)
    normal = np.cross(row, column)
    ordered = sorted(slices.values(), key=lambda s: float(normal @ np.array(s.ImagePositionPatient, float)))
    along = np.array([normal @ np.array(s.ImagePositionPatient, float) for s in ordered])
    step = np.diff(along)
    assert len({(s.Rows, s.Columns, tuple(s.PixelSpacing), tuple(s.ImageOrientationPatient), s.SeriesInstanceUID) for s in ordered}) == 1, members[0]
    assert np.allclose(step, step.mean(), atol=0.01) and step.mean() > 0, (members[0], step)
    assert all(float(getattr(s, "RescaleSlope", 1)) == 1 and float(getattr(s, "RescaleIntercept", 0)) == 0 for s in ordered), members[0]
    image = sitk.GetImageFromArray(np.stack([s.pixel_array for s in ordered]))
    image.SetSpacing([float(first.PixelSpacing[1]), float(first.PixelSpacing[0]), float(step.mean())])
    image.SetOrigin([float(v) for v in ordered[0].ImagePositionPatient])
    image.SetDirection(np.stack([row, column, normal], 1).ravel().tolist())
    return image


def fill(polygon: np.ndarray, mask: np.ndarray) -> None:
    """Flip the pixels of a slice whose centres lie inside the polygon (i, j): a contour inside another is a hole."""
    lo = np.maximum(np.floor(polygon.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(polygon.max(0)).astype(int) + 1, mask.shape[::-1])
    j, i = np.mgrid[lo[1]:hi[1], lo[0]:hi[0]]
    x, y = i.reshape(-1, 1), j.reshape(-1, 1)
    x0, y0 = polygon[:, 0], polygon[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossings = ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    mask[lo[1]:hi[1], lo[0]:hi[0]] ^= (crossings.sum(1) % 2 == 1).reshape(j.shape)


def masks(structures: pydicom.Dataset, image: sitk.Image) -> dict[str, np.ndarray]:
    """Each structure of the set filled on the image's grid, by name."""
    names = {r.ROINumber: r.ROIName for r in structures.StructureSetROISequence}
    out = {}
    for roi in structures.ROIContourSequence:
        array = np.zeros(image.GetSize()[::-1], bool)
        for contour in getattr(roi, "ContourSequence", []):
            points = np.array([image.TransformPhysicalPointToContinuousIndex(p) for p in np.reshape(contour.ContourData, (-1, 3)).astype(float).tolist()])
            k = round(float(points[:, 2].mean()))
            assert np.ptp(points[:, 2]) < 0.05 and abs(points[0, 2] - k) <= 0.5 and 0 <= k < array.shape[0], (names[roi.ReferencedROINumber], points[0])
            fill(points[:, :2], array[k])
        if array.any():
            out[names[roi.ReferencedROINumber]] = array
    return out


def centre(array: np.ndarray, image: sitk.Image) -> list[float]:
    return list(image.TransformContinuousIndexToPhysicalPoint(np.argwhere(array).mean(0)[::-1].tolist()))


def listing():
    """The archive, and patient -> session name -> (slice members, structure set member)."""
    archive = open_zip(URL, expires=5)  # figshare's signed links last 10 s
    if archive.fp.raw.size != SIZE:
        raise SystemExit(f"{URL} is not the archive pinned")
    sessions = {}
    for member in archive.namelist():
        parts = member.split("/")
        if len(parts) == 5 and parts[3] == "ADCmap" and parts[4].endswith(".dcm"):
            sessions.setdefault(parts[1], {}).setdefault(parts[2], ([], []))[0].append(member)
        elif len(parts) == 4 and parts[3].endswith(".dcm"):
            sessions.setdefault(parts[1], {}).setdefault(parts[2], ([], []))[1].append(member)
    return archive, sessions


def prepare(out: Path, patients: list[str]) -> None:
    archive, sessions = listing()
    for patient in patients:
        named = {re.match(r"[A-Za-z]+\d?", s[1][0].split("/")[-1])[0]: s for s in sessions[patient].values()}
        week = next(w for w in WEEKS if w in named)
        found, images = {}, {}
        for side, session in (("fixed", "BL"), ("moving", week)):
            members, (structure_set,) = named[session]
            images[side] = volume(archive, members)
            found[side] = masks(pydicom.dcmread(io.BytesIO(archive.read(structure_set))), images[side])
        nodes = sorted(n for n in found["fixed"].keys() & found["moving"].keys() if n.startswith("GTV_N"))
        pairs = [PRIMARY] * all(PRIMARY[s] in found[s] for s in PRIMARY) + [{"fixed": n, "moving": n} for n in nodes]
        if not pairs:
            print(patient, "skipped: no structure on both", {s: sorted(found[s]) for s in found}, flush=True)
            continue
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        for side, image in images.items():
            sitk.WriteImage(image, str(folder / f"{side}_ADC.nii.gz"), True)
            label = np.zeros(image.GetSize()[::-1], np.uint8)
            for name, array in found[side].items():
                if name.startswith("GTV_N"):
                    label[array] = 2
            if PRIMARY[side] in found[side]:
                label[found[side][PRIMARY[side]]] = 1
            gtv = sitk.GetImageFromArray(label)
            gtv.CopyInformation(image)
            sitk.WriteImage(gtv, str(folder / f"{side}_GTV.nii.gz"), True)
            np.savetxt(folder / f"{side}_landmarks.csv", np.array([centre(found[side][p[side]], image) for p in pairs]).reshape(-1, 3), fmt="%.17g", delimiter=",")
        print(patient, "BL", images["fixed"].GetSize(), np.round(images["fixed"].GetSpacing(), 3).tolist(), week, images["moving"].GetSize(),
              np.round(images["moving"].GetSpacing(), 3).tolist(), "pairs:", [p["moving"] for p in pairs],
              "voxels:", {s: {n: int(a.sum()) for n, a in found[s].items()} for s in found}, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for patient in listing()[1].keys() - SKIPPED:
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        prepare(Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
