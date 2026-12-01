"""HCC-TACE-Seg: one folder a patient, from TCIA (doi.org/10.7937/TCIA.5FNA-0924, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 105 patients has one DICOM SEG, drawn on a CT of the examination before the first TACE. A case is the
patient (HCC_019): OUT/<case>/image.nii.gz, the CT the masks were drawn on, and labels.nii.gz, the masks. The pool is
the 105 patients.

The series come from the NBIA API, which needs no account, one folder a series in RAW: for each case the SEG, then
the CT series it refers to (and, on HCC_043, the examination's other CT series). For each patient:

- The CT is the series the SEG refers to, written as NIfTI as read, in Hounsfield units and 16 bits, with two
  exceptions. Some series hold two phases, one acquisition each (exported together from the hospital's archive, says
  the data paper), and the SEG then refers to slices of both: the CT is the phase whose slices lie where the SEG's
  frames lie, and where both have their slices there, the one whose vessels the SEG's vessel mask finds (the mean of
  the CT under the vessel mask less its mean over the liver within 2 pixels of it; on the other phase the CT under
  the mask is hardly brighter than the liver around it). On HCC_043 the series the SEG refers to has its
  slices 1 mm from the SEG's frames, and the masks do not fit it (on it the liver's outline crosses the spleen): the
  CT is the examination's series whose slices lie where the frames lie, which they fit.
- The SEG's segments are painted on the CT's grid by their position in the world, by nearest neighbour: 1 the liver
  ("Liver"), 2 the tumour ("Mass"), 3 the vessels inside the liver ("Portal vein", described "vessels"). Every voxel
  of the SEG is in one segment at most, as in the map it was converted from: the liver is its parenchyma, the tumour
  and the vessels not included. On 19 of the 20 cases drawn the SEG's frames lie on the CT's voxels; on HCC_019 they
  sit 25 mm (35.56 pixels) from them along the patient's front-to-back axis and fit the CT where the world puts them:
  each voxel then takes the nearest of the SEG's, 0.31 mm from where the SEG puts it.
- HCC_001: the CT slice under the SEG's lowest frame is missing from the collection, as the data paper says; that
  frame (749 voxels of liver, its tip) is left out.
- "Abdominal aorta" is left out: on 19 of the 20 cases drawn it covers 6 to 18 slices of the aorta, a region of
  interest rather than the vessel, which a method cannot be scored against (on HCC_030 the whole series).

Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
PATIENTS = [f"HCC_{n:03d}" for n in range(1, 106)]
LABELS = {"Liver": 1, "Mass": 2, "Portal vein": 3}  # "Abdominal aorta" left out (docstring)

if sys.argv[1] == "--pool":
    for name in PATIENTS:
        (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])


def phases(uid: str) -> dict:
    """The series' slices, one list an acquisition: a series may hold two phases."""
    groups = {}
    for s in (pydicom.dcmread(f, stop_before_pixels=True) for f in sorted(tcia_series(raw, uid).glob("*.dcm"))):
        groups.setdefault((uid, s.get("AcquisitionNumber")), []).append(s)
    return groups


with urllib.request.urlopen(f"{API}getSeries?Collection=HCC-TACE-Seg&format=json", timeout=600) as response:
    listing = json.load(response)
found = {item["PatientID"]: item for item in listing if item["Modality"] == "SEG"}
assert sorted(found) == PATIENTS, "the collection changed"

dataset = json.loads((Path(__file__).parent / "dataset.json").read_text())
for name in sys.argv[3:] or dataset["cases"] + dataset["development"]:
    if name not in PATIENTS:
        raise SystemExit(f"{name}: not a case of this dataset (--pool)")
    seg = pydicom.dcmread(next(tcia_series(raw, found[name]["SeriesInstanceUID"]).glob("*.dcm")))
    shared = seg.SharedFunctionalGroupsSequence[0]
    orientation = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, float)
    normal = np.cross(orientation[:3], orientation[3:])
    depth = lambda s: float(np.dot(normal, np.array(s.ImagePositionPatient, float)))
    rows, columns = (float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing)
    names = {s.SegmentNumber: s.SegmentLabel.strip() for s in seg.SegmentSequence}
    assert set(names.values()) == {*LABELS, "Abdominal aorta"}, (name, names)
    # the SEG as a label map on a grid of its own
    positions = np.array([[float(v) for v in f.PlanePositionSequence[0].ImagePositionPatient] for f in seg.PerFrameFunctionalGroupsSequence])
    levels = np.unique(np.round(positions @ normal, 2))
    step = float(np.diff(levels).min())
    k = np.round((positions @ normal - levels[0]) / step).astype(int)
    origin = positions[np.argmin(positions @ normal)]
    assert np.allclose(positions, origin + np.outer(k * step, normal), atol=0.01), (name, "frames off one grid")
    masks = {label: np.zeros((k.max() + 1, seg.Rows, seg.Columns), bool) for label in names.values()}
    for frame, info, slice_ in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence, k):
        masks[names[info.SegmentIdentificationSequence[0].ReferencedSegmentNumber]][slice_] |= frame > 0
    array = np.zeros(masks["Liver"].shape, np.uint8)
    for label, value in LABELS.items():
        assert not (array > 0)[masks[label]].any(), (name, "segments overlap")
        array[masks[label]] = value
    drawn = sitk.GetImageFromArray(array)
    drawn.SetSpacing((columns, rows, step))
    drawn.SetDirection(np.column_stack([orientation[:3], orientation[3:], normal]).ravel().tolist())
    drawn.SetOrigin(origin.tolist())
    # the CT the masks were drawn on: the phases whose slices lie where the frames lie, then the vessels' contrast
    on_frames = lambda group: len(set(np.round([depth(s) for s in group], 2)) & set(levels))
    (reference,) = seg.ReferencedSeriesSequence
    candidates = phases(reference.SeriesInstanceUID)
    if not any(map(on_frames, candidates.values())):  # HCC_043: the series referred to lies 1 mm from the frames
        others = {key: group for item in listing if item["StudyInstanceUID"] == found[name]["StudyInstanceUID"]
                  and item["Modality"] == "CT" and item["SeriesInstanceUID"] != reference.SeriesInstanceUID
                  for key, group in phases(item["SeriesInstanceUID"]).items()}
        candidates = others if any(map(on_frames, others.values())) else candidates
    top = max(map(on_frames, candidates.values()))
    fits = {}
    for key, group in candidates.items():
        if on_frames(group) < top:
            continue
        group.sort(key=depth)
        steps = np.diff([depth(s) for s in group])
        assert np.allclose(steps, steps[0], atol=1e-3), (name, key, "uneven slices")
        assert all(np.allclose(s.ImageOrientationPatient, orientation, atol=1e-4) for s in group), (name, key, "orientation")
        ct = sitk.ReadImage([s.filename for s in group], sitk.sitkInt16)
        z = np.array([ct.TransformPhysicalPointToContinuousIndex(p.tolist())[2] for p in positions])
        assert np.all(np.abs(z - np.round(z)) < 0.45), (name, key, "the frames between the CT's slices")
        outside = (np.round(z) < 0) | (np.round(z) >= ct.GetSize()[2])  # HCC_001: a slice missing from the collection
        assert np.all(np.isin(np.round(z[outside]), [-1, ct.GetSize()[2]])), (name, key, "frames away from the CT")
        labels = sitk.Resample(drawn, ct, sitk.Transform(), sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
        vessels = sitk.GetArrayFromImage(labels == 3) > 0
        around = (sitk.GetArrayFromImage(sitk.BinaryDilate(labels == 3, [2, 2, 0])) > 0) & (sitk.GetArrayViewFromImage(labels) == 1)
        image = sitk.GetArrayViewFromImage(ct)
        fits[key] = float(image[vessels].mean() - image[around].mean()), ct, labels, int(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)[outside].sum())
    key = max(fits, key=lambda key: fits[key][0])
    contrast, ct, labels, lost = fits[key]
    folder = out / name
    folder.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(folder / "image.nii.gz"), True)
    sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
    first = candidates[key][0]
    print(name, f"series {first.SeriesNumber} {first.get('SeriesDescription')!r} acquisition {key[1]}",
          f"(referred to: {key[0] == reference.SeriesInstanceUID}), vessel contrast", {f"{c[0][-6:]}/{c[1]}": round(f[0], 1) for c, f in fits.items()},
          ct.GetSize(), [round(s, 4) for s in ct.GetSpacing()], "SEG origin in CT voxels", np.round(ct.TransformPhysicalPointToContinuousIndex(origin.tolist()), 3).tolist(),
          np.bincount(sitk.GetArrayViewFromImage(labels).ravel(), minlength=4)[1:].tolist(), "of", np.bincount(array.ravel(), minlength=4)[1:].tolist(),
          "aorta slices", int(masks["Abdominal aorta"].any((1, 2)).sum()), f"frame pixels outside: {lost}" if lost else "", flush=True)
