"""CT Lymph Nodes: one folder a patient, from TCIA (doi.org/10.7937/K9/TCIA.2015.AQIIDCNM, CC BY 3.0). It serves
CTLymphNodes_Mediastinum (the 90 patients MED_LYMPH_*) and CTLymphNodes_Abdomen (61 of the 86 patients ABD_LYMPH_*).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 176 patients has one CT, which the NIH wrote as DICOM with ITK from an anonymised volume, and, since the
collection's version 5, one DICOM SEG on it: dcmqi's conversion, by the NCI Imaging Data Commons, of the patient's
hand-traced mask of MED_ABD_LYMPH_MASKS.zip, one segment a traced node, each named "mediastinal lymph node" or
"abdominal lymph node". The series come from the NBIA API, which needs no account, one folder a series in RAW: the
SEG, then the CT it refers to. In each patient folder of OUT:

- image.nii.gz: the CT as read, in Hounsfield units, 16 bits. A series that is not axial or whose slices are unevenly
  spaced stops the script.
- labels.nii.gz: the SEG's segments on the CT's grid, 1 in a traced node and 0 elsewhere (the nodes' numbers are not
  kept). The SEG's frames share the CT's axes and pixel size, and each goes to the CT slice at its position: a frame
  off the CT's slices stops the script, and so does a map that differs from the NIH's own NIfTI mask, read from the
  zip on the collection's page (1.2 MB) and laid on the CT voxel for voxel.

Twenty-five scans are in the collection twice, once under each prefix, with the mediastinal nodes traced on one copy
and the abdominal nodes on the other (TWINS): the two masks have the same size, voxel size and origin, the two CTs
the same sex and age in their headers, and the pair read whole (ABD_LYMPH_086 and MED_LYMPH_090) the same voxels.
The corpus stores no image twice and keeps a patient on one side of a split: these scans are cases of the
mediastinal set only, and their ABD_LYMPH_* copies are left out of the abdominal pool. standard(dataset) runs the
script on either set, as ../CTLymphNodes_Abdomen/prepare.py does: --pool lists that set's patients, as the NBIA API
lists them (the other set's cases are another dataset's, never its development or training cases), and the cases by
default are its descriptor's. The cases named may be of either set.

Needs pydicom, SimpleITK, numpy and requests.
"""
import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip, tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
MASKS = "https://www.cancerimagingarchive.net/wp-content/uploads/MED_ABD_LYMPH_MASKS.zip"
AXIAL = [1, 0, 0, 0, 1, 0]
SEGMENT = {"MED": "mediastinal lymph node", "ABD": "abdominal lymph node"}
PREFIX = {"CTLymphNodes_Mediastinum": "MED", "CTLymphNodes_Abdomen": "ABD"}
TWINS = {f"ABD_LYMPH_{a:03d}": f"MED_LYMPH_{m:03d}" for a, m in [  # the same scan under both prefixes
    (1, 2), (2, 4), (10, 7), (11, 8), (12, 11), (15, 19), (19, 24), (24, 30), (27, 31), (28, 35), (31, 38), (32, 40), (34, 43),
    (36, 45), (39, 46), (40, 47), (42, 49), (46, 52), (50, 60), (52, 63), (56, 67), (62, 69), (69, 74), (83, 85), (86, 90)]}


def ct(raw: Path, uid: str) -> sitk.Image:
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(tcia_series(raw, uid)), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    assert all(np.allclose(h.ImageOrientationPatient, AXIAL, atol=1e-4) for h in headers), f"{uid}: not axial"
    steps = np.diff([float(h.ImagePositionPatient[2]) for h in headers])
    assert (steps > 0).all() and np.ptp(steps) < 1e-3, f"{uid}: slices not evenly spaced"
    image = sitk.ReadImage(files)
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
        image = sitk.Cast(image, sitk.sitkInt16)
    return image


def labels(seg: pydicom.Dataset, image: sitk.Image, name: str) -> np.ndarray:
    """The traced nodes on the CT's grid, each with its segment's number."""
    assert seg.SegmentationType == "BINARY" and {s.SegmentLabel for s in seg.SegmentSequence} == {SEGMENT[name[:3]]}, name
    shared = seg.SharedFunctionalGroupsSequence[0]
    assert np.allclose(shared.PlaneOrientationSequence[0].ImageOrientationPatient, AXIAL, atol=1e-4)
    assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing][::-1], image.GetSpacing()[:2], atol=1e-4)
    array = np.zeros(image.GetSize()[::-1], np.uint8)
    frames = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)
    for frame, item in zip(frames, seg.PerFrameFunctionalGroupsSequence):
        index = image.TransformPhysicalPointToContinuousIndex([float(v) for v in item.PlanePositionSequence[0].ImagePositionPatient])
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.01) and 0 <= k < len(array) and frame.shape == array.shape[1:], index
        array[k][frame > 0] = item.SegmentIdentificationSequence[0].ReferencedSegmentNumber
    return array


def standard(dataset: str) -> None:
    """The docstring's two lines on CTLymphNodes_Mediastinum or CTLymphNodes_Abdomen, sys.argv after the script."""
    with urllib.request.urlopen(f"{API}getSeries?Collection=CT%20Lymph%20Nodes&format=json", timeout=600) as response:
        series = {(item["PatientID"], item["Modality"]): item for item in json.load(response)}
    patients = sorted({p for p, _ in series})
    assert len(series) == 352 and [sum(p.startswith(s) for p in patients) for s in SEGMENT] == [90, 86], "the collection changed"
    pool = [p for p in patients if p not in TWINS]
    if sys.argv[1] == "--pool":
        for name in pool:
            if name.startswith(PREFIX[dataset]):
                (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).resolve().parents[1] / dataset / "dataset.json").read_text())
    masks = open_zip(MASKS)
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        if name not in pool:
            raise SystemExit(f"{name}: not a case; the scan of {TWINS.get(name, 'no patient')}")
        seg = pydicom.dcmread(next(tcia_series(raw, series[name, "SEG"]["SeriesInstanceUID"]).glob("*.dcm")))
        (reference,) = seg.ReferencedSeriesSequence
        assert reference.SeriesInstanceUID == series[name, "CT"]["SeriesInstanceUID"], name
        image = ct(raw, reference.SeriesInstanceUID)
        nodes = labels(seg, image, name)
        with tempfile.TemporaryDirectory() as work:  # the NIH's own mask: the same voxels, the same node numbers
            Path(work, "mask.nii.gz").write_bytes(masks.read(f"MED_ABD_LYMPH_MASKS/{name}/{name}_mask.nii.gz"))
            mask = sitk.ReadImage(f"{work}/mask.nii.gz")
        assert mask.GetSize() == image.GetSize() and np.allclose(mask.GetSpacing(), image.GetSpacing(), atol=1e-3), name
        assert np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=0.01) and mask.GetDirection() == image.GetDirection(), name
        assert (sitk.GetArrayViewFromImage(mask) == nodes).all(), f"{name}: the SEG is not the NIfTI mask"
        traced = sitk.GetImageFromArray((nodes > 0).astype(np.uint8))
        traced.CopyInformation(image)
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(traced, str(folder / "labels.nii.gz"), True)
        voxels, slices = int((nodes > 0).sum()), np.flatnonzero(nodes.any((1, 2)))
        print(name, image.GetSize(), [round(s, 4) for s in image.GetSpacing()], len(seg.SegmentSequence), "nodes,", voxels, "voxels,",
              round(voxels * np.prod(image.GetSpacing()) / 1000, 1), "ml, slices", slices.min(), "to", slices.max(), flush=True)


if __name__ == "__main__":
    standard("CTLymphNodes_Mediastinum")
