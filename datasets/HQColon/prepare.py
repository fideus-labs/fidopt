"""HQColon: one folder a patient, the supine CT (fixed) and the prone CT (moving) from TCIA's CT COLONOGRAPHY
collection, each with the dataset's mask of the whole colon.

    python prepare.py MASKS.zip META RAW OUT CASE ...

MASKS.zip is gas-and-fluid-filled-colon-segmentation.zip and META is meta-data.json, both from the OSF project
(doi.org/10.17605/OSF.IO/8TKPM; https://osf.io/download/d4sc3/ and https://osf.io/download/8w6q7/). META holds one
JSON object a line, one a mask: the SeriesInstanceUID of the CT it was drawn on ("InstanceUID"), the position
("supine" or "prone") and the mask's file (colon_XXX.mha). CASE is a TCIA patient ID (1.3.6.1.4.1.9328.50.4.0081 or
CTC-5401799343). Its CT series come from the NBIA API, which needs no account, one folder a series in RAW; the masks'
series are those of the patient whose SeriesInstanceUID META names. Where a position holds two masks, the series with
the lower number is taken, the lower UID on a tie: 1.3.6.1.4.1.9328.50.4.0102 has two prone series segmented (5 and
its second reconstruction 6), and 1.3.6.1.4.1.9328.50.4.0746 is on TCIA twice, as two identical studies, both
segmented.

The CT is written as NIfTI on its own grid, in 16 bits, the Hounsfield units as read, as CTColonography/prepare.py
does: the corners outside the reconstructed circle, which some scans fill with -2048 or -3024, become air (-1024),
and a series that misses slices is refused, since read as one grid it would be stretched. The mask (1 the colon, 0
elsewhere) is checked to lie on its CT's grid (same size, origin, spacing and direction) and written as it is, as
NIfTI: fixed_colon.nii.gz and moving_colon.nii.gz.

The pool of the draw is the 113 patients whose masks hold both positions, less the three that CTColonography uses
(1.3.6.1.4.1.9328.50.4.0080, 1.3.6.1.4.1.9328.50.4.0490 and CTC-3174825007, development cases there), so that no
image is in both datasets: 110 patients.

The other label set "organs" is TotalSegmentator's (task total) on each image, written next to these files
afterwards by datasets/segment.py:

    TOTALSEG/venv/bin/python ../segment.py total OUT fixed_CT.nii.gz moving_CT.nii.gz CASE ...
    python prepare.py --labels OUT CASE ...

--labels takes the network's colon out of both maps, since the dataset's own mask is the truth, and writes the case's
alignment, alignment/<case>.tfm next to this file, when the repository does not hold it: the least-squares rigid on
the centres of the labels both maps hold (imbench's rule for "labels"), refined by ITK's rigid registration of the two
maps' bones, the sacrum, the vertebrae and the hip bones taken as one mask, so that a vertebra the network names
differently on the two images weighs nothing. The colon, the ranked truth, plays no part in it. imbench build would
compute a missing transform from the colon alone: these files are part of the repository.

Needs pydicom, numpy and SimpleITK.
"""
import io
import json
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
COLON = 20  # TotalSegmentator's colon (task total)
BONES = set(range(25, 51)) | {77, 78}  # its sacrum, vertebrae S1 to C1 and hip bones


def get(query: str, **parameters):
    with urllib.request.urlopen(f"{API}{query}?{urllib.parse.urlencode(parameters)}", timeout=600) as response:
        return response.read()


def series(raw: Path, uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        zipfile.ZipFile(io.BytesIO(get("getImage", SeriesInstanceUID=uid))).extractall(raw / f"{uid}.part")
        (raw / f"{uid}.part").rename(folder)
    return folder


def prepare(masks: zipfile.ZipFile, meta: dict, raw: Path, out: Path, patient: str) -> None:
    listing = json.loads(get("getSeries", Collection="CT COLONOGRAPHY", PatientID=patient, Modality="CT", format="json"))
    found = {}
    for item in sorted(listing, key=lambda item: (item.get("SeriesNumber", 0), item["SeriesInstanceUID"])):
        if item["SeriesInstanceUID"] in meta:
            position, mask = meta[item["SeriesInstanceUID"]]
            found.setdefault({"supine": "fixed", "prone": "moving"}[position], (item["SeriesInstanceUID"], mask))
    assert "fixed" in found and "moving" in found, (patient, "no supine and prone pair")
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    for side, (uid, mask) in found.items():
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series(raw, uid)), uid)
        z = sorted(float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]) for f in files)
        steps = [b - a for a, b in zip(z, z[1:])]
        assert max(steps) < 1.5 * min(steps), (patient, side, "the series misses slices")
        ct = sitk.Maximum(sitk.ReadImage(files), -1024)  # outside the reconstructed circle: air
        values = sitk.MinimumMaximumImageFilter()
        values.Execute(ct)
        assert values.GetMaximum() <= 32767, (patient, side)
        sitk.WriteImage(sitk.Cast(ct, sitk.sitkInt16), str(folder / f"{side}_CT.nii.gz"), True)
        with tempfile.NamedTemporaryFile(suffix=".mha") as copy:
            copy.write(masks.read(f"Segmentation Air and Fluid/{mask}"))
            copy.flush()
            colon = sitk.ReadImage(copy.name)
        assert colon.GetSize() == ct.GetSize(), (patient, side, mask, "not on the CT's grid")
        for a, b in ((colon.GetOrigin(), ct.GetOrigin()), (colon.GetSpacing(), ct.GetSpacing()), (colon.GetDirection(), ct.GetDirection())):
            assert max(abs(x - y) for x, y in zip(a, b)) < 1e-3, (patient, side, mask, "not on the CT's grid")
        sitk.WriteImage(colon, str(folder / f"{side}_colon.nii.gz"), True)
        print(patient, side, uid, mask, ct.GetSize(), ct.GetSpacing(), flush=True)


def bones(labels: sitk.Image) -> sitk.Image:
    mask = sitk.GetImageFromArray(np.isin(sitk.GetArrayViewFromImage(labels), list(BONES)).astype(np.float32))
    mask.CopyInformation(labels)
    return mask


def alignment(fixed: Path, moving: Path) -> sitk.Transform:
    """The least-squares rigid on the centres of the labels both maps hold, refined by ITK's rigid registration of
    the two maps' bones taken as one mask (mean squares, on the masks shrunk 8, 4 then 2 times; the samples that fall
    outside the moving image are left out, so the field of view's cuts weigh nothing)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from imbench.build import _centroids, least_squares
    x, y = _centroids(fixed), _centroids(moving)
    both = sorted(x.keys() & y.keys())
    start = least_squares(np.array([x[k] for k in both]), np.array([y[k] for k in both]))
    masks = bones(sitk.ReadImage(str(fixed))), bones(sitk.ReadImage(str(moving)))
    shapes = sitk.LabelShapeStatisticsImageFilter()
    shapes.Execute(sitk.Cast(masks[0] > 0.5, sitk.sitkUInt8))
    centre, matrix = np.array(shapes.GetCentroid(1)), np.array(start.GetMatrix()).reshape(3, 3)
    rigid = sitk.Euler3DTransform()
    rigid.SetCenter(centre.tolist())
    rigid.SetMatrix(matrix.ravel().tolist())
    rigid.SetTranslation((np.array(start.TransformPoint(centre.tolist())) - centre).tolist())
    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMeanSquares()
    registration.SetMetricSamplingStrategy(registration.REGULAR)
    registration.SetMetricSamplingPercentage(0.05, 2026)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsRegularStepGradientDescent(learningRate=2.0, minStep=1e-3, numberOfIterations=300)
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetShrinkFactorsPerLevel([8, 4, 2])
    registration.SetSmoothingSigmasPerLevel([4.0, 2.0, 1.0])
    registration.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    registration.SetInitialTransform(rigid)  # optimised in place
    registration.Execute(*masks)
    return rigid


def labels(out: Path, patient: str) -> None:
    """The network's colon taken out of both maps, then the case's alignment written when the repository does not
    hold it."""
    for side in ("fixed", "moving"):
        path = out / patient / f"{side}_labels.nii.gz"
        sitk.WriteImage(sitk.ChangeLabel(sitk.ReadImage(str(path)), {COLON: 0}), str(path), True)
    path = Path(__file__).resolve().parent / "alignment" / f"{patient}.tfm"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        sitk.WriteTransform(alignment(out / patient / "fixed_labels.nii.gz", out / patient / "moving_labels.nii.gz"), str(path))
        print(patient, "aligned", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        for case in sys.argv[3:]:
            labels(Path(sys.argv[2]), case)
    else:
        rows = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines() if line.strip()]
        meta = {row["InstanceUID"]: (row["Position"], row["nnunet_label_file"]) for row in rows}
        with zipfile.ZipFile(sys.argv[1]) as masks:
            for case in sys.argv[5:]:
                prepare(masks, meta, Path(sys.argv[3]), Path(sys.argv[4]), case)
