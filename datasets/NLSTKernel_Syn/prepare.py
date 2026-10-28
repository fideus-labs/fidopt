"""NLST (TCIA collection, doi.org/10.7937/TCIA.HMQ8-J677): one folder a participant, one low-dose chest CT reconstructed
twice from the same acquisition, with a sharp kernel (the source) and with the maker's soft kernel (the target), on
one grid.

    python prepare.py --pool OUT              one empty folder a case, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named (NLST participant IDs), by default the descriptor's test
                                              and development cases

The series come from NLST's own NBIA instance (nlst.cancerimagingarchive.net), without an account: its listing of the
collection's CT series (getSeries, about 200,000 series, 160 MB) and each series as a zip (fetch.tcia_series, 50 to
170 MB a series), one folder a series in RAW. NLST describes each series by eleven comma-separated values
(SeriesDescription): the screening year, the image type, the maker, the model, the kernel, the reconstruction
diameter, the slice thickness, the kVp, the mAs, the effective mAs and the pitch.

A pair is two original axial series (image type OPA) of one study, one with a sharp kernel (Siemens B50f, GE LUNG or
BONE), the other with the same maker's soft kernel (Siemens B30f, GE STANDARD), with the same number of images and the
same model, diameter, slice thickness, kVp, mAs, effective mAs and pitch: one acquisition reconstructed twice. Its
images times its slice thickness must reach 25 cm, so that it covers the lungs (LIDC-annot-NLST501's threshold; a few
series hold part of the chest, down to one image). Series whose kernel the description gives as a code (a letter),
or with no slice thickness (one pair), are left out. A case is a participant: their earliest screening year with a
pair, and in it the pair with the most images, then the thinnest slices, then the lowest UID of the sharp series.
The pool is every such participant but those the corpus holds (IN_CORPUS) and the 501 of LIDC-annot-NLST501
(NLSTNodules's source, its patients.csv on TCIA), so that no participant is in two datasets. For each case:

- sharp.nii.gz, the source, and soft.nii.gz, the target: the two series as read, in Hounsfield units, 16 bits; a
  series whose rescale slope is 1.0002441 (4096/4095, some Siemens scanners) reads in fractions of a unit, and is
  rounded to whole units, at most 0.5 HU off. Before anything is written they are checked to be one grid: one frame
  of reference, the same slice positions (within 0.01 mm), evenly spaced, the same orientation, pixel size and
  matrix, and each header's kernel (ConvolutionKernel) the one the description names. Nothing is resampled.
- mask.nii.gz: the body, from the soft-kernel image: above -500 HU, opened by one voxel in the slice so that the table
  comes apart, its largest connected part, the holes of each axial slice filled (the lungs, the airways).

Needs pydicom, SimpleITK, numpy and requests.
"""
import csv
import io
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

NLST = "https://nlst.cancerimagingarchive.net/nbia-api/services/v1/"
LIDC = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-annot-NLST501-patients.csv"
SHARP = {("SE", "B50f"), ("GE", "LUNG"), ("GE", "BONE")}
SOFT = {"SE": "B30f", "GE": "STANDARD"}
# NLST participants of the corpus: Lung250M's pairs 114 to 123, which are L2R_NLST's validation pairs
# (Lung250M-4B's data_curation/nlst_test_nbia.csv), LUNA25's test and development pairs, NLSTNodules' cases, and
# NLSTSeg's test and development cases (added 2026-10-20, when this dataset grew)
IN_CORPUS = {100069, 100095, 100108, 100124, 100147, 100438, 100570, 100658, 100913, 101287,
             101811, 102161, 102214, 102388, 102609, 102658, 102660, 104363, 104765, 104815,
             104999, 105513, 106553, 106850, 107110, 107151, 107434, 107443, 107561, 107889,
             107933, 108433, 108543, 109189, 111395, 111454, 111668, 114746, 115524, 115571,
             117947, 118560, 118946, 118970, 119597, 120289, 120570, 121099, 121380, 121893,
             122361, 122721, 122866, 122937, 123515, 123521, 123546, 124014, 124298, 124505,
             124829, 124836, 126412, 126823, 126967, 128903, 128940, 129124, 129831, 130491,
             130695, 131005, 131611, 131666, 131963, 132227, 132606, 132925, 133201, 133811,
             134082, 201018, 201769, 202014, 202529, 203358, 204067, 204367, 205113, 205736,
             205900, 206543, 206971, 207647, 208944, 209095, 209512, 210090, 210118, 210653,
             211328, 211436, 211494, 211700, 211707, 211893, 212202, 212510, 212522, 212587,
             212863, 213046, 213413, 213442, 213510, 213630, 214175, 214571, 214812, 214907,
             215311, 215785, 216160, 216422, 216978, 217292, 217501, 218307}


def pairs() -> dict:
    """{participant: (sharp series, soft series)}: the case's pair of each participant who has one (see above)."""
    with urllib.request.urlopen(f"{NLST}getSeries?Collection=NLST&Modality=CT", timeout=1800) as reply:
        listing = json.load(reply)
    studies = defaultdict(list)
    for item in listing:
        fields = item["SeriesDescription"].split(",")
        if len(fields) == 11 and fields[1] == "OPA":
            studies[item["PatientID"], item["StudyInstanceUID"]].append((fields, item))
    found = {}
    for (pid, _), series in studies.items():
        for f, sharp in series:
            if (f[2], f[4]) not in SHARP or f[6] == "na" or sharp["ImageCount"] * float(f[6]) < 250:
                continue
            for g, soft in series:
                if g[2] == f[2] and g[4] == SOFT[f[2]] and g[3] == f[3] and g[5:] == f[5:] and soft["ImageCount"] == sharp["ImageCount"]:
                    key = (int(f[0]), -sharp["ImageCount"], float(f[6]), sharp["SeriesInstanceUID"])
                    if pid not in found or key < found[pid][0]:
                        found[pid] = (key, sharp, soft)
    return {pid: (sharp, soft) for pid, (_, sharp, soft) in found.items()}


def read(folder: Path, item: dict) -> tuple[sitk.Image, list]:
    """The series as one volume, after the checks its own headers allow, and its headers."""
    uid = item["SeriesInstanceUID"]
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    assert len(files) == item["ImageCount"], (uid, len(files))
    assert {h.ConvolutionKernel for h in headers} == {item["SeriesDescription"].split(",")[4]}, uid
    image = sitk.ReadImage(files)
    assert np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-4), (uid, image.GetDirection())
    z = np.array([image.TransformPhysicalPointToContinuousIndex([float(v) for v in h.ImagePositionPatient])[2] for h in headers])
    assert np.allclose(z, np.arange(len(files)), atol=0.01), f"{uid}: slices unevenly spaced"
    if image.GetPixelID() != sitk.sitkInt16:  # whole Hounsfield units, or a rescale slope of 4096/4095 to round
        values = sitk.GetArrayFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767, uid
        if not (values == np.round(values)).all():
            assert {round(float(h.RescaleSlope), 7) for h in headers} == {1.0002441}, uid
        rounded = sitk.GetImageFromArray(np.rint(values).astype(np.int16))
        rounded.CopyInformation(image)
        image = rounded
    return image, headers


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [1, 1, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def main() -> None:
    found = pairs()
    with urllib.request.urlopen(LIDC, timeout=600) as reply:
        nodules = {row["pid"] for row in csv.DictReader(io.TextIOWrapper(reply, "utf-8"))}
    pool = sorted(pid for pid in found if int(pid) not in IN_CORPUS and pid not in nodules)
    if sys.argv[1] == "--pool":
        for pid in pool:
            (Path(sys.argv[2]) / pid).mkdir(parents=True, exist_ok=True)
        print(len(pool), "participants")
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    assert set(names) <= set(pool), sorted(set(names) - set(pool))
    for pid in names:
        (sharp, sh), (soft, so) = (read(fetch.tcia_series(raw, item["SeriesInstanceUID"], NLST), item) for item in found[pid])
        assert {h.FrameOfReferenceUID for h in sh + so} == {sh[0].FrameOfReferenceUID}, pid
        assert np.allclose([[float(v) for v in h.ImagePositionPatient] for h in sh],
                           [[float(v) for v in h.ImagePositionPatient] for h in so], atol=0.01), f"{pid}: slices elsewhere"
        assert sharp.GetSize() == soft.GetSize() and np.allclose(sharp.GetSpacing(), soft.GetSpacing(), atol=1e-6) \
            and np.allclose(sharp.GetOrigin(), soft.GetOrigin(), atol=0.01), pid
        soft.CopyInformation(sharp)  # one grid (checked), its header written with the sharp series' digits
        mask = body(soft)
        folder = out / pid
        folder.mkdir(parents=True, exist_ok=True)
        for image, file in ((sharp, "sharp"), (soft, "soft"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(mask) > 0
        a, b = (sitk.GetArrayViewFromImage(i)[inside].astype(np.float32) for i in (sharp, soft))
        print(pid, sh[0].Manufacturer, sh[0].ConvolutionKernel, "to", so[0].ConvolutionKernel, sharp.GetSize(), np.round(sharp.GetSpacing(), 3).tolist(),
              f"body {inside.sum() * np.prod(sharp.GetSpacing()) / 1e6:.1f} L, |sharp - soft| {np.abs(a - b).mean():.1f} HU, soft median {np.median(b):.0f}", flush=True)


if __name__ == "__main__":
    main()
