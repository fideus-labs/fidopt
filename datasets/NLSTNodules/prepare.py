"""LIDC-annot-NLST501 (TCIA analysis result, doi.org/10.7937/y2dx-e334, version 1 of 2026-08-05): one folder a
participant, the NLST low-dose CT its four reads were made on and the nodules at least two of the reads segmented.

    python prepare.py --pool OUT                  one empty folder a case, for fidopt draw
    python prepare.py RAW OUT [CASE ...]          the cases named (NLST participant IDs), by default the descriptor's
                                                  test and development cases

Everything comes from TCIA without an account: the analysis result's tables (annotations.csv, series.csv,
correction.csv) from its page, each read's DICOM SEG from the NBIA API, and the CT from NLST's own NBIA instance
(nlst.cancerimagingarchive.net), or, for the 24 series the provider corrected, the corrected series from the NBIA API.
RAW receives the series, one folder a series (fetch.tcia_series): 50 to 170 MB a CT, about 5 MB a SEG.

Each of the 501 participants has one CT series, read four times independently (the reads s01 to s04, each by one of
20 radiologists); each read segmented its up to six most suspicious nodules of 4 to 30 mm (TL) and its masses. The
pool is the series where every read segmented every nodule and mass it reported (no read stopped at six), and where
two reads segmented one same nodule: two masks whose centres (annotations.csv, extracted_x/y/z, in voxels, the voxel
size from series.csv: the reconstruction diameter over 512 pixels, the slice interval or else the slice thickness)
lie closer than half the larger one's mean diameter (extracted_lad); minus the participants the corpus already holds
(IN_CORPUS) and the series whose files are broken (BROKEN, found among the cases drawn, the replacements included).
For each case:

- image.nii.gz: the CT as read, in Hounsfield units, 16 bits;
- labels.nii.gz: 1 where at least two of the four reads put a nodule or a mass, 0 elsewhere (LIDC's 50% consensus);
- read_s01.nii.gz to read_s04.nii.gz: each read's nodules and masses, 1 inside; not part of the cases, they measure
  the truth's own spread (the descriptor's notes).

Each SEG frame goes to the CT slice it derives from (its Referenced SOP Instance UID), checked against that slice's
position, orientation and pixel size. A read's segments are checked against annotations.csv: one MANUAL segment for
each finding it gave a mask, a "Nodule" for a TL and a "Mass" for a mass; the SEGs' AUTOMATIC lung segment
(TotalSegmentator's) is not used. Needs pydicom, SimpleITK, numpy and requests.
"""
import csv
import io
import json
import math
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"  # the SEGs and the corrected CTs
NLST = "https://nlst.cancerimagingarchive.net/nbia-api/services/v1/"  # NLST's images
TABLES = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-annot-NLST501-"
READS = ("s01", "s02", "s03", "s04")
# NLST participants of the corpus: Lung250M's pairs 114 to 123, which are L2R_NLST's validation pairs
# (Lung250M-4B's data_curation/nlst_test_nbia.csv), and LUNA25's test and development pairs
IN_CORPUS = {100108, 100124, 212202, 212587, 213510, 214907, 216160, 216422, 216978, 218307,
             102609, 117947, 121380, 122721, 124829, 124836, 203358, 214175, 215785, 217292,
             100069, 100095, 100438, 111668, 205113, 129831, 211700, 107933, 124014, 131666}
BROKEN = {"116385": "the provider's corrected series (153 slices 2 mm apart) still skips one position, -76 mm"}


def table(name: str) -> list[dict]:
    with urllib.request.urlopen(f"{TABLES}{name}.csv", timeout=600) as reply:
        return list(csv.DictReader(io.TextIOWrapper(reply, "utf-8")))


def candidates(annotations: list[dict], series: dict) -> list[str]:
    """The participants whose reads are complete and share a nodule (see above)."""
    reported, segmented = defaultdict(int), defaultdict(list)
    for row in annotations:
        if row["finding_type"] in ("TL", "Mass"):
            reported[row["pid"], row["db"]] += 1
            if row["mask_id"]:
                segmented[row["pid"], row["db"]].append(row)
    complete = {pid for pid in {r["pid"] for r in annotations}
                if all(reported[pid, db] == len(segmented[pid, db]) for db in READS)}

    def centre(row: dict) -> tuple:
        info = series[row["pid"]]
        pixel = float(info["reconstruction_diameter"]) / 512
        step = float(info["reconinterval"] or info["reconthickness"])
        return float(row["extracted_x"]) * pixel, float(row["extracted_y"]) * pixel, float(row["extracted_z"]) * step

    shared = set()
    for pid in complete:
        masks = [row for db in READS for row in segmented[pid, db]]
        if any(a["db"] != b["db"] and math.dist(centre(a), centre(b)) < max(float(a["extracted_lad"]), float(b["extracted_lad"])) / 2
               for i, a in enumerate(masks) for b in masks[i + 1:]):
            shared.add(pid)
    return sorted(pid for pid in shared if int(pid) not in IN_CORPUS and pid not in BROKEN)


def download(raw: Path, uid: str, api: str) -> Path:
    return fetch.tcia_series(raw, uid, api)


def ct(folder: Path, uid: str) -> tuple[sitk.Image, dict]:
    """The series as one volume, and the slice index of each SOP Instance UID."""
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    image = sitk.ReadImage(files)
    assert np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-4), (uid, image.GetDirection())
    z = np.array([image.TransformPhysicalPointToContinuousIndex([float(v) for v in h.ImagePositionPatient])[2] for h in headers])
    assert np.allclose(z, np.arange(len(files)), atol=0.01), f"{uid}: slices unevenly spaced"
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
        image = sitk.Cast(image, sitk.sitkInt16)
    return image, {h.SOPInstanceUID: k for k, h in enumerate(headers)}


def read(path: Path, image: sitk.Image, slices: dict, uid: str) -> tuple[str, set, np.ndarray, dict]:
    """One read's SEG: its reader, the (read, reader) codes of its nodules, its nodules and masses on the CT's grid,
    and {finding ID: "Nodule" or "Mass"} of the findings it segmented."""
    seg = pydicom.dcmread(path)
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == uid and seg.SegmentationType == "BINARY", path
    shared = seg.SharedFunctionalGroupsSequence[0]
    assert np.allclose([float(v) for v in shared.PlaneOrientationSequence[0].ImageOrientationPatient], [1, 0, 0, 0, 1, 0], atol=1e-4), path
    assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing], image.GetSpacing()[1::-1], atol=1e-4), path
    assert (seg.Columns, seg.Rows) == image.GetSize()[:2], path
    nodules, owners = {}, set()
    for item in seg.SegmentSequence:
        if item.SegmentAlgorithmType == "MANUAL":  # the lung's codes are TotalSegmentator's
            owners.add((item.InstitutionCodeSequence[0].CodeValue, item.PersonIdentificationCodeSequence[0].CodeValue))
            nodules[item.SegmentNumber] = int(item.SegmentLabel.removeprefix("finding_id ")), item.SegmentedPropertyTypeCodeSequence[0].CodeMeaning
        else:
            assert item.SegmentLabel == "Lung", (path, item.SegmentLabel)
    mask = np.zeros(image.GetSize()[::-1], bool)
    for frame, info in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
        if info.SegmentIdentificationSequence[0].ReferencedSegmentNumber not in nodules:
            continue
        k = slices[info.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID]
        position = [float(v) for v in info.PlanePositionSequence[0].ImagePositionPatient]
        assert np.allclose(image.TransformPhysicalPointToContinuousIndex(position), (0, 0, k), atol=0.01), (path, k)
        mask[k] |= frame > 0
    return str(seg.ContentCreatorName), owners, mask, dict(nodules.values())


def write(array: np.ndarray, image: sitk.Image, path: Path) -> None:
    out = sitk.GetImageFromArray(array.astype(np.uint8))
    out.CopyInformation(image)
    sitk.WriteImage(out, str(path), True)


def main() -> None:
    annotations, series = table("annotations"), {r["pid"]: r for r in table("series")}
    pool = candidates(annotations, series)
    if sys.argv[1] == "--pool":
        for pid in pool:
            (Path(sys.argv[2]) / pid).mkdir(parents=True, exist_ok=True)
        print(len(pool), "participants")
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    for pid in set(names) & BROKEN.keys():
        raise SystemExit(f"{pid}: left out, {BROKEN[pid]}")
    assert set(names) <= set(pool), sorted(set(names) - set(pool))
    corrected = {r["series_uid_after_correction"] for r in table("correction")}  # series.csv names these, not the originals
    with urllib.request.urlopen(f"{NBIA}getSeries?Collection=NLST&Modality=SEG", timeout=600) as reply:
        segs = defaultdict(list)
        for item in json.load(reply):
            segs[item["PatientID"]].append(item["SeriesInstanceUID"])
    for pid in names:
        uid = series[pid]["series_uid"]
        image, slices = ct(download(raw, uid, NBIA if uid in corrected else NLST), uid)
        reads = {}
        for seg_uid in segs[pid]:
            reader, owners, mask, ids = read(next(download(raw, seg_uid, NBIA).glob("*.dcm")), image, slices, uid)
            (db,) = {r["db"] for r in annotations if r["pid"] == pid and r["reader_id"] == reader}  # the reader's read
            expected = {int(r["finding_id"]): "Mass" if r["finding_type"] == "Mass" else "Nodule"
                        for r in annotations if r["pid"] == pid and r["db"] == db and r["mask_id"]}
            assert ids == expected and owners <= {(db, reader)} and db not in reads, (pid, db, reader, owners, ids, expected)
            reads[db] = (reader, mask)
        assert sorted(reads) == list(READS), (pid, sorted(reads))
        votes = sum(mask.astype(np.uint8) for _, mask in reads.values())
        assert (votes >= 2).any(), f"{pid}: no voxel shared by two reads"
        folder = out / pid
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        write(votes >= 2, image, folder / "labels.nii.gz")
        for db, (_, mask) in reads.items():
            write(mask, image, folder / f"read_{db}.nii.gz")
        values = sitk.GetArrayViewFromImage(image)
        print(pid, "corrected" if uid in corrected else "", image.GetSize(), np.round(image.GetSpacing(), 3).tolist(),
              f"HU {values.min()}..{values.max()}", {db: (reader, int(mask.sum())) for db, (reader, mask) in sorted(reads.items())},
              "truth", int((votes >= 2).sum()), "voxels", flush=True)


if __name__ == "__main__":
    main()
