"""LIDC-IDRI (TCIA collection, doi.org/10.7937/K9/TCIA.2015.LO9QL9SX, version 4 of 2020-09-21) with its readers'
nodule outlines as DICOM SEG (DICOM-LIDC-IDRI-Nodules, TCIA analysis result, doi.org/10.7937/TCIA.2018.h7umfurq,
version 3 of 2020-03-26): one folder a patient, the chest CT its four readers read and the nodules at least two of
them outlined.

    python prepare.py --pool OUT                  one empty folder a case, for fidopt draw
    python prepare.py RAW OUT [CASE ...]          the cases named (LIDC-IDRI patient IDs), by default the descriptor's
                                                  test and development cases

Everything comes from TCIA without an account: the lists of series and the series themselves from the NBIA API, and
LIDC's XML files (LIDC-XML-only.zip, 9 MB) from the collection's page. RAW receives the series, one folder a series
(fetch.tcia_series): 50 to 280 MB a CT, 0.2 to 1 MB a SEG.

The analysis result holds one SEG for each outline a reader drew around a nodule of 3 mm or more, named
"Segmentation of Nodule N - Annotation ID": N is the nodule pylidc's clustering put the outline in, ID the nodule ID
the reader's session gives it in the scan's XML file. The XML is read for one thing only, which the SEGs do not say:
which of the scan's reading sessions (readers) each outline belongs to. The pool is the CTs of the patients with one
CT, one XML file of four reading sessions, whose SEGs are the XML's outlined nodules name for name, each name in one
session only, and where two readers outlined one same nodule (two SEGs of one N from two sessions); minus the patients
the corpus already holds (IN_CORPUS) and the series whose files are broken (BROKEN, found among the cases drawn, the
replacements included). For each case:

- image.nii.gz: the CT as delivered, in Hounsfield units, 16 bits;
- labels.nii.gz: 1 where at least two of the four readers put a nodule of 3 mm or more, 0 elsewhere (the 50%
  consensus);
- read_1.nii.gz to read_4.nii.gz: each reader's nodules, 1 inside, in the XML's order of sessions; not part of the
  cases, they measure the truth's own spread (the descriptor's notes).

Each SEG frame goes to the CT slice it derives from (its Referenced SOP Instance UID), pixel for pixel, checked
against that slice's position and pixel size. Not against its orientation: on a patient scanned prone (rows and columns
turned over, LIDC-IDRI-0850 among the cases built) the SEG still states the supine orientation, while its frames hold
the CT's own rows and columns, as the XML's outlines, given in pixels of the CT image, run all along them (checked on
LIDC-IDRI-0850 and LIDC-IDRI-0170). The CT stays as delivered, its orientation in the NIfTI header.
Needs pydicom, SimpleITK, numpy and requests.
"""
import io
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

XML = "https://www.cancerimagingarchive.net/wp-content/uploads/LIDC-XML-only.zip"
NODULES = "10.7937/tcia.2018.h7umfurq"  # the analysis result's SEGs, among the collection's
NAME = re.compile(r"Segmentation of Nodule (\d+) - Annotation (.*)")
NS = "{http://www.nih.gov}"
IN_CORPUS = {f"LIDC-IDRI-{n}" for n in (  # LIDC-IDRI patients of the corpus's other datasets: SAROSBodyCT's test and development cases
    "0110", "0120", "0127", "0137", "0179", "0194", "0266", "0267", "0273", "0587", "0685", "0713", "0892", "0910",
    "0198", "0210", "0255", "0359", "0435", "0456", "0771", "0913", "0921", "0926")}
BROKEN = {"LIDC-IDRI-0909": "two readers name one nodule but share no voxel of it: no truth (found 2026-10-19, drawn for test)"}


def listed(modality: str) -> list[dict]:
    with urllib.request.urlopen(f"{fetch.TCIA}getSeries?Collection=LIDC-IDRI&Modality={modality}", timeout=600) as reply:
        return json.load(reply)


def sessions() -> dict[str, list[list[set]]]:
    """{CT series UID: for each of its XML files, the IDs of the nodules of 3 mm or more each reading session
    outlined} (an outlined nodule carries the reader's ratings and a contour; a nodule under 3 mm is one point)."""
    with urllib.request.urlopen(XML, timeout=600) as reply:
        archive = zipfile.ZipFile(io.BytesIO(reply.read()))
    found = defaultdict(list)
    for name in sorted(archive.namelist()):
        if not name.endswith(".xml"):
            continue
        root = ET.fromstring(archive.read(name))
        if root.tag != f"{NS}LidcReadMessage":  # the radiographs' files are IdriReadMessage
            continue
        found[root.find(f"{NS}ResponseHeader/{NS}SeriesInstanceUid").text.strip()].append(
            [{n.find(f"{NS}noduleID").text.strip() for n in s.findall(f"{NS}unblindedReadNodule")
              if n.find(f"{NS}characteristics") is not None and len(n.findall(f"{NS}roi/{NS}edgeMap")) > 1}
             for s in root.findall(f"{NS}readingSession")])
    return found


def candidates() -> dict[str, tuple[str, dict]]:
    """{patient: (CT series UID, {SEG series UID: its reader, 0 to 3})} of the pool (see above)."""
    cts, segs, xml = listed("CT"), defaultdict(list), sessions()
    for item in listed("SEG"):
        if NODULES in item.get("CollectionURI", "").lower():
            segs[item["StudyInstanceUID"]].append(item)
    scans = Counter(item["PatientID"] for item in cts)
    pool = {}
    for item in cts:
        patient, uid, mine = item["PatientID"], item["SeriesInstanceUID"], segs[item["StudyInstanceUID"]]
        if scans[patient] != 1 or len(xml[uid]) != 1 or len(xml[uid][0]) != 4 or not mine:
            continue
        owner = defaultdict(list)
        for reader, ids in enumerate(xml[uid][0]):
            for i in ids:
                owner[i].append(reader)
        names = [NAME.fullmatch(s["SeriesDescription"]).groups() for s in mine]
        if sorted(i for _, i in names) != sorted(owner) or any(len(r) != 1 for r in owner.values()):
            continue
        nodules = defaultdict(set)
        for nodule, i in names:
            nodules[nodule].add(owner[i][0])
        if max(map(len, nodules.values())) >= 2 and patient not in IN_CORPUS and patient not in BROKEN:
            pool[patient] = uid, {s["SeriesInstanceUID"]: owner[i][0] for s, (_, i) in zip(mine, names)}
    return pool


def ct(folder: Path, uid: str) -> tuple[sitk.Image, dict]:
    """The series as one volume, and the slice index of each SOP Instance UID."""
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    image = sitk.ReadImage(files)
    direction = np.reshape(image.GetDirection(), (3, 3))  # a patient lying prone has x and y turned over: kept as delivered
    assert np.allclose(direction, np.diag(np.diag(direction)), atol=1e-4) and direction[2, 2] > 0, (uid, image.GetDirection())
    z = np.array([image.TransformPhysicalPointToContinuousIndex([float(v) for v in h.ImagePositionPatient])[2] for h in headers])
    assert np.allclose(z, np.arange(len(files)), atol=0.01), f"{uid}: slices unevenly spaced"
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
        image = sitk.Cast(image, sitk.sitkInt16)
    return image, {h.SOPInstanceUID: k for k, h in enumerate(headers)}


def outline(path: Path, image: sitk.Image, slices: dict, uid: str) -> np.ndarray:
    """One SEG, a reader's outline of one nodule, on the CT's grid."""
    seg = pydicom.dcmread(path)
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == uid and seg.SegmentationType == "BINARY", path
    (segment,) = seg.SegmentSequence
    assert segment.SegmentedPropertyTypeCodeSequence[0].CodeMeaning == "Nodule", path
    shared = seg.SharedFunctionalGroupsSequence[0]
    # the SEGs state this orientation whatever the CT's: their frames are the CT's own pixels (see the docstring)
    assert np.allclose([float(v) for v in shared.PlaneOrientationSequence[0].ImageOrientationPatient], [1, 0, 0, 0, 1, 0], atol=1e-4), path
    assert np.allclose([float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing], image.GetSpacing()[1::-1], atol=1e-4), path
    assert (seg.Columns, seg.Rows) == image.GetSize()[:2], path
    mask = np.zeros(image.GetSize()[::-1], bool)
    for frame, info in zip(seg.pixel_array.reshape(-1, seg.Rows, seg.Columns), seg.PerFrameFunctionalGroupsSequence):
        k = slices[info.DerivationImageSequence[0].SourceImageSequence[0].ReferencedSOPInstanceUID]
        position = [float(v) for v in info.PlanePositionSequence[0].ImagePositionPatient]
        assert np.allclose(image.TransformPhysicalPointToContinuousIndex(position), (0, 0, k), atol=0.01), (path, k)
        mask[k] |= frame > 0
    return mask


def write(array: np.ndarray, image: sitk.Image, path: Path) -> None:
    out = sitk.GetImageFromArray(array.astype(np.uint8))
    out.CopyInformation(image)
    sitk.WriteImage(out, str(path), True)


def main() -> None:
    pool = candidates()
    if sys.argv[1] == "--pool":
        for patient in pool:
            (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
        print(len(pool), "patients")
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    for patient in set(names) & BROKEN.keys():
        raise SystemExit(f"{patient}: left out, {BROKEN[patient]}")
    assert set(names) <= set(pool), sorted(set(names) - set(pool))
    for patient in names:
        uid, segs = pool[patient]
        image, slices = ct(fetch.tcia_series(raw, uid), uid)
        reads = np.zeros((4, *image.GetSize()[::-1]), bool)
        for seg, reader in segs.items():
            reads[reader] |= outline(next(fetch.tcia_series(raw, seg).glob("*.dcm")), image, slices, uid)
        truth = reads.sum(0) >= 2
        assert truth.any(), f"{patient}: no voxel shared by two readers"
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        write(truth, image, folder / "labels.nii.gz")
        for reader, mask in enumerate(reads, 1):
            write(mask, image, folder / f"read_{reader}.nii.gz")
        values = sitk.GetArrayViewFromImage(image)
        print(patient, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), f"HU {values.min()}..{values.max()}",
              "readers", reads.sum((1, 2, 3)).tolist(), "truth", int(truth.sum()), "voxels", flush=True)


if __name__ == "__main__":
    main()
