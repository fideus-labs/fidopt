"""Spine-Mets-CT-SEG: one folder a patient, from TCIA (doi.org/10.7937/kh36-ds04).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each of the 55 patients has one CT, the simulation scan of a radiotherapy for spinal metastases, and one DICOM SEG on
that CT, one segment a vertebra (dcmqi's conversion of the provider's 3D Slicer label maps). RAW receives the series
from the NBIA API, which needs no account (version 1, CC BY 4.0), one folder a series. The pool is all 55 patients but
the five left out below, listed by that API. In each patient folder of OUT:

- ct.nii.gz: the CT as read, in Hounsfield units, 16 bits. 13653's series holds each of its 708 slices three times,
  pixel for pixel, under three runs of instance numbers: each slice is kept once. Slices unevenly spaced, or two
  images at one position that differ, stop the script.
- labels.nii.gz: the SEG's segments on the CT's grid, one value a vertebra, numbered as the provider's own NIfTI
  conversion numbers them (tcia_dcm2nifti.py in github.com/rouge1616/Spine-Mets-CT-SEG): 1 to 17, T1 to L5 (LEVELS).
  Each frame goes to the CT slice at its position; the SEGs store their rows bottom up (column direction -y, all 20
  built), and a frame is flipped wherever its axes run against the CT's. A segment of another name, or levels that
  skip one, stop the script.
- ignore.nii.gz: 1 on the slices beyond the labelled ones at an end where two vertebrae or more reach the last
  labelled slice, 0 elsewhere (everywhere on most CTs). The provider drew its label maps on part of the CT; where they
  stop on a plane inside the scan, that plane cuts the vertebrae it crosses (13055: T1 and T2, 118 mm below the
  scan's top; 13683: T8 and T9, 130 mm above its bottom) and nothing beyond it is annotated. Where the labels end with
  one vertebra, nothing is taken out, and that vertebra must be T1 under the cervical spine, L5 over the sacrum
  (neither of which is named) or one the scan's end cuts: labels that stop at another leave a vertebra the scan holds
  unlabelled, and stop the script.

Left out (BROKEN), five of the 25 CTs screened (every CT drawn, test or development, the replacements included), whose
levels are not whole or not those of their spine. 15094 and 14659 skip a level: on 15094 the vertebra under T7 is
labelled T9, on 14659 the one under L1 is labelled L3, no vertebra lying between them, so one part of each spine is
named a level off. 13627 and 13800 leave a vertebra of the image unlabelled: 13627's CT runs 111 mm above its T2,
through T1, which the clinical spreadsheet lists with a lytic lesion, and the neck, but its SEG has no T1; 13800's
labels begin at T3, and the 18 mm of image above it, up to where the slices turn blank (air only), show the lower part
of T2. A method that segments such a vertebra would be scored a false positive. 14655's 17 levels, T1 to L5, are a level
off its ribs: the spreadsheet counts 12 rib-bearing and 4 lumbar-type vertebral bodies, and TotalSegmentator's first
ribs meet its T2, its twelfth ribs its L1.

Needs pydicom, SimpleITK and numpy.
"""
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
LEVELS = [f"T{n}" for n in range(1, 13)] + [f"L{n}" for n in range(1, 6)]  # label = position + 1
BROKEN = {"15094": "its levels skip T8 (see above)", "14659": "its levels skip L2 (see above)",
          "13627": "its T1 is not labelled (see above)", "13800": "its T2 is not labelled (see above)",
          "14655": "its levels are a level off its ribs (see above)"}


def series(raw: Path, uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        archive = raw / f"{uid}.zip"
        with urllib.request.urlopen(f"{API}getImage?SeriesInstanceUID={uid}", timeout=600) as response, open(archive, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 24)
        part = raw / f"{uid}.part"  # not with_suffix: a UID's last dotted group is no suffix
        zipfile.ZipFile(archive).extractall(part)
        part.rename(folder)
        archive.unlink()
    return folder


def ct(folder: Path, uid: str) -> sitk.Image:
    """The series as one volume. A series that holds its slices more than once, pixel for pixel, gives each slice
    once (13653: three copies of 708 slices)."""
    copies = {}
    for f in sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid):
        copies.setdefault(round(float(pydicom.dcmread(f, stop_before_pixels=True).ImagePositionPatient[2]), 3), []).append(f)
    for same in (c for c in copies.values() if len(c) > 1):
        assert len({pydicom.dcmread(f).PixelData for f in same}) == 1, f"{same[0]}: two images at one position differ"
    z = np.array(sorted(copies))
    steps = np.diff(z)
    assert (steps > 0).all() and np.ptp(steps) < 1e-3, f"{folder.name}: slices not evenly spaced"
    image = sitk.ReadImage([copies[k][0] for k in z])
    assert np.allclose(image.GetDirection(), np.eye(3).ravel()), image.GetDirection()
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayViewFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all()
        image = sitk.Cast(image, sitk.sitkInt16)
    return image


def labels(path: Path, image: sitk.Image, uid: str) -> tuple[sitk.Image, int]:
    """The vertebrae on the CT's grid, and the number of voxels two segments claim (the later frame wins)."""
    seg = pydicom.dcmread(path)
    assert seg.ReferencedSeriesSequence[0].SeriesInstanceUID == uid and seg.SegmentationType == "BINARY"
    value = {s.SegmentNumber: LEVELS.index(s.SegmentLabel.removesuffix(" vertebra")) + 1 for s in seg.SegmentSequence}
    shared = seg.SharedFunctionalGroupsSequence[0]
    iop = np.array(shared.PlaneOrientationSequence[0].ImageOrientationPatient, float).reshape(2, 3)  # along a row, down a column
    between_rows, between_columns = (float(v) for v in shared.PixelMeasuresSequence[0].PixelSpacing)
    sign = np.einsum("ij,ji->i", iop, np.array(image.GetDirection()).reshape(3, 3)[:, :2])
    assert np.allclose(np.abs(sign), 1, atol=1e-4) and np.allclose((between_columns, between_rows), image.GetSpacing()[:2], atol=1e-4)
    sx, sy = (int(round(v)) for v in sign)
    array, overlap = np.zeros(image.GetSize()[::-1], np.uint8), 0
    frames = seg.pixel_array.reshape(-1, seg.Rows, seg.Columns)
    for frame, item in zip(frames, seg.PerFrameFunctionalGroupsSequence):
        first = np.array(item.PlanePositionSequence[0].ImagePositionPatient, float)
        first += (seg.Columns - 1) * between_columns * iop[0] * (sx < 0) + (seg.Rows - 1) * between_rows * iop[1] * (sy < 0)
        index = image.TransformPhysicalPointToContinuousIndex(first.tolist())
        k = round(index[2])
        assert np.allclose(index, (0, 0, k), atol=0.01) and frame.shape == array.shape[1:], index
        inside = frame[::sy, ::sx] > 0
        overlap += int((array[k][inside] > 0).sum())
        array[k][inside] = value[item.SegmentIdentificationSequence[0].ReferencedSegmentNumber]
    held = np.unique(array[array > 0])
    assert len(held) == held[-1] - held[0] + 1, f"{path}: the levels skip one, {[LEVELS[v - 1] for v in held]}"
    out = sitk.GetImageFromArray(array)
    out.CopyInformation(image)
    return out, overlap


def ignore(labels: sitk.Image) -> sitk.Image:
    """1 on the slices beyond the labelled ones at an end where two vertebrae or more reach the last labelled slice:
    there the labels stop on a plane inside the scan, and nothing beyond it is annotated, the rest of the vertebrae
    it cuts included. Labels that end with one vertebra take nothing out, and that vertebra must be L5 at the bottom,
    T1 at the top or one the scan's end cuts: any other leaves a vertebra of the scan unlabelled, and stops the script."""
    array = sitk.GetArrayViewFromImage(labels)  # slice 0 at the feet: the CT's axes are the world's (ct)
    out = np.zeros(array.shape, np.uint8)
    held = np.nonzero(array.reshape(len(array), -1).any(1))[0]
    for last, edge, end, beyond in ((held[0], 0, len(LEVELS), slice(None, held[0])), (held[-1], len(array) - 1, 1, slice(held[-1] + 1, None))):
        there = np.unique(array[last][array[last] > 0])
        if len(there) > 1:
            out[beyond] = 1
        else:
            assert last == edge or there[0] == end, f"the labels stop at {LEVELS[there[0] - 1]} inside the scan"
    image = sitk.GetImageFromArray(out)
    image.CopyInformation(labels)
    return image


def main() -> None:
    with urllib.request.urlopen(f"{API}getSeries?Collection=Spine-Mets-CT-SEG&format=json", timeout=600) as response:
        listing = json.load(response)
    patients = {}
    for item in listing:
        patients.setdefault(item["PatientID"], {})[item["Modality"]] = item["SeriesInstanceUID"]
    if sys.argv[1] == "--pool":
        for name in patients.keys() - BROKEN.keys():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    for name in sys.argv[3:] or info["cases"] + info["development"]:
        if name in BROKEN:
            raise SystemExit(f"{name}: left out, {BROKEN[name]}")
        if name not in patients:
            raise SystemExit(f"{name}: not a patient of the collection (--pool)")
        uids, folder = patients[name], out / name
        image = ct(series(raw, uids["CT"]), uids["CT"])
        vertebrae, overlap = labels(next(series(raw, uids["SEG"]).glob("*.dcm")), image, uids["CT"])
        outside = ignore(vertebrae)  # the checks first: a case that fails them leaves no folder
        folder.mkdir(parents=True, exist_ok=True)
        for picture, file in ((image, "ct.nii.gz"), (vertebrae, "labels.nii.gz"), (outside, "ignore.nii.gz")):
            sitk.WriteImage(picture, str(folder / file), True)
        held = [LEVELS[v - 1] for v in np.unique(sitk.GetArrayViewFromImage(vertebrae)) if v]
        print(name, image.GetSize(), image.GetSpacing(), held[0], "to", held[-1], len(held), "vertebrae,", overlap, "voxels claimed twice,",
              int(sitk.GetArrayViewFromImage(outside)[:, 0, 0].sum()), "slices ignored", flush=True)


if __name__ == "__main__":
    main()
