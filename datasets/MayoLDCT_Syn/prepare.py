"""LDCT-and-Projection-data (TCIA collection, doi.org/10.7937/9npb-2637, version 7): one folder a patient, one chest or
abdomen CT reconstructed from its projections at the routine dose (the full dose, the target) and from the same
projections with noise inserted by Mayo Clinic to simulate a lower dose (the source: 10% of the dose for a chest, 25%
for an abdomen), on one grid.

    python prepare.py --pool OUT              one empty folder a case, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named (TCIA patient IDs: C for a chest, L for an abdomen), by
                                              default the descriptor's test and development cases

The series come from TCIA's NBIA API, without an account: its listing of the collection's series (getSeries) and each
image series as a zip (fetch.tcia_series, 48 to 209 MB a series), one folder a series in RAW; the projection series
(about 1 GB each) are never downloaded. The API lists the chest and abdomen patients and the phantom, public under
CC BY 4.0 since version 7; the head patients, under NIH controlled access, are not listed and not used. Only the
patients scanned on Siemens scanners have their low dose reconstructed (the collection page): their 50 chest and 50
abdomen patients, each with a series "Full Dose Images" and a series "Low Dose Images" in one study, are the pool.
For each case:

- low.nii.gz, the source, and full.nii.gz, the target: the two series as read, in Hounsfield units, 16 bits (rescale
  slope 1). Before anything is written they are checked to be one grid: the same number of slices at the same
  positions (within 0.01 mm), axial, evenly spaced within 2% of their spacing, the same pixel size and matrix, and in
  every header the same kernel, slice thickness, field of view and tube potential. The two frames of reference carry
  different UIDs (the low dose was reconstructed later, off line): the positions are what is checked. Nothing is
  resampled; the low dose is written with the full dose's header digits. (L178 places six of its 202 slices 0.05 mm
  off its 3 mm grid, in both series alike: the grid, spaced from the first slice to the last, holds every slice within
  0.05 mm of its header's position.)
- mask.nii.gz: the body, from the full-dose image: above -500 HU, opened by one voxel in the slice so that the table
  comes apart, its largest connected part, the holes of each axial slice filled (the lungs, the gas of the bowel).

No patient of the pool is left out. Needs pydicom, SimpleITK, numpy and requests.
"""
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

COLLECTION = "LDCT-and-Projection-data"
SAME = ("ConvolutionKernel", "SliceThickness", "ReconstructionDiameter", "KVP", "PixelSpacing", "Rows", "Columns")


def pairs() -> dict:
    """{patient: (low-dose series, full-dose series)}: the two image series of each Siemens patient, in one study."""
    with urllib.request.urlopen(f"{fetch.TCIA}getSeries?Collection={COLLECTION}", timeout=600) as reply:
        listing = json.load(reply)
    found = defaultdict(dict)
    for item in listing:
        description = (item.get("SeriesDescription") or "").lower()
        if item.get("Manufacturer", "").lower().startswith("siemens") and description in ("low dose images", "full dose images"):
            found[item["PatientID"]][description.split()[0]] = item
    return {pid: (s["low"], s["full"]) for pid, s in sorted(found.items())
            if len(s) == 2 and s["low"]["StudyInstanceUID"] == s["full"]["StudyInstanceUID"]}


def read(folder: Path, item: dict) -> tuple[sitk.Image, list]:
    """The series as one volume of 16-bit Hounsfield units, after the checks its own headers allow, and its headers."""
    uid = item["SeriesInstanceUID"]
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    assert len(files) == item["ImageCount"], (uid, len(files))
    image = sitk.ReadImage(files)
    assert np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-4), (uid, image.GetDirection())
    z = np.array([image.TransformPhysicalPointToContinuousIndex([float(v) for v in h.ImagePositionPatient])[2] for h in headers])
    assert np.allclose(z, np.arange(len(files)), atol=0.02), f"{uid}: slices unevenly spaced"
    values = sitk.GetArrayFromImage(image)
    assert values.min() >= -32768 and values.max() <= 32767 and (values == np.round(values)).all(), uid
    out = sitk.GetImageFromArray(values.astype(np.int16))
    out.CopyInformation(image)
    return out, headers


def body(ct: sitk.Image) -> sitk.Image:
    mask = sitk.BinaryMorphologicalOpening(ct > -500, [1, 1, 0])
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(mask), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return sitk.Cast(filled, sitk.sitkUInt8)


def main() -> None:
    found = pairs()
    if sys.argv[1] == "--pool":
        for pid in found:
            (Path(sys.argv[2]) / pid).mkdir(parents=True, exist_ok=True)
        print(len(found), "patients:", sum(p[0] == "C" for p in found), "chest,", sum(p[0] == "L" for p in found), "abdomen")
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    assert set(names) <= set(found), sorted(set(names) - set(found))
    for pid in names:
        (low, lh), (full, fh) = (read(fetch.tcia_series(raw, item["SeriesInstanceUID"]), item) for item in found[pid])
        for key in SAME:
            assert len({str(h.get(key)) for h in lh + fh}) == 1, (pid, key)
        assert np.allclose([[float(v) for v in h.ImagePositionPatient] for h in lh],
                           [[float(v) for v in h.ImagePositionPatient] for h in fh], atol=0.01), f"{pid}: slices elsewhere"
        assert low.GetSize() == full.GetSize() and np.allclose(low.GetSpacing(), full.GetSpacing(), atol=1e-6) \
            and np.allclose(low.GetOrigin(), full.GetOrigin(), atol=0.01), pid
        low.CopyInformation(full)  # one grid (checked), written with the full dose's digits
        mask = body(full)
        folder = out / pid
        folder.mkdir(parents=True, exist_ok=True)
        for image, file in ((low, "low"), (full, "full"), (mask, "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(mask) > 0
        a, b = (sitk.GetArrayViewFromImage(i)[inside].astype(np.float32) for i in (low, full))
        print(pid, fh[0].ManufacturerModelName, fh[0].ConvolutionKernel, f"{fh[0].KVP} kV", full.GetSize(),
              np.round(full.GetSpacing(), 3).tolist(), f"body {inside.sum() * np.prod(full.GetSpacing()) / 1e6:.1f} L,",
              f"|low - full| {np.abs(a - b).mean():.1f} HU, low - full {(a - b).mean():+.2f} HU, full median {np.median(b):.0f}", flush=True)


if __name__ == "__main__":
    main()
