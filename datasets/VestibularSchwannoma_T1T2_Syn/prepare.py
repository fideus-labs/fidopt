"""Vestibular-Schwannoma-SEG, contrast-enhanced T1 to T2: one folder a patient, from TCIA (doi.org/10.7937/TCIA.9YTJ-5Q73).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Each patient had a contrast-enhanced T1 (ceT1) and a high-resolution T2 (hrT2) in one Gamma Knife session, the head
fixed in a Leksell frame. The collection gives, for each patient, the transform between the two images that the
planning software (Leksell GammaPlan) computed from the frame's fiducials (registration_matrices/vs_gk_<n>_t1/
inv_T1_LPS_to_T2_LPS.tfm: an ITK affine transform that sends a point of the T2, in mm, LPS, to its point in the T1).

A case is a patient, VS-SEG-<nnn>. The collection's archives of contours (16 MB, read only for the UIDs of each
patient's two series) and of transforms (0.3 MB) are read from RAW when they are there, otherwise from TCIA's site by
HTTP ranges, each member checked against its CRC-32; RAW receives the series from the NBIA API, which needs no account
(CC BY 4.0), one folder a series. The pool is the 234 patients whose two series are on NBIA (the contours, read whole
for it, give the UIDs); the descriptor's draw holds out the 23 the corpus's VestibularSchwannoma holds. In each patient
folder of OUT:

- T2.nii.gz: the hrT2 as read by SimpleITK (GDCM), its values and its grid unchanged: the target.
- T1.nii.gz: the ceT1 read the same way and brought onto the T2's grid through the provider's transform, by linear
  interpolation, 0 where the T1 has no data: the source.
- mask.nii.gz: the head inside both fields. The T1 on the T2's grid above a twentieth of its 99th percentile, opened
  by three voxels in the slice, its largest connected part, the holes of each axial slice filled, kept where the T1
  has data.

Slices of two orientations or unevenly spaced stop the script. Needs pydicom, SimpleITK, numpy and requests.
"""
import io
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip, tcia_series

SITE = "https://www.cancerimagingarchive.net/wp-content/uploads/"
CONTOURS, MATRICES = "Vestibular-Schwannoma-SEG-contours-Mar-2021.zip", "Vestibular-Schwannoma-SEG_matrices-Mar-2021.zip"


def series(folder: Path, uid: str) -> sitk.Image:
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    axes = {tuple(np.round(np.array(h.ImageOrientationPatient, float), 4)) for h in headers}
    assert len(axes) == 1, f"{uid}: slices of {len(axes)} orientations"
    row, column = np.array(next(iter(axes))).reshape(2, 3)
    normal = np.cross(row, column)
    places = [np.dot(np.array(h.ImagePositionPatient, float), normal) for h in headers]  # in the order ITK stacks them
    steps = np.diff(places)
    assert (steps > 0).all() and np.ptp(steps) < 1e-2, f"{uid}: slices unevenly spaced or reversed, {steps}"
    image = sitk.ReadImage(files)
    assert abs(image.GetSpacing()[2] - steps.mean()) < 1e-3 and np.allclose(np.array(image.GetDirection()).reshape(3, 3)[:, 2], normal, atol=1e-3), \
        f"{uid}: the image's slice axis is not the slices' own"
    return image


def head(source: sitk.Image, field: sitk.Image) -> sitk.Image:
    """The head inside the source's field (see the docstring)."""
    values = sitk.GetArrayViewFromImage(source)
    body = sitk.BinaryThreshold(source, float(np.percentile(values, 99)) / 20, float(values.max()) + 1)
    body = sitk.BinaryMorphologicalOpening(body, [3, 3, 0])  # noise at the head's edge, threads to the frame's fiducials
    parts = sitk.RelabelComponent(sitk.ConnectedComponent(body), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(parts[:, :, k]) for k in range(parts.GetDepth())])
    filled.CopyInformation(source)
    return sitk.Cast(filled & field, sitk.sitkUInt8)


def series_uids(contours, names: list[str] | None = None) -> dict[str, dict[str, str]]:
    """patient -> {"t1": uid, "t2": uid}, of the patients named or of every one."""
    uids = {}
    for item in contours.namelist():
        match = re.fullmatch(r"contours/vs_gk_(\d+)_(t[12])/contours.json", item)
        if match and (not names or f"VS-SEG-{int(match[1]):03d}" in names):
            uids.setdefault(f"VS-SEG-{int(match[1]):03d}", {})[match[2]] = json.loads(contours.read(item))[0]["MR_SeriesInstanceUID"]
    return uids


def pool() -> list[str]:
    """The patients whose two series are on NBIA. Every member of the contours is read: the archive comes whole."""
    import requests
    on_nbia = {s["SeriesInstanceUID"] for s in requests.get("https://services.cancerimagingarchive.net/nbia-api/services/v1/"
                                                         "getSeries?Collection=Vestibular-Schwannoma-SEG&format=json", timeout=600).json()}
    reply = requests.get(SITE + CONTOURS, timeout=600)
    reply.raise_for_status()
    return sorted(p for p, s in series_uids(zipfile.ZipFile(io.BytesIO(reply.content))).items() if set(s.values()) <= on_nbia)


def main(raw: Path, out: Path, names: list[str]) -> None:
    contours, matrices = (open_zip(raw / name if (raw / name).exists() else SITE + name) for name in (CONTOURS, MATRICES))
    uids = series_uids(contours, names)
    with tempfile.TemporaryDirectory() as work:
        for name in names:
            t1, t2 = (series(tcia_series(raw, uids[name][side]), uids[name][side]) for side in ("t1", "t2"))
            text = matrices.read(f"registration_matrices/vs_gk_{int(name[-3:])}_t1/inv_T1_LPS_to_T2_LPS.tfm").decode()
            assert f"#MR_SeriesInstanceUID: {uids[name]['t1']}" in text, f"{name}: the transform names another T1"
            (Path(work) / "frame.tfm").write_text(text)
            frame = sitk.ReadTransform(str(Path(work) / "frame.tfm"))  # a point of the T2 -> its point in the T1
            source = sitk.Resample(t1, t2, frame, sitk.sitkLinear, 0, t1.GetPixelID())
            field = sitk.Resample(sitk.Cast(t1 * 0 + 1, sitk.sitkUInt8), t2, frame, sitk.sitkNearestNeighbor, 0)  # where the T1 has data
            mask = head(source, field)
            folder = out / name
            folder.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(t2, str(folder / "T2.nii.gz"), True)
            sitk.WriteImage(source, str(folder / "T1.nii.gz"), True)
            sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
            inside = sitk.GetArrayViewFromImage(mask) > 0
            print(name, t1.GetSize(), np.round(t1.GetSpacing(), 3).tolist(), "->", t2.GetSize(), np.round(t2.GetSpacing(), 3).tolist(),
                  f"mask {inside.mean():.2f} of the grid, T1 field {sitk.GetArrayViewFromImage(field).mean():.3f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for name in pool():
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
