"""Thyroid lobes in 3D ultrasound: one folder a volume, from OpenCAS's one archive of the thyroid dataset (thyroid.zip,
432,315,445 bytes, Last-Modified 2017-02-08, no account): both lobes of eight healthy volunteers, each with its ground truth.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the archive's 16 volumes, D01 to D16, listed from its members. thyroid.zip is read at its URL
(https://archive.iar.kit.edu/opencas/data/thyroid.zip), only the members asked for (HTTP range requests, about 27 MB a
case); nothing is written to RAW. The archive carries no version: its central directory, every member's name and
CRC-32, read on 2026-10-21, is pinned by its SHA-256 (DIRECTORY), and zipfile checks each member read against its CRC-32.

A case is a volume, named by its file (data/D<nn>.dcm): an Enhanced US Volume written by MeVisLab, compounded from a
tracked sweep with a GE Logiq E9. Each file holds two volumes on one grid, its frames indexed (time position, slice):
time position 1 is the B-mode volume, 378 to 567 slices of about 250 x 350 pixels, isotropic (0.163 to 0.238 mm);
time position 2 is another map on the same grid (anti-correlated with the image, a fifth of it at 255), on which the
ground truth marks nothing: it is left out. The two lobes of a volunteer share a PatientID and a study: D01 and D02,
D03 and D04, and so on to D15 and D16.

image.nii.gz is the B-mode volume, 8 bits, its slices in order, its spacing PixelSpacing and SpacingBetweenSlices, its
origin 0 and its axes the array's, as the file's own geometry (position 0, orientation identity) gives. labels.nii.gz
is groundtruth/D<nn>.dcm's first volume on the same grid, 1 the lobe, thyroid_gland. Nothing is resampled. Needs pydicom, SimpleITK and
numpy and requests.
"""
import hashlib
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

HERE = Path(__file__).parent
URL = "https://archive.iar.kit.edu/opencas/data/thyroid.zip"
DIRECTORY = "a9c47ebe0538d8078ab1f9552d0e9de0f62346da4c8dd12593c39bde879649f7"


def index(ds) -> tuple[list[int], list[int]]:
    """The slice numbers of the first volume (time position 1) and its frames, in slice order."""
    frames = [(int(g.FrameContentSequence[0].DimensionIndexValues[1]), i) for i, g in enumerate(ds.PerFrameFunctionalGroupsSequence)
              if int(g.FrameContentSequence[0].DimensionIndexValues[0]) == 1]
    return [k for k, _ in sorted(frames)], [i for _, i in sorted(frames)]


def first_volume(ds, step: float) -> np.ndarray:
    slices, frames = index(ds)
    assert slices == list(range(1, len(slices) + 1)) and 2 * len(slices) == int(ds.NumberOfFrames), "not two whole volumes"
    for k, i in zip(slices, frames):  # each slice where its number puts it
        z = ds.PerFrameFunctionalGroupsSequence[i].PlanePositionVolumeSequence[0].ImagePositionVolume[2]
        assert abs(float(z) - (k - 1) * step) < 1e-3, "a slice out of place"
    return ds.pixel_array[frames]


def main() -> None:
    z = open_zip(URL)
    if hashlib.sha256(json.dumps(sorted((i.filename, i.CRC) for i in z.infolist())).encode()).hexdigest() != DIRECTORY:
        raise SystemExit(f"{URL}: not the archive pinned here")
    if sys.argv[1] == "--pool":
        for name in z.namelist():
            if match := re.fullmatch(r"data/(D\d+)\.dcm", name):
                (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
        return
    out = Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        volume, truth = (pydicom.dcmread(io.BytesIO(z.read(f"{part}/{case}.dcm"))) for part in ("data", "groundtruth"))
        assert volume.PatientID == truth.PatientID and volume.PixelSpacing == truth.PixelSpacing, f"{case}: not one grid"
        row, column = map(float, volume.PixelSpacing)
        step = float(volume.SpacingBetweenSlices)
        voxels, lobe = first_volume(volume, step), first_volume(truth, step)
        assert voxels.dtype == np.uint8 and lobe.shape == voxels.shape, f"{case}: not one grid"
        assert set(np.unique(lobe)) == {0, 1}, f"{case}: the ground truth is not one label"
        assert not np.delete(truth.pixel_array, index(truth)[1], 0).any(), f"{case}: truth on the second volume"
        image = sitk.GetImageFromArray(voxels)
        image.SetSpacing((column, row, step))
        labels = sitk.GetImageFromArray(lobe.astype(np.uint8))
        labels.CopyInformation(image)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, f"volunteer {volume.PatientID}, lobe {lobe.sum() * np.prod(image.GetSpacing()) / 1000:.1f} ml", flush=True)


if __name__ == "__main__":
    main()
