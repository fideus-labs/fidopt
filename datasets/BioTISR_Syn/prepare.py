"""BioTISR's 3D-SIM time-lapses (Zenodo records 13843673, 13932988 and 13843183): one folder a region of a live COS-7
cell, its wide-field volume taken at low excitation (the source) and the 3D-SIM reconstruction of the same volume (the
target), at the first of the ten time points.

    python prepare.py --survey                the shift between wide-field and SIM of every region (see below)
    python prepare.py --pool OUT              one empty folder an eligible region, for fidopt draw
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

A case is <structure>_<n>: actin_007 is BioTISR_Lifeact_3D/Cell_007 of BioTISR_F-actin_3D.zip, mt_ and mito_ the
same for BioTISR_MT_3D (BioTISR_Microtubules_3D.zip) and BioTISR_TOMM20_3D (BioTISR_Mitochondria_3D.zip). Only the
first time point of each member is read from the zip, by range requests (the members are stacks of 10 time points,
8 to 22 slices each, a time point after the other), and kept in RAW as an MRC file cut after that time point. Of a
region: RawSIMData_level_01.mrc, the wide-field volume at the lower of two excitation levels (512 x 512 pixels of
61.2 nm, uint16: the provider's average of the 15 raw SIM images of a slice), RawSIMData_level_02.mrc, the same at
the higher level, and SIM_gt.mrc, the 3D-SIM reconstruction of the higher level (1024 x 1024 pixels of 30.6 nm,
float32), all with slices 135 nm apart (the voxel sizes of the MRC headers). For each case:

- widefield.nii.gz: the level 1 volume on the SIM volume's grid, twice the pixels in the plane, by linear
  interpolation between its pixels; pixel k of the wide-field image lies on pixel 2k of the SIM image (the two
  headers' voxel sizes from one origin, and what the 2D sets of BioTISR show to 0.2 pixel). Camera counts as
  delivered, their offset of about 100 included.
- sim.nii.gz: the SIM volume divided by its largest value, as the provider's paper does before its PSNR and SSIM
  (negative values, which the reconstruction leaves, are kept).
- mask.nii.gz: the cell's labelled structures, the same outline on every slice: the SIM volume's brightest value
  along z, smoothed by a Gaussian of 0.3 µm, above Otsu's threshold, grown by 1 µm.

Eligible regions (ELIGIBLE): those whose SIM volume lies on its wide-field volume. On part of the regions the SIM
reconstruction is displaced by about 3.8 and 3.4 SIM pixels (0.11 µm) from the wide-field volumes it was made from;
the corpus does not register synthesis pairs, so they are not cases. --survey measures it on every region (the level
2 wide-field slice in the middle of the first time point against its SIM slice, both band-passed, the peak of their
cross-correlation); a region is eligible under one SIM pixel, and this script refuses a case that is not.
The voxel size is written in micrometres as if millimetres. Needs SimpleITK, numpy, scipy and requests.
"""
import io
import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

#: structure -> (Zenodo record, archive, folder in the archive, regions)
ARCHIVES = {"actin": (13843673, "BioTISR_F-actin_3D.zip", "BioTISR_Lifeact_3D", 50),
            "mt": (13932988, "BioTISR_Microtubules_3D.zip", "BioTISR_MT_3D", 53),
            "mito": (13843183, "BioTISR_Mitochondria_3D.zip", "BioTISR_TOMM20_3D", 60)}
TIMES = 10  # time points a member
#: structure -> the regions under one SIM pixel in the survey of 2026-10-13 (97 of 163; the 66 others read 3.3 to 4.4 and
#: 2.7 to 3.9 pixels along rows and columns)
ELIGIBLE = {"actin": [1, 2, 3, 4, 7, 12, 14, 15, 16, 20, 21, 22, 23, 26, 28, 30, 31, 37, 40, 42, 43, 44, 45, 46, 47, 49, 50],
            "mt": [4, 6, 7, 8, 9, 12, 15, 16, 17, 19, 20, 21, 24, 26, 29, 32, 34, 38, 39, 40, 42, 47, 48, 50, 52],
            "mito": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 32, 33,
                     36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 50, 51, 52, 53, 55, 56, 57, 58, 59, 60]}


def archive(structure: str) -> zipfile.ZipFile:
    record, name, _, _ = ARCHIVES[structure]
    return zipfile.ZipFile(io.BufferedReader(fetch.Remote(f"https://zenodo.org/api/records/{record}/files/{name}/content"), 1 << 22))


def volume(source, sections: int | None = None) -> tuple[np.ndarray, tuple]:
    """The first time point of an MRC stack read from ``source`` (or its first ``sections`` slices) as slices, rows,
    columns, and its voxel size along x, y, z: the header's cell size, which these files give a voxel (mx = 1)."""
    header = source.read(1024)
    nx, ny, nz, mode = struct.unpack("<4i", header[:16])
    kind = {2: "<f4", 6: "<u2"}[mode]
    count = sections or nz // TIMES
    assert nz % TIMES == 0 and struct.unpack("<3i", header[28:40]) == (1, 1, 1) and struct.unpack("<i", header[92:96]) == (0,)
    values = np.frombuffer(source.read(nx * ny * count * np.dtype(kind).itemsize), kind).reshape(count, ny, nx)
    return values, struct.unpack("<3f", header[40:52])


def member(raw: Path, case: str, name: str, archives: dict) -> tuple[np.ndarray, tuple]:
    """The first time point of a region's member, kept in ``raw`` as the member cut after it."""
    structure, number = case.split("_")
    path = raw / ARCHIVES[structure][2] / f"Cell_{number}" / name
    if not path.exists():
        if structure not in archives:
            archives[structure] = archive(structure)
        with archives[structure].open(f"{ARCHIVES[structure][2]}/Cell_{number}/{name}") as source:
            head = source.read(1024)
            nx, ny, nz, mode = struct.unpack("<4i", head[:16])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(head + source.read(nx * ny * (nz // TIMES) * {2: 4, 6: 2}[mode]))
    with open(path, "rb") as source:
        return volume(source)


def on_grid(values: np.ndarray, spacing: tuple, like: sitk.Image | None = None) -> sitk.Image:
    """The volume as an image with its voxel size, from the origin; with ``like``, resampled on that image's grid."""
    image = sitk.GetImageFromArray(values.astype(np.float32))
    image.SetSpacing([float(s) for s in spacing])
    if like is not None:
        image = sitk.Resample(image, like, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32, True)  # the edge by its nearest pixel
    return image


def shift(sim: np.ndarray, wide: np.ndarray) -> tuple[float, float, float]:
    """By how many pixels (rows, columns) the slice ``sim`` is displaced from ``wide``, both on one grid, and the
    correlation at that shift: the peak of the cross-correlation of the two, band-passed between Gaussians of 1.5 and
    6 pixels, refined by a parabola."""
    a, b = (ndimage.gaussian_filter(x, 1.5) - ndimage.gaussian_filter(x, 6) for x in (sim.astype(np.float32), wide.astype(np.float32)))
    correlation = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real)
    peak, found = np.unravel_index(correlation.argmax(), correlation.shape), []
    for axis in (0, 1):
        low, top, high = (correlation[tuple(p + d * (i == axis) for i, p in enumerate(peak))] for d in (-1, 0, 1))
        found.append(peak[axis] - correlation.shape[axis] // 2 + 0.5 * (low - high) / (low - 2 * top + high))
    return found[0], found[1], float(correlation.max() / np.sqrt((a * a).sum() * (b * b).sum()))


def survey_one(case: str) -> str:
    structure, number = case.split("_")
    folder, files = f"{ARCHIVES[structure][2]}/Cell_{number}", archive(structure)
    slices = (files.getinfo(f"{folder}/RawSIMData_level_02.mrc").file_size - 1024) // (512 * 512 * 2 * TIMES)
    with files.open(f"{folder}/RawSIMData_level_02.mrc") as source:
        wide, coarse = volume(source, slices // 2 + 1)
    with files.open(f"{folder}/SIM_gt.mrc") as source:
        sim, fine = volume(source, slices // 2 + 1)
    target = on_grid(sim[-1:], fine)
    dy, dx, r = shift(sim[-1], sitk.GetArrayFromImage(on_grid(wide[-1:], coarse, target))[0])
    return f"{case} {slices} slices, shift {dy:+.2f} {dx:+.2f} SIM pixels, correlation {r:.2f}"


def main() -> None:
    if sys.argv[1] == "--survey":
        from concurrent.futures import ThreadPoolExecutor
        cases = [f"{s}_{n:03d}" for s, (_, _, _, count) in ARCHIVES.items() for n in range(1, count + 1)]
        with ThreadPoolExecutor(6) as pool:
            for line in pool.map(survey_one, sys.argv[2:] or cases):
                print(line, flush=True)
        return
    if sys.argv[1] == "--pool":
        for structure, numbers in ELIGIBLE.items():
            for n in numbers:
                (Path(sys.argv[2]) / f"{structure}_{n:03d}").mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    archives = {}
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        (low, coarse), (high, _), (sim, fine) = (member(raw, case, name, archives) for name in
                                                 ("RawSIMData_level_01.mrc", "RawSIMData_level_02.mrc", "SIM_gt.mrc"))
        assert low.shape == high.shape and sim.shape == (low.shape[0], 2 * low.shape[1], 2 * low.shape[2]) and low.shape[0] >= 7, case
        assert np.allclose(coarse, (2 * fine[0], 2 * fine[1], fine[2]), rtol=1e-4) and np.isfinite(sim).all(), case
        target = on_grid(sim / sim.max(), fine)
        middle = low.shape[0] // 2
        dy, dx, _ = shift(sim[middle], sitk.GetArrayFromImage(on_grid(high[middle:middle + 1], coarse, on_grid(sim[middle:middle + 1], fine)))[0])
        assert np.hypot(dy, dx) < 1, f"{case}: the SIM volume is displaced by {dy:+.2f}, {dx:+.2f} pixels from its wide-field volume"
        source = on_grid(low, coarse, target)
        flat = sitk.GetImageFromArray(sitk.GetArrayFromImage(target).max(0))
        flat.SetSpacing(fine[:2])
        cell = sitk.BinaryDilate(sitk.OtsuThreshold(sitk.SmoothingRecursiveGaussian(flat, 0.3), 0, 1), [round(1 / fine[0])] * 2)
        mask = on_grid(np.broadcast_to(sitk.GetArrayFromImage(cell), sim.shape), fine)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for image, file in ((source, "widefield"), (target, "sim"), (sitk.Cast(mask, sitk.sitkUInt8), "mask")):
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        inside, values = sitk.GetArrayFromImage(mask) > 0, sitk.GetArrayFromImage(target)
        print(case, sim.shape, f"shift {dy:+.2f} {dx:+.2f}; largest SIM value {sim.max():.0f}, mask {inside.mean():.0%} of the field,",
              f"SIM there: median {np.median(values[inside]):.3f}, mean {values[inside].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
