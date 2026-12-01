"""BioSR (figshare 13264793, version 9): one folder a cell, its wide-field image at the lowest signal level (the source)
and the linear SIM image of the same field (the target), 2D, from the TIRF or grazing-incidence SIM microscope of the
DFCAN paper (Qiao et al., Nature Methods 2021). One script for the four datasets, one a structure: BioSR_CCP_Syn,
BioSR_ER_Syn, BioSR_MT_Syn and BioSR_Actin_Syn.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

standard(dataset) runs it on one of the four, as BioSR_CCP_Syn/prepare.py, BioSR_ER_Syn/prepare.py and
BioSR_MT_Syn/prepare.py do: the pool is the cells 1 to 50 of the dataset's structure (actin_001 to actin_050 here;
the zips hold a few cells past Cell_050, which it leaves out), and the cases by default are the dataset's descriptor's.

A case is <structure>_<n>: ccp_036 is Cell_036 of CCPs.zip, er_, mt_ and actin_ the same for ER.zip,
Microtubules.zip and F-actin.zip (linear SIM; F-actin_Nonlinear.zip is not used). Two members of a cell are read from
the zip by range requests (figshare's signed links last 10 seconds, asked again every 5), kept in RAW under their path in
the zip and read from there next time, checked by the zip's CRC-32 as they are read from it and against the SHA-256
pinned in source.json for the cells the four descriptors name: RawSIMData_level_01.mrc, the nine raw SIM images
(3 angles x 3 phases, 502 x 502 pixels of 62.6 nm, uint16 camera counts) at the lowest of the signal levels, and
SIM_gt.mrc, the SIM image reconstructed from the cell's high-signal raw images (RawSIMData_gt.mrc, not read), 1004 x 1004
pixels of 31.3 nm, uint16 (the voxel sizes of the MRC headers). ER's cells are time series with a SIM image a level:
RawSIMData/RawSIMData_level_01.mrc and GTSIM/GTSIM_level_01.mrc. For each case:

- widefield.nii.gz: the mean of the nine raw images, as the provider makes its wide-field images (DL-SR,
  DataAugumentation_ForTest.m), in camera counts, offset included, linearly interpolated onto the SIM image's grid:
  wide-field pixel k lies on SIM pixel 2k (both from one origin, as for BioTISR_Syn; measured below, a wide-field
  image centred on SIM pixels 2k and 2k + 1 instead reads half a SIM pixel off along both axes on every case), the edge
  taken by its nearest pixel.
- sim.nii.gz: the SIM image divided by its largest value.
- mask.nii.gz: the cell's labelled structure: the SIM image smoothed by a Gaussian of 0.3 µm, above Otsu's threshold,
  grown by 1 µm.

The script measures the shift between the SIM image and the wide-field image on every case (both band-passed between
Gaussians of 1.5 and 6 SIM pixels, the peak of their cross-correlation refined by a parabola) and refuses a case over
one SIM pixel. Test cells are the provider's test cells, 36 to 50 (DataAugumentation_ForTest.m, test_cell_list), and
development cells come from its training and validation cells, 1 to 35. The pixel size is written in micrometres as if
millimetres. Needs SimpleITK, numpy, scipy and requests.
"""
import hashlib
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

#: structure -> (figshare file of version 9, folder in the zip)
ARCHIVES = {"ccp": (25714583, "CCPs"), "er": (25714658, "ER"), "mt": (25714514, "Microtubules"), "actin": (25944599, "F-actin")}
CELLS = range(1, 51)  # the provider's training and validation cells, 1 to 35, and its test cells, 36 to 50
#: case -> SHA-256 of its two members (raw images, SIM image), read on 2026-10-14; another cell has its CRC-32 only
SHA256 = json.loads((Path(__file__).parent / "source.json").read_text())


def members(case: str) -> tuple[str, str]:
    structure, number = case.split("_")
    folder = f"{ARCHIVES[structure][1]}/Cell_{number}"
    if structure == "er":
        return f"{folder}/RawSIMData/RawSIMData_level_01.mrc", f"{folder}/GTSIM/GTSIM_level_01.mrc"
    return f"{folder}/RawSIMData_level_01.mrc", f"{folder}/SIM_gt.mrc"


def mrc(data: bytes) -> tuple[np.ndarray, tuple]:
    """An MRC file's images as sections, rows, columns, and its pixel size along x, y: the header's cell size, which
    these files give a pixel (mx = 1)."""
    nx, ny, nz, mode = struct.unpack("<4i", data[:16])
    assert mode == 6 and struct.unpack("<3i", data[28:40]) == (1, 1, 1) and struct.unpack("<i", data[92:96]) == (0,)
    return np.frombuffer(data[1024:], "<u2").reshape(nz, ny, nx), struct.unpack("<2f", data[40:48])


def shift(sim: np.ndarray, wide: np.ndarray) -> tuple[float, float, float]:
    """By how many pixels (rows, columns) ``sim`` is displaced from ``wide``, both on one grid, and their correlation
    there (the same estimate as BioTISR_Syn's prepare.py)."""
    a, b = (ndimage.gaussian_filter(x, 1.5) - ndimage.gaussian_filter(x, 6) for x in (sim.astype(np.float32), wide.astype(np.float32)))
    correlation = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real)
    peak, found = np.unravel_index(correlation.argmax(), correlation.shape), []
    for axis in (0, 1):
        low, top, high = (correlation[tuple(p + d * (i == axis) for i, p in enumerate(peak))] for d in (-1, 0, 1))
        found.append(peak[axis] - correlation.shape[axis] // 2 + 0.5 * (low - high) / (low - 2 * top + high))
    return found[0], found[1], float(correlation.max() / np.sqrt((a * a).sum() * (b * b).sum()))


def standard(dataset: str) -> None:
    """The docstring's two lines on one of the four datasets, sys.argv after the script."""
    structure = dataset.split("_")[1].lower()  # BioSR_CCP_Syn: ccp
    assert structure in ARCHIVES, dataset
    if sys.argv[1] == "--pool":
        for n in CELLS:
            (Path(sys.argv[2]) / f"{structure}_{n:03d}").mkdir(parents=True, exist_ok=True)
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads((Path(__file__).resolve().parents[1] / dataset / "dataset.json").read_text())
    archives = {}

    def read(structure: str, name: str) -> bytes:
        path = raw / name
        if not path.exists():
            if structure not in archives:
                archives[structure] = zipfile.ZipFile(io.BufferedReader(fetch.Remote(f"https://ndownloader.figshare.com/files/{ARCHIVES[structure][0]}", 5), 1 << 22))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archives[structure].read(name))
        return path.read_bytes()

    for case in sys.argv[3:] or info["cases"] + info["development"]:
        files = [read(case.split("_")[0], name) for name in members(case)]
        if case in SHA256 and [hashlib.sha256(f).hexdigest() for f in files] != SHA256[case]:
            raise SystemExit(f"{case}: not the files pinned in source.json")
        (frames, coarse), (sim, fine) = (mrc(f) for f in files)
        assert frames.shape == (9, 502, 502) and sim.shape == (1, 1004, 1004) and np.allclose(coarse, 2 * np.array(fine), rtol=1e-4), case
        target = sitk.GetImageFromArray((sim[0] / sim.max()).astype(np.float32))
        target.SetSpacing([float(s) for s in fine])
        wide = sitk.GetImageFromArray(frames.astype(np.float32).mean(0))
        wide.SetSpacing([float(s) for s in coarse])
        source = sitk.Resample(wide, target, sitk.Transform(), sitk.sitkLinear, 0.0, sitk.sitkFloat32, True)
        dy, dx, r = shift(sitk.GetArrayFromImage(target), sitk.GetArrayFromImage(source))
        assert np.hypot(dy, dx) < 1, f"{case}: the SIM image is displaced by {dy:+.2f}, {dx:+.2f} pixels from its wide-field image"
        cell = sitk.BinaryDilate(sitk.OtsuThreshold(sitk.SmoothingRecursiveGaussian(target, 0.3), 0, 1), [round(1 / fine[0])] * 2)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for image, name in ((source, "widefield"), (target, "sim"), (sitk.Cast(cell, sitk.sitkUInt8), "mask")):
            sitk.WriteImage(image, str(folder / f"{name}.nii.gz"), True)
        inside, values = sitk.GetArrayFromImage(cell) > 0, sitk.GetArrayFromImage(target)
        print(case, f"shift {dy:+.2f} {dx:+.2f} (correlation {r:.2f}); wide-field mean {frames.mean():.1f} counts; largest SIM value {sim.max()};",
              f"mask {inside.mean():.0%} of the field, SIM there: median {np.median(values[inside]):.3f}", flush=True)


if __name__ == "__main__":
    standard("BioSR_Actin_Syn")
