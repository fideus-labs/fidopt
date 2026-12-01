"""DICChallenge2D: one folder a speckle pattern, its reference image and one image of it moved by a displacement the
challenge imposed, from the 2D DIC Challenge 1.0 (public Google Drive folder 1tNUKPJ7UJOm23JhERtkrIy5gSBiwV3Dj, linked
from idics.org/challenge; each file read by its Drive id and checked against its MD5):

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

A case is a sample, named as the challenge names it (Sample14); the pool is the nine below. The zip of each case asked
for, and the challenge's MATLAB analysis (2.8 MB), are downloaded into RAW if missing. Uses numpy, scipy and
SimpleITK, and requests.

Nine of the challenge's samples, one a speckle pattern (patterns compared by the peak of their cross-correlation: 3 and
3b share one, 5, 9 and 11b another, every other pair stays under 0.25), each with the displacement its images were made
with, as the challenge documents it:

    Sample1, Sample2  TexGen, 0.05 px in x and y a step: image 20 is 1.0 px from image 00. TexGen counts y upwards,
                      so in image rows the step is -1.0 px (measured: x 0.999 and 1.006, y -0.997 and -1.004).
    Sample3, 4, 5     FFT shift, the amount in the file name: X1.00 Y1.00 against the reference.
    Sample6, Sample7  a 16-megapixel camera's image binned by 10 from offsets of whole pixels, 0.1 px a step:
                      Y10 X10 is 1.0 px from the reference.
    Sample14          FFT, a sine of rising frequency along x, 0.1 px amplitude, the challenge's analysed image
                      (L5, 5 counts of noise); u(x) from Sample14Commanded.mat of the challenge's MATLAB analysis.
    Sample15          TexGen, a vertical displacement v(y) with a strain concentration and a step, image K250 (the one
                      the challenge analysed); v(y) from Sample15Commanded.mat.

The commanded fields are Eulerian (at the pixels of the moved image); they are taken at the reference's positions as
the challenge's own code does (Sample14_Euler2Lagrangian.m, a cubic spline; Sample15_Euler2Lagrangian.m, pchip). Each
convention was checked on the images: the moved image sampled at x + d(x) matches the reference to its noise (Sample15:
residual 2.80 grey levels against 28.1 with no displacement and 31.1 with the sign reversed).

The reference is the fixed image and the moved image the moving one, each as delivered: 8-bit grey from its TIFF,
spacing 1 (the images have no pixel size; Sample1's TIFF header says 72 dpi). The points are a 16 x 16 grid of pixel
centres on the reference, the pixel nearest the centre of each of 16 equal strips along each side, and their images
p + d(p), kept inside the moving image; in pixels from 0 at the first pixel's centre, one file per image.
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import scipy.io
import SimpleITK as sitk
from scipy.interpolate import CubicSpline, PchipInterpolator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import download_file

DRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="
FILES = {  # name: (Drive id, md5)
    "Sample1.zip": ("1UUL4-mzJhp0Ffl1E0e6gcbXdGSP_VXUh", "d2a36627c63cce02077f381062ef006b"),
    "Sample2.zip": ("1Ri_VyujPXYgfNoiIBD13xfPrN09Eu0pz", "ec2474781e58b99163f2793b2cdd4e22"),
    "Sample3.zip": ("15KE1UcxWE7hs_SI-Bjwi0RbM6By6OkXf", "eb95b92045a8c2b83fe9121aaac672e1"),
    "Sample4.zip": ("1X3i6mjNqTPvtpdnoqLNsEbS5_u2K6d44", "3e0cf40674153df31e13ca1e2407e0a1"),
    "Sample5.zip": ("1scWn-WSm2RdVW1Y2wNsXOgeDhLLMs7ax", "88791fe87da40afb548182631f7bcb25"),
    "Sample6.zip": ("1dGME-Pu8hbzBJ5hpR8lowW2VElw3KHtt", "adebf4adb2516e8de27ea5e1d55ebc4a"),
    "Sample7.zip": ("1bLYMspa8_kVf-992TCYo7zVakCSp5G9h", "d1af23dc833fa576a74382b31742d834"),
    "Sample14.zip": ("13lG8piOhYXqMdvIFmmmRq9wzodoCAXhX", "f047d3394e2774b42039eac3fddefa04"),
    "Sample15.zip": ("1atXVEI7cx6MlwXexrZn7MohbY_RP0mHF", "2cc92e3692b668809266ef5fc3672d7a"),
    "2D-DIC-Challenge-Matlab-Analysis.zip": ("1347IO2DzmFnTaBhpN-z3-AL4WiQVc4ot", "0297fbd827d578839a5adec38a3b8c40"),
}
SHIFT = lambda dx, dy: (lambda x, y: (np.full_like(x, dx), np.full_like(y, dy)))
CASES = {  # case: (reference, moved image, displacement d(x, y) -> (dx, dy)), filled for 14 and 15 below
    "Sample1": ("trxy_s2_00.tif", "trxy_s2_20.tif", SHIFT(1.0, -1.0)),
    "Sample2": ("trs2_b8_00.tif", "trs2_b8_20.tif", SHIFT(1.0, -1.0)),
    "Sample3": ("Sample3 Reference.tif", "Sample3-010 X1.00 Y1.00 N2 C0 R0.tif", SHIFT(1.0, 1.0)),
    "Sample4": ("Sample 4 Reference.tif", "Sample4-010 X1.00 Y1.00 N8 C50 R0.tif", SHIFT(1.0, 1.0)),
    "Sample5": ("Sample5 Reference.tif", "Sample5-010 X1.00 Y1.00 N2 C200 R5.tif", SHIFT(1.0, 1.0)),
    "Sample6": ("Sample 6 Reference Image.tif", "Sample6-Pro Dot G0_Y10 X10.tif", SHIFT(1.0, 1.0)),
    "Sample7": ("Sample7-Reference Image.tif", "Sample7-LCG24-Y10 X10.tif", SHIFT(1.0, 1.0)),
    "Sample14": ("Sample14 Reference.tif", "Sample14 L5 Amp0.1.tif", None),
    "Sample15": ("Reference.tif", "P200_K250_N2.tif", None),
}
GRID = 16

if sys.argv[1] == "--pool":
    for case in CASES:
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
names = sys.argv[3:] or info["cases"] + info["development"]
zips = {name: zipfile.ZipFile(download_file(raw / name, DRIVE + drive, md5)) for name, (drive, md5) in FILES.items()
        if name.removesuffix(".zip") in names or name == "2D-DIC-Challenge-Matlab-Analysis.zip"}
analysis = zips["2D-DIC-Challenge-Matlab-Analysis.zip"]
xE, uE = scipy.io.loadmat(io.BytesIO(analysis.read("Sample14/Sample14Commanded.mat")))["Sample14Commanded"][:, :2].T
u = CubicSpline(xE - uE, uE)  # Sample14_Euler2Lagrangian.m: uL = spline(xE - uE, uE, x)
CASES["Sample14"] = CASES["Sample14"][:2] + (lambda x, y: (u(x), np.zeros_like(y)),)
yE, vE = scipy.io.loadmat(io.BytesIO(analysis.read("Sample15/Sample15Commanded.mat")))["Sample15Commanded"].T
v = PchipInterpolator(yE - vE, vE)  # Sample15_Euler2Lagrangian.m: vL = pchip(yE - vE, vE, y)
CASES["Sample15"] = CASES["Sample15"][:2] + (lambda x, y: (np.zeros_like(x), v(y)),)
for case in names:
    reference, moved, displacement = CASES[case]
    archive = zips[f"{case}.zip"]
    member = lambda name: next(n for n in archive.namelist() if n.split("/")[-1] == name)
    folder = out / case
    folder.mkdir(parents=True, exist_ok=True)
    images = []
    for side, name in (("fixed", reference), ("moving", moved)):
        tiff = folder / f"{side}.tif"
        tiff.write_bytes(archive.read(member(name)))
        image = sitk.ReadImage(str(tiff))
        tiff.unlink()
        image.SetSpacing((1.0, 1.0))
        sitk.WriteImage(image, str(folder / f"{side}.nii.gz"), True)
        images.append(image)
    (width, height), (wide, high) = images[0].GetSize(), images[1].GetSize()
    xs = np.round((np.arange(GRID) + 0.5) * width / GRID - 0.5).astype(int)
    ys = np.round((np.arange(GRID) + 0.5) * height / GRID - 0.5).astype(int)
    points = np.array([(x, y) for y in ys for x in xs], float)
    moved_points = points + np.stack(displacement(points[:, 0], points[:, 1]), 1)
    keep = ((moved_points >= 0) & (moved_points <= [wide - 1, high - 1])).all(1)
    np.savetxt(folder / "fixed_points.txt", points[keep], fmt="%.17g")
    np.savetxt(folder / "moving_points.txt", moved_points[keep], fmt="%.17g")
    print(case, keep.sum(), "points", flush=True)
