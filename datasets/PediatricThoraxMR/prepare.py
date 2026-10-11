"""Pediatric thoracic dynamic MRI: one folder a child, from the dataset's archive dicom_dMRI.zip (Dryad,
doi:10.5061/dryad.vmcvdnczf; the same file, byte for byte, is Thorax_dMRI_DICOM.zip of the authors' page
http://www.mipg.upenn.edu/Vnews/mipg_data_share/Thorax_dMRI.html, which downloads without a browser).

    python prepare.py RAW OUT CASE...

RAW holds the archive unpacked (RAW/dicom_dMRI/VGC264/EE/...), CASE is a child as the archive names it (VGC264).
Needs pydicom and SimpleITK.

Each child has two volumes of one 4D image, end expiration (EE, the fixed image) and end inspiration (EI, the moving
image), and ten masks on each, every one a tar.gz of DICOM files, one a sagittal slice. The files hold the pixels,
the pixel spacing, the slice thickness and a slice location, nothing else: no position, no orientation. The slices are
stacked in the order of their location, 6 mm apart, and given the one orientation the anatomy shows: location grows
from the child's right to the left (the right lung and the liver come first), rows run from the head to the feet,
columns from the front to the back. The origin is at zero. The two phases share that grid. Voxels as stored.

The organ masks become one label map a phase: 1 left lung (LLg), 2 right lung (RLg), 3 liver (Lvr), 4 spleen (Spl),
5 left kidney (LKd), 6 right kidney (RKd); where two overlap (a few voxels at their borders), the later in that list
is kept. The hemi-diaphragms are thin sheets that overlap the lung bases and the liver dome, so they get a map of their
own: 1 left (LDphm), 2 right (RDphm); the diaphragm mask (Dphm) is their union and is left out. The skin outer
boundary (TA-Skn), the whole body, is a third map (1).
"""
import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

MAPS = {"labels": ["LLg", "RLg", "Lvr", "Spl", "LKd", "RKd"], "diaphragm": ["LDphm", "RDphm"], "body": ["TA-Skn"]}
DIRECTION = (0, 0, 1, 1, 0, 0, 0, -1, 0)  # columns -> posterior, rows -> inferior, slices -> left (LPS)


def volume(path: Path) -> tuple[np.ndarray, tuple]:
    with tarfile.open(path) as archive:
        slices = [pydicom.dcmread(io.BytesIO(archive.extractfile(m).read())) for m in archive.getmembers() if m.name.endswith(".dcm")]
    slices.sort(key=lambda s: float(s.SliceLocation))
    steps = np.diff([float(s.SliceLocation) for s in slices])
    assert np.allclose(steps, float(slices[0].SliceThickness)), f"{path.name}: slices not evenly spaced"
    return np.stack([s.pixel_array for s in slices]), (*map(float, slices[0].PixelSpacing[::-1]), float(slices[0].SliceThickness))


def write(array: np.ndarray, spacing: tuple, path: Path) -> None:
    image = sitk.GetImageFromArray(array)
    image.SetSpacing(spacing), image.SetDirection(DIRECTION)
    sitk.WriteImage(image, str(path), True)


raw, out, wanted = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]
for case in wanted:
    (out / case).mkdir(parents=True, exist_ok=True)
    for side, phase in (("fixed", "EE"), ("moving", "EI")):
        folder = raw / "dicom_dMRI" / case / phase
        image, spacing = volume(folder / f"{case}_{phase}_image" / f"{case}_{phase}_image.tar.gz")
        write(image, spacing, out / case / f"{side}_MR.nii.gz")
        mask = lambda name: volume(folder / f"{case}_{phase}_label" / f"{case}_{phase}_{name}_label.tar.gz")[0] > 0
        for map_name, names in MAPS.items():
            labels = np.zeros(image.shape, np.uint8)
            for value, name in enumerate(names, 1):
                labels[mask(name)] = value
            write(labels, spacing, out / case / f"{side}_{map_name}.nii.gz")
        shapes = sitk.LabelShapeStatisticsImageFilter()
        shapes.Execute(sitk.ReadImage(str(out / case / f"{side}_labels.nii.gz")))
        left, right, liver = (np.array(shapes.GetCentroid(k)) for k in (1, 2, 3))
        assert right[0] < left[0] and liver[0] < left[0] and liver[2] < right[2], f"{case} {phase}: not the anatomy's orientation"
    print(case, flush=True)
