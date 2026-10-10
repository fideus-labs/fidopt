"""Prostate-MRI-US-Biopsy: one folder a patient, from TCIA (doi.org/10.7937/TCIA.2020.A61IOC1A).

    python prepare.py STLs.zip TCIA-Biopsy-Data_2020-07-14.xlsx RAW OUT [Prostate-MRI-US-Biopsy-<nnnn> ...]

A patient's pair is its first biopsy: its first ultrasound in the biopsy spreadsheet (the earliest one), and the T2 MR
the Artemis system fused with it (the spreadsheet's MRI series of that ultrasound). Both images have a prostate surface
in TCIA's STL package (STLs.zip, "STL Files" on the collection page: an IBM Aspera public link, no account, which
Aspera Connect or IBM's free ascp fetches). Each surface becomes a label map on its own image's grid, 1 inside. The
lesion surfaces and the biopsy coordinates are left out: on the ultrasound they come from the vendor's MR-to-US fusion.

The series come from the NBIA API, which needs no account, one folder a series in RAW; all 842 patients that have a
pair, or the ones named. The MR is written as it is read. The ultrasound's DICOM (Ultrasound Multi-frame) holds no
geometry: it is given Eigen's convention as SlicerHeart reads it (isotropic voxels of PixelAspectRatio / 1000 mm, the
volume centred on 0) turned by the axis permutation TCIA applied to the ultrasound surfaces, so that the surface lies
on the gland. Nothing else is changed. Needs pydicom, SimpleITK, numpy, openpyxl and vtk (to fill the surfaces).
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
import pydicom
import SimpleITK as sitk
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
surfaces, sheet, raw, out = zipfile.ZipFile(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])


def series(uid: str) -> Path:
    folder = raw / uid
    if not folder.exists():
        with urllib.request.urlopen(f"{API}getImage?SeriesInstanceUID={uid}", timeout=600) as response:
            archive = zipfile.ZipFile(io.BytesIO(response.read()))
        archive.extractall((raw / f"{uid}.part"))
        (raw / f"{uid}.part").rename(folder)
    return folder


def ultrasound(uid: str) -> sitk.Image:
    path = str(next(series(uid).glob("*.dcm")))
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    assert (ds.Manufacturer, ds.ManufacturerModelName, ds.NumberOfFrames) == ("Eigen", "Artemis", ds.NumberOfSlices), uid
    s = float(ds.PixelAspectRatio[0]) / 1000 if "PixelAspectRatio" in ds else float(ds.get_private_item(0x1129, 0x16, "Eigen, Inc").value)
    image = sitk.ReadImage(path)
    image.SetSpacing((s, s, s))
    image.SetDirection((0, 1, 0, 0, 0, -1, -1, 0, 0))  # x along the rows, y against the frames, z against the columns
    image.SetOrigin((-0.5 * ds.Columns * s, 0.5 * ds.NumberOfSlices * s, 0.5 * ds.Rows * s))
    return image


def label(patient: str, uid: str, image: sitk.Image) -> sitk.Image:
    """The closed surface of the series, 1 inside, on its image's grid."""
    data = surfaces.read(f"STLs/{patient}-ProstateSurface-seriesUID-{uid}.STL")
    count = int(np.frombuffer(data, "<u4", 1, 80)[0])
    corners = np.frombuffer(data, np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count, 84)["v"]
    local = (corners.reshape(-1, 3).astype(float) - image.GetOrigin()) @ np.array(image.GetDirection()).reshape(3, 3)
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(local, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, len(local) + 1, 3, dtype=np.int64), deep=True),
                  numpy_to_vtkIdTypeArray(np.arange(len(local), dtype=np.int64), deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points), mesh.SetPolys(cells)
    clean = vtk.vtkCleanPolyData()  # the STL repeats each corner once a triangle
    clean.SetInputData(mesh)
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputConnection(clean.GetOutputPort())
    stencil.SetOutputSpacing(image.GetSpacing()), stencil.SetOutputOrigin(0, 0, 0)
    stencil.SetOutputWholeExtent(0, image.GetSize()[0] - 1, 0, image.GetSize()[1] - 1, 0, image.GetSize()[2] - 1)
    stencil.Update()
    filled = vtk.vtkImageStencilToImage()
    filled.SetInputConnection(stencil.GetOutputPort()), filled.SetInsideValue(1), filled.SetOutsideValue(0)
    filled.SetOutputScalarTypeToUnsignedChar()
    filled.Update()
    mask = sitk.GetImageFromArray(vtk_to_numpy(filled.GetOutput().GetPointData().GetScalars()).reshape(image.GetSize()[::-1]))
    mask.CopyInformation(image)
    return mask


pairs = {}  # patient -> (ultrasound, MR) of its first row with both
rows = openpyxl.load_workbook(sheet, read_only=True).active.iter_rows(values_only=True)
header = next(rows)
column = {name: header.index(name) for name in ("Patient Number", "Series Instance UID (US)", "Series Instance UID (MRI)")}
for row in rows:
    patient, us, mr = (row[column[name]] for name in column)
    if us and mr:
        pairs.setdefault(patient, (us, mr))

for patient in sys.argv[5:] or sorted(pairs):
    us_uid, mr_uid = pairs[patient]
    folder = out / patient
    folder.mkdir(parents=True, exist_ok=True)
    mr = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(series(mr_uid)), mr_uid))
    us = ultrasound(us_uid)
    volumes = []
    for side, image, uid, name in (("fixed", mr, mr_uid, "MR"), ("moving", us, us_uid, "US")):
        sitk.WriteImage(image, str(folder / f"{side}_{name}.nii.gz"), True)
        mask = label(patient, uid, image)
        sitk.WriteImage(mask, str(folder / f"{side}_labels.nii.gz"), True)
        volumes.append(sitk.GetArrayViewFromImage(mask).sum() * np.prod(image.GetSpacing()) / 1000)
    print(patient, "gland %.1f cc on the MR, %.1f cc on the ultrasound" % tuple(volumes), flush=True)
