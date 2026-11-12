"""PleThora CT: one folder a patient, the CT of TCIA's NSCLC-Radiomics with PleThora's masks of the two thoracic
cavities and of the pleural effusion (doi.org/10.7937/tcia.2020.6c7y-gq39, version 3).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The masks are read in place from the two archives on PleThora's TCIA page, PleThora-Thoracic_Cavities-June-2020.zip and
PleThora-Effusions-June-2020.zip, by HTTP range requests: only the patients asked for are downloaded. The CT series come
from TCIA's NBIA API, which needs no account, one folder a series in RAW.

The pool, out of which the descriptor's cases are drawn, is the 78 patients whose pleural effusion PleThora segmented
(Effusions/<id>/<id>_effusion_first_reviewer, listed from the archive's members), on whom every structure of the map is
drawn and checked by physicians. On the 324 others the provider's table records no effusion, as the medical student
judged, which no physician is said to have checked: they are not used. LUNG1-108 (both thoracic cavities under one
label) and LUNG1-246 (TCIA added a slice to its CT after the masks were drawn: 116 slices for their 115) have no
effusion map either.

For each patient (LUNG1-<id>, one CT a patient):

- image.nii.gz: the patient's CT series, as read, in Hounsfield units and 16 bits.
- labels.nii.gz: 1 thoracic_cavity_left and 2 thoracic_cavity_right, the left and the right thoracic cavity of <id>_thor_cav_primary_reviewer
  (its labels 1 and 2), then 3 pleural_effusion, <id>_effusion_first_reviewer, written over them. Both masks were drawn
  on the authors' dcm2niix conversion of the same series: the CT's voxels in another order, rows from back to front
  (the page's "RPI"), with that conversion's header. They are put in the CT's order by their headers, checked to fall
  on the CT's voxels (every corner within 0.05 mm), and written on the CT's header. Each case is checked to have label
  1 on the patient's left of label 2.

Needs SimpleITK, numpy and requests.
"""
import json
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip, tcia_series

API = "https://services.cancerimagingarchive.net/nbia-api/services/v1/"
PAGE = "https://www.cancerimagingarchive.net/wp-content/uploads/"
effusions = open_zip(PAGE + "PleThora-Effusions-June-2020.zip")
if sys.argv[1] == "--pool":
    for item in effusions.namelist():
        if match := re.fullmatch(r"Effusions/(LUNG1-\d+)/\1_effusion_first_reviewer\.nii\.gz", item):
            (Path(sys.argv[2]) / match[1]).mkdir(parents=True, exist_ok=True)
    sys.exit()
raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
cavities = open_zip(PAGE + "PleThora-Thoracic_Cavities-June-2020.zip")
with urllib.request.urlopen(f"{API}getSeries?Collection=NSCLC-Radiomics&Modality=CT&format=json", timeout=600) as response:
    series = {item["PatientID"]: item["SeriesInstanceUID"] for item in json.load(response)}


def corners(image: sitk.Image) -> np.ndarray:
    size = np.array(image.GetSize()) - 1
    return np.array([image.TransformIndexToPhysicalPoint([int(v) for v in size * np.array(c)])
                     for c in np.ndindex(2, 2, 2)])


def mask(archive, member: str, ct: sitk.Image) -> np.ndarray:
    """A mask of the authors' conversion as an array on the CT's voxels: reordered by the two headers, not resampled."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "mask.nii.gz"
        path.write_bytes(archive.read(member))
        image = sitk.ReadImage(str(path))
    image = sitk.DICOMOrient(image, sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(ct.GetDirection()))
    assert image.GetSize() == ct.GetSize(), (member, image.GetSize(), ct.GetSize())
    offset = np.abs(corners(image) - corners(ct)).max()
    assert offset < 0.05, (member, "off the CT's voxels by", offset)
    return sitk.GetArrayFromImage(image)


for case in sys.argv[3:] or info["cases"] + info["development"]:
    folder = tcia_series(raw, series[case])
    ct = sitk.ReadImage(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), series[case]))
    values = sitk.MinimumMaximumImageFilter()
    values.Execute(ct)
    assert -32768 <= values.GetMinimum() and values.GetMaximum() <= 32767, case
    ct = sitk.Cast(ct, sitk.sitkInt16)  # the Hounsfield units as read, in 16 bits
    cavity = mask(cavities, f"Thoracic_Cavities/{case}/{case}_thor_cav_primary_reviewer.nii.gz", ct)
    fluid = mask(effusions, f"Effusions/{case}/{case}_effusion_first_reviewer.nii.gz", ct)
    assert set(np.unique(cavity)) == {0, 1, 2} and set(np.unique(fluid)) == {0, 1}, case
    labels = cavity.astype(np.uint8)  # 1 the left cavity, 2 the right one, as PleThora numbers them
    labels[fluid > 0] = 3
    centre = lambda v: ct.TransformContinuousIndexToPhysicalPoint(np.argwhere(cavity == v).mean(0)[::-1].tolist())
    assert centre(1)[0] > centre(2)[0], (case, "label 1 is not on the patient's left of label 2")  # LPS: left is +x
    image = sitk.GetImageFromArray(labels)
    image.CopyInformation(ct)
    (out / case).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(ct, str(out / case / "image.nii.gz"), True)
    sitk.WriteImage(image, str(out / case / "labels.nii.gz"), True)
    voxel = np.prod(ct.GetSpacing()) / 1000
    print(case, series[case], ct.GetSize(), [round(s, 4) for s in ct.GetSpacing()],
          "cm3 left, right, effusion", [round(float((labels == v).sum() * voxel), 1) for v in (1, 2, 3)], flush=True)
