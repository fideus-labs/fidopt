"""ReMIND, the Brain Resection Multimodal Imaging Database: one folder a patient, the pre-operative MR series its tumour
was outlined on and that outline, from TCIA (doi.org/10.7937/3RAG-D070).

    python prepare.py RAW OUT [ReMIND-nnn ...]

RAW holds the tumour outlines of the collection's NRRD package, ReMIND-nnn-preop-SEG-tumor-MR-<series>.nrrd, at any
depth: "Download" on the collection page (row "Segmentations", 208 MB) is an IBM Aspera faspex public link, no account,
which Aspera Connect, IBM's free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5 packages
receive 755 --url=<the link> <paths> --to-folder=RAW; the files sit under ReMIND_NRRD_Seg_Sep_2023/ReMIND-nnn/, and ten
of the names end in -r.nrrd). The package's .sums file holds the MD5 of an empty file for every name: it checks
nothing. The MR series come from TCIA's NBIA API, no account, into RAW/series, one series a patient.

A patient's case is the one series of its pre-operative study that its tumour outline names (the DICOM SEG "tumor seg
- MR ref: <series>", whose name the NRRD carries): the contrast-enhanced T1 for an enhancing tumour, a T2 or a FLAIR
for one that does not enhance. For every patient with one pre-operative tumour outline whose NRRD RAW holds, or the
ones named, OUT/<patient> receives image.nii, that series as SimpleITK reads its DICOM files, values untouched, and
seg.nii, the outline as 0 and 1 on the image's grid. The provider co-registered a patient's series by rewriting their
headers, without resampling, and exported each outline as a block of voxels in that common frame: on 12 of the 20
cases built the block is cut out of its image's own lattice and is put back voxel for voxel; on the 8 others it lies on
another lattice (0.7 mm voxels, axes turned by one to three degrees, another series' axes, or a shift of a fraction of
a voxel) and is brought onto the image's grid by nearest neighbour, read in world coordinates as a DICOM viewer
overlays it. The script checks that the outline keeps its volume within a tenth. Both files are written uncompressed:
fidopt build compresses them the same way every time.

Left out: the 16 patients with two pre-operative tumour outlines (on two series, or two lesions in two files: no one
file holds their truth) and ReMIND-032, which has none. The other series of the study, the intra-operative MR and
ultrasound, the outlines of the residual tumour and of a previous resection cavity, and Brainlab's automatic cerebrum
and ventricles are not read.

Needs SimpleITK and requests.
"""
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, _session, tcia_series

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
series = {}  # patient -> its pre-operative series
for row in _session().get(f"{TCIA}getSeries?Collection=ReMIND", timeout=600).json():
    if row["StudyDesc"] == "Preop":
        series.setdefault(row["PatientID"], []).append(row)
outlines = {p.name[:10]: p for p in raw.rglob("ReMIND-*-preop-SEG-tumor-MR-*.nrrd")}
pool = {}  # patient -> the series its one tumour outline names
for patient, rows in series.items():
    named = [r["SeriesDescription"].split("MR ref: ")[1] for r in rows if r["Modality"] == "SEG" and r["SeriesDescription"].startswith("tumor seg")]
    if len(named) == 1:
        (pool[patient],) = [r["SeriesInstanceUID"] for r in rows if r["Modality"] == "MR" and r["SeriesDescription"] == named[0]]
for patient in sys.argv[3:] or sorted(pool.keys() & outlines.keys()):
    folder = tcia_series(raw / "series", pool[patient])
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(reader.GetGDCMSeriesFileNames(str(folder)))
    image, outline = reader.Execute(), sitk.ReadImage(str(outlines[patient]))
    labels = sitk.Resample(sitk.Cast(outline != 0, sitk.sitkUInt8), image, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    volume = [float(sitk.GetArrayViewFromImage(m).astype(bool).sum() * np.prod(m.GetSpacing())) for m in (outline, labels)]
    assert abs(volume[1] / volume[0] - 1) < 0.1, f"{patient}: the outline holds {volume[0]:.0f} mm3, {volume[1]:.0f} on its image's grid"
    if not sitk.GetArrayViewFromImage(labels).any():
        print(patient, "left out: no tumour in its outline", flush=True)
        continue
    (out / patient).mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(out / patient / "image.nii"))
    sitk.WriteImage(labels, str(out / patient / "seg.nii"))
    print(patient, f"{volume[0] / 1000:.2f} ml, {volume[1] / 1000:.2f} on the image's grid", flush=True)
