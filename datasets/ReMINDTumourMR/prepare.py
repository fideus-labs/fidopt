"""ReMIND, the Brain Resection Multimodal Imaging Database: one folder a patient, the pre-operative MR series its tumour
was outlined on and that outline, from TCIA (doi.org/10.7937/3RAG-D070).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the 97 patients whose one tumour outline is pre-operative, listed by TCIA's NBIA API. RAW holds the tumour
outlines of the collection's NRRD package, ReMIND-nnn-preop-SEG-tumor-MR-<series>.nrrd, at any depth, put there by hand:
"Download" on the collection page (row "Segmentations", 208 MB) is an IBM Aspera faspex public link, no account, which
Aspera Connect, IBM's free ascp or IBM's aspera-cli receives whole or one file at a time (ascli faspex5 packages
receive 755 --url=<the link> <paths> --to-folder=RAW; the files sit under ReMIND_NRRD_Seg_Sep_2023/ReMIND-nnn/, and ten
of the names end in -r.nrrd). The package's .sums file holds the MD5 of an empty file for every name: it checks
nothing. The MR series come from the NBIA API, no account, into RAW/series, one series a patient.

A patient's case is the one series of its pre-operative study that its tumour outline names (the DICOM SEG "tumor seg
- MR ref: <series>", whose name the NRRD carries): the contrast-enhanced T1 for an enhancing tumour, a T2 or a FLAIR
for one that does not enhance. OUT/<patient> receives image.nii, that series as SimpleITK reads its DICOM files, values
untouched, and seg.nii, the outline as 0 and 1 on the image's grid. The provider co-registered a patient's series by
rewriting their headers, without resampling, and exported each outline as a block of voxels in that common frame: on 12
of the 20 cases built the block is cut out of its image's own lattice and is put back voxel for voxel; on the 8 others
it lies on another lattice (0.7 mm voxels, axes turned by one to three degrees, another series' axes, or a shift of a
fraction of a voxel) and is brought onto the image's grid by nearest neighbour, read in world coordinates as a DICOM
viewer overlays it. The script checks that the outline keeps its volume within a tenth. Both files are written
uncompressed: fidopt build compresses them the same way every time.

Left out: the 14 patients with two pre-operative tumour outlines (on two series, or two lesions in two files: no one
file holds their truth), ReMIND-043 and ReMIND-107, whose intra-operative study holds a second tumour outline, and
ReMIND-032, which has none. The other series of the study, the intra-operative MR and ultrasound, the outlines of the
residual tumour and of a previous resection cavity, and Brainlab's automatic cerebrum and ventricles are not read.

Needs SimpleITK and requests.
"""
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import TCIA, _session, tcia_series

series = {}  # patient -> its series
for row in _session().get(f"{TCIA}getSeries?Collection=ReMIND", timeout=600).json():
    series.setdefault(row["PatientID"], []).append(row)
pool = {}  # patient -> the pre-operative series its one tumour outline names
for patient, rows in series.items():
    named = [r for r in rows if r["Modality"] == "SEG" and r["SeriesDescription"].startswith("tumor seg")]
    if len(named) == 1 and named[0]["StudyDesc"] == "Preop":
        reference = named[0]["SeriesDescription"].split("MR ref: ")[1]
        (pool[patient],) = [r["SeriesInstanceUID"] for r in rows
                            if r["StudyDesc"] == "Preop" and r["Modality"] == "MR" and r["SeriesDescription"] == reference]
if sys.argv[1] == "--pool":
    for patient in pool:
        (Path(sys.argv[2]) / patient).mkdir(parents=True, exist_ok=True)
    sys.exit()

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
info = json.loads((Path(__file__).parent / "dataset.json").read_text())
outlines = {p.name[:10]: p for p in raw.rglob("ReMIND-*-preop-SEG-tumor-MR-*.nrrd")}
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    if patient not in pool:
        raise SystemExit(f"{patient}: not a patient with one pre-operative tumour outline (--pool)")
    if patient not in outlines:
        raise SystemExit(f"{patient}: put its outline, {patient}-preop-SEG-tumor-MR-<series>.nrrd of the NRRD package, in RAW")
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
