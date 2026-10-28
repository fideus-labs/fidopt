"""NLSTseg (Zenodo record 14838349; Chen, Lin et al., Scientific Data 12, 1475, 2025): one folder a participant, the
NLST low-dose CT its lesions were painted on and its lesion mask.

    python prepare.py --pool OUT                  one empty folder a case, for fidopt draw
    python prepare.py RAW OUT [CASE ...]          the cases named (NLST participant IDs), by default the descriptor's
                                                  test and development cases

Everything is read without an account. From the Zenodo record, by HTTP ranges (fetch.open_zip): its tables
(1_Table.zip: Image.xlsx names each participant's CT series, Label.xlsx its lesions) and, out of the six archives of
about 100 participants (2_LungTumor.zip to 7_LungTumor.zip, 4.7 to 7.2 GB each), each participant's mask
<ID>_tumor.nii.gz alone, a few kB; the archives' CTs (<ID>_CT.nii.gz, the authors' NIfTI of the series) are not read.
The CT is the series Image.xlsx names, from NLST's own NBIA instance (nlst.cancerimagingarchive.net), one folder a
series in RAW (fetch.tcia_series, 40 to 170 MB a CT), or, where the authors' NIfTI is another series of the study voxel
for voxel (PAINTED), that series, the one the mask was painted on.

The 605 participants are NLST's lung cancers diagnosed after a positive screening, one CT each, of the screening
year of the diagnosis. The pool is all of them but the participants the corpus already holds (IN_CORPUS) and those whose series is broken
(BROKEN: unevenly spaced slices). The mask
holds one value a lesion, 1 to 7, as Label.xlsx numbers them (Mark_labels; labels_type 1 a tumour, 2 a nodule), on
the grid of the authors' NIfTI of the series: it must be the series' own grid (size, spacing, axes, origin within
0.01 mm), and each lesion's volume the one Label.xlsx gives (Tumor_V, cm3, within 0.01 cm3 or 1%). For each case:

- image.nii.gz: the series as delivered, in Hounsfield units, 16 bits (a series whose rescale slope is 4096/4095 is
  rounded to whole units, at most 0.5 HU off);
- labels.nii.gz: 1 inside a lesion, tumour or nodule, 0 elsewhere.

Needs pydicom, SimpleITK, numpy and requests.
"""
import io
import json
import re
import sys
import zipfile
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import pydicom
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

RECORD = "https://zenodo.org/api/records/14838349/files/"
ARCHIVES = [f"{k}_LungTumor.zip" for k in range(2, 8)]
NLST = "https://nlst.cancerimagingarchive.net/nbia-api/services/v1/"  # NLST's images
# NLST participants of the corpus, none of them a case here: Lung250M's pairs 114 to 123, which are L2R_NLST's
# validation pairs (Lung250M-4B's data_curation/nlst_test_nbia.csv), LUNA25's test and development pairs, and the
# test and development cases of NLSTNodules and of NLSTKernel_Syn
IN_CORPUS = {100108, 100124, 212202, 212587, 213510, 214907, 216160, 216422, 216978, 218307,
             102609, 117947, 121380, 122721, 124829, 124836, 203358, 214175, 215785, 217292,
             100069, 100095, 100438, 111668, 205113, 129831, 211700, 107933, 124014, 131666,
             102214, 105513, 107110, 107443, 107889, 108433, 120570, 122866, 128903, 132925,
             106850, 130695, 205736, 122937, 118970, 212863, 124298, 211707, 123521, 212510,
             101329, 103578, 109666, 119902, 122185, 131967, 133481, 204985, 207694, 211515,
             116378, 101204, 214844, 133182, 215825, 201156, 214826, 214111, 205275, 216101,
             101811, 102161, 111395, 118946, 122361, 126412, 130491, 202529, 204367, 210118,  # NLSTNodules, 2026-10-19
             207647, 206971, 201769, 211436, 129124, 123546, 118560, 104765,
             104386, 105850, 105899, 107743, 118526, 121887, 126803, 130740, 133308, 200299,  # NLSTKernel_Syn's other 40
             202896, 203067, 203567, 203668, 210035, 211715, 212974, 218284, 218342, 218480,
             217983, 202252, 202127, 118611, 206074, 103003, 130531, 206525, 130681, 120589,
             215528, 110881, 211035, 201489, 115759, 217755, 115606, 216155, 112609, 108073}
# series found broken among the cases drawn (2026-10-19, when the test set grew)
BROKEN = {"133076": "its series' slices are unevenly spaced"}
# Image.xlsx names one series a participant; where the authors' NIfTI, which the mask was painted on, is another series
# of the study voxel for voxel (found among the cases drawn), that series is read
PAINTED = {"211328": "1.3.6.1.4.1.14519.5.2.1.7009.9004.248778583292788158198559561174"}  # its kernel C reconstruction:
# Image.xlsx names the D one, of the same acquisition, its field of view centred 24 mm further back


def masks() -> dict[str, tuple[zipfile.ZipFile, str]]:
    """{participant: (archive, member)} of the lesion masks, each archive opened once (its central directory)."""
    out = {}
    for name in ARCHIVES:
        archive = fetch.open_zip(f"{RECORD}{name}/content")
        out.update({member.split("/")[-2]: (archive, member) for member in archive.namelist() if member.endswith("_tumor.nii.gz")})
    return out


def sheet(data: bytes) -> list[dict]:
    """An .xlsx's first sheet as rows of {column: text}, read from its XML (its text in shared strings)."""
    book = zipfile.ZipFile(io.BytesIO(data))
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    strings = ["".join(t.text or "" for t in item.iter(f"{ns}t")) for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
    rows = []
    for row in ET.fromstring(book.read("xl/worksheets/sheet1.xml")).iter(f"{ns}row"):
        cells = {}
        for cell in row.iter(f"{ns}c"):
            value = cell.find(f"{ns}v")
            cells[re.match("[A-Z]+", cell.get("r")).group()] = "" if value is None else \
                strings[int(value.text)] if cell.get("t") == "s" else value.text
        rows.append(cells)
    return [{rows[0][k].strip(): v for k, v in row.items() if k in rows[0]} for row in rows[1:]]  # empty cells lie beyond the header


def ct(folder: Path, uid: str) -> sitk.Image:
    """The series as one volume, its slices evenly spaced along its axes, in whole Hounsfield units."""
    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
    headers = [pydicom.dcmread(f, stop_before_pixels=True) for f in files]
    image = sitk.ReadImage(files)
    assert np.allclose(image.GetDirection(), np.eye(3).ravel(), atol=1e-4), (uid, image.GetDirection())
    z = np.array([image.TransformPhysicalPointToContinuousIndex([float(v) for v in h.ImagePositionPatient])[2] for h in headers])
    assert np.allclose(z, np.arange(len(files)), atol=0.01), f"{uid}: slices unevenly spaced"
    if image.GetPixelID() != sitk.sitkInt16:
        values = sitk.GetArrayFromImage(image)
        assert values.min() >= -32768 and values.max() <= 32767, uid
        if not (values == np.round(values)).all():
            assert {round(float(h.RescaleSlope), 7) for h in headers} == {1.0002441}, uid
        rounded = sitk.GetImageFromArray(np.rint(values).astype(np.int16))
        rounded.CopyInformation(image)
        image = rounded
    return image


def main() -> None:
    where = masks()
    pool = sorted(pid for pid in where if int(pid) not in IN_CORPUS and pid not in BROKEN)
    if sys.argv[1] == "--pool":
        for pid in pool:
            (Path(sys.argv[2]) / pid).mkdir(parents=True, exist_ok=True)
        print(len(pool), "participants")
        return
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    info = json.loads(Path(__file__).with_name("dataset.json").read_text())
    names = sys.argv[3:] or info["cases"] + info["development"]
    assert set(names) <= set(pool), sorted(set(names) - set(pool))
    with fetch.open_zip(f"{RECORD}1_Table.zip/content") as tables:
        series = {row["ID"]: row["SeriesInstanceUID"] for row in sheet(tables.read("1_Table/Image.xlsx"))} | PAINTED
        lesions = defaultdict(dict)
        for row in sheet(tables.read("1_Table/Label.xlsx")):
            lesions[row["ID"]][int(row["Mark_labels"])] = float(row["Tumor_V(cm3)"])
    for pid in names:
        image = ct(fetch.tcia_series(raw, series[pid], NLST), series[pid])
        archive, member = where[pid]
        (raw / f"{pid}_tumor.nii.gz").write_bytes(archive.read(member))
        mask = sitk.ReadImage(str(raw / f"{pid}_tumor.nii.gz"))
        assert mask.GetSize() == image.GetSize() and np.allclose(mask.GetSpacing(), image.GetSpacing(), atol=1e-4) \
            and np.allclose(mask.GetDirection(), image.GetDirection(), atol=1e-4) \
            and np.allclose(mask.GetOrigin(), image.GetOrigin(), atol=0.01), f"{pid}: the mask is not on the series' grid"
        mask.CopyInformation(image)  # the same grid (checked), its header written with the series' digits
        values = sitk.GetArrayViewFromImage(mask)
        found = {int(k): n * np.prod(image.GetSpacing()) / 1000 for k, n in zip(*np.unique(values, return_counts=True)) if k}
        assert found.keys() == lesions[pid].keys() and all(abs(found[k] - v) <= max(0.01, v / 100) for k, v in lesions[pid].items()), \
            (pid, found, lesions[pid])
        folder = out / pid
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(sitk.Cast(mask > 0, sitk.sitkUInt8), str(folder / "labels.nii.gz"), True)
        print(pid, image.GetSize(), np.round(image.GetSpacing(), 3).tolist(), {k: round(v, 2) for k, v in found.items()}, "cm3", flush=True)


if __name__ == "__main__":
    main()
