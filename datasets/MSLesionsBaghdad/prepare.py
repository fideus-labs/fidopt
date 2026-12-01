"""Multiple sclerosis lesions, Baghdad Teaching Hospital: one folder a patient, from Mendeley Data
(doi.org/10.17632/8bctsm8jz7.1).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The source is the record's one archive, "Brain MRI Dataset of Multiple Sclerosis with Consensus Manual Lesion
Segmentation and Patient Meta Information.zip" (745,030,828 bytes, sha256 c90f0f47...31a7b3), read by HTTP range
requests at the URL pinned below: only the patients asked for are downloaded, about 2 MB a patient, nothing to RAW,
and zipfile checks each member's CRC. A patient keeps the archive's folder name, Patient-1 to Patient-60; the pool is the
60, listed from the archive's members. Needs requests.

A patient's FLAIR (<n>-Flair.nii) becomes FLAIR.nii and its lesion mask (<n>-LesionSeg-Flair.nii, 1 inside) MASK.nii.
The voxels are the provider's, byte for byte (64-bit floats); one number of each header is changed, the spacing along
the third axis. The provider's headers say 1 x 1 x 1 mm for every file, with no orientation: the stacks are 2D slices
several millimetres apart, axial on most patients, coronal or sagittal on some. The script writes there the "Spacing Between Slices" of the patient's FLAIR from
the archive's "Supplementary Table 2 for sequence parameters" (4.86 to 8.3 mm), the one fact on the geometry the
provider gives. The table holds no pixel size and no field of view: the first two axes keep the header's 1, which is
a pixel count, not a millimetre.

The patient's T1 and T2 and their own masks are left out: they lie on other grids than the FLAIR (other matrix, often
another number of slices), so a case holds one image.
"""
import io
import json
import re
import struct
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://data.mendeley.com/public-files/datasets/8bctsm8jz7/files/9356efeb-dcd8-4213-a2d4-8febe9f1a5db/file_downloaded"
SIZE = 745030828
SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def slice_spacing(archive: zipfile.ZipFile) -> dict[str, float]:
    """The FLAIR's "Spacing Between Slices" of each patient, in mm, from supplementary table 2 (an xlsx: a zip of XML)."""
    name = next(n for n in archive.namelist() if n.endswith(".xlsx") and "Table 2" in n)
    with zipfile.ZipFile(io.BytesIO(archive.read(name))) as book:
        strings = ["".join(t.text or "" for t in s.iter(SHEET + "t")) for s in ElementTree.parse(book.open("xl/sharedStrings.xml")).getroot()]
        rows = []
        for row in ElementTree.parse(book.open("xl/worksheets/sheet1.xml")).getroot().iter(SHEET + "row"):
            cells = {re.sub(r"\d", "", c.get("r")): c for c in row.iter(SHEET + "c") if c.find(SHEET + "v") is not None}
            rows.append({k: strings[int(c.find(SHEET + "v").text)] if c.get("t") == "s" else c.find(SHEET + "v").text for k, c in cells.items()})
    # the FLAIR's four columns are B to E, under the merged heading "FLAIR"
    assert rows[0]["B"] == "FLAIR" and rows[1]["A"] == "ID" and rows[1]["E"].strip() == "Spacing Between Slices", rows[:2]
    return {f"Patient-{row['A']}": float(row["E"]) for row in rows[2:]}


def with_spacing(nifti: bytes, spacing: float) -> bytes:
    """The NIfTI-1 file with its third spacing (pixdim[3], a float at byte 88) set; a header that is not the bare one
    the provider wrote (little-endian, three axes, 1 x 1 x 1, no qform, no sform) is refused."""
    size, axes = struct.unpack("<i", nifti[:4])[0], struct.unpack("<h", nifti[40:42])[0]
    assert size == 348 and axes == 3 and struct.unpack("<3f", nifti[80:92]) == (1, 1, 1) and nifti[252:256] == bytes(4), "not the provider's header"
    return nifti[:88] + struct.pack("<f", spacing) + nifti[92:]


archive = open_zip(URL)
if archive.fp.raw.size != SIZE:
    raise SystemExit("the archive is not the one pinned")
if sys.argv[1] == "--pool":
    for item in archive.namelist():
        if re.fullmatch(r"Patient-(\d+)/\1-LesionSeg-Flair\.nii", item):
            (Path(sys.argv[2]) / item.split("/")[0]).mkdir(parents=True, exist_ok=True)
    sys.exit()
out = Path(sys.argv[2])
info = json.loads(Path(__file__).with_name("dataset.json").read_text())
spacing = slice_spacing(archive)
for patient in sys.argv[3:] or info["cases"] + info["development"]:
    number = patient.removeprefix("Patient-")
    image, mask = (archive.read(f"{patient}/{number}-{name}.nii") for name in ("Flair", "LesionSeg-Flair"))
    assert image[40:48] == mask[40:48] and image[70:74] == mask[70:74] == struct.pack("<hh", 64, 64), f"{patient}: the mask is not on its image's grid"
    assert set(struct.unpack(f"<{(len(mask) - 352) // 8}d", mask[352:])) == {0.0, 1.0}, f"{patient}: the mask is empty or not 0 and 1"
    (out / patient).mkdir(parents=True, exist_ok=True)
    (out / patient / "FLAIR.nii").write_bytes(with_spacing(image, spacing[patient]))
    (out / patient / "MASK.nii").write_bytes(with_spacing(mask, spacing[patient]))
    print(patient, spacing[patient], flush=True)
