"""Longitudinal-CT: one folder a patient, from the dataset's archive (Longitudinal_CT_v3.zip, version 3 of the FDAT
record, https://doi.org/10.57754/FDAT.qe950-g4h94, 51,047,900,775 bytes), read by HTTP ranges.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then their labels, by ../segment.py

The zip stores the images uncompressed, so only the patients asked are downloaded (about 130 MB each), nothing to RAW.
The pool is the archive's 300 patients, the provider's train, val and test splits (data_split.json). The test cases are
29 of the 30 of its test split, the development patients drawn from its training split.

The baseline is the fixed image, the follow-up the moving one: the first acquisition volume of each (_img_00). A
second or third volume (another body region, such as a dedicated head and neck scan, in about one study in ten) is left
out, with its lesions. The images are copied as they are, and so are the lesion masks of those volumes (_mask_00 in
inputsTr/ for the baseline, targetsTr/ for the follow-up): one label a lesion, the CSV's lesion_id, so that a lesion
linked between the two times holds the same label in both (fixed_lesion.nii.gz, moving_lesion.nii.gz, the other label
set "lesion", shown and never ranked).

The landmarks are the lesion centres of gravity the patient's CSV gives at both times (cog_bl, cog_fu), for the lesions
the readers matched one to one on those two volumes (topology_class UNCHANGED, linking_unclear not True), one row a
lesion: its lesion_id, then the centre along the image's index axes as the CSV writes it, counted from the corner of
the first voxel (on the masks, cog is the centroid of the lesion's voxels plus 0.5, hence first_index 0.5 in the
descriptor). The CSV's other centres (cog_propagated, cog_backpropagated) were carried from one image to the other by a
registration and are not used; nor are the follow-up JSON files, which hold the propagated centre wherever there is
one. A patient with no lesion matched at both times gets no landmark file and keeps its labels.

The labels are TotalSegmentator's (task total) on each image, made by the third line through ../segment.py, its KonfAI
app, which reads a whole-body scan by patches. The test cases' recorded labels were made by TotalSegmentator itself in
overlapping parts along the body, 20 million voxels at its 1.5 mm (a whole-body scan holds up to 116 million,
31fefc0e57), overlapping by 30 mm, each slice taking its labels from the part it is central in.

It uses requests to read the record, and SimpleITK and konfai-apps for the labels.
"""
import csv
import io
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://fdat.uni-tuebingen.de/api/records/qe950-g4h94/files/Longitudinal_CT_v3.zip/content"
SIZE = 51047900775


def landmarks(rows: list[dict]) -> tuple[str, str]:
    matched = [r for r in rows if r["topology_class"] == "UNCHANGED" and r.get("linking_unclear") != "True"
               and r["cog_bl"].strip() and r["cog_fu"].strip() and r["img_id_bl"] == r["img_id_fu"] == "0"]
    return tuple("".join(f"{r['lesion_id']} {r[column].strip()}\n" for r in matched) for column in ("cog_bl", "cog_fu"))


def main(pool: bool, out: Path, patients: list[str]) -> None:
    archive = open_zip(URL, expires=45)  # the record's storage link lasts 60 s, and it allows 500 requests a while
    if archive.fp.raw.size != SIZE:
        raise SystemExit("Longitudinal_CT_v3.zip is not the archive pinned")
    if pool:  # a patient's CSV, in each of the three splits
        for item in archive.namelist():
            if item.startswith("inputsTr/") and item.endswith(".csv"):
                (out / Path(item).stem).mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((Path(__file__).resolve().parent / "dataset.json").read_text())
    for patient in patients or info["cases"] + info["development"]:
        folder = out / patient
        folder.mkdir(parents=True, exist_ok=True)
        rows = list(csv.DictReader(io.TextIOWrapper(archive.open(f"inputsTr/{patient}.csv"), encoding="utf-8")))
        for name, text in zip(("fixed_landmarks.txt", "moving_landmarks.txt"), landmarks(rows)):
            if text:
                (folder / name).write_text(text)
        for name, member in (("fixed_CT.nii.gz", f"inputsTr/{patient}_BL_img_00.nii.gz"), ("moving_CT.nii.gz", f"inputsTr/{patient}_FU_img_00.nii.gz"),
                             ("fixed_lesion.nii.gz", f"inputsTr/{patient}_BL_mask_00.nii.gz"), ("moving_lesion.nii.gz", f"targetsTr/{patient}_FU_mask_00.nii.gz")):
            if not (folder / name).exists() or (folder / name).stat().st_size != archive.getinfo(member).file_size:
                with archive.open(member) as stream, open(folder / name, "wb") as target:
                    shutil.copyfileobj(stream, target, 1 << 24)
        print(patient, landmarks(rows)[0].count("\n"), "lesions", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        from segment import labels
        labels(Path(__file__).resolve().parent, "total", {"fixed": "fixed_CT.nii.gz", "moving": "moving_CT.nii.gz"})
    else:
        main(sys.argv[1] == "--pool", Path(sys.argv[2]), sys.argv[3:])
