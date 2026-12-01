"""TopBrain 2025/2026: one folder a patient, from the data release (TopBrain_Data_Release_Batches1n2nTA36_081726.zip of
zenodo.org/records/21972006).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The archive (2.0 GB) is read by HTTP ranges at the URL source.json pins with its size and the members of each case:
only the members of the cases asked for are downloaded, nothing to RAW. A case is named topcow_<patient id>, as the
release names its files: its images are the TopCoW 2024 images of the same patients, byte for byte (same names, sizes
and CRC-32 in the two archives). Uses nibabel and numpy, and requests.

The release holds 25 patients (001 to 027, without 009 and 019). Five of them are in datasets/TopCoW: 001, 002, 003
and 014 among its development cases, 008 among its test cases. They stay there, so that no image is in two datasets,
and this dataset holds the 20 others: the pool, source.json's cases.

The MRA is the fixed image, the CTA the moving one, copied as they are, and so is each image's 2025 label map
(labelsTr_topbrain_v1_mr and _ct: fixed_topbrain.nii.gz, moving_topbrain.nii.gz). Classes 1 to 34 name the same
arteries on both maps; above 34 the two maps reuse the same values for different vessels (the CTA's veins, the MRA's
external carotid branches), so those are set to 0. The internal carotid (4, 6) and ophthalmic (33, 34) arteries are
labelled over different lengths on the two images (the paper's Table 1): each map is split in two, the other 30
classes (fixed_labels.nii.gz, moving_labels.nii.gz) and those four alone (fixed_partial.nii.gz, moving_partial.nii.gz:
the other label set "partial", shown and never ranked). The 2026 maps (labelsTr_topbrain_v2_topaneu36class) are left
out. No patient is dropped: all 20 have both images and both label maps.

The pair is not moved here: fidopt build gives it its starting transform from the intensities (dataset.json,
"alignment").
"""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import nibabel
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

NAMES = {("imagesTr_topbrain", "mr"): "fixed_MRA", ("imagesTr_topbrain", "ct"): "moving_CTA",
         ("labelsTr_topbrain_v1_mr", "mr"): "fixed_topbrain", ("labelsTr_topbrain_v1_ct", "ct"): "moving_topbrain"}
IN_TOPCOW = {"001", "002", "003", "008", "014"}
SHARED = 34
PARTIAL = (4, 6, 33, 34)
MEMBER = (r"TopBrain_Data_Release_\w+/(imagesTr_topbrain|labelsTr_topbrain_v1_mr|labelsTr_topbrain_v1_ct)/"
          r"topcow_(mr|ct)_(\d+)(_0000)?\.nii\.gz")

if __name__ == "__main__":
    pin = json.loads((Path(__file__).parent / "source.json").read_text())
    if sys.argv[1] == "--pool":
        for name in pin["cases"]:
            (Path(sys.argv[2]) / name).mkdir(parents=True, exist_ok=True)
        sys.exit()
    out = Path(sys.argv[2])
    info = json.loads((Path(__file__).parent / "dataset.json").read_text())
    wanted = set(sys.argv[3:] or info["cases"] + info["development"])
    if not wanted <= set(pin["cases"]):
        raise SystemExit(f"Unpinned cases: {sorted(wanted - set(pin['cases']))}")
    archive = open_zip(pin["archive"]["url"])
    if archive.fp.raw.size != pin["archive"]["size"]:
        raise OSError("The source archive size differs from the pinned release")
    seen = set()
    for item in archive.namelist():
        match = re.fullmatch(MEMBER, item)
        case = match and f"topcow_{match[3]}"
        if not match or match[3] in IN_TOPCOW or (wanted and case not in wanted):
            continue
        if item not in pin["members"]:
            raise OSError(f"{item}: no pinned source member")
        expected, member = pin["members"][item], archive.getinfo(item)
        if (member.file_size, member.CRC) != (expected["size"], expected["crc"]):
            raise OSError(f"{item}: source member metadata changed")
        folder, name = out / case, NAMES[match[1], match[2]]
        folder.mkdir(parents=True, exist_ok=True)
        with archive.open(item) as stream, open(folder / f"{name}.nii.gz", "wb") as target:
            shutil.copyfileobj(stream, target, 1 << 24)
        with open(folder / f"{name}.nii.gz", "rb") as copied:
            if hashlib.file_digest(copied, "sha256").hexdigest() != expected["sha256"]:
                (folder / f"{name}.nii.gz").unlink()
                raise OSError(f"{item}: source bytes changed")
        seen.add(item)
        if name.endswith("_topbrain"):
            image = nibabel.load(folder / f"{name}.nii.gz")
            labels = np.asanyarray(image.dataobj)
            labels = np.where(labels > SHARED, 0, labels).astype(labels.dtype)
            partial = np.isin(labels, PARTIAL)
            for kept, file in ((~partial, "labels"), (partial, "partial")):  # the provider's header, only the values change
                nibabel.Nifti1Image(np.where(kept, labels, 0).astype(labels.dtype), image.affine, image.header).to_filename(
                    folder / f"{name[:-9]}_{file}.nii.gz")
            print(case, name, flush=True)
    expected_names = {item for item in pin["members"] if (match := re.fullmatch(MEMBER, item))
                      and f"topcow_{match[3]}" in wanted}
    if seen != expected_names or len(seen) != 4 * len(wanted):
        raise OSError(f"Expected four pinned source files per case; saw {len(seen)} for {len(wanted)} cases")
