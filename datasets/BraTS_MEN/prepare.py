"""Prepare the manually obtained BraTS-MEN training archive, Synapse syn51514055 version 3.

    python prepare.py ARCHIVE OUT [CASE ...]
    python prepare.py ARCHIVE --pool

Only the first examination of each patient is eligible. With no cases, prepare the descriptor's
test and development cases. The older FIX-V4 archive must not overwrite this later training release.
Channels are T1, contrast-enhanced T1, T2 and FLAIR; released voxels and label IDs are retained.
Needs SimpleITK and numpy. Set TMPDIR to disk-backed scratch space for the temporary source files.
"""
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

MD5 = "96de39aceab975e36b245034dc7f5b25"  # Synapse's contentMd5 of syn51514055 version 3
SEQUENCES = ("t1n", "t1c", "t2w", "t2f")


def main(source: Path, output: str, cases: list[str]) -> None:
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != MD5:
            raise ValueError("Expected the pinned version 3 BraTS-MEN training archive")
    with open_zip(source) as archive:
        files = {Path(n).name: n for n in archive.namelist() if n.endswith(".nii.gz")}
        exams = sorted(n.removesuffix("-seg.nii.gz") for n in files if n.endswith("-seg.nii.gz"))
        patients = {}
        for exam in exams:
            patients.setdefault(exam.rsplit("-", 1)[0], exam)
        pool = set(patients.values())
        if len(exams) != 1000 or len(pool) != 944:
            raise ValueError("Unexpected training examination or patient inventory")
        if output == "--pool":
            print("\n".join(sorted(pool)))
            return
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        cases = cases or info["cases"] + info["development"]
        if len(set(cases)) != len(cases) or set(cases) - pool:
            raise ValueError("Cases must be distinct first examinations from the patient pool")
        for case in cases:
            folder = Path(output) / case
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as temporary:
                paths = {}
                for sequence in (*SEQUENCES, "seg"):
                    paths[sequence] = Path(temporary) / f"{sequence}.nii.gz"
                    with archive.open(files[f"{case}-{sequence}.nii.gz"]) as stream, paths[sequence].open("wb") as out:
                        shutil.copyfileobj(stream, out)
                images = [sitk.ReadImage(str(paths[q])) for q in SEQUENCES]
                labels = sitk.ReadImage(str(paths["seg"]))
                if not all(i.IsSameImageGeometryAs(labels) and i.GetPixelID() == images[0].GetPixelID() for i in images):
                    raise ValueError(f"{case}: channels and labels must share geometry and channel pixel type")
                values = set(np.unique(sitk.GetArrayViewFromImage(labels)).tolist())
                if not values <= {0, 1, 2, 3} or not values - {0}:
                    raise ValueError(f"{case}: unexpected or empty tumour labels: {values}")
                if not all(np.isfinite(sitk.GetArrayViewFromImage(i)).all() for i in images):
                    raise ValueError(f"{case}: non-finite image values")
                sitk.WriteImage(sitk.Compose(images), str(folder / "image.nii"))
                shutil.copyfile(paths["seg"], folder / "seg.nii.gz")
            print(case, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
