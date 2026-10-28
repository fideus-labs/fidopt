"""Calgary-Campinas-359 (CC-359), brain masks drawn by hand: one folder a subject, read by HTTP ranges out of the
deposit's zips on the CONP server (no account), each zip checked against the ETag and size pinned.

    python prepare.py --pool OUT              one empty folder for each of the 12 subjects with a manual mask
    python prepare.py RAW OUT [CASE ...]      the cases (by default the descriptor's test and development cases)

RAW keeps the members read (a file already there is not read again). In each case folder:
- image.nii.gz: the subject's T1-weighted volume (Original/<subject>.nii.gz), byte for byte;
- labels.nii.gz: the expert's manual brain mask (Manual/<subject>_manual.nii.gz), 1 for brain, on the image's grid.
Needs SimpleITK, numpy and requests.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session, open_zip

BASE = "https://sftp.conp.ca/users/calgary-campinas/CC359/Reconstructed/"
ZIPS = {  # zip: (folder inside, suffix of the member, ETag, size)
    "Original.zip": ("Original", "", '"f79187dc-5b45ba678d40a"', 4153509852),
    "Manual.zip": ("Manual", "_manual", '"195bb4-5b45ae7b2570a"', 1661876),
}
OUTPUT = {"Original.zip": "image.nii.gz", "Manual.zip": "labels.nii.gz"}
HERE = Path(__file__).resolve().parent


def archive(name: str):
    with _session().head(BASE + name, timeout=300) as reply:
        reply.raise_for_status()
        if reply.headers["ETag"] != ZIPS[name][2] or int(reply.headers["Content-Length"]) != ZIPS[name][3]:
            raise SystemExit(f"{name}: not the archive pinned")
    return open_zip(BASE + name)


def subjects() -> dict:
    """case (CC0003) -> the deposit's file stem (CC0003_philips_15_63_F), for the subjects with a manual mask."""
    names = [Path(n).name for n in archive("Manual.zip").namelist() if n.startswith("Manual/CC")]
    return {n.split("_")[0]: n.removesuffix("_manual.nii.gz") for n in names}


def prepare(raw: Path, out: Path, cases: list[str]) -> None:
    stems, opened = subjects(), {}
    raw.mkdir(parents=True, exist_ok=True)
    for case in cases:
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for zip_name, (inside, suffix, _, _) in ZIPS.items():
            member = f"{inside}/{stems[case]}{suffix}.nii.gz"
            path = raw / Path(member).name
            if not path.exists():
                opened.setdefault(zip_name, archive(zip_name))
                path.with_suffix(".part").write_bytes(opened[zip_name].read(member))
                path.with_suffix(".part").rename(path)
            shutil.copyfile(path, folder / OUTPUT[zip_name])
        image = sitk.ReadImage(str(folder / "image.nii.gz"))
        m = sitk.ReadImage(str(folder / "labels.nii.gz"))
        if m.GetSize() != image.GetSize() or not np.allclose(m.GetOrigin(), image.GetOrigin(), atol=1e-3) \
                or not np.allclose(m.GetDirection(), image.GetDirection(), atol=1e-4) or set(np.unique(sitk.GetArrayViewFromImage(m)).tolist()) - {0, 1}:
            raise SystemExit(f"{case}: the mask is not 0/1 on the image's grid")
        print(case, stems[case], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in subjects():
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((HERE / "dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
