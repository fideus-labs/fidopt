"""Head Neck CBCT CT (HUST): one folder a patient, from the dataset's archive (Head-Neck-CBCT-CT.rar, 406 MB, of
zenodo.org/records/13231287).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the labels on both images

The archive holds ct/<n>.nii.gz and cbct/<n>.nii.gz for 190 patients, n from 0 to 195 (52, 60, 76, 99, 120 and 149 are
missing from both). Patient n becomes the folder case<nnn> with ct.nii.gz and cbct.nii.gz, copied byte for byte; the
pool is the 190, as source.json lists them. A RAR cannot be read by ranges: the archive is downloaded whole to
RAW/Head-Neck-CBCT-CT.rar when it is not there and checked against its MD5 either way, and each member read against
its size and sha256 (source.json). This step needs unrar-cffi (pip install unrar-cffi).

The segmentations the dataset's paper describes are not in the archive. The labels are TotalSegmentator's (task total,
through ../segment.py, its KonfAI app) on each image, with two differences:
- The values are not Hounsfield units (0 to 255, the scale not stated), and TotalSegmentator, trained on Hounsfield
  units, finds little on them. It reads a copy of each image rescaled linearly so that 0 (the air and the background)
  reads -1000 and the most frequent value inside the body (soft tissue) 40. The case keeps the provider's values.
- The two fields of view do not end at the same levels. The CT's labels are cut to the part the CBCT's grid covers
  through the case's starting transform, the build's own (alignment/<case>.tfm, from the intensities as dataset.json's
  "alignment" says, computed here by fidopt's code and kept when the repository does not hold it yet): no
  registration can match the rest. The CBCT keeps its labels whole, on its own grid.
It needs SimpleITK and konfai-apps.
"""
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def start(out: Path, case: str) -> sitk.Transform:
    """The case's starting transform, alignment/<case>.tfm, computed by fidopt's own code when the repository does not
    hold it."""
    path = Path(__file__).resolve().parent / "alignment" / f"{case}.tfm"
    if not path.exists():
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from fidopt.build import alignment
        from fidopt.corpus import descriptor
        with tempfile.TemporaryDirectory() as pair:  # the pair under the names the build gives it
            for side, name in (("fixed", "ct.nii.gz"), ("moving", "cbct.nii.gz")):
                (Path(pair) / f"{side}.nii.gz").symlink_to((out / case / name).resolve())
            alignment("HNCBCTCT", case, Path(pair), descriptor("HNCBCTCT")["alignment"])
    return sitk.ReadTransform(str(path))


def labels(out: Path, cases: list[str]) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from segment import segment
    for case in cases:
        images = {"fixed": sitk.ReadImage(str(out / case / "ct.nii.gz")), "moving": sitk.ReadImage(str(out / case / "cbct.nii.gz"))}
        maps = {}
        for side, image in images.items():
            values = sitk.GetArrayViewFromImage(image)
            peak = np.bincount(values[values > 0].astype(int)).argmax()
            with tempfile.TemporaryDirectory() as work:
                sitk.WriteImage(sitk.Cast(sitk.Cast(image, sitk.sitkFloat32) * (1040.0 / peak) - 1000, sitk.sitkInt16), f"{work}/image.nii.gz")
                maps[side] = segment(Path(work, "image.nii.gz"), "total")
            maps[side].CopyInformation(image)
        grid = sitk.Image(images["moving"].GetSize(), sitk.sitkUInt16) + 1
        grid.CopyInformation(images["moving"])
        transform = start(out, case)
        maps["fixed"] *= sitk.Resample(grid, images["fixed"], transform, sitk.sitkNearestNeighbor, 0)
        for side, found in maps.items():
            sitk.WriteImage(found, str(out / case / f"{side}_labels.nii.gz"), True)
            print(case, side, len(np.unique(sitk.GetArrayViewFromImage(found))) - 1, "labels", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        labels(Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
    elif sys.argv[1] == "--pool":
        for case in json.loads(Path(__file__).with_name("source.json").read_text())["files"]:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        from unrar.cffi import rarfile
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from fetch import download_file
        raw, out = Path(sys.argv[1]), Path(sys.argv[2])
        info = json.loads(Path(__file__).with_name("dataset.json").read_text())
        wanted = set(sys.argv[3:] or info["cases"] + info["development"])
        source = json.loads(Path(__file__).with_name("source.json").read_text())
        path = download_file(raw / "Head-Neck-CBCT-CT.rar", source["archive"]["url"], source["archive"]["md5"])
        archive = rarfile.RarFile(str(path))
        for item in archive.namelist():
            match = re.fullmatch(r"Head-Neck-CBCT-CT/(ct|cbct)/(\d+)\.nii\.gz", item)
            if match and f"case{int(match[2]):03d}" in wanted:
                case = f"case{int(match[2]):03d}"
                pin = source["files"][case][match[1]]
                data = archive.read(item)
                if item != pin["member"] or len(data) != pin["size"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
                    raise ValueError(f"HNCBCTCT source member differs from pin: {item}")
                folder = out / case
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{match[1]}.nii.gz").write_bytes(data)
