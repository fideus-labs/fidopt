"""TSPO PET/MR in chronic pain (MGH, OpenNeuro ds007907), T1w to [11C]PBR28 PET: one folder a subject, from the
dataset's snapshot 1.0.2 on OpenNeuro (CC0), read file by file without an account.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

The pool is the snapshot's 147 subjects, as its participants.tsv lists them. Three files a subject are downloaded into
RAW, under the snapshot's own names (a file already in RAW is not downloaded again):

    sub-<id>/anat/sub-<id>_T1w.nii.gz    the T1w, which the provider coregistered to the PET and resampled onto its grid
    sub-<id>/pet/sub-<id>_pet.nii.gz     the static [11C]PBR28 PET of minutes 60 to 90 after the injection, in SUV
    sub-<id>/pet/sub-<id>_pet.json       its sidecar (units g/mL, one frame from 3600 s for 1800 s: checked here)

A case is a subject (sub-CBD007). The two images share one grid, 344 x 344 x 127 voxels of 2.09 x 2.09 x 2.03 mm with
the same header geometry (checked here), so nothing is resampled. In each case folder of OUT:

- T1w.nii.gz: the T1w as delivered, byte for byte.
- PET.nii.gz: the PET as delivered, byte for byte (SUV, float32).
- mask.nii.gz: the head where both images hold data: the T1w above Otsu's threshold, its largest connected part, the
  holes of each axial slice filled, where the PET is not 0. The provider set the air around the head and the face it
  removed to 0 in both images (where the T1w is 0, so is the PET, on the subjects built), but kept a few hundred to
  29,000 voxels of background noise on the subjects built, and the noise of the T1w's whole field around the head on
  one of them (sub-CLBP046): Otsu's threshold (37 to 41 on the T1w's scale) leaves it out, with the air of the sinuses
  and of the pharynx, open to the outside where the face was removed. The PET's 0 also leaves out the end slices of its
  axial field, where the T1w still reads the top of the head, and a few air spaces the provider set to 0.

No subject is dropped. Needs SimpleITK and numpy, and requests to read the files.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).resolve().parent
SNAPSHOT = "https://openneuro.org/crn/datasets/ds007907/snapshots/1.0.2/files/"


def fetch(raw: Path, relative: str) -> Path:
    path = raw / relative
    if not path.exists():
        remote = Remote(SNAPSHOT + relative.replace("/", ":"))  # OpenNeuro names a file by its path, ':' for '/'
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        part.write_bytes(remote.read(remote.size))
        part.rename(path)
    return path


def head(image: sitk.Image) -> sitk.Image:
    mask = sitk.RelabelComponent(sitk.ConnectedComponent(sitk.OtsuThreshold(image, 0, 1)), sortByObjectSize=True) == 1
    filled = sitk.JoinSeries([sitk.BinaryFillhole(mask[:, :, k]) for k in range(mask.GetSize()[2])])
    filled.CopyInformation(mask)
    return filled


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    info = json.loads((HERE / "dataset.json").read_text())
    for name in names or info["cases"] + info["development"]:
        files = {k: fetch(raw, f"{name}/{k}/{name}_{v}") for k, v in (("anat", "T1w.nii.gz"), ("pet", "pet.nii.gz"))}
        sidecar = json.loads(fetch(raw, f"{name}/pet/{name}_pet.json").read_text())
        assert sidecar["Units"] == "g/mL" and sidecar["FrameTimesStart"] == [3600] and sidecar["FrameDuration"] == [1800], name
        t1w, pet = (sitk.ReadImage(str(files[k])) for k in ("anat", "pet"))
        assert t1w.GetSize() == pet.GetSize() and np.allclose(t1w.GetOrigin(), pet.GetOrigin()), name
        assert np.allclose(t1w.GetSpacing(), pet.GetSpacing()) and np.allclose(t1w.GetDirection(), pet.GetDirection()), name
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(files["anat"], folder / "T1w.nii.gz")
        shutil.copyfile(files["pet"], folder / "PET.nii.gz")
        pet.CopyInformation(t1w)  # the same geometry, to the float digit
        mask = sitk.Cast(head(t1w) & (pet != 0), sitk.sitkUInt8)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        inside = sitk.GetArrayViewFromImage(pet)[sitk.GetArrayViewFromImage(mask) > 0]
        print(name, f"mask {inside.size * np.prod(pet.GetSpacing()) / 1e6:.2f} L, SUV in it: median {np.median(inside):.2f}, "
              f"99.9th percentile {np.percentile(inside, 99.9):.2f}, max {inside.max():.2f}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        remote = Remote(SNAPSHOT + "participants.tsv")
        for row in remote.read(remote.size).decode().splitlines()[1:]:
            (Path(sys.argv[2]) / row.split("\t")[0]).mkdir(parents=True, exist_ok=True)
        sys.exit()
    prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
