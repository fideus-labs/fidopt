"""NuInsSeg, H&E patches of 31 human and mouse organs with every nucleus outlined by hand: one folder a whole slide,
one patch of it, from Zenodo record 10518968 (doi.org/10.5281/zenodo.10518968).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --pin                writes source.json from the record's zip

The record's NuInsSeg.zip (1,627,427,342 bytes, md5 08f9a33e23e983d82ee93aa58e69d095) is read at its URL, without an
account: only the members of the cases asked for, by range requests, and nothing is written to RAW. The record's MD5
covers the whole zip, so the SHA-256 of every member read is pinned in source.json and a member that changed stops the
script. The pool is the 24 cases of source.json.

The deposit has one folder an organ, each organ one whole slide (the authors' README: 31 slides for 31 organs). A case
is a human slide, named after its folder (human_liver), or "mouse" for the eight mouse slides together: they come from
mice of one study whose organs the deposit does not tell apart by animal. The patch of a case is the first of its
patches in the order of sha256("2026:NuInsSeg:<case>:<folder>/<file>"). For each case:

- image.nii.gz: the patch as stored (tissue images/*.png), 512 x 512 pixels in colour, red, green and blue; the files
  give no pixel size, so its spacing is 1.
- labels.nii.gz: the provider's label map (label masks/*.tif, one number a nucleus) made semantic: every nucleus 1.
- ignore.nii.gz: the provider's ambiguous areas (vague areas/mask binary/*.png), 1 where no deterministic outline
  could be drawn; taken out of truth and prediction before scoring, never given to methods.

Needs SimpleITK, numpy, Pillow and requests.
"""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import open_zip

URL = "https://zenodo.org/records/10518968/files/NuInsSeg.zip"
HERE = Path(__file__).parent
SOURCE = HERE / "source.json"
ROLES = {"image": "tissue images/{}.png", "labels": "label masks/{}.tif", "ignore": "vague areas/mask binary/{}.png"}


def case_of(folder: str) -> str:
    return "mouse" if folder.startswith("mouse") else folder.replace(" ", "_")


def pin() -> None:
    files = open_zip(URL)
    patches = {}
    for name in files.namelist():
        folder, kind, file = (name.split("/") + ["", ""])[:3]
        if kind == "tissue images" and file.endswith(".png"):
            patches.setdefault(case_of(folder), []).append((folder, file[:-4]))
    pinned = {}
    for case, found in sorted(patches.items()):
        folder, stem = min(found, key=lambda p: hashlib.sha256(f"2026:NuInsSeg:{case}:{p[0]}/{p[1]}.png".encode()).hexdigest())
        pinned[case] = {"folder": folder, "patch": stem, "of": len(found)}
        for role, path in ROLES.items():
            pinned[case][role] = hashlib.sha256(files.read(f"{folder}/{path.format(stem)}")).hexdigest()
        print(case, pinned[case], flush=True)
    SOURCE.write_text(json.dumps(pinned, indent=1) + "\n")


def main() -> None:
    if sys.argv[1] == "--pin":
        return pin()
    pins = json.loads(SOURCE.read_text())
    if sys.argv[1] == "--pool":
        for case in pins:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    files, out = open_zip(URL), Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        pin_ = pins[case]

        def read(role: str) -> np.ndarray:
            data = files.read(f"{pin_['folder']}/{ROLES[role].format(pin_['patch'])}")
            if hashlib.sha256(data).hexdigest() != pin_[role]:
                raise SystemExit(f"{case} {role}: not the file pinned in source.json")
            return np.array(Image.open(io.BytesIO(data)))

        tissue, nuclei, vague = read("image"), read("labels"), read("ignore")
        assert tissue.shape == (512, 512, 3) and tissue.dtype == np.uint8, (case, tissue.shape)
        assert nuclei.shape == vague.shape == tissue.shape[:2] and (nuclei > 0).any(), case
        image = sitk.GetImageFromArray(tissue, isVector=True)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        for values, name in ((nuclei > 0, "labels"), (vague > 0, "ignore")):
            mask = sitk.GetImageFromArray(values.astype(np.uint8))
            mask.CopyInformation(image)
            sitk.WriteImage(mask, str(folder / f"{name}.nii.gz"), True)
        print(case, f"{pin_['folder']}/{pin_['patch']}:", f"{len(np.unique(nuclei)) - 1} nuclei,",
              f"{(nuclei > 0).mean():.0%} nucleus, {(vague > 0).mean():.1%} ambiguous", flush=True)


if __name__ == "__main__":
    main()
