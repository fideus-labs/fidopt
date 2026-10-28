"""C-TRUS, the colon wall outlined on transabdominal ultrasound of patients with ulcerative colitis: one folder a patient,
from the authors' GitHub repository (github.com/wwu-mmll/c-trus at commit ad3ce4d), file by file.

    python prepare.py --pool OUT              one empty folder a patient, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

SOURCE is "github", each file then read at the pinned commit, or a local clone (original/<image>.jpg,
labels/<image>.jpg). Every file read is checked against the git blob hash source.json pins.

A case is a patient, patient_<nn> (1 to 13, the patient column of c-trus.csv), and its one image is source.json's: of
the patient's images in SonoCorpus's test list (splits/C-TRUS_test.txt, doi:10.5281/zenodo.22770825), those whose mask is
not empty and whose bytes no other image repeats, the first in the order of sha256("2026:CTRUS:<image>"). image.nii.gz is
the JPEG's grey pixels as stored; the files give no pixel size, so its spacing is 1. labels.nii.gz is the provider's mask,
a JPEG too, so a pixel is colon_wall (1) where it is above 127. Nothing else is changed.
Needs SimpleITK, numpy and Pillow, and requests for GitHub.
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
from fetch import _session

HERE = Path(__file__).parent
RAW = "https://raw.githubusercontent.com/wwu-mmll/c-trus/ad3ce4d4bbc4b89792f757c7aeb83f31f9a229bd/"


def main() -> None:
    pins = json.loads((HERE / "source.json").read_text())
    if sys.argv[1] == "--pool":
        for case in pins:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1], Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    session = _session()

    def read(case: str, role: str) -> bytes:
        path = f"{'original' if role == 'image' else 'labels'}/{pins[case]['file']}.jpg"
        if source == "github":
            reply = session.get(RAW + path, timeout=300)
            reply.raise_for_status()
            data = reply.content
        else:
            data = Path(source, path).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != pins[case][role]:
            raise SystemExit(f"{case} {path}: not the file pinned in source.json")
        return data

    for case in sys.argv[3:] or info["cases"] + info["development"]:
        picture = np.array(Image.open(io.BytesIO(read(case, "image"))).convert("L"))
        wall = np.array(Image.open(io.BytesIO(read(case, "labels"))).convert("L")) > 127
        assert wall.shape == picture.shape and wall.any(), case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(picture)
        labels = sitk.GetImageFromArray(wall.astype(np.uint8))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, pins[case]["file"], f"wall {wall.mean():.1%} of the image", flush=True)


if __name__ == "__main__":
    main()
