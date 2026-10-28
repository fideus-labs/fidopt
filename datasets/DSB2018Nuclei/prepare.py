"""The 2018 Data Science Bowl's nuclei (BBBC038v1): one folder an experiment, one image of it with every nucleus drawn
by hand, from the Broad Bioimage Benchmark Collection (https://bbbc.broadinstitute.org/BBBC038).

    python prepare.py --pin                   writes source.json from the collection's zips and solution files
    python prepare.py --pool OUT [--training] one empty folder a test case (or a development one), for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

SOURCE is the folder that holds the collection's files, local or at its URL (https://data.broadinstitute.org/bbbc/BBBC038):
stage2_test_final.zip and stage2_solution_final.csv for a test case, stage1_test.zip and stage1_solution.csv or
stage1_train.zip and stage1_train_labels.csv for a development case. Only the images asked for are read from a zip (by
range requests from the URL); the CSVs are read whole. The files carry no version: the SHA-256 of each CSV and of each
image read is pinned in source.json, and a file that changed stops the script.

The images are crops of fields, several from one experiment, and the collection does not say which image comes from
which experiment. Its metadata.xlsx (Supplementary Table S1 of Caicedo et al. 2019) gives each experiment's split, image
count, crop size and stain; an image's size and whether it is grey (red, green and blue equal) tell the experiments
apart where no other experiment of the split shares them (GROUPS). A case is one such group: one experiment, or several
that cannot be told apart, taken as one. --pin checks that each group holds the number of images the table gives it.
The image of a case is the first of its group in the order of sha256("2026:DSB2018Nuclei:<case>:<ImageId>"). For each
case:

- image.nii.gz: the image as stored (a PNG), red, green and blue, its alpha channel (255 everywhere) left out; the
  files give no pixel size, so its spacing is 1.
- labels.nii.gz: the nuclei of the solution file (run-length encoded, pixels numbered from 1 down each column), every
  nucleus 1.

Needs SimpleITK, numpy and Pillow, and requests for the URL.
"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch

URL = "https://data.broadinstitute.org/bbbc/BBBC038"
HERE = Path(__file__).parent
SOURCE = HERE / "source.json"
SPLITS = {"stage2": ("stage2_test_final.zip", "stage2_solution_final.csv", "Private"),
          "stage1_test": ("stage1_test.zip", "stage1_solution.csv", "Public"),
          "stage1_train": ("stage1_train.zip", "stage1_train_labels.csv", None)}
#: case -> split, the sizes (width, height) of its images, grey or colour (None: either), and the images metadata.xlsx
#: gives its experiments. The test cases are the 15 experiments of the second stage in 10 groups; the development cases
#: are the first stage's experiments that share no image size and colour with an experiment of the second stage.
GROUPS = {
    "michesonn_annedm_fraunhofer": ("stage2", [(694, 520)], True, 40),  # p_17_forum_michesonn, p_17annedm, p_17Fraunhofer carp, koi, trout
    "marinaccio": ("stage2", [(320, 256)], False, 16),  # p_17Marinaccio, mouse bone marrow
    "moscow": ("stage2", [(360, 360)], True, 16),  # p_17Moscow, HEK293
    "nelson_frias": ("stage2", [(512, 512)], True, 10),  # p_17_forum_nelson_diff, p_17frias
    "montel": ("stage2", [(574, 574)], True, 8),  # p_17_forum_montel, mouse tissue
    "ure_pig": ("stage2", [(256, 256)], True, 4),  # p_16ure_pig, pig urethral epithelium
    "florian": ("stage2", [(694, 205), (694, 206)], True, 4),  # p_17_forum_florian
    "cham": ("stage2", [(345, 364)], True, 1),  # p_17_forum_cham, mouse tissue
    "fraunhofer_sturgeon": ("stage2", [(376, 348)], True, 1),  # p_17Fraunhofer_sturgeon
    "cc0_public_set1": ("stage2", [(231, 228), (411, 448), (337, 248), (556, 994), (340, 299), (346, 553)], None, 6),  # p_18_cc0_public_set1
    "jager": ("stage1_test", [(640, 512)], True, 8),  # p_15jager, human brain tissue
    "mito": ("stage1_test", [(347, 260)], True, 4),  # p_07mito, human iPS-derived oligodendrocytes
    "isbi": ("stage1_train", [(1024, 1024)], True, 16),  # p_14ISBI, human cervical cells
    "keller": ("stage1_train", [(1272, 603)], True, 6),  # p_17Keller, Drosophila embryo
    "stachler_bw": ("stage1_train", [(320, 256)], True, 4),  # p_15Stachler_bw, human oesophagus
    "eggert_bbbc022": ("stage1_train", [(696, 520)], True, 92),  # p_06Eggert (49) and bbbc022, U2OS (43)
}


def read(where: str, name: str) -> bytes:
    if where.startswith(("http://", "https://")):
        reply = fetch._session().get(f"{where}/{name}", timeout=600)
        reply.raise_for_status()
        return reply.content
    return Path(where, name).read_bytes()


def runs(text: bytes, usage: str | None) -> dict[str, list[str]]:
    """Each image's run-length encoded nuclei in a solution file, of the usage asked (the scored ones)."""
    found = {}
    for row in csv.DictReader(io.StringIO(text.decode())):
        if usage is None or row["Usage"] == usage:
            found.setdefault(row["ImageId"], []).append(row["EncodedPixels"])
    return found


def decode(encoded: list[str], height: int, width: int) -> np.ndarray:
    """The nuclei as one mask: Kaggle's run-length code numbers the pixels from 1, down each column."""
    flat = np.zeros(height * width, bool)
    for line in encoded:
        numbers = list(map(int, line.split()))
        for start, length in zip(numbers[::2], numbers[1::2]):
            flat[start - 1:start - 1 + length] = True
    return flat.reshape(width, height).T


def picture(data: bytes) -> np.ndarray:
    """The image's red, green and blue, an alpha channel checked constant and left out."""
    array = np.array(Image.open(io.BytesIO(data)))
    assert array.ndim == 3 and array.shape[2] in (3, 4) and array.dtype == np.uint8, array.shape
    assert array.shape[2] == 3 or (array[..., 3] == 255).all(), "an alpha channel that is not constant"
    return array[..., :3]


def pin() -> None:
    pinned, archives = {"files": {}}, {}
    for split, (archive, solution, usage) in SPLITS.items():
        text = read(URL, solution)
        pinned["files"][solution] = hashlib.sha256(text).hexdigest()
        encoded, files = runs(text, usage), fetch.open_zip(f"{URL}/{archive}")
        seen = {}  # image -> (width, height), grey, sha256
        for image in encoded:
            data = files.read(f"{image}/images/{image}.png")
            rgb = picture(data)
            seen[image] = (rgb.shape[1], rgb.shape[0]), bool((rgb == rgb[..., :1]).all()), hashlib.sha256(data).hexdigest()
        archives[split] = (encoded, files, seen)
    for case, (split, sizes, grey, count) in GROUPS.items():
        encoded, files, seen = archives[split]
        group = {i: sha for i, (size, gray, sha) in seen.items() if size in sizes and grey in (None, gray)}
        assert len(group) == count, f"{case}: {len(group)} images where metadata.xlsx gives {count}"
        image = min(group, key=lambda i: hashlib.sha256(f"2026:DSB2018Nuclei:{case}:{i}".encode()).hexdigest())
        if split == "stage1_train":  # the run-length code read as the provider's own masks, one PNG a nucleus
            masks = [np.array(Image.open(io.BytesIO(files.read(n)))) > 0 for n in files.namelist() if n.startswith(f"{image}/masks/") and n.endswith(".png")]
            assert (np.any(masks, axis=0) == decode(encoded[image], *masks[0].shape)).all(), f"{case}: the code does not read as the masks"
        pinned[case] = {"split": split, "image": image, "sha256": group[image], "of": count}
        print(case, pinned[case], flush=True)
    SOURCE.write_text(json.dumps(pinned, indent=1) + "\n")


def main() -> None:
    if sys.argv[1] == "--pin":
        return pin()
    pins = json.loads(SOURCE.read_text())
    if sys.argv[1] == "--pool":
        for case, (split, *_) in GROUPS.items():
            if (split == "stage2") != ("--training" in sys.argv):
                (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1].rstrip("/"), Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    solutions = {}
    for case in sys.argv[3:] or info["cases"] + info["development"]:
        pin_ = pins[case]
        archive, solution, usage = SPLITS[pin_["split"]]
        if solution not in solutions:
            text = read(source, solution)
            if hashlib.sha256(text).hexdigest() != pins["files"][solution]:
                raise SystemExit(f"{solution}: not the file pinned in source.json")
            solutions[solution] = runs(text, usage)
        data = fetch.open_zip(f"{source}/{archive}").read(f"{pin_['image']}/images/{pin_['image']}.png")
        if hashlib.sha256(data).hexdigest() != pin_["sha256"]:
            raise SystemExit(f"{case}: not the image pinned in source.json")
        rgb = picture(data)
        nuclei = decode(solutions[solution][pin_["image"]], *rgb.shape[:2])
        assert nuclei.any(), case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(rgb, isVector=True)
        labels = sitk.GetImageFromArray(nuclei.astype(np.uint8))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, pin_["split"], pin_["image"][:12], rgb.shape[:2], f"{len(solutions[solution][pin_['image']])} nuclei, {nuclei.mean():.0%} of the image", flush=True)


if __name__ == "__main__":
    main()
