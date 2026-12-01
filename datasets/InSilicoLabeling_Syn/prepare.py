"""In silico labeling (Christiansen et al., Cell 2018): one folder a well, the middle plane of its transmitted-light
z-stack (the source) and its nucleus fluorescence (the target), from the paper's data in Google Cloud Storage
(gs://in-silico-labeling/paper_data, CC BY 4.0, no account).

    python prepare.py --pin [CASE ...]        source.json from the bucket's object listing
    python prepare.py --pool OUT              one empty folder a training well, for fidopt draw --development
    python prepare.py RAW OUT [CASE ...]      the cases named, by default the descriptor's test and development cases

The data come as the provider's train and test sets of single-channel PNGs (train_single_channel_images,
test_single_channel_images), one file a channel and plane of a well: <lab>/<condition>/lab-...,well-<well>,....png. A
case is a well, named <condition>_<well>: the test cases are the provider's 17 test wells, the development cases come
from its 119 training wells. Each file is read at the object generation source.json pins (for another well, the one
the bucket lists) and checked against its MD5, and kept in RAW under its name in the bucket.

- transmitted.nii.gz, the source: z_depth-6, the middle of the well's 13 transmitted-light planes (bright field,
  phase contrast or DIC by condition), 16-bit grey, as delivered;
- nucleus.nii.gz, the target: the nucleus stain's maximum projection over z (DAPI_CONFOCAL, or DAPI_WIDEFIELD for the
  Rubin lab's condition), kind ORIGINAL, 16-bit grey, as delivered;
- mask.nii.gz: the whole field.

The PNGs carry no pixel size: the spacing is 1 and the unit the pixel. The two images must have one size. Needs
SimpleITK, numpy and requests.
"""
import base64
import hashlib
import json
import re
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

BUCKET = "in-silico-labeling"
SETS = ("test_single_channel_images", "train_single_channel_images")
NAME = re.compile(r"paper_data/(?P<set>[a-z_]+)/(?P<lab>[^/]+)/(?P<condition>[^/]+)/lab-[^,]+,condition-[^,]+,acquisition_date,"
                  r"year-\d+,month-\d+,day-\d+,well-(?P<well>[A-Za-z0-9]+),(?P<rest>.*)\.png")
here = Path(__file__).parent
SOURCE = here / "source.json"
session = _session()


def objects(prefix: str):
    token = None
    while True:
        query = {"prefix": prefix, "fields": "items(name,generation,md5Hash,size),nextPageToken", **({"pageToken": token} if token else {})}
        reply = session.get(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o", params=query, timeout=300)
        reply.raise_for_status()
        yield from reply.json().get("items", [])
        token = reply.json().get("nextPageToken")
        if not token:
            return


def role(rest: str) -> str | None:
    if rest.startswith("z_depth-6,channel,") and rest.endswith("is_mask-false,kind,value-ORIGINAL"):
        return "transmitted"
    if re.fullmatch(r"depth_computation,value-MAXPROJECT,channel,value-DAPI_(CONFOCAL|WIDEFIELD),is_mask-false,kind,value-ORIGINAL", rest):
        return "nucleus"
    return None


def wells(kind: str) -> dict:
    """The wells of the provider's test or train set: case -> {role: object}."""
    out = {}
    for item in objects(f"paper_data/{SETS[kind == 'train']}/"):
        m = NAME.fullmatch(item["name"])
        if m and role(m["rest"]):
            out.setdefault(f"{m['condition']}_{m['well']}", {})[role(m["rest"])] = item
    assert all(len(files) == 2 for files in out.values()), "a well lacks its plane or its nucleus image"
    return out


def names(args: list[str]) -> list[str]:
    info = json.loads((here / "dataset.json").read_text())
    return args or info["cases"] + info["development"]


def fetch(raw: Path, item: dict) -> Path:
    path = raw / item["name"]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(item['name'])}?generation={item['generation']}"
        reply = session.get(url, timeout=600)
        reply.raise_for_status()
        path.write_bytes(reply.content)
    if base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode() != item["md5Hash"]:
        raise SystemExit(f"{item['name']}: not the file pinned")
    return path


if sys.argv[1] == "--pin":
    found = {**wells("train"), **wells("test")}
    pins = {case: {r: {k: found[case][r][k] for k in ("name", "generation", "md5Hash", "size")} for r in found[case]} for case in names(sys.argv[2:])}
    SOURCE.write_text(json.dumps(pins, indent=1) + "\n")
elif sys.argv[1] == "--pool":
    for case in wells("train"):
        (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
else:
    raw, out, pins, listed = Path(sys.argv[1]), Path(sys.argv[2]), json.loads(SOURCE.read_text()), {}
    for case in names(sys.argv[3:]):
        if case not in pins:  # not pinned: its objects as the bucket lists them, generation and MD5
            listed = listed or wells("train")
            pins[case] = listed[case]
        images = {r: sitk.ReadImage(str(fetch(raw, item))) for r, item in pins[case].items()}
        source, target = images["transmitted"], images["nucleus"]
        assert source.GetSize() == target.GetSize() and source.GetNumberOfComponentsPerPixel() == target.GetNumberOfComponentsPerPixel() == 1, case
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for image, name in ((source, "transmitted"), (target, "nucleus")):
            image.SetSpacing((1.0, 1.0)), image.SetOrigin((0.0, 0.0))
            sitk.WriteImage(image, str(folder / f"{name}.nii.gz"), True)
        mask = sitk.Image(source.GetSize(), sitk.sitkUInt8) + 1
        mask.CopyInformation(source)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        print(case, source.GetSize(), source.GetPixelIDTypeAsString(), flush=True)
