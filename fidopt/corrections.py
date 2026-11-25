"""The corrections readers propose to a reference: pull requests on the corpus's dataset on Hugging Face,
fideus-labs/fidopt, each opened on the site under its reader's own account (web/scout.js), read here with yours.

    fidopt corrections                   the open correction pull requests, one line each
    fidopt corrections --apply PR FILE   a pull request's retouch or mask as an image on its case's grid

A pull request adds one folder, corrections/<dataset>/<case>/<id>/: correction.json (the dataset, the case, the
structure, the kind: retouch, mask or file; the remark of KonfAI Scout it answers, the reader's note and Hugging Face
name, the files beside it) and the correction itself. A retouch is a region of a segmentation's reference drawn again
on the workbench (web/bench.js), a mask is where a reader marked a synthesis's target off its source: each as the
workbench holds it, <kind>.json where the region sits and <kind>.bin its labels, 16 bits a voxel. A file is what the
reader made in their own tool, sent as it is. ``--apply`` puts a region back in its place: the reference with the
retouch in it, or the mask on the source's grid.

That file is not the reference yet. Accepting a correction is merging its pull request on Hugging Face and versioning the
new reference in the corpus; the scores that follow are the corpus's to rescore. A pull request closed without merging
is a correction not accepted, and says why.
"""
import json
import re
from pathlib import Path, PurePosixPath

import numpy as np

from .corpus import results

REPO = "fideus-labs/fidopt"  # the corpus's dataset on Hugging Face
ADDED = re.compile(r"^\+\+\+ b/(corrections/\S+/correction\.json)$", re.M)  # a correction a diff adds


def _pulls():
    """The corpus's open pull requests, the latest first."""
    from huggingface_hub import HfApi
    return HfApi().get_repo_discussions(REPO, discussion_type="pull_request", discussion_status="open", repo_type="dataset")


def _diff(number: int) -> str:
    from huggingface_hub import HfApi
    return HfApi().get_discussion_details(REPO, number, repo_type="dataset").diff or ""


def _download(number: int, path: str) -> Path:
    """A file of a pull request, at its own revision."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=f"refs/pr/{number}"))


def folders(diff: str) -> list[str]:
    """The folders of the corrections a pull request's diff adds, corrections/<dataset>/<case>/<id>."""
    return sorted({str(PurePosixPath(path).parent) for path in ADDED.findall(diff)})


def listed() -> list[dict]:
    """The open pull requests that add a correction, the first one first."""
    found = []
    for pull in _pulls():
        added = folders(_diff(pull.num))
        if added:
            found.append({"pr": pull.num, "title": pull.title, "by": pull.author, "at": pull.created_at.isoformat(),
                          "corrections": added, "url": pull.url})
    return found[::-1]


def apply(number: int, to: Path, truth: Path | None = None) -> Path:
    """A pull request's retouch or mask as an image on its case's grid, at ``to``. A retouch is put in the reference
    the report names (``truth``: another file, for a report made without its reference)."""
    import SimpleITK as sitk
    from konfai_scout import InspectionCase

    from .site import keyed

    added = folders(_diff(number))
    if len(added) != 1:
        raise SystemExit(f"pull request {number} adds {len(added)} corrections: one is put in place at a time")
    said = json.loads(_download(number, f"{added[0]}/correction.json").read_text())
    kind = said.get("kind")
    if kind not in ("retouch", "mask") or f"{kind}.bin" not in said.get("files", []):
        raise SystemExit(f"pull request {number} holds no region drawn on the workbench (a {kind}): nothing to put back in place")
    head = json.loads(_download(number, f"{added[0]}/{kind}.json").read_text())
    drawn = np.frombuffer(_download(number, f"{added[0]}/{kind}.bin").read_bytes(), "<u2").reshape(head["shape"])  # 16 bits a voxel, as the workbench holds them
    folder = next((f.parent for f in results().glob("*/*/*.scout/*/report.json") if keyed(f.parent) == head["key"]), None)
    if not folder:
        raise SystemExit(f"pull request {number} was drawn on a result whose report is no longer in {results()}")
    described = json.loads((folder / "report.json").read_text())["case"]
    paths = {role: entry["path"] for role, entry in described["inputs"].items()}
    retouch = kind == "retouch"
    if retouch and not (truth or paths.get("truth")):
        raise SystemExit(f"the report of pull request {number}'s result names no reference: give it with --truth")
    role = "truth" if retouch else "source"
    case = InspectionCase.from_dict({"task": described["task"], "name": said["case"], "inputs": {**paths, **({"truth": str(truth)} if truth else {})}})
    grid = case.volume(role).grid
    whole = case.volume(role).region((0, 0, 0), grid.size_zyx)[0].copy() if retouch else np.zeros(grid.size_zyx, np.uint8)  # the reference keeps its own type
    place = tuple(slice(start, start + side) for start, side in zip(head["start"], head["shape"]))
    if whole[place].shape != drawn.shape:
        raise SystemExit(f"pull request {number} does not fit its case: a region of {head['shape']} at {head['start']} in an image of {list(grid.size_zyx)}")
    whole[place] = drawn.astype(whole.dtype)
    image = sitk.GetImageFromArray(whole)
    image.SetSpacing([float(v) for v in grid.spacing_xyz])
    image.SetOrigin([float(v) for v in grid.origin_xyz])
    image.SetDirection([float(v) for v in np.asarray(grid.direction_xyz).ravel()])
    sitk.WriteImage(image, str(to), useCompression=True)
    return to
