"""The corrections readers propose to a reference: pull requests on the corpus repository of the dataset's licence on
Hugging Face (corpus.CORPORA), each opened on the site under its reader's own account (web/scout.js), read here with
yours. A region drawn on the workbench is of an openly licensed dataset, the only ones whose results the site shows:
``--apply`` reads it from fideus-labs/fidopt.

    fidopt corrections                   the open correction pull requests, one line each
    fidopt corrections --apply PR FILE   a pull request's retouch or mask as an image on its case's grid

A pull request adds one folder, corrections/<dataset>/<case>/<id>/: correction.json (the dataset, the case, the
structure, the kind: retouch, mask or file; the remark of KonfAI Scout it answers, the reader's note and Hugging Face
name, the files beside it, and for a drawn one ``base``, the revision of the published results whose region the reader
drew on) and the correction itself. A retouch is a region of a segmentation's reference drawn again on the workbench
(web/bench.js), a mask is where a reader marked a synthesis's target off its source: each as the workbench holds it,
<kind>.json where the region sits and <kind>.bin its labels, 16 bits a voxel. A file is what the reader made in their
own tool, sent as it is. ``--apply`` puts a region back in its place: into the reference, the voxels the reader changed
against the region they drew on (a correction accepted since keeps its own), or the mask on the source's grid.

A pull request is a reader's: what it holds is read as data and checked before it is used, every file of it at the one
commit its branch pointed at when it was read. That file is not the reference yet. Accepting a correction is merging
its pull request on Hugging Face and versioning the new reference in the corpus; the scores that follow are the
corpus's to rescore. A pull request closed without merging is a correction not accepted, and says why.
"""
import gzip
import json
import re
import sys
from pathlib import Path, PurePosixPath

import numpy as np

from . import published, store
from .corpus import CORPORA, results

REPO = CORPORA["open"]  # the corpus of the open datasets, the only ones drawn on the workbench
ADDED = re.compile(r"^\+\+\+ b/(corrections/\S+/correction\.json)$", re.M)  # a correction a diff adds
COMMIT = re.compile(r"[0-9a-f]{40}")  # a revision on the hub


def _pulls(repository: str):
    """A corpus repository's open pull requests, the latest first."""
    from huggingface_hub import HfApi
    return HfApi().get_repo_discussions(repository, discussion_type="pull_request", discussion_status="open", repo_type="dataset")


def _diff(repository: str, number: int) -> str:
    from huggingface_hub import HfApi
    return HfApi().get_discussion_details(repository, number, repo_type="dataset").diff or ""


def _head(number: int) -> str:
    """The commit a pull request's branch (refs/pr/<number>) points at now."""
    from huggingface_hub import HfApi
    refs = HfApi().list_repo_refs(REPO, repo_type="dataset", include_pull_requests=True)
    found = next((ref.target_commit for ref in refs.pull_requests or [] if ref.ref == f"refs/pr/{number}"), None)
    if not found:
        raise SystemExit(f"pull request {number} has no branch on {REPO}")
    return found


def _download(at: str, path: str) -> Path:
    """A file of the corpus's dataset at the commit ``at``."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO, path, repo_type="dataset", revision=at))


def _region_at(at: str, key: str, remark: str) -> bytes | None:
    """The region the workbench showed for a remark on the result ``key``, as the published results held it at the
    revision ``at`` (scout_readers.py wrote it, judge/<remark>.region beside the result's report); None where none is."""
    from huggingface_hub import HfApi, hf_hub_download

    from .site import keyed
    for name in HfApi().list_repo_files(published.REPOS["open"], repo_type="dataset", revision=at):
        path = PurePosixPath(name)
        if path.parts[0] == "scout" and path.parent.name == "judge" and path.name == f"{remark}.region" and keyed(Path(*path.parent.parent.parts)) == key:
            return Path(hf_hub_download(published.REPOS["open"], name, repo_type="dataset", revision=at)).read_bytes()
    return None


def _shown(region: bytes) -> tuple[dict, np.ndarray]:
    """A region as scout_readers.py keeps it: its header, and the reference's labels the workbench showed in it."""
    raw = gzip.decompress(region)
    size = int.from_bytes(raw[:4], "little")
    head = json.loads(raw[4:4 + size])
    n = int(np.prod(head["shape"]))
    return head, np.frombuffer(raw, "<u2", n, 4 + size + 2 * n * len(head["layers"])).reshape(head["shape"])


def _report(key: str) -> Path:
    """The folder of the report on the result ``key``: this machine's, then the published ones, as the site reads them."""
    from .site import keyed
    roots = [root for root in (results(), published.reports()) if root]
    folder = next((f.parent for root in roots for f in sorted(root.glob("*/*/*.scout/*/report.json")) if keyed(f.parent) == key), None)
    if not folder:
        raise SystemExit(f"no report on the result it was drawn on, neither in {results()} nor among the published reports of {published.REPOS['open']}")
    return folder


def folders(diff: str) -> list[str]:
    """The folders of the corrections a pull request's diff adds, corrections/<dataset>/<case>/<id>."""
    return sorted({str(PurePosixPath(path).parent) for path in ADDED.findall(diff)})


def listed() -> list[dict]:
    """The open pull requests that add a correction, of each corpus repository, the first one of each first."""
    found = []
    for repository in CORPORA.values():
        mine = []
        try:
            for pull in _pulls(repository):
                added = folders(_diff(repository, pull.num))
                if added:
                    mine.append({"repository": repository, "pr": pull.num, "title": pull.title, "by": pull.author,
                                 "at": pull.created_at.isoformat(), "corrections": added, "url": pull.url})
        except Exception as error:  # the network, an account that cannot read it: said, never taken for none
            print(f"fidopt: the corrections of {repository} could not be read ({type(error).__name__})", file=sys.stderr)
            continue
        found += mine[::-1]
    return found


def apply(number: int, to: Path, truth: Path | None = None) -> Path:
    """A pull request's retouch or mask as an image on its case's grid, at ``to``. A retouch is put in the reference
    the report names (``truth``: another file, for a report made without its reference): the voxels the reader changed
    against the region they drew on, at the revision correction.json gives as its ``base``; the others stay as the
    reference holds them now."""
    import SimpleITK as sitk

    from huggingface_hub.errors import HfHubHTTPError
    try:
        added = folders(_diff(REPO, number))
    except HfHubHTTPError as error:  # no such pull request: said, not a traceback
        raise SystemExit(f"no pull request {number} on {REPO} could be read ({error.response.status_code if error.response is not None else error}): "
                         "fidopt corrections lists those open") from None
    if len(added) != 1:
        raise SystemExit(f"pull request {number} adds {len(added)} corrections: one is put in place at a time")
    at = _head(number)  # every file at one commit: a branch that moves meanwhile does not mix two of its states
    said = json.loads(_download(at, f"{added[0]}/correction.json").read_text())
    kind = said.get("kind") if isinstance(said, dict) else None
    if kind not in ("retouch", "mask") or not isinstance(said.get("files"), list) or f"{kind}.bin" not in said["files"]:
        raise SystemExit(f"pull request {number} holds no region drawn on the workbench (a {kind}): nothing to put back in place")
    retouch = kind == "retouch"
    if retouch and not COMMIT.fullmatch(str(said.get("base"))):
        raise SystemExit(f"pull request {number} does not say which region its retouch was drawn on (no base revision): "
                         "what the reader changed cannot be told from what they left, and nothing is put in place")
    head = json.loads(_download(at, f"{added[0]}/{kind}.json").read_text())
    start, shape = head.get("start"), head.get("shape")
    three = lambda v: isinstance(v, list) and len(v) == 3 and all(type(x) is int for x in v)
    if not (three(start) and three(shape) and min(start) >= 0 and min(shape) > 0 and isinstance(head.get("key"), str) and isinstance(head.get("remark"), str)):
        raise SystemExit(f"pull request {number}'s region is not one: its start {start} and shape {shape} must be three whole numbers, "
                         "the start from 0 and the shape above 0, and it must name its result and its remark")
    kept = _download(at, f"{added[0]}/{kind}.bin").read_bytes()
    if len(kept) != 2 * int(np.prod(shape)):
        raise SystemExit(f"pull request {number}'s {kind}.bin holds {len(kept)} bytes, not the {2 * int(np.prod(shape))} of a region of {shape}")
    drawn = np.frombuffer(kept, "<u2").reshape(shape)  # 16 bits a voxel, as the workbench holds them
    if retouch:  # the region the reader drew on, as the workbench showed it
        region = _region_at(said["base"], head["key"], head["remark"])
        if region is None:
            raise SystemExit(f"pull request {number} was drawn on a region the published results ({published.REPOS['open']}) do not hold at {said['base']}: "
                             "what the reader changed cannot be told, and nothing is put in place")
        was_at, was = _shown(region)
        if [was_at["start"], was_at["shape"]] != [start, shape]:
            raise SystemExit(f"pull request {number}'s region ({shape} at {start}) is not the one it was drawn on ({was_at['shape']} at {was_at['start']})")
    report = _report(head["key"])
    named = list(PurePosixPath(added[0]).parts[1:3])  # corrections/<dataset>/<case>/<id>, the case as its slug
    if [report.parent.name.removesuffix(".scout"), report.name.partition("--")[0]] != named \
            or [said.get("dataset"), str(said.get("case", "")).replace("/", "__")] != named:
        raise SystemExit(f"pull request {number} names {'/'.join(named)}, and its correction or the result it was drawn on another case: "
                         "nothing is put in place")
    described = json.loads((report / "report.json").read_text())["case"]
    # a published report names its files without their folders: the reference given with --truth stands for them, the
    # mask's source too, on the same grid
    paths = {role: entry["path"] for role, entry in described["inputs"].items() if Path(entry["path"]).is_file()}
    held = str(truth) if truth else paths.get("truth" if retouch else "source")
    if not held:
        raise SystemExit(f"the report of pull request {number}'s result names no {'reference' if retouch else 'source'} on this machine: "
                         "give the case's reference with --truth")
    held = store.read(held)  # the case's own grid
    whole = sitk.GetArrayFromImage(held) if retouch else np.zeros(sitk.GetArrayFromImage(held).shape, np.uint8)  # the reference keeps its own type
    size = list(whole.shape)
    if any(a + s > n for a, s, n in zip(start, shape, size)):
        raise SystemExit(f"pull request {number} does not fit its case: a region of {shape} at {start} in an image of {size}")
    if np.issubdtype(whole.dtype, np.integer) and int(drawn.max()) > np.iinfo(whole.dtype).max:
        raise SystemExit(f"pull request {number} draws the label {int(drawn.max())}, which a reference of {whole.dtype} cannot hold")
    place = whole[tuple(slice(a, a + s) for a, s in zip(start, shape))]  # a view: what is written in it is written in whole
    if retouch:
        changed = drawn != was
        place[changed] = drawn[changed].astype(whole.dtype)
    else:
        place[...] = drawn.astype(whole.dtype)
    image = sitk.GetImageFromArray(whole)
    image.CopyInformation(held)
    sitk.WriteImage(image, str(to), useCompression=True)
    return to
