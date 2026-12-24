"""The corrections readers propose to a reference: pull requests on the corpus repository of the dataset's license on
Hugging Face (corpus.CORPORA), each opened on the site under its reader's own account (web/contribute.js), read here with
yours.

    fidopt corrections                   the open correction pull requests, one line each
    fidopt corrections PULL_REQUEST      what the label maps of one change, structure by structure

A pull request adds one folder, corrections/<dataset>/<case>/<id>/: correction.json and the correction itself, the file
or files the reader made in their own tool, sent as they are (docs/review.md, "What the pull request holds").

A pull request is a reader's: what it holds is read as data and checked before it is used. That file is not the
reference yet. Accepting a correction is merging its pull request on Hugging Face and versioning the new reference in
the corpus; the scores that follow are the corpus's to rescore. A pull request closed without merging is a correction
not accepted, and says why.
"""
import json
import re
import sys
from pathlib import Path, PurePosixPath

import huggingface_hub
import numpy as np
import SimpleITK as sitk

from . import CORPORA, descriptor, present

ADDED = re.compile(r"^\+\+\+ b/(corrections/\S+/correction\.json)$", re.M)  # a correction a diff adds


def _pulls(repository: str):
    """A corpus repository's open pull requests, the latest first."""
    return huggingface_hub.HfApi().get_repo_discussions(repository, discussion_type="pull_request", discussion_status="open", repo_type="dataset")


def _diff(repository: str, number: int) -> str:
    """What a pull request changes: a file beside it, which its details in the API do not hold."""
    reply = huggingface_hub.get_session().get(f"{huggingface_hub.constants.ENDPOINT}/datasets/{repository}/discussions/{number}/files.diff",
                                              headers=huggingface_hub.utils.build_hf_headers(), timeout=60)
    reply.raise_for_status()
    return reply.text


def folders(diff: str) -> list[str]:
    """The folders of the corrections a pull request's diff adds, corrections/<dataset>/<case>/<id>."""
    return sorted({str(PurePosixPath(path).parent) for path in ADDED.findall(diff)})


#: The corpus repositories the last ``listed`` could not read
UNREAD: list[str] = []


def listed() -> list[dict]:
    """The open pull requests that add a correction, of each corpus repository, the first one of each first; a
    repository that cannot be read is said, and named in UNREAD."""
    found = []
    UNREAD.clear()
    for repository in CORPORA.values():
        mine = []
        try:
            for pull in _pulls(repository):
                added = folders(_diff(repository, pull.num))
                if added:
                    mine.append({"repository": repository, "pr": pull.num, "title": pull.title, "by": pull.author,
                                 "at": pull.created_at.isoformat(), "corrections": added, "url": pull.url})
        except Exception as error:  # the network (huggingface_hub 2 raises httpx2 errors, not OSError), an account that cannot read it: said, never taken for none
            UNREAD.append(repository)
            print(f"fidopt: the corrections of {repository} could not be read ({type(error).__name__})", file=sys.stderr)
            continue
        found += mine[::-1]
    return found


def changed(new: np.ndarray, old: np.ndarray, names: dict) -> list[str]:
    """What a corrected label map changes of the reference: for each structure (``names``, id to name) its voxels gained and
    lost, and the slices it leaves altogether, which a tool that exports badly empties without a word."""
    if (between := new[new % 1 != 0]).size:
        return [f"it holds {between[0]:.10g}, between two labels: it was interpolated, and is no label map"]
    said = []
    for value in sorted({*np.unique(new), *np.unique(old)} - {0}):
        now, was = new == value, old == value
        won, lost = int((now & ~was).sum()), int((was & ~now).sum())
        axes = tuple(range(1, old.ndim))
        left = np.flatnonzero(was.any(axes) & ~now.any(axes)).tolist() if old.ndim == 3 else []
        if won or lost:
            said.append(f"{names.get(f'{value:.10g}', f'{value:.10g}, no label of the dataset')}: +{won:,} -{lost:,} voxels, of {int(was.sum()):,}"
                        + (f"; gone from slice{'s' * (len(left) > 1)} {', '.join(map(str, left))} (the first is 0)" if left else ""))
    return said or ["no voxel differs from the reference"]


def against(path, dataset: str, name: str, what: str) -> list[str] | None:
    """What the corrected label map at ``path`` changes of the reference it replaces, or why it cannot replace it, the case
    on this machine (fidopt get DATASET --test); None for landmarks, a mask or a target, which it does not read."""
    from .. import store
    from . import fields
    case = present(dataset, [name])[0]
    reference = {"labels": case.truth_labels, **dict(zip(("fixed_labels", "moving_labels"), case.labels or ()))}.get(what)
    if not reference:
        return None
    try:
        new, old = store.read(path, None), store.read(reference, None)
    except ValueError as error:
        return [str(error)]
    except RuntimeError:
        return [f"{Path(path).name} cannot be read as an image"]
    if old.GetDimension() == 2 and new.GetDimension() == 3 and new.GetSize()[2] == 1:  # a 2D map a tool wrote as one slice
        new = new[:, :, 0]
    if new.GetDimension() == old.GetDimension() == 3:  # the same voxels whatever way a tool stores its axes, as the site takes them
        new = sitk.DICOMOrient(new, sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(old.GetDirection()))
    return [off] if (off := fields.off_grid(new, old, Path(path).name)) else changed(
        *(sitk.GetArrayFromImage(image) for image in (new, old)), descriptor(dataset)["truth"]["labels"])


def compare(address: str) -> list[str]:
    """What each correction of this pull request changes, its files read at the pull request's head, beside the case on
    this machine (fidopt get DATASET --test). Landmarks, a mask, a target and an archive are for its reviewer's eyes."""
    if not (found := re.fullmatch(r"(?:https://huggingface\.co/datasets/)?([\w.-]+/[\w.-]+)/discussions/(\d+)/?(?:#.*)?", address)):
        raise SystemExit(f"{address}: not the address of a pull request, https://huggingface.co/datasets/<repository>/discussions/<number>")
    repository, number = found[1], int(found[2])
    fetch = lambda path: Path(huggingface_hub.hf_hub_download(repository, path, repo_type="dataset", revision=f"refs/pr/{number}"))
    try:
        added = folders(_diff(repository, number))
    except Exception as error:  # no such pull request, the network: huggingface_hub 2 raises httpx2 errors, not OSError
        raise SystemExit(f"{address} could not be read: {error}") from None
    if not added:
        raise SystemExit(f"{address} adds no correction")
    out = []
    for folder in added:
        said = json.loads(fetch(f"{folder}/correction.json").read_text())
        out.append(f"{said['dataset']}, case {said['case']}, {said['what']}: {said.get('note', '')}")
        for name in said["files"]:
            lines = None if name.endswith(".zip") or "labels" not in said["what"] else against(fetch(f"{folder}/{PurePosixPath(name).name}"), said["dataset"], said["case"], said["what"])
            out += [f"  to look at: {name}"] if lines is None else [f"  {line}" for line in lines]
    return out
