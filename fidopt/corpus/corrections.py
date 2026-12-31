"""The corrections readers propose to a reference: pull requests on the corpus repository of the dataset's license on
Hugging Face (corpus.CORPORA), each opened on the site under its reader's own account (web/contribute.js), read here with
yours.

    fidopt corrections                   the open correction pull requests, one line each
    fidopt corrections PULL_REQUEST      what the label maps of one change, structure by structure
    fidopt corrections PULL_REQUEST --accept    its files in the cases on this machine, their checksums recorded

A pull request adds one folder, corrections/<dataset>/<case>/<id>/: correction.json and the correction itself, the file
or files the reader made in their own tool, sent as they are (docs/review.md, "What the pull request holds").

A pull request is a reader's: what it holds is read as data and checked before it is used. That file is not the
reference yet. Accepting a correction is merging its pull request on Hugging Face and versioning the new reference in
the corpus (accept, then truth.py); the scores that follow are the corpus's to rescore. A pull request closed without merging is a correction
not accepted, and says why.
"""
import json
import re
import shutil
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath

import huggingface_hub
import numpy as np
import SimpleITK as sitk

from . import CORPORA, build, descriptor, fields, label_map_flaw, present, store, writable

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


def _given(path, old: sitk.Image) -> sitk.Image:
    """The corrected image at ``path`` on the very grid of the one it replaces, whatever way its tool stored its axes; a
    ValueError says why it cannot replace it."""
    try:
        new = store.read(path)
    except RuntimeError:
        raise ValueError(f"{Path(path).name} cannot be read as an image") from None
    if (count := new.GetNumberOfComponentsPerPixel()) != old.GetNumberOfComponentsPerPixel():
        raise ValueError(f"{Path(path).name} holds {count} values a pixel, a picture's colors say, for {old.GetNumberOfComponentsPerPixel()}")
    if old.GetDimension() == 2 and new.GetDimension() == 3 and new.GetSize()[2] == 1:  # a 2D map a tool wrote as one slice
        new = new[:, :, 0]
    if new.GetDimension() == old.GetDimension() == 3:  # the same voxels whatever way a tool stores its axes, as the site takes them
        new = sitk.DICOMOrient(new, sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(old.GetDirection()))
    if off := fields.off_grid(new, old, Path(path).name):
        raise ValueError(off)
    new.CopyInformation(old)
    return new


def against(path, dataset: str, name: str, what: str) -> list[str] | None:
    """What the corrected label map at ``path`` changes of the reference it replaces, or why it cannot replace it, the case
    on this machine (fidopt get DATASET --test); None for landmarks, a mask or a target, which it does not read."""
    case = present(dataset, [name])[0]
    reference = {"labels": case.truth_labels, **dict(zip(("fixed_labels", "moving_labels"), case.labels or ()))}.get(what)
    if not reference:
        return None
    old = store.read(reference)
    try:
        new = _given(path, old)
    except ValueError as error:
        return [str(error)]
    return changed(*(sitk.GetArrayFromImage(image) for image in (new, old)), descriptor(dataset)["truth"]["labels"])


def _sent(address: str) -> list[tuple[dict, Callable[[str], Path]]]:
    """The corrections a pull request adds, at its head: what each says, and what fetches one of its files."""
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
    sent = [(json.loads(fetch(f"{folder}/correction.json").read_text()), lambda name, folder=folder: fetch(f"{folder}/{PurePosixPath(name).name}"))
            for folder in added]
    for said, _ in sent:  # the names are a reader's: they lead to no folder but a case's own
        if any((name := PurePosixPath(said[key])).is_absolute() or ".." in name.parts for key in ("dataset", "case")):
            raise SystemExit(f"{address}: {said['dataset']}/{said['case']} is not the name of a case")
    return sent


def compare(address: str) -> list[str]:
    """What each correction of this pull request changes, its files read at the pull request's head, beside the case on
    this machine (fidopt get DATASET --test). Landmarks, a mask, a target and an archive are for its reviewer's eyes."""
    out = []
    for said, fetch in _sent(address):
        out.append(f"{said['dataset']}, case {said['case']}, {said['what']}: {said.get('note', '')}")
        for name in said["files"]:
            lines = None if name.endswith(".zip") or "labels" not in said["what"] else against(fetch(name), said["dataset"], said["case"], said["what"])
            out += [f"  to look at: {name}"] if lines is None else [f"  {line}" for line in lines]
    return out


def accept(address: str) -> list[str]:
    """Put each correction of this pull request in its case on this machine, and the case's checksums beside its local
    descriptor. A correction is made on the case as built, its landmarks in the world: no step of a build (a unit, a
    start) applies to it. Returns the cases, and what a person must look at in them."""
    out = []
    for said, fetch in _sent(address):
        dataset, what, case = said["dataset"], said["what"], present(said["dataset"], [said["case"]])[0]
        holder, split = descriptor(dataset).get("from", {}).get("dataset", dataset), case.folder.parent.name
        writable(holder)  # refused before a file is written
        held = {"landmarks": case.landmarks, "labels": [case.truth_labels], "mask": [case.mask], "target": [case.target],
                **{name: [path] for name, path in zip(("fixed_labels", "moving_labels"), case.labels or ())}}.get(what) or [None]
        files = sorted(said["files"])  # fixed_landmarks.csv first
        if None in held or len(files) != len(held) or files[0].endswith(".zip"):
            raise SystemExit(f"{dataset}/{case.name}, {what}: {', '.join(files)} is put in place by hand")
        here = case.folder.parent / f".{case.folder.name}.building"  # beside the case, which it replaces once whole, as a build
        shutil.rmtree(here, ignore_errors=True)
        shutil.copytree(case.folder, here)
        try:
            for file, path in zip(map(fetch, files), held):
                there = here / path.relative_to(case.folder)
                if what == "landmarks":
                    build._landmarks(file, case.folder / f"{path.name.partition('_')[0]}{store.SUFFIX}", there, {"unit": "world"})
                    continue
                new = _given(file, old := store.read(path))
                if what != "target" and (flaw := label_map_flaw(sitk.GetArrayViewFromImage(new))):
                    raise ValueError(f"{file.name}: {flaw}")
                if what == "mask":  # the region not to score, taken out of the one scored
                    new = old * sitk.Cast(new == 0, old.GetPixelID())
                kept = sitk.Cast(new, old.GetPixelID())  # the type of the file it replaces, unless a value is lost in it
                if not np.array_equal(*map(sitk.GetArrayViewFromImage, (kept, new))):
                    kept = new if what == "target" else sitk.Cast(new, sitk.sitkInt32)
                build._write(kept, there)
            told = build.doubts(here, descriptor(holder))
        except (RuntimeError, ValueError) as error:
            shutil.rmtree(here)
            raise SystemExit(f"{dataset}/{case.name} left as it was: {error}") from None
        shutil.rmtree(case.folder)
        here.rename(case.folder)
        build.clear_ome_zarr_cache()
        build.record_checksums(holder, split == "development", [case.folder.name])
        out.append("\n  look: ".join([f"{holder}/{case.folder.name}: {what} corrected", *told]))
    return out
