"""What readers propose for a reference, once the site has kept it (cli.py, ``fidopt site OUT --serve``): read,
settled, and turned into a file.

    fidopt proposals OUT                          every proposal, one line each
    fidopt proposals OUT --settle ID accepted     its status: proposed, accepted or rejected (the site shows it)
    fidopt proposals OUT --write ID FILE          a retouch or a mask as an image on its case's grid

A retouch is a region of a segmentation's reference drawn again on the workbench (web/bench.js); a mask is where a
reader marked a synthesis's target off its source. ``--write`` puts the region back in its place: the reference with
the retouch in it, or the mask on the source's grid. That file is a proposal still. Whether it becomes the reference,
under which version, and the scores that follow are the corpus's to decide.
"""
import json
from pathlib import Path

import numpy as np

from .corpus import results

STATUS = ("proposed", "accepted", "rejected")


def listed(out: Path) -> list[dict]:
    """The proposals the site kept under ``out``, the first one first."""
    record = out / "proposals" / "index.jsonl"
    return [json.loads(line) for line in record.read_text().splitlines() if line.strip()] if record.exists() else []


def _named(out: Path, name: str) -> dict:
    found = [p for p in listed(out) if p["id"] == name]
    if not found:
        raise SystemExit(f"no proposal {name} under {out}: fidopt proposals {out} lists them")
    return found[0]


def settle(out: Path, name: str, status: str) -> dict:
    """A proposal's status, written in the record the site reads."""
    _named(out, name)
    lines = [{**p, "status": status} if p["id"] == name else p for p in listed(out)]
    (out / "proposals" / "index.jsonl").write_text("".join(json.dumps(p) + "\n" for p in lines))
    return _named(out, name)


def write(out: Path, name: str, to: Path, truth: Path | None = None) -> Path:
    """A retouch or a mask as an image on its case's grid, at ``to``. A retouch is put in the reference the report
    names (``truth``: another file, for a report made without its reference)."""
    import SimpleITK as sitk
    from konfai_scout import InspectionCase

    from .site import keyed

    proposal = _named(out, name)
    if proposal.get("kind") not in ("retouch", "mask") or not proposal.get("file"):
        raise SystemExit(f"{name} is a {proposal.get('kind')} sent as it is: nothing to put back in place")
    kept = (out / "proposals" / proposal["dataset"] / proposal["case"] / name / "file.bin").read_bytes()
    size = int.from_bytes(kept[:4], "little")
    head = json.loads(kept[4:4 + size])
    drawn = np.frombuffer(kept, np.uint8, offset=4 + size).reshape(head["shape"])
    folder = next((f.parent for f in results().glob("*/*/*.scout/*/report.json") if keyed(f.parent) == head["key"]), None)
    if not folder:
        raise SystemExit(f"{name} was drawn on a result whose report is no longer in {results()}")
    described = json.loads((folder / "report.json").read_text())["case"]
    paths = {role: entry["path"] for role, entry in described["inputs"].items()}
    retouch = proposal["kind"] == "retouch"
    if retouch and not (truth or paths.get("truth")):
        raise SystemExit(f"the report of {name}'s result names no reference: give it with --truth")
    role = "truth" if retouch else "source"
    case = InspectionCase.from_dict({"task": described["task"], "name": proposal["case"], "inputs": {**paths, **({"truth": str(truth)} if truth else {})}})
    grid = case.volume(role).grid
    whole = case.volume(role).region((0, 0, 0), grid.size_zyx)[0].astype(np.uint8) if retouch else np.zeros(grid.size_zyx, np.uint8)
    place = tuple(slice(start, start + side) for start, side in zip(head["start"], head["shape"]))
    if whole[place].shape != drawn.shape:
        raise SystemExit(f"{name} does not fit its case: a region of {head['shape']} at {head['start']} in an image of {list(grid.size_zyx)}")
    whole[place] = drawn
    image = sitk.GetImageFromArray(whole)
    image.SetSpacing([float(v) for v in grid.spacing_xyz])
    image.SetOrigin([float(v) for v in grid.origin_xyz])
    image.SetDirection([float(v) for v in np.asarray(grid.direction_xyz).ravel()])
    sitk.WriteImage(image, str(to), useCompression=True)
    return to
