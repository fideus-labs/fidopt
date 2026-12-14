"""What a person needs to say whether KonfAI Scout is right, drawn beside a report: run in the environment that holds
Scout (scout.py runs it with the apps' Python, as it runs the inspection), never imported by fidopt's own process.

    python scout_readers.py CASE.json REPORT_FOLDER

CASE.json is the case as Scout was handed it (``InspectionCase.to_dict``: its task, its files by role, its labels):
a test case without its truth, so that nothing drawn here shows a test case's reference. Prints how many remarks were
drawn under ``REPORT_FOLDER/judge/``.
"""
import gzip
import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

# the most voxels a region kept for the workbench has along an axis: three images weigh three times one
SIDE = {"segmentation": 176, "synthesis": 128}
PLACES = {"segmentation": ("image", "prediction", "contours"), "registration": ("fixed", "warped", "checkerboard"),
          "synthesis": ("source", "synthetic", "target")}  # a remark's place, as a reader is shown it
LAYERS = {"segmentation": ("image",), "synthesis": ("source", "target", "synthetic")}  # the images of a region


def _kept(around: slice, own: slice, side: int) -> tuple[int, int]:
    """The voxels kept along an axis of the window ``around`` a remark (``own``): the window, or, when it is wider than
    ``side``, that many voxels centred on the remark and inside the window, so that a window the image's edge cut
    short on one side does not push the remark out."""
    if around.stop - around.start <= side:
        return around.start, around.stop
    start = min(max((own.start + own.stop - side) // 2, around.start), around.stop - side)
    return start, start + side


def _region(case, report: dict, remark: dict) -> bytes | None:
    """The region around a remark's box at the image's own resolution, for the site's workbench (web/bench.js): a JSON
    header (its length first, four bytes), each layer as 16-bit integers, then the reference's labels, 16 bits a
    voxel (a label's id may pass 255), and, for a segmentation, the result's. A synthesis has no label: what a reader marks there is theirs. None for a task
    the workbench does not take, or a case whose files are not on one grid."""
    from konfai_scout.planes import box, box_from_dict, same_grid

    layers = LAYERS.get(case.task)
    maps = [role for role in ("truth", "prediction") if role in case.inputs] if case.task == "segmentation" else []
    if not layers or any(name not in case.inputs for name in layers):
        return None
    grid = case.grid
    if not all(same_grid(case.volume(role).grid, grid) for role in (*layers, *maps)):
        return None
    margin = 40.0 if case.task == "synthesis" else 25.0  # more room to judge an alignment
    said = grid.index_window(box_from_dict(remark["box_mm"]), 0)  # the remark's own box, in the grid's voxels
    around = grid.index_window(box(np.array(remark["box_mm"]["min"]) - margin, np.array(remark["box_mm"]["max"]) + margin), 0)
    low, high = (list(ends) for ends in zip(*(_kept(part, own, SIDE[case.task]) for part, own in zip(around, said))))
    shape = [b - a for a, b in zip(low, high)]
    described, body = [], b""
    for name in layers:
        pixels = case.volume(name).region(low, high)[0].astype(np.float32)
        # a CT keeps its Hounsfield units; another image, a synthesis's source among them (an MR, a cone-beam CT whose
        # numbers are not Hounsfield units), is spread over 0..4000
        ct = name != "source" and float(pixels.min()) < -500
        if not ct:
            lo, hi = (float(v) for v in np.percentile(pixels, [0.5, 99.5]))
            pixels = (pixels - lo) / max(hi - lo, 1e-6) * 4000.0
        described.append({"name": name, "ct": ct, "window": [-160, 240] if ct else [0, 4000]})
        body += np.clip(pixels, -32000, 32000).astype("<i2").tobytes()
    drawn = {role: case.volume(role).region(low, high)[0] for role in maps}
    if any(labels.min() < 0 or labels.max() > 65535 for labels in drawn.values()):
        return None  # ids the workbench's 16 bits cannot hold: no region rather than other labels
    drawn = {role: labels.astype("<u2") for role, labels in drawn.items()}
    body += drawn["truth"].tobytes() if "truth" in drawn else bytes(2 * int(np.prod(shape)))
    body += drawn["prediction"].tobytes() if "prediction" in drawn else b""
    held = sorted({int(v) for labels in drawn.values() for v in np.unique(labels)} - {0})
    # what Scout's survey measured of a synthesis's target here: the cells where its edges lie off the source's, for
    # the workbench to mark in one press (the survey's own words say by how much)
    survey = []
    for lead in report.get("leads") or []:
        if case.task == "synthesis" and lead["kind"] == "displacement" and "points at the target" in lead["reason"]:
            cell = grid.index_window(box_from_dict(lead["box_mm"]), 0)
            lo, hi = [max(0, c.start - a) for c, a in zip(cell, low)], [min(n, c.stop - a) for c, a, n in zip(cell, low, shape)]
            if all(h > l for l, h in zip(lo, hi)):
                survey.append({"lo": lo, "hi": hi, "reason": lead["reason"]})
    direction = np.asarray(grid.direction_xyz, dtype=float).reshape(3, 3)
    header = json.dumps({
        "task": case.task, "shape": shape, "start": low, "spacing": [float(v) for v in grid.spacing_xyz][::-1],
        "along": [bool(direction[i, i] > 0) for i in (2, 1, 0)],  # z, y, x: the index grows with the axis
        "layers": described, "result": "prediction" in drawn, "survey": survey,
        "box": {"lo": [max(0, c.start - a) for c, a in zip(said, low)], "hi": [min(n, c.stop - a) for c, a, n in zip(said, low, shape)]},
        "labels": {str(v): case.labels.get(v, f"label {v}") for v in held}}).encode()
    return len(header).to_bytes(4, "little") + header + body


def readers(case, report: dict, folder: Path, credible: float = 0.5) -> int:
    """What a person needs to say whether Scout is right, for each error it stands behind (a confidence of ``credible``
    or more, and a box), under ``<folder>/judge/``: the remark's place drawn three ways with its box
    (``<id>-<mode>.png``), the whole slice it lies in (``<id>-whole.png``) and the region around it, gzipped
    (``<id>.region``, see ``_region``). For people: Scout reads none of it. Returns how many remarks were drawn: one
    that cannot be (a box outside the image) is said and left out."""
    from konfai_scout import ScoutConfig
    from konfai_scout.planes import box_around
    from konfai_scout.views import Renderer
    from PIL import Image, ImageDraw

    todo = [o for o in report["observations"] if o["kind"] != "measured_property" and o["confidence"] >= credible and o.get("box_mm")]
    if not todo:
        return 0
    (folder / "judge").mkdir(parents=True, exist_ok=True)
    synthesis = case.task == "synthesis"
    with tempfile.TemporaryDirectory(prefix="fidopt_readers_", dir=os.environ.get("FIDOPT_WORK")) as work:
        case.stage(Path(work) / "stage")  # its own: an inspection's stage may be gone with its work
        renderer = Renderer(case, Path(work) / "work", ScoutConfig(max_px=512), Path(work) / "evidence")
        modes = [mode for mode in PLACES[case.task] if mode in renderer.modes()]
        ct = case.task != "registration" and renderer.window("target" if synthesis else "image")[0] < -500
        drawn = 0
        for o in todo:
            try:
                low, high = np.array(o["box_mm"]["min"]), np.array(o["box_mm"]["max"])
                centre = (low + high) / 2
                zoom = box_around(centre, float(max(160.0 if synthesis else 120.0, 1.3 * (high - low).max())))
                # the place three ways, then the whole slice it lies in, for a reader who wants to know where they are
                for mode, name, around in [*((mode, mode, zoom) for mode in modes), *([(modes[0], "whole", None)] if modes else [])]:
                    png, view = renderer.render(o.get("plane") or "axial", mode=mode, position_mm=centre.tolist(), zoom=around,
                                                window="ct_soft" if ct and mode != "source" else None, sent=False)
                    image = Image.open(io.BytesIO(png)).convert("RGB")
                    origin, basis = np.asarray(view.px_to_mm["origin"]), np.stack([view.px_to_mm["u"], view.px_to_mm["v"]], axis=1)
                    (x0, y0), (x1, y1) = (np.linalg.lstsq(basis, corner - origin, rcond=None)[0] for corner in (low, high))
                    ImageDraw.Draw(image).rectangle((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), outline=(255, 235, 60), width=2)
                    image.save(folder / "judge" / f"{o['id']}-{name}.png")
                region = _region(case, report, o)
                if region:
                    (folder / "judge" / f"{o['id']}.region").write_bytes(gzip.compress(region, 6))
                drawn += 1
            except Exception as error:  # one remark's views never cost the others'
                print(f"no reader's view for remark {o['id']} of {case.name}: {error}", flush=True)
    return drawn


if __name__ == "__main__":
    from konfai_scout import InspectionCase

    case, folder = InspectionCase.load(sys.argv[1]), Path(sys.argv[2])
    print(readers(case, json.loads((folder / "report.json").read_text()), folder))
