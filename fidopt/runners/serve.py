"""A prompted KonfAI app under the session contract of fidopt/prompted.py (docs/contract.md, "Segmentation from
prompts"): serve.py --serve.

The app is the method (FIDOPT_APP, with its settings FIDOPT_APP_SET, where {modality} stands for the case's: CT, MR,
PET...), kept open in this process from one step to the next (KonfAIApp.session): its model loaded once, the case's
image read once by KonfAI from the corpus's store, every input and output in memory, each output written where it
changed. FIDOPT_APPS names a local folder of apps, used for an app it holds.

Each target of a step is a case of its own, named by its id from one step to the next:

- the image, shared by the targets;
- its prompts, physical points, each labelled with its kind: the box's two opposite corners (box), then the clicks in
  their order (positive, negative). FIDOPT_BOX says which box the method takes of the protocol's:
  "volume", its middle slice's box over the lesion's slices, or "slice", on that middle slice alone (app.json "box").

An app that corrects its last mask reads it from the session (Prediction.yml, from_output).
"""
import json
import os
import sys
import traceback
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import SimpleITK as sitk

assert sys.argv[1:] == ["--serve"], "serve.py --serve: fidopt's prompted contract"
APP = os.environ["FIDOPT_APP"]  # <repository>:<app>
NAME = APP.rsplit(":", 1)[-1]
if os.environ.get("FIDOPT_APPS") and (Path(os.environ["FIDOPT_APPS"]) / NAME.split("#")[0]).is_dir():
    APP = str(Path(os.environ["FIDOPT_APPS"]) / NAME)  # an app's folder, its preset kept
SETTINGS = [line for line in os.environ.get("FIDOPT_APP_SET", "").splitlines() if line.strip()]
BOX = os.environ.get("FIDOPT_BOX", "volume")
GEOMETRY = ("Origin", "Spacing", "Direction")
TTA = int(os.environ.get("FIDOPT_APP_TTA") or 0)  # the test-time copies the authors run (app.json "tta")
#: The objects a run predicts at once
OBJECTS_AT_ONCE = 8

from konfai import cuda_visible_devices  # noqa: E402
from konfai.network.prompted import BOX as CORNER, NEGATIVE, POSITIVE  # noqa: E402
from konfai.utils.dataset.attribute import Attribute, data_to_image  # noqa: E402
from konfai.utils.dataset.memory_file import held, take  # noqa: E402
from konfai_apps.app import KonfAIApp  # noqa: E402
GPU = cuda_visible_devices()[:1]  # KonfAI names a GPU by the index CUDA_VISIBLE_DEVICES lists; none: the CPU

# the app as published, not the copy the cache kept; its requirements installed on first use
app = KonfAIApp(APP, download=True, force_update=not Path(APP).is_dir())
opened = ExitStack()  # the app's session, open from one step to the next
shown: dict = {}  # its settings, the session, the image it holds (its path, its header) and where each target's mask is


def session(modality: str):
    """The app's session for the settings of ``modality``: the one open, or a new one when they change."""
    settings = [setting.replace("{modality}", modality.upper()) for setting in SETTINGS]
    if shown.get("settings") != settings:
        opened.close()
        shown.clear()
        shown.update(settings=settings,
                     session=opened.enter_context(
                         app.session(tta=TTA, config_overrides=settings, gpu=GPU, incremental=True)))
    return shown["session"]


def image(path: str, first: bool):
    """The case's image, read by KonfAI from its store and held by the session once; and its grid (one voxel carrying
    its geometry) and size, to place the prompts and the result: the session alone holds the image. The last image's
    outputs go. A case's ``first`` step holds it anew, so that a case run twice (fidopt's untimed first run of an app)
    owes nothing to its last run: no mask to correct, nothing prepared."""
    if first or shown.get("path") != path:
        store = shown["session"].store
        store.commit(store.revision, [(*entry.rsplit("/", 1), None, None, None) for entry in held(store.store)])
        given = shown["session"].image(path)
        grid = data_to_image(np.zeros((1, 1, 1, 1), np.uint8), Attribute(dict(given.attributes)))
        shown.update(path=path, grid=grid, size=given.data.shape[1:][::-1], given=given, boxes={})
    return shown["grid"], shown["size"], shown["given"]


def placed(image: sitk.Image, like: sitk.Image) -> None:
    """``image`` on the grid of ``like``, whatever their sizes."""
    image.SetOrigin(like.GetOrigin()), image.SetSpacing(like.GetSpacing()), image.SetDirection(like.GetDirection())


def prompts(target) -> tuple[list[list[int]], list[str]]:
    """The target's prompts, each a voxel (i, j, k) and its kind: the box's corners, then the clicks in their order."""
    points, kinds = [], []
    if "box" in target:
        b = target["box"]
        low, high = (b["z_min"], b["z_max"]) if BOX == "volume" else (b["z_mid"], b["z_mid"])
        points += [[b["z_mid_x_min"], b["z_mid_y_min"], low], [b["z_mid_x_max"], b["z_mid_y_max"], high]]
        kinds += [CORNER, CORNER]
    clicks = ([{"at": target["point"], "positive": True}] if "point" in target else []) + target["clicks"]
    points += [click["at"] for click in clicks]
    kinds += [POSITIVE if click["positive"] else NEGATIVE for click in clicks]
    return points, kinds


def spanned(box, values) -> tuple[slice, ...]:
    """The box a write of ``values`` may hold its object in: the write's, or the object's in an output written whole."""
    if box is not None:
        return box[-3:]
    mask = values[0] > 0
    hits = [np.flatnonzero(mask.any(tuple({0, 1, 2} - {axis}))) for axis in range(3)]
    return tuple(slice(hit[0], hit[-1] + 1) if len(hit) else slice(0, 0) for hit in hits)


def masks(step: dict, grid: sitk.Image, given):
    """Each target, the box that holds its mask and the mask there, a few targets a run."""
    targets, boxes, grid_of = step["targets"], shown["boxes"], Attribute(dict(given.attributes))
    for start in range(0, len(targets), OBJECTS_AT_ONCE):
        batch, cases = targets[start:start + OBJECTS_AT_ONCE], {}
        for target in batch:
            points, kinds = prompts(target)
            physical = np.array([grid.TransformIndexToPhysicalPoint(point) for point in points])
            cases[str(target["id"])] = [given, (physical, kinds)]
        for group, case, box, values, _ in shown["session"].update(cases):
            if values is None:
                raise RuntimeError(f"the app gave no mask for target {case}")
            new = spanned(box, values)
            if box is not None and any(side.stop > side.start for side in boxes[case]):
                new = tuple(slice(min(a.start, b.start), max(a.stop, b.stop)) for a, b in zip(boxes[case], new))
            boxes[case] = new
            shown["group"] = group
        for target in batch:
            case = str(target["id"])
            data, attributes = take(shown["session"].store.store, shown["group"], case)
            if data.shape[-3:] != given.data.shape[-3:] or not all(
                    np.allclose(attributes.get_np_array(k), grid_of.get_np_array(k), atol=1e-4) for k in GEOMETRY):
                raise RuntimeError(f"the app's mask of target {case} is not on the image's grid")
            yield target, boxes[case], data[(0, *boxes[case])] > 0


def warm(modality: str) -> None:
    """The app's model built and loaded before the session says it is ready, so that a step's time is the step's: one
    prediction on a small synthetic case, with the settings of the dataset's modality."""
    synthetic = sitk.GetImageFromArray((np.random.RandomState(0).rand(16, 64, 64) * 100).astype(np.float32))
    # a target of the box protocol and its first correction when the method takes a box, a click otherwise
    corners = [(24, 24, 6), (40, 40, 10 if BOX == "volume" else 6)] if "FIDOPT_BOX" in os.environ else []
    points = [synthetic.TransformIndexToPhysicalPoint(voxel) for voxel in [*corners, (32, 32, 8)]]
    opening = session(modality)
    opening.update({"warm": [opening.image(synthetic), (np.array(points), [CORNER] * len(corners) + [POSITIVE])]})


if os.environ.get("FIDOPT_MODALITY"):
    try:
        warm(os.environ["FIDOPT_MODALITY"])
    except Exception:  # the first step loads the model then
        traceback.print_exc()
print("fidopt: ready", flush=True)
try:
    for line in sys.stdin:
        step = json.loads(line)
        try:
            session(step["modality"])
            # no last mask (the first step, or a step whose mask was not scored): the session starts again from none
            grid, size, given = image(step["image"], step["previous"] is None)
            result = np.zeros(size[::-1], np.uint16)
            for target, box, mask in masks(step, grid, given):
                result[box][mask] = target["id"]  # in order: a later object's mask wins an overlap
            mask = sitk.GetImageFromArray(result)
            placed(mask, grid)
            sitk.WriteImage(mask, step["out"])
            print("fidopt: done", flush=True)
        except BaseException as error:  # a refusal of KonfAI's is an exit: the step fails, the session goes on
            if isinstance(error, KeyboardInterrupt):
                raise
            traceback.print_exc()
            print(f"fidopt: error {type(error).__name__}: {error}".replace("\n", " ")[:300], flush=True)
finally:
    opened.close()
