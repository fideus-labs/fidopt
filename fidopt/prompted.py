"""Segmentation from prompts.

A prompted method segments each lesion of a case from what a person would give it, then corrects its masks from
clicks, and is scored after every step, under each protocol its app.json names (``"protocols"``), its rows kept by
protocol (``results/<machine>/<method>/<dataset>.<protocol>.json``, PROTOCOL.md):

- ``box``: a 2D box on the lesion's middle slice along the image's third axis, with the lesion's first and last slice;
- ``click``: one click at the lesion's centre.

Then five corrective clicks follow, each where the method's last mask of that lesion is most wrong. The method never
reads the truth: the prompts are drawn from it here.

The boxes and the clicks are those of the CVPR 2025 challenge on interactive 3D segmentation (SEGFM3D), as its
evaluation code draws them: github.com/JunMa11/CVPR-MedSegFMCompetition at 748e862, ``get_boxes.py`` and
``CVPR25_iter_eval.py``, Apache-2.0. ``tests/cvpr25_reference.py`` holds the parts this module is checked against.
Three things differ:

- **A target is a lesion,** not a whole label: a 26-connected component of a lesion structure, of at least 0.1 mL. A
  case gives ten targets at most: one with more lesions gives ten of them, drawn from a seed of its own.
- **A box's random margin** (0 to 5 pixels at the scale of a 256-pixel slice) is drawn per lesion, from a seed of its
  own. It therefore does not depend on the order the cases are processed in.
- **The click protocol's first prompt** is the challenge's correction click on an empty mask: the voxel of the lesion
  farthest from its edge.

A method runs as a session, through the runner of prompted apps (runners/serve.py). ``serve.py --serve`` loads
the app and prints ``fidopt: ready``, then reads one JSON line a step on its standard input. It answers
``fidopt: done`` once it has written the step's mask, or ``fidopt: error <why>``. Its other output goes to the log. A
line reads::

    {"case": "<name>", "step": 0, "protocol": "box", "image": "<the case's image: its store>", "modality": "ct",
     "mask": "<its mask>" or null, "previous": "<its mask of the last step>" or null, "out": "<where this step's mask goes>",
     "targets": [{"id": 1, "box": {...}, "clicks": [{"at": [i, j, k], "positive": true}, ...]}, ...]}

**Points** are voxel indices (i, j, k) of the image, in the order ITK and NIfTI number its axes. A NumPy array read
with SimpleITK holds that voxel at [k, j, i].

**A box** has the challenge's keys, x being i, y being j and z being k: ``z_min``, ``z_max``, ``z_mid``,
``z_mid_x_min``, ``z_mid_y_min``, ``z_mid_x_max`` and ``z_mid_y_max``. A ``click`` target gives ``"point": [i, j, k]``
instead.

**The clicks** a target has received so far are listed in their order. A target whose mask was right at the last step
gets no new click.

**Each target is segmented from its own prompts alone.** The mask is a label map on the image's grid, written as
NIfTI: target k at value k, 0 elsewhere.
"""
import atexit
import functools
import hashlib
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import SimpleITK as sitk
from scipy import ndimage

from . import evaluation, store
from .corpus import Case, descriptor, slug

PROTOCOLS = ("box", "click")
CORRECTIONS = 5  #: the clicks after the first prompt, as the challenge gives
SMALLEST_ML = 0.1  #: a lesion below this volume is not a target
MOST = 10  #: the targets a case gives at most: one patient's many lesions do not outweigh the other patients'
#: the structures that are lesions, by their name in datasets/structures.json
LESION = re.compile(r"(^|_)(lesion|tumou?r|nodule|cancer|sarcoma|schwannoma|myoma|lymph_node|metastas[ie]s)(_|$)")
#: a set whose lesion is split into sub-regions (BraTS): the target a person prompts is the whole tumour, a structure
#: no such set names yet
SPLIT = {"enhancing_tumour", "non_enhancing_tumour", "non_enhancing_tumour_core", "tumour_cyst"}
#: lesions too many a patient to be prompted one by one
LEFT_OUT = {"multiple_sclerosis_lesion"}
BALL = np.ones((3, 3, 3), bool)  # 26-connectivity


def protocols(method: str) -> list[str]:
    """The protocols a prompted method runs under (``"protocols"`` of its app.json); none for a method that takes no
    prompt, or that is not an app (results computed elsewhere)."""
    from .run import described, method_info
    return [p for p in method_info(method).get("protocols", []) if p in PROTOCOLS] if described(method) else []


def task(protocol: str):
    """The task a prompted method's run under ``protocol`` is (tasks.Task): its sessions, then its steps scored."""
    from .tasks import Task  # not at the top: tasks binds run's routes, and run reads this module
    return Task("SEG.nii.gz", functools.partial(produce, protocol=protocol), evaluate)


def lesions(info: dict) -> dict[int, str]:
    """A dataset's lesion structures, the targets' source: none on a 2D dataset, a set split into sub-regions (SPLIT)
    or lesions too many to prompt (LEFT_OUT)."""
    labels = {int(k): name for k, name in info["truth"].get("labels", {}).items()}
    if info.get("dimension", 3) != 3 or SPLIT & set(labels.values()):
        return {}
    return {k: name for k, name in labels.items() if LESION.search(name) and name not in LEFT_OUT}


def targets(truth: np.ndarray, spacing, structures: dict[int, str], draw: int | None = None) -> tuple[np.ndarray, list[dict]]:
    """A case's targets: each 26-connected component of a lesion structure of at least SMALLEST_ML, numbered from 1 by
    structure, then in the order of their first voxel. Returns their map on the truth's grid and, for each, its
    structure and volume. ``spacing`` is in the array's order.

    With ``draw``, the case's seed, a case of more than MOST lesions gives MOST of them, drawn with it, in their order
    and numbered again from 1."""
    millilitres = float(np.prod(spacing)) / 1000.0
    found: list[dict] = []
    out = np.zeros(truth.shape, np.uint16)
    for label, name in sorted(structures.items()):
        parts, count = ndimage.label(truth == label, structure=BALL)
        sizes = np.bincount(parts.ravel(), minlength=count + 1)
        renumber = np.zeros(count + 1, np.uint16)
        for part in range(1, count + 1):
            if sizes[part] * millilitres >= SMALLEST_ML:
                found.append({"id": len(found) + 1, "structure": name, "ml": round(float(sizes[part] * millilitres), 3)})
                renumber[part] = len(found)
        out = np.maximum(out, renumber[parts])
    if draw is not None and len(found) > MOST:
        kept = np.sort(np.random.RandomState(draw).choice(len(found), MOST, replace=False))
        renumber = np.zeros(len(found) + 1, np.uint16)
        renumber[kept + 1] = np.arange(1, MOST + 1)
        out, found = renumber[out], [{**found[k], "id": n + 1} for n, k in enumerate(kept)]
    return out, found


def box(mask: np.ndarray, shift: int) -> dict:
    """The challenge's box of a lesion (get_boxes.py, mask3D_to_bbox), on an array (k, j, i).

    - ``z_mid`` is the median of the slices the lesion lies on, not the middle of its extent.
    - The 2D box there is widened by ``shift`` pixels at the scale of a 256-pixel slice, inside the slice.
    - ``z_min`` and ``z_max`` are the lesion's first and last slice.
    """
    slices = np.unique(np.nonzero(mask)[0])
    middle = int(slices[len(slices) // 2])
    rows, columns = np.nonzero(mask[middle])
    height, width = mask.shape[1:]
    dx, dy = int(shift * width / 256), int(shift * height / 256)
    return {"z_min": int(slices[0]), "z_max": int(slices[-1]), "z_mid": middle,
            "z_mid_x_min": max(0, int(columns.min()) - dx), "z_mid_y_min": max(0, int(rows.min()) - dy),
            "z_mid_x_max": min(width - 1, int(columns.max()) + dx), "z_mid_y_max": min(height - 1, int(rows.max()) + dy)}


def correction(segmented: np.ndarray, target: np.ndarray) -> tuple[list[int], bool] | None:
    """The challenge's correction click (CVPR25_iter_eval.py), on arrays (k, j, i). Returns the voxel (i, j, k) and
    whether the click is positive, or None when the mask is right.

    - The click goes in the largest 26-connected component of the voxels the mask gets wrong, on the voxel farthest
      from that component's edge. The distance is Euclidean, in voxels, with the image border counting as an edge.
      Ties are drawn with seed 42.
    - It is positive where the lesion was missed, negative where the mask spills over.
    """
    either = np.argwhere(np.logical_or(segmented, target))
    if not len(either):
        return None
    # every error lies where the mask or the lesion is: the same components, in the same order, on that box alone
    origin = either.min(axis=0)
    window = tuple(slice(a, b) for a, b in zip(origin, either.max(axis=0) + 1))
    error = segmented[window] != target[window]
    if not error.any():
        return None
    parts, _ = ndimage.label(error, structure=BALL)
    sizes = np.bincount(parts.ravel())
    sizes[0] = 0
    largest = parts == int(np.argmax(sizes))
    low = np.argwhere(largest).min(axis=0)
    high = np.argwhere(largest).max(axis=0) + 1
    crop = largest[tuple(slice(a, b) for a, b in zip(low, high))]
    # ponytail: the challenge halves a crop above 6e7 voxels before the distance transform; no lesion's error reaches it
    distance = ndimage.distance_transform_edt(np.pad(crop, 1))[1:-1, 1:-1, 1:-1] * crop
    peaks = np.argwhere(distance == distance.max())
    voxel = peaks[np.random.RandomState(42).choice(len(peaks))] + low + origin
    return [int(v) for v in voxel[::-1]], bool(target[tuple(voxel)])


def first(protocol_name: str, target: np.ndarray, seed: int) -> dict:
    """A target's first prompt under a protocol: its box, or one click at its centre."""
    if protocol_name == "box":
        return {"box": box(target, int(np.random.RandomState(seed).randint(0, 6)))}
    if protocol_name == "click":
        return {"point": correction(np.zeros_like(target), target)[0]}
    raise ValueError(f"no protocol {protocol_name!r}: {', '.join(PROTOCOLS)}")


def first_of(protocol_name: str, instances: np.ndarray, lesion: tuple[slice, ...], target: int, seed: int) -> dict:
    """Target ``target``'s first prompt, drawn on the slices it lies on (``lesion``, its box in ``instances``): the
    prompt ``first`` draws on the whole image, without reading it."""
    along = lesion[0]
    prompt = first(protocol_name, instances[along] == target, seed)
    if "box" in prompt:
        prompt["box"].update({key: prompt["box"][key] + along.start for key in ("z_min", "z_max", "z_mid")})
    else:
        prompt["point"][2] += along.start
    return prompt


def click_of(last: np.ndarray, instances: np.ndarray, boxes: list, target: int) -> tuple[list[int], bool] | None:
    """Target ``target``'s correction click, drawn on the box that holds the lesion and its mask (``boxes``: the box
    of each, None for a mask that is empty): the click ``correction`` draws on the whole image, without reading it."""
    held = [box for box in boxes if box is not None]
    window = tuple(slice(min(b[axis].start for b in held), max(b[axis].stop for b in held)) for axis in range(last.ndim))
    click = correction(last[window] == target, instances[window] == target)
    return click and ([at + part.start for at, part in zip(click[0], window[::-1])], click[1])


def seed(case: Case, target: int) -> int:
    """A target's own seed: its box does not depend on the order the cases are processed in."""
    return int(hashlib.sha256(f"2025:{case.dataset}:{case.name}:{target}".encode()).hexdigest()[:8], 16)


def auc(values: list[float]) -> float:
    """The challenge's area under a curve: the trapezoids over the 5 correction steps, at most 4."""
    return float(np.trapezoid(values[-CORRECTIONS:]))


class Session:
    """A method's ``serve.py --serve``: its model loaded once, then one step a line.

    It records the time the load took and the peaks of RAM and GPU memory of the method's process tree. The peaks can
    be reset between cases (``reset``).
    """

    def __init__(self, method: str, gpu: str, log: Path, timeout: float, modality: str = ""):
        from .run import _gpu_apps, command, foreign, method_info, ready
        self._gpu_apps, self._foreign, self.gpu = _gpu_apps, foreign, gpu
        arguments, extra = command(method)
        ready(arguments)
        info = method_info(method)
        if info.get("box"):  # which box the app takes of the protocol's: "volume" or "slice"
            extra["FIDOPT_BOX"] = info["box"]
        environment = {**os.environ, **extra, "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu, "FIDOPT_MODALITY": modality}
        log.parent.mkdir(parents=True, exist_ok=True)
        self.log = open(log, "a", buffering=1)
        self.lines: queue.Queue = queue.Queue()
        self.peaks = {"ram_mb": 0.0, "vram_mb": 0.0}
        self.shared, self.busy = False, True  # loading the model, then during each step
        start = time.time()
        self.process = subprocess.Popen([*arguments, "--serve"], env=environment, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=self.log, text=True)
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._sample, daemon=True).start()
        answer = self._answer(timeout)
        if answer != "ready":
            self.close()
            raise RuntimeError(f"the method did not load: {answer}")
        self.load_seconds, self.busy = round(time.time() - start, 2), False

    def _read(self) -> None:
        for line in self.process.stdout:
            if line.startswith("fidopt: "):
                self.lines.put(line[len("fidopt: "):].strip())
            else:
                self.log.write(line)
        self.lines.put("error the method stopped")

    def _sample(self) -> None:
        while self.process.poll() is None:
            try:
                tree = [psutil.Process(self.process.pid), *psutil.Process(self.process.pid).children(recursive=True)]
                own = {p.pid for p in tree}
                self.peaks["ram_mb"] = max(self.peaks["ram_mb"], sum(p.memory_info().rss for p in tree) / 1e6)
                apps = self._gpu_apps(self.gpu) if self.gpu != "cpu" else {}
                self.peaks["vram_mb"] = max(self.peaks["vram_mb"], sum(mb for pid, mb in apps.items() if pid in own))
                # a load or a step run while another process was on its GPU: produce runs the case again (run.exclusive)
                self.shared |= self.busy and bool(self._foreign(apps, [self.process.pid]))
            except psutil.Error:
                pass
            time.sleep(0.5)

    def _answer(self, timeout: float) -> str:
        try:
            return self.lines.get(timeout=timeout)
        except queue.Empty:
            return f"error no answer after {timeout:.0f} s"

    def reset(self) -> None:
        # the peaks start again for the case; ``shared`` stays: a session it marks is never reused (produce), so here it
        # can only come from the model's load, which counts too
        self.peaks = {"ram_mb": 0.0, "vram_mb": 0.0}

    def step(self, message: dict, timeout: float) -> tuple[str | None, float]:
        """Send a step and wait for its answer. Returns the error, or None, and the seconds the step took."""
        start, self.busy = time.time(), True
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
        except (BrokenPipeError, OSError):
            self.busy = False
            return "the method stopped", 0.0
        answer = self._answer(timeout)
        self.busy = False
        if answer.startswith("error no answer after"):
            # its late answer would be read as the next step's: the session stops, the next case starts another
            self.kill()
        return (None if answer == "done" else answer.removeprefix("error ").strip() or answer), round(time.time() - start, 3)

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def kill(self) -> None:
        """Stop the method's process tree now."""
        try:
            children = psutil.Process(self.process.pid).children(recursive=True)
        except psutil.Error:
            children = []
        for child in children:
            try:
                child.kill()
            except psutil.Error:
                pass  # gone between the listing and the kill
        self.process.kill()
        self.process.wait(timeout=60)

    def close(self) -> None:
        if self.process.stdin and not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.kill()
        self.log.close()


_sessions: dict[tuple[str, str], Session] = {}


def _session(method: str, dataset: str, gpu: str, timeout: float) -> Session:
    """The method's session on this GPU, started once and kept for every case of the run, on a GPU no other process
    uses (run.exclusive)."""
    if (method, gpu) not in _sessions or not _sessions[(method, gpu)].alive:
        from .run import exclusive
        exclusive(gpu)
        logs = Path(os.environ.get("FIDOPT_WORK", tempfile.gettempdir())) / "fidopt-logs"
        _sessions[(method, gpu)] = Session(method, gpu, logs / f"{slug(method)}__{dataset}.session.log", timeout,
                                           descriptor(dataset)["modalities"][0])
    return _sessions[(method, gpu)]


def close() -> None:
    for session in _sessions.values():
        session.close()
    _sessions.clear()


atexit.register(close)


def _read_mask(path: Path, image) -> tuple[np.ndarray | None, str | None]:
    """A step's mask as an array (k, j, i), or why it cannot be read: missing, or not on the image's grid."""
    if not path.exists():
        return None, f"no mask at {path.name}"
    try:
        mask = sitk.ReadImage(str(path))
    except RuntimeError as error:
        return None, f"{path.name} cannot be read: {str(error).strip().splitlines()[-1][:120]}"
    if mask.GetNumberOfComponentsPerPixel() != 1:
        return None, f"{path.name} has {mask.GetNumberOfComponentsPerPixel()} components a voxel, a label map one"
    same = mask.GetSize() == image.GetSize() and all(
        np.allclose(getattr(mask, f"Get{key}")(), getattr(image, f"Get{key}")(), rtol=1e-4, atol=1e-4)
        for key in ("Spacing", "Origin", "Direction"))
    if not same:
        return None, f"{path.name} is not on the image's grid: {mask.GetSize()} for {image.GetSize()}"
    values = sitk.GetArrayFromImage(mask)
    if not np.issubdtype(values.dtype, np.integer) and not (np.isfinite(values).all() and (values == np.rint(values)).all()):
        return None, f"{path.name} holds values that are not labels"
    return (values if np.issubdtype(values.dtype, np.integer) else values.astype(np.int64)), None


def produce(method: str, case: Case, work: Path, gpu: str, timeout: float, protocol: str = "box") -> tuple[dict, sitk.Image | None]:
    """``_produce``, with the GPU to itself: a case during which another process was on the GPU is run again in a new
    session once the GPU is free, three times at most."""
    for _ in range(3):
        row, shown = _produce(method, case, work, gpu, timeout, protocol)
        if not (session := _sessions.get((method, gpu))) or not session.shared:
            return row, shown
        _sessions.pop((method, gpu)).kill()
    raise SystemExit(f"another process took GPU {gpu} during each of three runs of {method} on {case.name}: a run needs it to itself")


def _produce(method: str, case: Case, work: Path, gpu: str, timeout: float, protocol: str = "box") -> tuple[dict, sitk.Image | None]:
    """A prompted method on one case under ``protocol``: the first prompt of each target, then the five corrections.

    Returns the row's values (``seconds``: the case's steps, without the model's load, ``load_seconds``, once a
    session) and the last step's map with each target at its structure's label, as a preview reads it. Each step's map of
    the targets is kept in ``work`` with the targets' map and their list, for ``evaluate``.

    A step that fails counts as an empty mask, as in the challenge, and its error is kept (``step_errors``). The case
    fails (``error``) only when no step produced a mask.
    """
    from .run import channels, method_info
    info = descriptor(case.dataset)
    name = protocol
    truth_image = store.read(case.truth_labels)
    truth = sitk.GetArrayFromImage(truth_image)
    spacing = truth_image.GetSpacing()[::-1]
    # the region a protocol takes out of both maps (evaluation.stage_segmentation): no target there, no mask scored there
    ignore = sitk.GetArrayFromImage(store.read(case.ignore)) > 0 if case.ignore else None
    if ignore is not None:
        truth = np.where(ignore, 0, truth)
    instances, found = targets(truth, spacing, lesions(info), seed(case, 0))
    if not found:
        return {"targets": 0}, None
    given = work.parent / f"{work.name}_inputs"
    image_path = channels(case.image, info.get("channels", []), method_info(method).get("channels", []), given)
    mask_path = case.mask
    image = store.geometry(case.image)  # the grid of the case's image: the method holds the image, not this process
    lesion = ndimage.find_objects(instances)  # each target's box, by its id: a prompt is drawn there, not on the image
    prompts = [{"id": t["id"], **first_of(name, instances, lesion[t["id"] - 1], t["id"], seed(case, t["id"])), "clicks": []}
               for t in found]
    try:
        session = _session(method, case.dataset, gpu, timeout)
    except RuntimeError as error:
        return {"targets": len(found), "error": str(error)}, None
    session.reset()
    last, previous, errors, seconds, produced = np.zeros(truth.shape, np.uint16), None, [], [], 0

    def placed(array: np.ndarray) -> sitk.Image:  # a map on the image's grid
        out = sitk.GetImageFromArray(array)
        out.SetOrigin(image.GetOrigin()), out.SetSpacing(image.GetSpacing()), out.SetDirection(image.GetDirection())
        return out

    def keep(array: np.ndarray, name: str) -> None:  # a map on the image's grid, for the evaluation
        sitk.WriteImage(placed(array.astype(np.uint16)), str(work / name), True)

    keep(instances, "TARGETS.mha")
    deadline = time.monotonic() + timeout  # the case's time, its steps sharing it
    corrects = method_info(method).get("corrections", True)  # a method that takes none is run once, scored on that mask
    for step in range(CORRECTIONS + 1 if corrects else 1):
        if step:
            reached = ndimage.find_objects(last, len(found))  # each target's mask, where it is
            for prompt in prompts:
                click = click_of(last, instances, [lesion[prompt["id"] - 1], reached[prompt["id"] - 1]], prompt["id"])
                if click:
                    prompt["clicks"].append({"at": click[0], "positive": click[1]})
        out = work / f"step{step}.nii"
        if (left := deadline - time.monotonic()) <= 0:  # out of time: this step and the next are empty
            error, took = f"the case took more than {timeout:g} s", 0.0
        else:
            error, took = session.step({"case": case.name, "step": step, "protocol": name, "image": str(image_path),
                                        "modality": info["modalities"][0], "mask": str(mask_path) if mask_path else None,
                                        "previous": str(previous) if previous else None, "out": str(out),
                                        "targets": prompts}, left)
        seconds.append(took)
        mask, unread = (None, error) if error else _read_mask(out, image)
        if mask is not None and (mask.min() < 0 or mask.max() > len(found)):  # a label that is no target's
            mask, unread = None, f"{out.name} holds labels outside 0 to {len(found)}, its targets"
        if mask is None:
            errors.append(f"step {step}: {unread}")
            mask = np.zeros(truth.shape, np.uint16)
            out.unlink(missing_ok=True)  # the next step starts from the empty mask scored here, not the rejected one
        else:
            produced += 1
            if ignore is not None:
                mask[ignore] = 0
        if previous and previous != out:
            previous.unlink(missing_ok=True)  # a step's mask is kept until the next has read it
        last, previous = mask, out if out.exists() else None
        keep(last, f"STEP{step}.mha")
        if not session.alive:  # a method that stopped is started again for the next case; this one's steps are empty
            errors.append("the method stopped")
            break
    if step < CORRECTIONS:  # the steps that did not run: the first mask again for a method that takes no correction,
        if corrects:        # else an empty mask, and so is the map
            last = np.zeros(truth.shape, np.uint16)
        for later in range(step + 1, CORRECTIONS + 1):
            keep(last, f"STEP{later}.mha")
    clicks = {p["id"]: len(p["clicks"]) for p in prompts}
    (work / "targets.json").write_text(json.dumps([{**t, "clicks": clicks[t["id"]]} for t in found]))
    # the output, the site's result image: the last mask, each target at its structure's label, as the truth holds it
    label = {name: k for k, name in lesions(info).items()}
    shown = placed(np.array([0, *(label[t["structure"]] for t in found)], np.uint16)[last])
    sitk.WriteImage(shown, str(work / "SEG.nii.gz"))
    if previous:
        previous.unlink(missing_ok=True)
    row = {"protocol": name, "targets": len(found),
           "seconds": round(sum(seconds), 2), "step_seconds": seconds, "load_seconds": session.load_seconds,
           **{k: round(v) for k, v in session.peaks.items()}}
    if errors:  # a step that failed scored as an empty mask; the case failed when none produced one
        row["error" if not produced else "step_errors"] = "; ".join(errors)[:300]
    return row, shown


def evaluate(dataset: str, outputs: dict, gpu: str = "cpu") -> tuple[dict[str, dict], str]:
    """Each case's six maps against its targets (``produce`` keeps them beside ``outputs``), scored by KonfAI's evaluator
    (evaluation/prompted.yml): each target's Dice and its surface Dice at the tolerance of its structure, one run per
    tolerance. Then, as the challenge has it, a surface Dice at 0 where the Dice is 0.2 or less. A case's values, for
    each step:

    - ``dice_steps`` and ``sdice_steps``: the means over the case's targets;
    - ``dice`` and ``sdice``: the last step;
    - ``dice_first``: the first mask;
    - ``dice_auc`` and ``sdice_auc``: the challenge's areas over the corrections;
    - ``per_target``: each target's structure, volume, clicks and steps.

    The sessions end here."""
    close()
    given = descriptor(dataset)["truth"].get("tolerance_mm", 1.0)

    def tolerance(structure: str) -> float:
        return float(given.get(structure, 1.0) if isinstance(given, dict) else given)

    found = {case: json.loads((path.parent / "targets.json").read_text()) for case, path in outputs.items()}
    values, records = {}, []  # (tolerance, case folder, metric, target): KonfAI's value
    with tempfile.TemporaryDirectory(prefix="fidopt_eval_", dir=os.environ.get("FIDOPT_WORK")) as scratch:
        work = Path(scratch)
        for index, mm in enumerate(sorted({tolerance(t["structure"]) for held in found.values() for t in held})):
            folder, labels = work / "Dataset" / str(index), set()
            for case, path in outputs.items():
                ids = [t["id"] for t in found[case] if tolerance(t["structure"]) == mm]
                labels.update(ids)
                for step in range(CORRECTIONS + 1) if ids else ():
                    _stage(path.parent / f"STEP{step}.mha", path.parent / "TARGETS.mha",
                           ids if len(ids) < len(found[case]) else None, folder / f"{case.slug}__s{step}")
            blocks = [("labels", {"labels": sorted(labels)}), ("surface", {"tolerance_mm": mm, "labels": sorted(labels)})]
            runs = [(f"{name}{index}", run, [folder]) for name, run in evaluation.configuration("prompted", blocks).items()]
            # each tolerance's report read alone: a target's id is another case's target in another tolerance's run
            report, record = evaluation._konfai(runs, {}, gpu, work)
            records.append(record)
            for key, per_case in report["case"].items():
                parts = key.split(":")
                if len(parts) == 4 and parts[2] in ("Dice", "SurfaceDice"):
                    values.update({(mm, name, parts[2], int(parts[3])): value for name, value in per_case.items()})
    record = "---\n".join(records)
    rows = {}
    for case, held in found.items():
        def score(step: int, metric: str, target: dict) -> float:  # read in its tolerance's run; not held there: 0
            value = values.get((tolerance(target["structure"]), f"{case.slug}__s{step}", metric, target["id"]))
            return 0.0 if value is None or np.isnan(value) else float(value)
        per_target = []
        for t in held:
            dice = [score(step, "Dice", t) for step in range(CORRECTIONS + 1)]
            sdice = [round(score(step, "SurfaceDice", t), 5) if d > 0.2 else 0.0 for step, d in enumerate(dice)]
            per_target.append({**t, "dice": [round(d, 5) for d in dice], "sdice": sdice})
        dice_steps = [round(float(np.mean([t["dice"][s] for t in per_target])), 5) for s in range(CORRECTIONS + 1)]
        sdice_steps = [round(float(np.mean([t["sdice"][s] for t in per_target])), 5) for s in range(CORRECTIONS + 1)]
        rows[case.name] = {"dice": dice_steps[-1], "sdice": sdice_steps[-1], "dice_first": dice_steps[0],
                           "dice_auc": round(auc(dice_steps), 5), "sdice_auc": round(auc(sdice_steps), 5),
                           "dice_steps": dice_steps, "sdice_steps": sdice_steps, "per_target": per_target}
    return rows, record


def _stage(step: Path, targets: Path, ids: list[int] | None, folder: Path) -> None:
    """One step's map and the targets' as a case folder for KonfAI: the maps as they are kept, or, for ``ids``, each
    keeping those targets alone."""
    folder.mkdir(parents=True)
    for source, name in ((step, "PRED"), (targets, "TRUTH")):
        if ids is None:
            (folder / f"{name}.mha").symlink_to(source.resolve())
            continue
        image = sitk.ReadImage(str(source))
        array = sitk.GetArrayFromImage(image)
        staged = sitk.GetImageFromArray(np.where(np.isin(array, ids), array, 0).astype(np.uint16))
        staged.CopyInformation(image)
        # compressed: a large CT's case is six steps of two maps, mostly zeros, and the folder holds every case
        sitk.WriteImage(staged, str(folder / f"{name}.mha"), True)
