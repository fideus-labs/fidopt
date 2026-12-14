"""A prompted method as the workbench's assistant: a reader clicks, the method draws.

    fidopt site OUT --inspections --serve PORT --assist METHOD

The site's workbench (web/bench.js, the Assist tool) sends the reader's prompts on a region: clicks, each positive or
negative, or the box of Scout's remark, with the structure as it is drawn now. They go to the method as a step of the
prompted contract (prompted.py, PROTOCOL.md "Segmentation from prompts"): the same session a prompted method is scored
in, its model loaded once, so that any method of that track can assist, a KonfAI app among them. The region is the
image: the method sees what the reader sees, and its mask comes back on the region's grid.
"""
import gzip
import json
import tempfile
import threading
from pathlib import Path

import numpy as np


class Assistant:
    def __init__(self, method: str, gpu: str = "0"):
        try:
            from .prompted import Session  # one session for the life of the server
        except ImportError as error:
            raise SystemExit(f"--assist needs the prompted track (fidopt/prompted.py), which this version does not have ({error})") from error

        self.method, self.work = method, Path(tempfile.mkdtemp(prefix="fidopt_assist_"))
        self.session = Session(method, gpu, self.work / "session.log", 600.0)
        self.turn, self.steps = threading.Lock(), 0  # one step at a time: the session is one model

    def step(self, region: Path, asked: dict, previous: bytes) -> bytes:
        """The method's mask of one object on a region kept by scout_readers.py, as bytes of the region's shape.
        ``asked``: ``clicks``, each ``{"at": [z, y, x], "positive": bool}`` in the order given, or ``box``, its
        ``lo`` and ``hi`` (z, y, x); ``previous``: the object as it is drawn now, or nothing."""
        import SimpleITK as sitk

        raw = gzip.decompress(region.read_bytes())
        size = int.from_bytes(raw[:4], "little")
        head = json.loads(raw[4:4 + size])
        shape, spacing = head["shape"], [float(v) for v in head["spacing"][::-1]]

        def written(array: np.ndarray, name: str) -> str:
            image = sitk.GetImageFromArray(array)
            image.SetSpacing(spacing)
            sitk.WriteImage(image, str(self.work / name))
            return str(self.work / name)

        with self.turn:
            image = self.work / f"{region.stem}.nii.gz"
            if not image.exists():  # the region's first image: a segmentation's image
                written(np.frombuffer(raw, "<i2", int(np.prod(shape)), 4 + size).reshape(shape), image.name)
            last = np.frombuffer(previous, np.uint8).reshape(shape) if previous else None
            clicks = [{"at": [int(v) for v in click["at"][::-1]], "positive": bool(click["positive"])} for click in asked.get("clicks") or []]
            target = {"id": 1, "clicks": clicks}
            if asked.get("box"):  # the contract's box: on the middle slice, over the object's slices
                lo, hi = asked["box"]["lo"], [v - 1 for v in asked["box"]["hi"]]
                target["box"] = {"z_min": lo[0], "z_max": hi[0], "z_mid": (lo[0] + hi[0]) // 2, "z_mid_x_min": lo[2],
                                 "z_mid_y_min": lo[1], "z_mid_x_max": hi[2], "z_mid_y_max": hi[1]}
            elif clicks:  # the click protocol's first prompt is its point
                target["point"], target["clicks"] = clicks[0]["at"], clicks[1:]
            else:
                raise ValueError("nothing asked: a click or a box")
            out = self.work / "out.nii.gz"
            out.unlink(missing_ok=True)
            self.steps += 1
            error, _ = self.session.step({
                "case": region.stem, "step": self.steps, "protocol": "box" if "box" in target else "click", "image": str(image),
                "modality": "ct" if head["layers"][0]["ct"] else "mr", "mask": None,
                "previous": written(last, "previous.nii.gz") if last is not None and last.any() else None,
                "out": str(out), "targets": [target]}, 300.0)
            if error:
                raise RuntimeError(error)
            return (sitk.GetArrayFromImage(sitk.ReadImage(str(out))) == 1).astype(np.uint8).tobytes()
