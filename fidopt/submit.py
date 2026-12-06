"""Send results to a scoring server for a test line (server.py): the client side.

    fidopt submit <method> <dataset> --outputs DIR [--server URL] [--resume ID]

Each result, ``DIR/<case>.nii.gz`` (a case <pair>/<side> as <pair>__<side>), goes as a Zarr store: a field in the
benchmark's convention compressed by ZFP, every value within 0.01 mm of it (the server reads the store's array,
components last, on the case's fixed grid); a label map in the dataset's label ids, or a synthetic image, as it is,
compressed without loss (the server reads it on the case image's grid). The store is sent file by file; a file the server already holds with the same content is not sent again, so a submission
interrupted by the network resumes with ``--resume``. The token is the caller's Hugging Face token (``HF_TOKEN``, or
the one ``hf auth login`` saved).
"""
import hashlib
import tempfile
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

#: The largest difference a ZFP-compressed field may hold from the field, in mm.
TOLERANCE = 0.01


def store(result: Path, out: Path, kind: str = "registration") -> Path:
    """The result as a Zarr store: a field's array, components last, ZFP within ``TOLERANCE``; a label map as whole
    numbers, a synthetic image as float32, either compressed without loss (zarr's default)."""
    import zarr

    if kind != "registration":
        from .corpus import label_map_flaw

        # a label map read as it is stored: float32 holds whole numbers exactly only up to 2**24
        image = sitk.ReadImage(str(result)) if kind == "segmentation" else sitk.ReadImage(str(result), sitk.sitkFloat32)
        array = sitk.GetArrayFromImage(image)
        if kind == "segmentation" and (flaw := label_map_flaw(array)):
            raise SystemExit(f"{result}: not a label map, {flaw}")
        if not np.isfinite(array).all():
            raise SystemExit(f"{result}: it holds values that are not finite")
        array = array.astype(np.int32 if kind == "segmentation" else np.float32)
        target = zarr.create_array(str(out), shape=array.shape, chunks=tuple(min(64, n) for n in array.shape),
                                   dtype=array.dtype, overwrite=True)
        target[:] = array
        return _grid(target, image, out)
    import zfpy
    from zarr.codecs.numcodecs import ZFPY

    image = sitk.ReadImage(str(result), sitk.sitkVectorFloat32)
    array = sitk.GetArrayFromImage(image).astype(np.float32)
    chunks = (*[min(64, n) for n in array.shape[:-1]], array.shape[-1])
    target = zarr.create_array(str(out), shape=array.shape, chunks=chunks, dtype="float32", overwrite=True,
                               serializer=ZFPY(mode=zfpy.mode_fixed_accuracy, tolerance=TOLERANCE), compressors=None)
    target[:] = array
    return _grid(target, image, out)


def _grid(target, image: sitk.Image, out: Path) -> Path:
    """The result's grid in the store's attributes: the server holds it to the case's, as fidopt score does."""
    target.attrs.update(spacing=list(image.GetSpacing()), origin=list(image.GetOrigin()), direction=list(image.GetDirection()))
    return out


def _token() -> str:
    import os

    from huggingface_hub import get_token

    token = os.environ.get("HF_TOKEN") or get_token()
    if not token:
        raise SystemExit("A Hugging Face token is needed: HF_TOKEN, or `hf auth login`.")
    return token


def _session():
    """A session that tries a request again after a network failure or a server error, waiting longer each time."""
    import requests
    from urllib3.util import Retry

    session, retry = requests.Session(), Retry(5, backoff_factor=1, status_forcelist=[500, 502, 503, 504], allowed_methods=None,
                                               raise_on_status=False)
    for scheme in ("http://", "https://"):
        session.mount(scheme, requests.adapters.HTTPAdapter(max_retries=retry))
    return session


def _call(session, method: str, url: str, **kwargs):
    try:
        response = getattr(session, method)(url, **kwargs)
    except OSError as error:  # requests' ConnectionError is one: the server is down, or the address wrong
        raise SystemExit(f"{method.upper()} {url}: the server does not answer ({error.__class__.__name__})") from error
    if response.status_code >= 400:
        raise SystemExit(f"{method.upper()} {url}: {response.status_code} {response.text}")
    return response.json()


def submit(method: str, dataset: str, outputs: Path, server: str = "http://127.0.0.1:8000", resume: str | None = None,
           session=None, wait: float = 5.0) -> dict:
    """The line the server scores ``outputs`` to; the submission opened (or resumed), filled, then scored."""
    from .corpus import RESULTS, descriptor, task

    session = session or _session()
    headers = {"Authorization": f"Bearer {_token()}"}
    base = server.rstrip("/")
    if resume:
        identifier = resume
        cases = _call(session, "get", f"{base}/datasets", headers=headers)[dataset]["cases"]
    else:
        opened = _call(session, "post", f"{base}/submissions", json={"method": method, "dataset": dataset}, headers=headers)
        identifier, cases = opened["id"], opened["cases"]
        print(f"submission {identifier}: {len(cases)} cases, {opened['left']} scored submissions left on {dataset} in the window")
    received = _call(session, "get", f"{base}/submissions/{identifier}", headers=headers)["received"]
    kind = task(descriptor(dataset))
    with tempfile.TemporaryDirectory(prefix="fidopt_submit_") as scratch:
        for slug in cases:
            path = outputs / f"{slug}.nii.gz"
            if not path.exists():
                raise SystemExit(f"{path}: no {RESULTS[kind]} for this test case")
            local = store(path, Path(scratch) / f"{slug}.zarr", kind)
            for file in sorted(p for p in local.rglob("*") if p.is_file()):
                name = f"{slug}.zarr/{file.relative_to(local)}"
                content = file.read_bytes()
                if received.get(name) != hashlib.sha256(content).hexdigest():  # what the server holds is not sent again
                    _call(session, "put", f"{base}/submissions/{identifier}/{name}", data=content, headers=headers)
    _call(session, "post", f"{base}/submissions/{identifier}/score", headers=headers)
    while (record := _call(session, "get", f"{base}/submissions/{identifier}", headers=headers))["status"] == "scoring":
        time.sleep(wait)
    if record["status"] != "scored":
        raise SystemExit(f"submission {identifier} was not scored: {record.get('error')}")
    return record["line"]
