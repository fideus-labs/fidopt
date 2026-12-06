"""AIND SmartSPIM: one folder a brain, two channels of one stitched session at one level of the provider's pyramid,
from the Allen Institute for Neural Dynamics' public bucket aind-open-data (anonymous, CC BY 4.0).

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

RAW keeps the chunks as the bucket serves them, under their keys. The pool is pool.txt, the 227 brains the
descriptor's notes keep: their rule reads the images, so the list is kept here rather than redrawn from the bucket.
sources.json names the stitched asset of each of the descriptor's cases (its name carries the session and the
stitching time, and the bucket never rewrites it), its two channels (fixed, moving) and the sha256 of each channel's
level as read here. Another brain of the pool is found in the bucket's listing: its subject's latest stitched asset,
as the pool took it, and its channels Ex_488 (fixed) and Ex_639 (moving). A channel is
<asset>/image_tile_fusing/OMEZarr/<channel>.zarr: Zarr v2, OME-NGFF 0.4, axes t, c, z, y, x in µm, uint16 big-endian,
128^3 chunks, zstd. Its level LEVEL is read chunk by chunk over HTTPS, one request at a time, each object checked
against the MD5 the bucket gives as its ETag, the t and c axes (one each) dropped, checked against the pinned sha256
where there is one (of the level's values as little-endian uint16, z, y, x in C order) and written as an uncompressed
MetaImage (fidopt reads it by blocks), at the level's scale, the first voxel at the origin: the two channels of a
brain share one grid, voxel for voxel.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numcodecs
import numpy as np
import requests
import SimpleITK as sitk

BUCKET = "https://aind-open-data.s3.amazonaws.com/"
LEVEL = 3  # 8 times level 0 along each axis: 14.4 x 14.4 x 16 µm

session = requests.Session()


def get(key: str, raw: Path) -> bytes | None:
    """The object at key, kept under RAW; None for a chunk the store leaves out (Zarr: all fill value, 0)."""
    path = raw / key
    if not path.exists():
        reply = session.get(BUCKET + key, timeout=300)
        if reply.status_code == 404 and not key.endswith(("zattrs", "zarray")):
            return None
        reply.raise_for_status()
        etag = reply.headers["ETag"].strip('"')
        if "-" not in etag and hashlib.md5(reply.content).hexdigest() != etag:  # a multipart upload's ETag is no MD5
            raise OSError(f"{key}: not the object the bucket lists (ETag {etag})")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".part").write_bytes(reply.content)
        path.with_suffix(".part").rename(path)
    return path.read_bytes()


def folders(prefix: str) -> list[str]:
    """The bucket's folders right under prefix, by key."""
    text = session.get(BUCKET, params={"list-type": "2", "prefix": prefix, "delimiter": "/"}, timeout=300).text
    return [p.rstrip("/") for p in re.findall(r"<CommonPrefixes><Prefix>([^<]*)</Prefix>", text)]


def listed(case: str) -> dict:
    """The source of a brain sources.json does not name: its subject's latest stitched asset (by name: the session, then
    the stitching time), as the pool took it, and its 488 and 639 nm channels."""
    asset = max(p for p in folders(f"SmartSPIM_{case}_") if "_stitched_" in p)
    channels = [p.rpartition("/")[2].removesuffix(".zarr") for p in folders(f"{asset}/image_tile_fusing/OMEZarr/")]
    (fixed,), (moving,) = ([c for c in channels if c.startswith(f"Ex_{nm}_")] for nm in (488, 639))
    return {"asset": asset, "fixed": fixed, "moving": moving}


def channel(raw: Path, asset: str, name: str) -> sitk.Image:
    root = f"{asset}/image_tile_fusing/OMEZarr/{name}.zarr/"
    attrs = json.loads(get(root + ".zattrs", raw))["multiscales"][0]
    meta = json.loads(get(root + f"{LEVEL}/.zarray", raw))
    assert [a["name"] for a in attrs["axes"]] == list("tczyx") and meta["shape"][:2] == [1, 1], (asset, name)
    assert meta["dtype"] == ">u2" and meta["dimension_separator"] == "/" and meta["compressor"]["id"] == "zstd", meta
    codec, shape, chunk = numcodecs.Zstd(), meta["shape"][2:], meta["chunks"][2:]
    values = np.zeros(shape, "<u2")
    for index in np.ndindex(*[-(-n // c) for n, c in zip(shape, chunk)]):
        data = get(root + f"{LEVEL}/0/0/" + "/".join(map(str, index)), raw)
        if data is None:
            continue
        block = np.frombuffer(codec.decode(data), ">u2").reshape(chunk)
        where = tuple(slice(i * c, min((i + 1) * c, n)) for i, c, n in zip(index, chunk, shape))
        values[where] = block[tuple(slice(0, s.stop - s.start) for s in where)]
    image = sitk.GetImageFromArray(values)
    scale = attrs["datasets"][LEVEL]["coordinateTransformations"][0]["scale"][2:]
    image.SetSpacing(scale[::-1])  # x, y, z
    return image


def main(raw: Path, out: Path, names: list[str]) -> None:
    sources = json.loads((Path(__file__).parent / "sources.json").read_text())
    for case in names or sources:
        source, folder = sources.get(case) or listed(case), out / case
        if all((folder / f"{side}.mha").exists() for side in ("fixed", "moving")):
            continue
        folder.mkdir(parents=True, exist_ok=True)
        for side in ("fixed", "moving"):
            image = channel(raw, source["asset"], source[side])
            digest = hashlib.sha256(sitk.GetArrayViewFromImage(image).tobytes()).hexdigest()
            if source.get("sha256", {}).get(side, digest) != digest:
                raise SystemExit(f"{case} {side}: not the level pinned ({digest})")
            sitk.WriteImage(image, str(folder / f"{side}.mha"), False)
            print(case, side, source[side], image.GetSize(), digest, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        for case in (Path(__file__).parent / "pool.txt").read_text().split():
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:])
