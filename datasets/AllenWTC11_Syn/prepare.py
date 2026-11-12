"""Allen Institute hiPSC single-cell image dataset (Viana et al., Nature 2023; s3://allencell/aics/
hipsc_single_cell_image_dataset, Allen Institute for Cell Science terms of use, no account): one folder a field of view
of live gene-edited WTC-11 hiPS cells, the 3D bright-field stack (the source) and the DNA (Hoechst 33342) stack (the
target) of one acquisition.

    python prepare.py --pool OUT          one empty folder a plate's field of view, for fidopt draw
    python prepare.py --pin               source.json: each case's file and ETag
    python prepare.py RAW OUT [CASE ...]  the cases named, by default the descriptor's test and development cases

metadata.csv (1.7 GB, one row a cell, read as a stream against its ETag) gives each field of view its plate and cell
line. The pool is one field a plate, the plate's lowest FOVId, leaving out the 22 plates of the label-free data
(../AllenLabelFree_Syn), whose 80 lamin B1 fields this dataset holds 71 of, and the 62 plates of 2018-10 onwards whose files
are "alignV2" (<hash>_<name>.tiff): there the bright field and the DNA come from two cameras, the DNA camera's image
brought onto the other by the provider's alignment, so the pair is registered, not taken on one grid. A case is named after its file
(fov_path/<hash>_<name>.ome.tiff), fetched whole into RAW with If-Match on the ETag source.json pins for the
descriptor's cases, or on the one the bucket lists for any other. The OME-TIFF holds about 43
to 75 planes of 4 or 7 channels, all taken by one camera; the channels are taken by their OME names:

- brightfield.nii.gz, the source: "Bright_100" (or "Bright_100X" in early files, "TL 100x" in some of 2018), the transmitted-light bright field, uint16 as delivered;
- dna.nii.gz, the target: "H3342", the Hoechst 33342 stack of the same acquisition, uint16 as delivered;
- mask.nii.gz: the whole field.

The voxel size is the OME's PhysicalSize (X, Y, Z), in micrometres written as if millimetres. Needs SimpleITK, numpy,
requests, tifffile and imagecodecs (the files are LZW-compressed; tifffile 2026.6.1, imagecodecs 2026.3.6 were used).
"""
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

HERE = Path(__file__).resolve().parent
BUCKET = "https://allencell.s3.amazonaws.com/"
PREFIX = "aics/hipsc_single_cell_image_dataset/"
METADATA = ("metadata.csv", "abf93a812e0be6f439dda5ec7d91a281-202")
LABEL_FREE = ("https://raw.githubusercontent.com/AllenCellModeling/pytorch_fnet/e1f51f50a641af048f76d71c9ce03a740ab33195/data/csvs/lamin_b1.csv",
              "38d0a3182277c8b9d8e727773e40202703ca6c18b3dfe4aa66a851e039503aba")  # as ../AllenLabelFree_Syn pins it


def name(key: str) -> str:
    """fov_path/<hash>_<plate>_100X_<date>_<scene>.ome.tiff -> <plate>_100X_<date>_<scene>"""
    return key.rsplit("/", 1)[1].split("_", 1)[1].removesuffix(".ome.tiff")


def fields() -> dict[str, dict]:
    """One row a field of view of metadata.csv (FOVId, structure_name, fov_path, PlateId), streamed."""
    csv.field_size_limit(1 << 30)
    found = {}
    with _session().get(BUCKET + PREFIX + METADATA[0], headers={"If-Match": f'"{METADATA[1]}"'}, stream=True, timeout=600) as reply:
        reply.raise_for_status()
        reply.encoding = "utf-8"
        for row in csv.DictReader(reply.iter_lines(decode_unicode=True)):
            found.setdefault(row["FOVId"], {k: row[k] for k in ("FOVId", "structure_name", "fov_path", "PlateId")})
    assert len(found) == 18100, "metadata.csv changed"
    return found


def pool(found: dict) -> dict[str, dict]:
    """The lowest FOVId of each plate, the label-free data's plates left out: name -> row."""
    data = _session().get(LABEL_FREE[0], timeout=300).content  # the label-free authors' 80 lamin B1 fields
    assert hashlib.sha256(data).hexdigest() == LABEL_FREE[1], "lamin_b1.csv: not the file pinned"
    lamin = {Path(r["path_czi"]).stem.split("_")[0] for r in csv.DictReader(io.StringIO(data.decode()))}
    assert len(lamin) == 22, lamin
    first = {}
    for row in sorted(found.values(), key=lambda r: int(r["FOVId"])):
        if row["PlateId"] not in lamin and "alignV2" not in row["fov_path"]:  # alignV2: two cameras, aligned by the provider
            first.setdefault(row["PlateId"], row)
    return {name(r["fov_path"]): r for r in first.values()}


def listing(wanted: set[str]) -> dict[str, dict]:
    """The bucket's file of each case wanted: name -> {key, etag}."""
    out, token = {}, None
    while True:
        query = {"list-type": "2", "prefix": PREFIX + "fov_path/", **({"continuation-token": token} if token else {})}
        text = _session().get(BUCKET, params=query, timeout=300).text
        for key, etag in re.findall(r"<Key>([^<]*)</Key>.*?<ETag>&quot;([^&]*)&quot;</ETag>", text, re.S):
            if name(key) in wanted:
                out[name(key)] = {"key": key, "etag": etag}
        token = (re.findall(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", text) or [None])[0]
        if not token:
            break
    assert set(out) == wanted, wanted - set(out)
    return out


def main() -> None:
    if sys.argv[1] == "--pool":
        for case in pool(fields()):
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    info = json.loads((HERE / "dataset.json").read_text())
    if sys.argv[1] == "--pin":
        files = listing(set(info["cases"] + info["development"]))
        (HERE / "source.json").write_text(json.dumps(dict(sorted(files.items())), indent=1) + "\n")
        return
    source = json.loads((HERE / "source.json").read_text())
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    cases = sys.argv[3:] or info["cases"] + info["development"]
    if other := set(cases) - source.keys():  # not pinned: the file and ETag the bucket lists
        source |= listing(other)
    for case in cases:
        path = raw / f"{case}.ome.tiff"
        if not path.exists():
            raw.mkdir(parents=True, exist_ok=True)
            with _session().get(BUCKET + source[case]["key"], headers={"If-Match": f'"{source[case]["etag"]}"'}, stream=True, timeout=600) as reply, \
                    open(path.with_suffix(".part"), "wb") as stream:
                reply.raise_for_status()
                for chunk in reply.iter_content(1 << 22):
                    stream.write(chunk)
            path.with_suffix(".part").replace(path)
        with tifffile.TiffFile(path) as tiff:
            xml = tiff.ome_metadata
            series = tiff.series[0]
            assert series.axes == "ZCYX", (case, series.axes)
            first = re.search(r"<Pixels [^>]*>.*?</Pixels>", xml, re.S).group()  # the file's first image (early files list a 10x one too)
            channels = re.findall(r'<Channel [^>]*Name="([^"]+)"', first)
            pixels = dict(re.findall(r'(PhysicalSize[XYZ])="([0-9.]+)"', re.search(r"<Pixels [^>]*>", first).group()))
            bright = next(c for c in channels if c.startswith(("Bright_100", "TL 100x")))  # Bright_100, Bright_100X or TL 100x
            stack = series.asarray()
        assert len(channels) == stack.shape[1], (case, channels)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        for channel, file in ((bright, "brightfield"), ("H3342", "dna")):
            image = sitk.GetImageFromArray(np.ascontiguousarray(stack[:, channels.index(channel)]))
            image.SetSpacing(tuple(float(pixels[f"PhysicalSize{a}"]) for a in "XYZ"))
            sitk.WriteImage(image, str(folder / f"{file}.nii.gz"), True)
        mask = sitk.Image(image.GetSize(), sitk.sitkUInt8) + 1
        mask.CopyInformation(image)
        sitk.WriteImage(mask, str(folder / "mask.nii.gz"), True)
        dna = stack[:, channels.index("H3342")]
        print(case, stack.shape, [round(float(pixels[f"PhysicalSize{a}"]), 4) for a in "XYZ"], "dna 50/99.9%:", np.percentile(dna, [50, 99.9]).round().tolist(), flush=True)


if __name__ == "__main__":
    main()
