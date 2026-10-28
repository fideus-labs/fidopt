"""Brachial plexus in neck ultrasound videos: one folder a patient, one frame of the patient's video, from the authors'
Harvard Dataverse deposit (doi:10.7910/DVN/EVLM8B, version 1.0), whose three zips, one a scanner, are read by HTTP range
requests.

    python prepare.py --pool OUT [--training]   one empty folder a video of SonoCorpus's test list, or with --training
                                                of its training and validation lists, for fidopt draw
    python prepare.py SOURCE OUT [CASE ...]     the cases named, by default the descriptor's test and development cases

SOURCE is "dataverse", each zip then read by its Dataverse file id, or a folder holding eSaote.zip, Sonosite.zip and
Butterfly.zip. source.json pins each zip's file id, size and MD5: Dataverse never changes a published file, the size is
checked on the remote zip and the MD5 on a local one, and zipfile checks every member read against its CRC-32. The lists
of SonoCorpus (splits/Brachial-Plexus_*.txt, doi:10.5281/zenodo.22770825) are in source.json: the 220 videos with a plexus,
the six eSaote videos with none and the demonstration video left out.

A case is <scanner>_<video> (eSaote_1032, Sonosite_s005, Butterfly_b240), and its frame is chosen from
bb_annotations/<video>.txt, which gives each frame's boxes and who placed them: the lower middle of the frames whose boxes
the anaesthesiologist drew by hand (tracker "human"; "csrt" and "kcf" frames were carried by a tracker). image.nii.gz is
that frame of videos/<video>.mp4 as ffmpeg decodes it (frame n of the stream, n from 0), in colour, one vector of red,
green and blue a pixel; the files give no pixel size, so its spacing is 1. labels.nii.gz is the provider's mask of that
frame, ac_masks/<video>/<video>_<nnn>.jpg, a JPEG, so a pixel is brachial_plexus (1) where it is above 127.
Needs SimpleITK, numpy, Pillow and ffmpeg on the PATH, and requests for Dataverse.
"""
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import Remote

HERE = Path(__file__).parent


def hand_frame(boxes: bytes) -> int:
    """The lower middle of the frames whose boxes were drawn by hand."""
    drawn = []
    for line in boxes.decode().splitlines():
        if line.strip():
            (number, entry), = json.loads(line).items()
            if entry["tracker"] == "human" and entry["bounding_boxes"] not in (None, "None") and json.loads(entry["bounding_boxes"]):
                drawn.append(int(number))
    drawn.sort()
    return drawn[(len(drawn) - 1) // 2]


def decode(video: bytes, number: int, shape: tuple) -> np.ndarray:
    """Frame ``number`` of an MP4, red, green and blue."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as file:
        file.write(video)
        file.flush()
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", file.name, "-vf", f"select=eq(n\\,{number})", "-frames:v", "1",
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    assert len(raw) == shape[0] * shape[1] * 3, f"frame {number}: {len(raw)} bytes for a {shape} frame"
    return np.frombuffer(raw, np.uint8).reshape(*shape, 3)


def main() -> None:
    pins = json.loads((HERE / "source.json").read_text())
    if sys.argv[1] == "--pool":
        for case in pins["sonocorpus_train_val" if "--training" in sys.argv else "sonocorpus_test"]:
            (Path(sys.argv[2]) / case).mkdir(parents=True, exist_ok=True)
        return
    source, out = sys.argv[1], Path(sys.argv[2])
    info = json.loads((HERE / "dataset.json").read_text())
    archives = {}

    def archive(scanner: str) -> zipfile.ZipFile:
        if scanner not in archives:
            file_id, size, md5 = pins["files"][scanner]
            if source == "dataverse":
                remote = Remote(f"https://dataverse.harvard.edu/api/access/datafile/{file_id}", expires=1800)
                assert remote.size == size, f"{scanner}.zip: {remote.size} bytes, not the {size} pinned"
                archives[scanner] = zipfile.ZipFile(io.BufferedReader(remote, 1 << 16))
            else:
                path = Path(source, f"{scanner}.zip")
                with path.open("rb") as stream:
                    if hashlib.file_digest(stream, "md5").hexdigest() != md5:
                        raise SystemExit(f"{path}: not the zip pinned in source.json")
                archives[scanner] = zipfile.ZipFile(path)
        return archives[scanner]

    for case in sys.argv[3:] or info["cases"] + info["development"]:
        scanner, video = case.split("_", 1)
        zip_ = archive(scanner)
        number = hand_frame(zip_.read(f"{scanner}/bb_annotations/{video}.txt"))
        plexus = np.array(Image.open(io.BytesIO(zip_.read(f"{scanner}/ac_masks/{video}/{video}_{number:03d}.jpg"))).convert("L")) > 127
        assert plexus.any(), f"{case}: frame {number} has an empty mask"
        frame = decode(zip_.read(f"{scanner}/videos/{video}.mp4"), number, plexus.shape)
        folder = out / case
        folder.mkdir(parents=True, exist_ok=True)
        image = sitk.GetImageFromArray(frame, isVector=True)
        labels = sitk.GetImageFromArray(plexus.astype(np.uint8))
        labels.CopyInformation(image)
        sitk.WriteImage(image, str(folder / "image.nii.gz"), True)
        sitk.WriteImage(labels, str(folder / "labels.nii.gz"), True)
        print(case, f"frame {number}", f"plexus {plexus.mean():.1%} of the image", flush=True)


if __name__ == "__main__":
    main()
