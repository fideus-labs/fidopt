"""Pig lung CT: one folder a pair, state T01 (fixed) against each of the states T02 to T14 (moving), from the two
archives of zenodo.org/records/1400558 (Images.rar, 3.3 GB, and Landmarks.rar).

    python prepare.py Images.rar Landmarks.rar OUT

The archives are RAR5, read with unrar-cffi (pip install unrar-cffi, RARLAB's own decoder, which checks each file's
CRC). Each state's ITK MetaImage (Images/Part1/3D CT/ITK Format/Txx.mhd and Txx.raw, its DICOM series voxel for voxel,
in Hounsfield units) and its 120 landmarks (LandmarksIn3DCT/landmark_Txx.txt, voxel indices from 0, the same row the
same point in every state) are copied byte for byte, with one fix: the header becomes fixed_CT.mhd or moving_CT.mhd
and names its own Txx.raw, hard-linked between the cases that share it. The provider's T13.mhd names T12.raw, while its
size, origin and spacing are those of T13.raw and of the T13 DICOM series: it is pointed at T13.raw.

States T15 to T17 (Images/Part2) are left out, their files being inconsistent: the landmarks of T15 sit one voxel off
along each axis of its volume, and the ITK volumes of T16 and T17 differ from their DICOM series by more than a shift
(39 and 48 HU apart on average at their best whole-voxel shift), with landmarks a constant offset of up to 6 voxels off
them. Measured by matching each landmark's neighbourhood in T01 (a 13-voxel cube, normalised cross-correlation) to the
other state within 6 voxels of its landmark: on T02 to T14 the best shift is zero. The DICOM copies of the CT, the CT
scouts and the X-rays (the dataset's 2D/3D part) are not used.
"""
import os
import re
import sys
from pathlib import Path

from unrar.cffi.unrarlib import RarArchive

images, landmarks, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
REFERENCE, STATES = "T01", [f"T{t:02d}" for t in range(2, 15)]
NAMES = {"mhd": ("fixed_CT.mhd", "moving_CT.mhd"), "txt": ("fixed_landmarks.txt", "moving_landmarks.txt")}


def write(state: str, kind: str, header) -> None:
    """The entry into every case that holds this state: written once, hard-linked into the others."""
    fixed, moving = NAMES.get(kind, (f"{state}.raw",) * 2)
    places = [out / f"{REFERENCE}_{s}" / fixed for s in STATES] if state == REFERENCE else [out / f"{REFERENCE}_{state}" / moving]
    for place in places:
        place.parent.mkdir(parents=True, exist_ok=True)
        place.unlink(missing_ok=True)
    with open(places[0], "wb") as stream:
        header.test(lambda block: stream.write(re.sub(rb"ElementDataFile = \S+", f"ElementDataFile = {state}.raw".encode(), block)
                                                if kind == "mhd" else block))
    for place in places[1:]:
        os.link(places[0], place)


for archive, pattern in ((images, r"Images/Part1/3D CT/ITK Format/(T\d\d)\.(mhd|raw)"),
                         (landmarks, r"Landmarks/LandmarksIn3DCT/landmark_(T\d\d)\.(txt)")):
    with RarArchive.open_for_processing(archive) as entries:
        for header in entries.iterate_headers():
            match = re.fullmatch(pattern, header.FileNameW)
            if match and match[1] in (REFERENCE, *STATES):
                write(match[1], match[2], header)
                print(header.FileNameW, flush=True)
            else:
                header.skip()
