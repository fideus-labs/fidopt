"""SynthRAD2025_HN_MRCT: one folder a patient, from SynthRAD2025's Task 1 training archive, synthRAD2025_Task1_Train.zip
(zenodo.org/records/15373853, 14,846,718,591 bytes, CC BY-NC 4.0), read by HTTP ranges; see ../synthrad.py.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases
    python prepare.py --labels OUT [CASE ...]   then the labels

The pool is the archive's 156 head and neck patients, listed from its members. A case holds ct.mha (fixed), mr.mha
(moving) and mask.mha, copied byte for byte; nothing is written to RAW. The labels, fixed_labels.nii.gz and
moving_labels.nii.gz, are TotalSegmentator's (task total) through ../segment.py: on the CT, and for the MR on a CT
synthesised from it by ImpactSynth (task MR) at the revision pinned below. The recorded test labels came from another
synthesis, not recorded; they stay as recorded. Needs requests.
"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from synthrad import main_2025

SYNTHESIS = "VBoussot/ImpactSynth", "b8c114de2eb805a620c16c21d6b27a1af70d531e", "MR"  # app, revision, task


def labels() -> None:
    import SimpleITK as sitk
    from segment import labels, segment
    out, cases = labels(Path(__file__).parent, "total", {"fixed": "ct.mha"})
    app, revision, task = SYNTHESIS
    for case in cases:
        target = out / case / "moving_labels.nii.gz"
        if target.exists():
            continue
        with tempfile.TemporaryDirectory() as work:
            synthetic = Path(work) / "sct.mha"
            sitk.WriteImage(segment(out / case / "mr.mha", task, app, revision, sitk.sitkFloat32), str(synthetic))
            sitk.WriteImage(segment(synthetic, "total"), str(target), True)
        print(case, "moving", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--labels":
        labels()
    else:
        main_2025(Path(__file__).parent, "Task1", "mr", "HN")
