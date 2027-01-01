"""The runner of a KonfAI app as a method, for the three tasks: fidopt run gives it the app the method is (FIDOPT_APP, as
konfai-apps names one: <repository>[@<revision>]:<App>[#<preset>], or an app's folder) and its settings
(FIDOPT_APP_SET, NAME=VALUE a line, for --set), and runs it through konfai-apps, or impact-reg-konfai on a pair to
register (``command``), which read the app from the cache the fetch filled.

    app.py fetch
        the app, fetched whole into the Hugging Face cache with the apps it needs, its requirements installed
        (konfai-apps download): fidopt does it once a process, before the first case, the app named at the commit its
        cases then run (run.fetch).

    app.py registration FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK MOVING_MASK]
        writes OUTDIR/DVF.mha: the app's DisplacementField (or its Transform sampled there) on the fixed grid, in
        mm along the ITK (LPS) world axes. A setting may take {fixed_modality}, {moving_modality} and {registration}:
        rigid where fidopt run says so (FIDOPT_REGISTRATION), deformable otherwise.
    app.py segmentation IMAGE OUTDIR MODALITY [MASK]
        writes OUTDIR/SEG.nii.gz, the app's label map on the image's grid, in the app's own label ids.
    app.py synthesis IMAGE OUTDIR SOURCE_MODALITY TARGET_MODALITY [MASK]
        writes OUTDIR/SYN.nii.gz, the app's synthetic image on the image's grid, in the target modality's units.

An image too large for the machine fails, never run on a coarser grid (--no-downsample, --out-of-core whole). IMPACT-Reg's
own presets alone run out of core, on every pair (--out-of-core sampled; PROTOCOL.md, "The command that runs it").

A mask goes to the app when fidopt run gives one: when the dataset has one and the app's app.json declares an input for
it. It runs in the Python of the apps (fidopt setup's, or FIDOPT_APP_PYTHON), with konfai-apps and impact-reg-konfai
beside it, or the command FIDOPT_APP_RUNNER names in place of both (another runner of konfai-apps' interface, its
arguments included: konfai-edge-apps, KonfAI Edge). The GPU is the first CUDA_VISIBLE_DEVICES lists, or none.
"""
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import SimpleITK as sitk


def grid(path: Path) -> tuple:
    """An image's size, origin, spacing and direction, read without its voxels."""
    from konfai_apps import entry_of
    dataset, group, case = entry_of(path)
    shape, header = dataset.get_infos(group, case)
    return shape[:0:-1], *(header.get_np_array(k).tolist() for k in ("Origin", "Spacing", "Direction"))


def command(app: str, inputs: list[str], pair: bool) -> list[str]:
    """What runs the app on these images, but for the options both commands take. impact-reg-konfai registers a ``pair``:
    IMPACT-Reg's own presets (from their repository, not a folder) out of core, any other app on two whole volumes.
    konfai-apps runs the rest, an app of 2D images included, which it gives the images as they are."""
    if pair and not os.environ.get("FIDOPT_APP_RUNNER"):
        from impact_reg_konfai import PRESETS_REPO
        own = app.partition(":")[0].partition("@")[0] == PRESETS_REPO
        if own or len(grid(Path(inputs[0]))[0]) == 3:
            named = zip(("--fixed-images", "--moving-images", "--fixed-mask", "--moving-mask"), inputs)
            return [*runner("impact-reg-konfai"), "register", app, *(x for one in named for x in one), "--fields-only",
                    *(("--out-of-core", "sampled", "--output-format", "mha") if own else ("--out-of-core", "whole"))]
    return [*runner(), "infer", app, *(x for i in inputs for x in ("-i", i)), "--no-downsample"]


def runner(name: str = "konfai-apps") -> list[str]:
    """The command ``name`` beside this Python, or what FIDOPT_APP_RUNNER names."""
    found = shlex.split(os.environ.get("FIDOPT_APP_RUNNER", "")) or [str(Path(sys.executable).parent / name)]
    if not shutil.which(found[0]):
        sys.exit(f"no {name} at {found[0]}: run fidopt setup")
    return found


def main(task: str, *arguments: str) -> None:
    if not (app := os.environ.get("FIDOPT_APP")):
        sys.exit("the app to run is FIDOPT_APP, which fidopt run sets")
    if task == "fetch":
        print(f"fetching {app}", flush=True)
        done = subprocess.run([*runner(), "download", app], capture_output=True, text=True)
        if done.returncode:
            sys.exit((done.stdout + done.stderr).strip()[-3000:] or f"konfai-apps download {app} failed")
        return
    settings = [line for line in os.environ.get("FIDOPT_APP_SET", "").splitlines() if line]
    if task == "registration":
        fixed, moving, out, fixed_modality, moving_modality, *masks = arguments
        inputs = [fixed, moving, *(masks if len(masks) == 2 and all(masks) else [])]
        settings = [s.replace("{fixed_modality}", fixed_modality).replace("{moving_modality}", moving_modality)
                    .replace("{registration}", os.environ.get("FIDOPT_REGISTRATION") or "deformable") for s in settings]
    else:
        image, out, *rest = arguments
        mask = rest[1 if task == "segmentation" else 2:][:1]  # given when the app takes one (run._on_image)
        inputs = [image, *(mask if mask and mask[0] else [])]
    out = Path(out).resolve()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]  # KonfAI names a GPU as that variable lists it
    tta = os.environ.get("FIDOPT_APP_TTA")  # the test-time copies the authors run ("tta"), which konfai-apps runs only when told
    done = subprocess.run([*command(app, [str(Path(i).resolve()) for i in inputs], task == "registration"), "-o", str(out / "app"),
                           "--tmp-dir", str(out / "tmp"), *(["--gpu", gpu] if gpu else []),
                           *(f"--set={s}" for s in settings), *(["--tta", tta] if tta else [])])
    if done.returncode:
        sys.exit(done.returncode if done.returncode > 0 else 128 - done.returncode)  # a signal, as a shell says it
    from konfai_apps import case_volumes, entry_of, is_stack
    written = [p for p in case_volumes(out / "app", 1)["P000"] if not is_stack(p)]  # for its case, in whatever format
    if task == "registration":  # a displacement field, or a transform (the IMPACT-Reg presets)
        named = {entry_of(p)[1]: p for p in written}
        if not (path := named.get("DisplacementField", named.get("Transform"))):
            sys.exit(f"the app wrote no DisplacementField nor Transform under {out / 'app'}")
        if path.suffix == ".mha":  # as it is: this process's memory is counted with the app's
            path.rename(out / "DVF.mha")
        else:
            dataset, name, case = entry_of(path)
            field = dataset.read_image(name, case) if name == "DisplacementField" else sitk.TransformToDisplacementField(
                dataset.read_transform(name, case), sitk.sitkVectorFloat64, *grid(Path(fixed).resolve()))
            sitk.WriteImage(sitk.Cast(field, sitk.sitkVectorFloat32), str(out / "DVF.mha"))
    else:  # one image
        if len(written) != 1:
            sys.exit(f"the app wrote {len(written)} images under {out / 'app'}, one is expected")
        dataset, name, case = entry_of(written[0])
        result = dataset.read_image(name, case)  # a label map as the app wrote it: fidopt refuses one that is not whole numbers
        if task == "segmentation":
            sitk.WriteImage(result, str(out / "SEG.nii.gz"))
        else:
            sitk.WriteImage(sitk.Cast(result, sitk.sitkFloat32), str(out / "SYN.nii.gz"))
    shutil.rmtree(out / "app"), shutil.rmtree(out / "tmp", ignore_errors=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
