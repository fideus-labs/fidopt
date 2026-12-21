"""The runner of a KonfAI app as a method, for the three tasks: fidopt run gives it the app the method is (FIDOPT_APP, as
konfai-apps names one: <repository>[@<revision>]:<App>[#<preset>]) and its settings (FIDOPT_APP_SET, NAME=VALUE a line,
for --set), and runs it through konfai-apps, which fetches the app and installs its requirements on first use.

    app.py registration FIXED MOVING OUTDIR FIXED_MODALITY MOVING_MODALITY [FIXED_MASK MOVING_MASK]
        writes OUTDIR/DVF.nii.gz: the app's DisplacementField (or its Transform.h5 sampled there) on the fixed grid, in
        mm along the ITK (LPS) world axes. A setting may take {fixed_modality}, {moving_modality} and {registration}:
        rigid where fidopt run says so (FIDOPT_REGISTRATION), deformable otherwise.
    app.py segmentation IMAGE OUTDIR MODALITY [MASK]
        writes OUTDIR/SEG.nii.gz, the app's label map on the image's grid, and OUTDIR/terminology.json, the app's own
        label ids and names (app.json's "terminology"), which the benchmark matches with the dataset's by name.
    app.py synthesis IMAGE OUTDIR SOURCE_MODALITY TARGET_MODALITY [MASK]
        writes OUTDIR/SYN.nii.gz, the app's synthetic image on the image's grid, in the target modality's units.

A mask goes to a segmentation or synthesis app when the dataset gives one and the app's app.json declares a second
input. It runs in fidopt's Python (or FIDOPT_APP_PYTHON), with konfai-apps beside it, or the
command FIDOPT_APP_RUNNER names (another runner of konfai-apps' interface, its arguments included: konfai-edge-apps,
KonfAI Edge). FIDOPT_APPS names a local folder of apps, used for an app it holds. The GPU is the first
CUDA_VISIBLE_DEVICES lists, or none.
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import SimpleITK as sitk


def manifest(app: str) -> Path:
    """The app's app.json, next to the app or from the Hugging Face cache at the revision konfai-apps runs (a preset's
    is its app's)."""
    app = app.split("#")[0]
    if ":" not in app:
        return Path(app) / "app.json"
    from huggingface_hub import hf_hub_download
    from konfai_apps.app_repository import split_repo_reference  # the revision konfai-apps runs: after @, else its release's tag
    repository, entry = app.rsplit(":", 1)
    repository, revision = split_repo_reference(repository)
    return Path(hf_hub_download(repository, f"{entry}/app.json", repo_type="model", revision=revision))


def grid(path: str) -> tuple:
    """An image's size, origin, spacing and direction, read without its voxels."""
    if path.endswith(".ome.zarr"):
        from konfai.utils.ome_zarr import get_ome_zarr_info
        info = get_ome_zarr_info(path)
        return info["canonical_shape"][:0:-1], *(info["standard_geometry"][k] for k in ("Origin", "Spacing", "Direction"))
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.ReadImageInformation()
    return reader.GetSize(), reader.GetOrigin(), reader.GetSpacing(), reader.GetDirection()


def main(task: str, *arguments: str) -> None:
    runner = shlex.split(os.environ.get("FIDOPT_APP_RUNNER") or str(Path(sys.executable).parent / "konfai-apps"))
    if not shutil.which(runner[0]):
        sys.exit(f"no konfai-apps at {runner[0]}: pip install fidopt installs it beside its Python")
    if not (app := os.environ.get("FIDOPT_APP")):
        sys.exit("the app to run is FIDOPT_APP, which fidopt run sets")
    name = app.split(":", 1)[-1]
    if os.environ.get("FIDOPT_APPS") and (Path(os.environ["FIDOPT_APPS"]) / name.split("#")[0]).is_dir():
        app = str(Path(os.environ["FIDOPT_APPS"]) / name)  # an app's folder, its preset kept
    settings = [line for line in os.environ.get("FIDOPT_APP_SET", "").splitlines() if line]
    if task == "registration":
        fixed, moving, out, fixed_modality, moving_modality, *masks = arguments
        inputs = [fixed, moving, *(masks if len(masks) == 2 and all(masks) else [])]
        settings = [s.replace("{fixed_modality}", fixed_modality).replace("{moving_modality}", moving_modality)
                    .replace("{registration}", os.environ.get("FIDOPT_REGISTRATION") or "deformable") for s in settings]
    else:
        image, out, *rest = arguments
        mask = rest[1 if task == "segmentation" else 2:][:1]
        known = json.loads(manifest(app).read_text())
        if task == "segmentation" and not known.get("terminology"):  # before the run: its label ids could not be named
            sys.exit(f"{app}: its app.json names no terminology, the ids and names of the structures it writes")
        inputs = [image, *(mask if mask and mask[0] and len(known["inputs"]) >= 2 else [])]
    out = Path(out).resolve()
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]  # KonfAI names a GPU as that variable lists it
    tta = os.environ.get("FIDOPT_APP_TTA")  # the test-time copies the authors run ("tta"), which konfai-apps runs only when told
    # --force-update: the app as published, not the copy the cache kept (konfai-apps reads a cached file as it is)
    done = subprocess.run([*runner, "infer", app, *(x for i in inputs for x in ("-i", str(Path(i).resolve()))), "-o", str(out / "app"),
                           "--tmp-dir", str(out / "tmp"), "--force-update", *(["--gpu", gpu] if gpu else []),
                           *(f"--set={s}" for s in settings), *(["--tta", tta] if tta else [])])
    if done.returncode:
        sys.exit(done.returncode)
    written = [p for p in (out / "app").rglob("*") if "Evaluations" not in p.parts]
    if task == "registration":  # a displacement field, or a transform (the IMPACT-Reg presets) sampled on the fixed grid
        field = next((p for p in written if p.name in ("DisplacementField.mha", "Transform.h5")), None)
        if field is None:
            sys.exit(f"the app wrote no DisplacementField.mha nor Transform.h5 under {out / 'app'}")
        result = (sitk.TransformToDisplacementField(sitk.ReadTransform(str(field)), sitk.sitkVectorFloat64, *grid(str(Path(fixed).resolve())))
                  if field.suffix == ".h5" else sitk.ReadImage(str(field)))
        sitk.WriteImage(sitk.Cast(result, sitk.sitkVectorFloat32), str(out / "DVF.nii.gz"))
    else:  # one image; a label map comes with its terminology
        images = sorted(p for p in written if p.suffix == ".mha" and p.name != "InferenceStack.mha")
        if len(images) != 1:
            sys.exit(f"the app wrote {len(images)} .mha files under {out / 'app'}, one image is expected")
        result = sitk.ReadImage(str(images[0]))  # a label map as the app wrote it: fidopt refuses one that is not whole numbers
        if task == "segmentation":
            sitk.WriteImage(result, str(out / "SEG.nii.gz"))
            (out / "terminology.json").write_text(json.dumps({k: v["name"] for k, v in known["terminology"].items()}))
        else:
            sitk.WriteImage(sitk.Cast(result, sitk.sitkFloat32), str(out / "SYN.nii.gz"))
    shutil.rmtree(out / "app"), shutil.rmtree(out / "tmp", ignore_errors=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
