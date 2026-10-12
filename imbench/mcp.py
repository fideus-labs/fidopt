"""The benchmark as an MCP server, for agents: ``imbench mcp`` over stdio.

What an agent does, in order: find a problem that fits its method, take the cases, loop on the development cases
until its outputs score well, submit to the hidden test a few times a month. Every tool here is a thin layer over
the commands people use, and runs on the agent's machine; only the test is scored elsewhere. The protocol and the
contract of each task are resources, so an agent never has to read the repository.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from mcp.server.mcpserver import MCPServer

from . import evaluation, tables
from .corpus import REPOSITORY, Case, datasets, descriptor, tracks

server = MCPServer("imbench", instructions="Benchmarks for medical image registration, segmentation and synthesis: "
                   "list the problems, fetch the cases, evaluate your outputs on the development cases as often as you "
                   "like, read the leaderboards. Read imbench://protocol first.")

CONTRACTS = {
    "registration": """A case holds fixed.nii.gz and moving.nii.gz, the modality of each (ct, cbct, mr, us, pet, spect, microct, fluorescence,
fundus, xray, photo, chlorophyll) and, when the dataset allows them, fixed_mask.nii.gz and moving_mask.nii.gz. The pair is already aligned, rigidly
for one patient and by an affine transform between two subjects: run only your deformable stage. A 2D dataset
("dimension": 2) holds 2D images as their provider delivers them, a colour photograph one vector of components a pixel.
Write one file per case, <case>.nii.gz: a float32 image on the fixed image's grid with one component per dimension (3,
or 2 in 2D), each voxel holding the displacement u in millimetres along the world axes (ITK, LPS), or in the dataset's
unit when it names one ("unit": "px" when the provider gives no pixel size), such that the fixed point x matches
x + u(x) in the moving image. This is what sitk.DisplacementFieldTransform and ANTs read. A field with a wrong sign,
component order or unit still gives a plausible score: evaluate on the development cases first, the evaluation warns
when a wrong reading of your field scores better than the field itself.
A case without a valid field counts as no registration.""",
}
CONTRACTS["registration"] += """
On a large dataset (whole slides, light-sheet volumes) the images, masks and label maps are multiscale OME-Zarr stores,
<name>.ome.zarr: read the level you can hold and write your field on a grid of your choice, along the fixed image's
axes, that covers the fixed image (the grid of the level you read does). Landmarks are scored at full resolution, labels
at a reduced level, the same for every method."""


def _development() -> Path:
    if "IMBENCH_DEV" not in os.environ:
        raise ValueError("IMBENCH_DEV is not set: the folder that holds the development cases, one folder per dataset.")
    return Path(os.environ["IMBENCH_DEV"])


def _cases(dataset: str, split: str) -> list[Case]:
    info = descriptor(dataset)
    if split == "test":
        from .corpus import root
        return [Case(dataset, name, root() / dataset / name) for name in info["cases"]]
    if split != "development":
        raise ValueError("split is 'development' or 'test'")
    return [Case(dataset, name, _development() / dataset / name) for name in info.get("development", [])]


@server.resource("imbench://protocol", description="The rules behind every number: corpus, evaluation, methods, boards.")
def protocol() -> str:
    return (REPOSITORY / "PROTOCOL.md").read_text()


@server.resource("imbench://contract/{task}", description="What a case holds and what to write, per task.")
def contract(task: str) -> str:
    if task not in CONTRACTS:
        raise ValueError(f"no task {task}: {', '.join(CONTRACTS)}")
    return CONTRACTS[task]


@server.tool(description="The problems: one entry per dataset, with its task, what it is, what it is scored on, "
             "how many test and development cases it has, the tracks it belongs to and the baselines' lines.")
def list_problems(task: str | None = None, track: str | None = None) -> list[dict]:
    wanted = set(tracks()[track]["datasets"]) if track else None
    out = []
    for name in datasets():
        info = descriptor(name)
        if (task and info.get("task", "registration") != task) or (wanted is not None and name not in wanted):
            continue
        truth = info.get("truth", {})
        ranked_on = [m for m in tables.METRICS if m not in info.get("unranked", [])]
        baselines = {method: {k: round(v, 4) for k, v in line.items() if k in tables.METRICS or k == "rank"}
                     for (method, _), line in tables.board(name) if method != "identity" and "rank" in line}
        out.append({"dataset": name, "task": info.get("task", "registration"), "title": info["title"],
                    "description": info["description"], "anatomy": info["anatomy"], "setting": info["setting"],
                    "modalities": info["modalities"], "dimension": info.get("dimension", 3), "unit": info.get("unit", "mm"),
                    "truth": {k: v for k, v in truth.items() if k != "quality"},
                    "truth_quality": truth.get("quality", {}), "ranked_on": ranked_on, "test_cases": len(info["cases"]),
                    "development_cases": len(info.get("development", [])), "use": info.get("use"),
                    "tracks": [t for t, v in tracks().items() if name in v["datasets"]], "baselines": baselines})
    return out


@server.tool(description="The cases of a dataset on this machine: for each, the paths of its inputs and, on the "
             "development split, of its truth. The test split has no truth.")
def fetch_cases(dataset: str, split: str = "development") -> dict:
    cases = _cases(dataset, split)
    modalities = descriptor(dataset)["modalities"]
    out = []
    for case in cases:
        inputs = {"fixed": str(case.fixed), "moving": str(case.moving), "fixed_modality": modalities[0], "moving_modality": modalities[1]}
        if case.fixed_mask:
            inputs["fixed_mask"] = str(case.fixed_mask)
        if case.moving_mask:
            inputs["moving_mask"] = str(case.moving_mask)
        entry = {"case": case.name, "inputs": inputs}
        if split == "development":
            entry["truth"] = {p.name: str(p) for p in sorted((case.folder / "truth").glob("*"))}
        out.append(entry)
    return {"dataset": dataset, "split": split, "cases": out}


def _line(rows: dict[str, dict]) -> dict:
    """The means over the cases of the metrics the boards show, and how many cases gave no valid output."""
    line = {"cases": len(rows), "failed": sum("error" in r for r in rows.values())}
    for metric in (*tables.METRICS, "rtre", "folds"):
        values = [r[metric] for r in rows.values() if metric in r and r[metric] is not None and np.isfinite(r[metric])]
        if values:
            line[metric] = float(np.mean(values))
    return line


def _readings(outputs: dict[Case, Path], folder: Path) -> dict[str, dict[Case, Path]]:
    """The fields negated and with their components reversed, written next to the outputs: a wrong reading that
    scores better than the field as written is the most common silent error."""
    import SimpleITK as sitk
    out: dict[str, dict[Case, Path]] = {"negated": {}, "components reversed": {}}
    for case, path in outputs.items():
        field = sitk.ReadImage(str(path))
        u = sitk.GetArrayFromImage(field)
        for name, values in (("negated", -u), ("components reversed", u[..., ::-1])):
            image = sitk.GetImageFromArray(np.ascontiguousarray(values), isVector=True)
            image.CopyInformation(field)
            target = folder / name.replace(" ", "_") / f"{case.name}.nii.gz"
            target.parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(image, str(target))
            out[name][case] = target
    return out


@server.tool(description="Score outputs on the development cases of a dataset: one row per case, the line (means), "
             "and warnings when a wrong reading of a field scores better than the field itself. `outputs` is a folder "
             "holding one <case>.nii.gz per case; `command` instead runs a command per case, timed, with {fixed} "
             "{moving} {out} {fixed_modality} {moving_modality} {fixed_mask} {moving_mask} filled in, and the output "
             "expected at {out}/DVF.nii.gz.")
def evaluate(dataset: str, outputs: str | None = None, command: str | None = None, cases: list[str] | None = None,
             gpu: str = "cpu") -> dict:
    if (outputs is None) == (command is None):
        raise ValueError("give outputs or command, not both")
    wanted = _cases(dataset, "development")
    if cases:
        wanted = [c for c in wanted if c.name in cases]
    if not wanted:
        raise ValueError(f"{dataset} has no development cases" + (f" among {cases}" if cases else ""))
    with tempfile.TemporaryDirectory(prefix="imbench_mcp_", dir=os.environ.get("IMBENCH_WORK")) as scratch:
        work = Path(scratch)
        costs: dict[str, dict] = {}
        fields: dict[Case, Path] = {}
        if command:
            from .run import measure
            modalities = descriptor(dataset)["modalities"]
            for case in wanted:
                out = work / "runs" / case.name
                out.mkdir(parents=True)
                filled = command.format(fixed=case.fixed, moving=case.moving, out=out, fixed_modality=modalities[0],
                                        moving_modality=modalities[1], fixed_mask=case.fixed_mask or "", moving_mask=case.moving_mask or "")
                code, cost = measure(["bash", "-c", filled], {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu == "cpu" else gpu},
                                     out.with_suffix(".log"), 3600)
                if code == 0 and (out / "DVF.nii.gz").exists():
                    fields[case] = out / "DVF.nii.gz"
                else:
                    cost["error"] = f"exit {code}, no DVF.nii.gz"
                costs[case.name] = cost
        else:
            for case in wanted:
                path = Path(outputs) / f"{case.name}.nii.gz"
                if path.exists():
                    fields[case] = path
                else:
                    costs[case.name] = {"error": "no output"}
        rows = evaluation.evaluate(dataset, fields, gpu)[0] if fields else {}
        for case in wanted:
            rows[case.name] = {**costs.get(case.name, {}), **rows.get(case.name, {})}
        result = {"dataset": dataset, "split": "development", "rows": rows, "line": _line(rows), "warnings": []}
        if fields and wanted[0].folder.joinpath("truth").exists():
            written = result["line"]
            for reading, derived in _readings(fields, work / "readings").items():
                other = _line(evaluation.evaluate(dataset, derived, gpu)[0])
                better = [m for m, sign in ((k, s) for k, (_, s) in tables.METRICS.items()) if m in written and m in other
                          and sign * (other[m] - written[m]) > 1e-6]
                if better:
                    result["warnings"].append(f"the field {reading} scores better on {', '.join(better)}: check the "
                                              f"sign and the component order of your fields (imbench://contract/registration)")
        if command:
            result["times"] = {c: {k: v for k, v in costs[c].items() if k in ("seconds", "ram_mb", "vram_mb")} for c in costs}
        return result


@server.tool(description="A dataset's leaderboard, or a track's: the ranked lines of the methods run on it.")
def leaderboard(dataset: str | None = None, track: str | None = None) -> list[dict]:
    if (dataset is None) == (track is None):
        raise ValueError("give a dataset or a track")
    if track:
        return [{"method": m, **v} for m, v in tables.track(track)]
    return [{"method": method, "machine": machine, **{k: v for k, v in line.items() if k != "notes"}}
            for (method, machine), line in tables.board(dataset)]


def serve() -> None:
    server.run("stdio")
