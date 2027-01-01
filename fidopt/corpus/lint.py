"""What a dataset's folder, a method's app.json and the notes on results must hold, checked on what the hub holds
(with FIDOPT_DATASETS and FIDOPT_APPS first): run it on a dataset or a method before its pull request.

    fidopt lint [DATASET ...]    the datasets named; by default every dataset, then every method and every note
    fidopt lint --fix DATASET    writes the dataset's LICENSE.md from its descriptor first
"""
import functools
import json
import os
import re
from pathlib import Path

import huggingface_hub
from konfai.utils.hub import MODELS_REPO, MODELS_REVISION, split_model_ref

from .. import corpus, run
from ..boards import published
from . import datasets, descriptor, flaws


OTHER = re.compile(r"""(?:folder|sibling)\(\s*["']([\w.-]+)["']|(?<![.\w])\.\./(?!\.\.?/)([\w.-]+)/""")  # another dataset's folder a prepare.py names
USE = {"open": "any purpose, under the license's conditions", "restricted": "what the license allows: it is not an open one",
       "ask": "not redistributed: each user builds the cases from the provider's files, under the provider's terms"}


def license(name: str) -> str:
    """The dataset's LICENSE.md, written from its descriptor: what anyone who takes its files must know, as an
    attribution license asks it (the creators and their citation, the license's legal code, what was changed)."""
    info = descriptor(name)
    parts, known = info["license"].split(" AND "), corpus.licenses()
    terms = " and ".join(f"[{known[p]['name']}]({known[p]['url']})" if "url" in known[p] else known[p]["name"] for p in parts)
    lines = [f"# {info['title']}", "", f"License: {terms} (SPDX: {info['license']})", "", f"Use: {USE[corpus.use(info['license'])]}"]
    if credit := info.get("credit"):
        lines += ["", f"Credit: {credit}"]
    if note := info.get("license_note"):
        lines += ["", note]
    if "from" in info:
        made = [f"Its cases are images of {info['from']['dataset']}'s, under its terms."]
    else:
        made = ["Changes: the provider's files are converted without loss to OME-Zarr, with a pyramid of reduced levels "
                "for viewing, and prepare.py's steps are applied to them (crops, pairing, a starting alignment, labels "
                "added, as it states). The result keeps the provider's terms."]
        if any("-SA-" in p for p in parts):
            made.append("What fidopt added (the pyramids, the alignment, the pairing, the labels it made) is shared under "
                        "the same license.")
    made += [archive["terms"] for archive in corpus.archived(info)]
    return "\n".join([*lines, "", *(x for m in made for x in (m, "")), "Source:", "",
                      *(f"- {u}" for u in info.get("origin", []))]) + "\n"


def dataset(name: str) -> list[str]:
    """What is wrong with the dataset, one sentence a problem."""
    # each file it reads, fetched alone from the hub (corpus.dataset_file), not the dataset's whole folder
    info, found, known, file = descriptor(name), [], set(datasets()), lambda relative: corpus.dataset_file(name, relative)
    if found := flaws("dataset", info):  # the rest reads what these say
        return found
    if not file("LICENSE.md").exists() or file("LICENSE.md").read_text() != license(name):
        found.append("its LICENSE.md is missing or not the one its descriptor writes (fidopt lint --fix)")
    for archive in corpus.archived(info):
        def named(key: str, *text: str, by=archive) -> set[str]:
            return {m[m.lastindex or 0].upper() for m in re.finditer(by[key], " ".join(text), re.I)}
        given = named("doi", *info.get("origin", []))
        if len(named("page", *info.get("origin", []))) > len(given):
            found.append(f"its origin names a dataset of {archive['name']} by its page alone: with its DOI, or not at all when no image comes from it")
        if uncited := given - named("doi", info.get("credit", "")):
            found.append(f"its credit does not cite {', '.join(sorted(uncited))} of {archive['name']}, where images of its origin are")
    held, right = corpus.held_by(name), corpus.corpus_of(info["license"])
    if held != right and held in corpus.CORPORA.values():  # a local folder of another name is no repository's copy
        found.append(f"it is in {held}, and its license puts it in {right}")
    for track, spec in info["tracks"].items():
        whole = corpus.tracks()[track]
        if spec != {k: whole.get(k) for k in spec} or whole.keys() - spec.keys() - {"datasets", "task"}:
            found.append(f"its track {track} is not defined as the track's other datasets define it")
        if corpus.task(whole) != corpus.task(info):
            found.append(f"its track {track} is a {corpus.task(whole)} track, and the dataset is of {corpus.task(info)}")
    shared = info.get("shared_subjects", {})  # a dataset not on the hub (not published) is named, never checked
    for other in shared.get("datasets", []):
        if other in known and name not in descriptor(other).get("shared_subjects", {}).get("datasets", []):
            found.append(f"it shares subjects with {other}, which does not name it back")
    for case, test in shared.get("cases", {}).items():
        other, _, test_case = test.partition("/")
        if other in known and test_case not in descriptor(other)["cases"]:
            found.append(f"its case {case} shares a subject with {test}, which is no test case")
    ours, names = {*info.get("cases", []), *info.get("development", [])}, set((info.get("truth", {}).get("labels") or {}).values())
    for case, left in info.get("truth", {}).get("not_annotated", {}).items():
        if case not in ours or not names.issuperset(left):
            found.append(f"its truth.not_annotated names {case} ({', '.join(left)}): a case or a structure it does not have")
    if (theirs := file(corpus.LEADERBOARDS)).exists():
        found += [f"{corpus.LEADERBOARDS}: {p}" for board in json.loads(theirs.read_text()) for p in flaws("leaderboard", board)]
    if "from" in info:  # its cases are another dataset's images: no files, no checksums of its own
        source_name = info["from"]["dataset"]
        if source_name not in known:
            return [*found, f"it takes its cases from {source_name}, which is no dataset"]
        source = descriptor(source_name)
        if "from" in source:
            found.append(f"its source {source_name} takes its cases from another")
        if (corpus.use(info["license"]) == "open") != (corpus.use(source["license"]) == "open"):
            found.append(f"its license is not {source_name}'s: it goes beside its source, in the repository of its license")
        for key in ("cases", "development"):  # its own list, when it has one, holds images of the source's pairs of that key
            pairs = {c.rsplit("/", 1)[0] if "images" in info["from"] else c for c in info.get(key, [])}
            if not pairs <= set(source.get(key, [])):
                found.append(f"its {key} are not {source_name}'s")
        return found
    sums = file("checksums.json")
    if not sums.exists() or {key.split("/")[0] for key in json.loads(sums.read_text())} != set(info.get("cases", [])):
        found.append("checksums.json does not hold its test cases")
    cases, development = set(info.get("cases", [])), set(info.get("development", []))
    sums = file("checksums_development.json")
    if {key.split("/")[0] for key in json.loads(sums.read_text())} != development if sums.exists() else development:
        found.append("checksums_development.json does not hold its development cases")
    if both := cases & development:
        found.append(f"{', '.join(sorted(both)[:5])}: both a test and a development case")
    if out := (cases | development) & set(info.get("draw", {}).get("held_out", [])):
        found.append(f"{', '.join(sorted(out)[:5])}: held out of the draw (draw.held_out), and yet a case")
    if corpus.use(info["license"]) != "ask" and not file("thumb.webp").exists():  # no image of a dataset not redistributed
        found.append("it has no thumb.webp (skills/add-dataset/scripts/thumbs.py)")
    for split, held in (("test", cases), ("development", development)):  # a former draw's, once copied, would be sent
        at = file("dataset.json").parent / split
        if stray := sorted(p.name for p in at.iterdir() if p.name not in held) if at.is_dir() else []:
            found.append(f"its folder {split}/ holds {', '.join(stray[:5])}{' ...' * (len(stray) > 5)}, no {split} case of its descriptor")
    if "challenge_measures" in info and (not file("challenge_zero.json").exists()
                                         or set(json.loads(file("challenge_zero.json").read_text())["cases"]) != set(info.get("cases", []))):
        found.append("challenge_zero.json does not hold its test cases")
    script = file("prepare.py")
    if not script.exists() or not corpus.standard_prepare(script):
        found.append("it has no prepare.py of its own on the one interface (docs/add-dataset.md, The prepare.py interface)")
    elif absent := sorted({a or b for a, b in OTHER.findall(script.read_text())} - known - {name}):
        found.append(f"its prepare.py reads the folder of {', '.join(absent)}, which is no dataset of the corpus")
    return found


#: What Python reads by running it (a pickle), by its name (``model.pth.tar`` too): no weights are published in one
PICKLED = re.compile(r"\.(bin|ckpt|pickle|pkl|pt|pth)(\.|$)", re.IGNORECASE)
WORK = (".onnx", ".pt", ".py", ".safetensors", ".wasm")  # what an app publishes under a license: its weights, its code
_listed = functools.cache(huggingface_hub.list_repo_files)


def _files(app: Path, repository: str) -> list[str]:
    """What the app of this app.json publishes, named in its repository, and the LICENSE at its root."""
    root, name = app.parents[1], app.parent.name
    if root.parent.name != "snapshots":  # a folder (FIDOPT_APPS), not Hugging Face's cache
        return [p.relative_to(root).as_posix() for p in (*root.glob("LICENSE"), *app.parent.rglob("*"))]
    if not huggingface_hub.constants.HF_HUB_OFFLINE:
        return [f for f in _listed(repository, revision=root.name) if f == "LICENSE" or f.startswith(f"{name}/")]
    # offline, what was fetched, all that would run: in this cache, and in the sandbox's own (runners/sandbox). No cache
    # is sure to hold the LICENSE: it is asked for online
    own = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fidopt/apps/.cache/huggingface/hub"
    return ["LICENSE", *(p.relative_to(at).as_posix() for at in (root, own.joinpath(*root.parts[-3:])) for p in (at / name).rglob("*"))]


def method(name: str) -> list[str]:
    path = run._manifest(name)
    found = flaws("app", corpus.written(path)) + (["its folder's name holds --, which separates the parts of a method's name in a path"] if "--" in name.rpartition(":")[2] else [])
    repository = run.split(name)[0].rpartition(":")[0]
    files = _files(path, repository)
    if any(f.endswith(WORK) for f in files) and not {"LICENSE", f"{path.parent.name}/LICENSE"} & {*files}:
        found.append("it publishes weights or code, and holds no LICENSE, in its folder or at its repository's root")

    def needed_by(file: Path, held: str) -> list[tuple[str, Path, str]]:  # once what it publishes is read
        manifest, read = corpus.written(file), {*_files(file, held.partition("@")[0])}
        for model in manifest.get("model_files", []):  # what it downloads of other repositories
            repo, commit, path = split_model_ref(f"{model.get('repo_id')}:{model.get('filename')}")
            commit = str(model.get("revision") or commit)
            if (repo, commit) == (MODELS_REPO, MODELS_REVISION):  # the networks of IMPACT, TorchScript, where KonfAI reads them
                continue
            read.add(path)
            if not re.fullmatch("[0-9a-f]{40}", commit):
                found.append(f"model_files: {repo}:{path}, without its commit (its 'revision')")
        if pickled := sorted(f for f in read if PICKLED.search(f)):
            found.append(f"{', '.join(pickled)}: a format that can run code when it is read; weights are .safetensors")
        needs = manifest.get("needs")
        return [(str(app), file, held) for app in needs.values()] if isinstance(needs, dict) else []  # else a flaw above

    needs, seen = needed_by(path, repository if run._local(name) else f"{repository}@{path.parents[1].name}"), set()
    while needs:  # and what those need in turn
        needed, file, held = needs.pop()
        needed = needed.partition("#")[0]  # whatever its preset
        beside = file.parents[1] / needed / "app.json"  # a name alone: an app of the same repository, at its commit
        if alone := ":" not in needed:
            needed = f"{held}:{needed}"
        if needed in seen:
            continue
        seen.add(needed)
        if not alone and not re.search("@[0-9a-f]{40}:", needed):
            found.append(f"it needs {needed}, without its commit: <repository>@<commit>:<App>")
        elif there := beside if alone and beside.exists() else run._fetched(needed):
            needs += needed_by(there, needed.rpartition(":")[0])
        else:
            found.append(f"it needs {needed}, which could not be read")
    return found


def lint(names: list[str], fix: bool = False) -> int:
    """Print each problem, ``<what>: <problem>``; 1 when there is one."""
    if fix and not names:
        raise SystemExit("name the datasets whose LICENSE.md to write: fidopt lint --fix DATASET")
    # what a file says comes first, the licenses then the descriptors: the checks after read it
    found = [(f"license {k}", p) for k, v in corpus.licenses().items() for p in flaws("license", v)]
    for name in names if fix and not found else []:
        if not flaws("dataset", descriptor(name)):  # one that says it wrong is told below, its LICENSE.md left as it is
            (corpus.writable(name) / "LICENSE.md").write_text(license(name))
    found = found or [(n, p) for n in names or datasets() for p in flaws("dataset", descriptor(n))]
    found = found or [(n, p) for n in names or datasets() for p in dataset(n)]
    if not names:
        methods = run.methods()
        apps = {m.partition("#")[0] for m in methods}
        found += [(app, p) for app in sorted(apps) for p in method(app)]  # its presets are in its file
        found += [(f"note {note.get('method')} on {note.get('dataset')}", p) for note in published.notes() for p in flaws("note", note) or (
            [] if note["method"].partition("#")[0] in apps and note["dataset"] in datasets() else ["names no method or no dataset"])]
        found += [(f"machine {m}", p) for m, card in published.machines().items() for p in flaws("machine", card)]
    for what, problem in found:
        print(f"{what}: {problem}")
    if not found:
        print("nothing to fix")
    return 1 if found else 0
