"""What a dataset's folder, a method's app.json and the notes on results must hold, checked on what the hub holds
(with FIDOPT_DATASETS and FIDOPT_APPS first): run it on a dataset or a method before its pull request.

    fidopt lint [DATASET ...]    the datasets named; by default every dataset, then every method and every note
    fidopt lint --fix DATASET    writes the dataset's LICENSE.md from its descriptor first
"""
import json
import re

from . import corpus, published, run
from .corpus import datasets, descriptor, folder


OTHER = re.compile(r"""folder\(\s*["']([\w.-]+)["']|(?<![.\w])\.\./([\w.-]+)/""")  # another dataset's folder a prepare.py names
USE = {"open": "any purpose, under the licence's conditions", "non-commercial": "non-commercial research only",
       "ask": "only with the provider's permission"}


def licence(name: str) -> str:
    """The dataset's LICENSE.md, written from its descriptor: what anyone who takes its files must know."""
    info = descriptor(name)
    terms = " AND ".join(p if p.startswith("LicenseRef-") or p == "NOASSERTION" else f"[{p}](https://spdx.org/licenses/{p}.html)"
                         for p in info.get("spdx", "NOASSERTION").split(" AND "))
    lines = [f"# {info['title']}", "", f"Licence: {info.get('licence', 'not stated')}", "", f"SPDX: {terms}", "",
             f"Use in fidopt: {USE[info.get('use', 'ask')]}"]
    if note := info.get("licence_note"):
        lines += ["", note]
    made = (f"Its cases are images of {info['from']['dataset']}'s, under its terms." if "from" in info else
            "Its cases are built from the provider's files by prepare.py, and keep the provider's terms.")
    return "\n".join([*lines, "", made, "", "Source:", "", *(f"- {u}" for u in info.get("origin", []))]) + "\n"


def dataset(name: str) -> list[str]:
    """What is wrong with the dataset, one sentence a problem."""
    info, here, found, known = descriptor(name), folder(name), [], set(datasets())
    registration = corpus.task(info) == "registration"
    if not (here / "LICENSE.md").exists() or (here / "LICENSE.md").read_text() != licence(name):
        found.append("its LICENSE.md is missing or not the one its descriptor writes (fidopt lint --fix)")
    if missing := ({"title", "anatomy", "modalities", "truth", "cases", "origin"} | ({"setting", "aligned"} if registration else set())) - info.keys():
        found.append(f"its descriptor lacks {', '.join(sorted(missing))}")
    if not info.get("spdx") or corpus.admitted(name) != (info.get("use") == "open"):
        found.append("its spdx and its use disagree")
    if info.get("dimension", 3) not in (2, 3) or not isinstance(info.get("unit", "mm"), str):
        found.append("its dimension is not 2 or 3, or its unit is not a word")
    tracks = info.get("tracks", {})
    if not isinstance(tracks, dict) or not all(isinstance(spec, dict) and spec.get("title") for spec in tracks.values()):
        found.append('its "tracks" is not {track: {"title": ...}}')
    else:
        for track, spec in tracks.items():
            if spec != {k: v for k, v in corpus.tracks()[track].items() if k != "datasets"}:
                found.append(f"its track {track} is not defined as the track's other datasets define it")
    if not isinstance(info.get("family", ""), str):
        found.append('its "family" is not a name')
    shared = info.get("shared_subjects", {})  # a dataset not on the hub (not published) is named, never checked
    for other in shared.get("datasets", []):
        if other in known and name not in descriptor(other).get("shared_subjects", {}).get("datasets", []):
            found.append(f"it shares subjects with {other}, which does not name it back")
    for case, test in shared.get("cases", {}).items():
        other, _, test_case = test.partition("/")
        if other in known and test_case not in descriptor(other)["cases"]:
            found.append(f"its case {case} shares a subject with {test}, which is no test case")
    if "from" in info:  # its cases are another dataset's images: no files, no checksums of its own
        source_name = info["from"]["dataset"]
        if source_name not in known:
            return [*found, f"it takes its cases from {source_name}, which is no dataset"]
        source = descriptor(source_name)
        if "from" in source:
            found.append(f"its source {source_name} takes its cases from another")
        if info.get("use") != source.get("use"):
            found.append(f"its use is not {source_name}'s: it goes beside its source, in the repository of its licence")
        for key in ("cases", "development"):  # its own list, when it has one, holds images of the source's pairs of that key
            pairs = {c.rsplit("/", 1)[0] if "images" in info["from"] else c for c in info.get(key, [])}
            if not pairs <= set(source.get(key, [])):
                found.append(f"its {key} are not {source_name}'s")
        return found
    sums = here / "checksums.json"
    if not sums.exists() or {key.split("/")[0] for key in json.loads(sums.read_text())} != set(info.get("cases", [])):
        found.append("checksums.json does not hold its test cases")
    if "official" in info and (not (here / "official_zero.json").exists()
                               or set(json.loads((here / "official_zero.json").read_text())["cases"]) != set(info.get("cases", []))):
        found.append("official_zero.json does not hold its test cases")
    script = here / info.get("source", {}).get("prepare", "prepare.py")
    if script != here / "prepare.py" or not script.exists() or not corpus.standard_prepare(script):
        found.append("it has no prepare.py of its own on the one interface (docs/add-dataset.md, The prepare.py interface)")
    elif absent := sorted({a or b for a, b in OTHER.findall(script.read_text())} - known - {name}):
        found.append(f"its prepare.py reads the folder of {', '.join(absent)}, which is no dataset of the corpus")
    if (fetch := info.get("source", {}).get("fetch")) and (fetch != "RAW OUT" or info.get("access", "open") != "open"):
        found.append('its source.fetch is not "RAW OUT" on data open to anyone')
    return found


def method(name: str) -> list[str]:
    info = run.method_info(name)
    if info.get("device") not in ("cpu", "gpu") or not info.get("title") or not set(info.get("dimensions", [3])) <= {2, 3}:
        return ["its app.json lacks a device (cpu or gpu) or a display_name, or its dimensions are not 2 or 3"]
    return ["its folder's name holds --, which separates the parts of a method's name in a path"] if "--" in name.rpartition(":")[2] else []


def lint(names: list[str], fix: bool = False) -> int:
    """Print each problem, ``<what>: <problem>``; 1 when there is one."""
    for name in names if fix else []:
        (folder(name) / "LICENSE.md").write_text(licence(name))
    found = [(n, p) for n in names or datasets() for p in dataset(n)]
    if not names:
        methods = run.methods()
        apps = {m.partition("#")[0] for m in methods}
        found += [(m, p) for m in methods for p in method(m)]
        found += [(f"note {note.get('method')} on {note.get('dataset')}", "names no method, no dataset or nothing")
                  for note in published.notes()
                  if note.get("method", "").partition("#")[0] not in apps or note.get("dataset") not in datasets() or not note.get("note")]
    for what, problem in found:
        print(f"{what}: {problem}")
    if not found:
        print("nothing to fix")
    return 1 if found else 0
