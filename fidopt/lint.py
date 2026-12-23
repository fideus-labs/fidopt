"""What a dataset's folder, a method's app.json and the notes on results must hold, checked on what the hub holds
(with FIDOPT_DATASETS and FIDOPT_APPS first): run it on a dataset or a method before its pull request.

    fidopt lint [DATASET ...]    the datasets named; by default every dataset, then every method and every note
    fidopt lint --fix DATASET    writes the dataset's LICENSE.md from its descriptor first
"""
import json
import re

from . import build, corpus, published, run
from .corpus import datasets, descriptor


#: The words of docs/contract.md and docs/add-dataset.md
MODALITIES = {"ct", "cbct", "fluorescence", "fundus", "microct", "mr", "pet", "spect", "us", "xray", "photo", "dermoscopy", "endoscopy",
              "microscopy", "histology", "brightfield", "shg", "em", "chlorophyll", "optical", "sar"}
QUALITIES = {"expert", "semi-automatic", "automatic", "synthetic", "provider"}
OTHER = re.compile(r"""(?:folder|sibling)\(\s*["']([\w.-]+)["']|(?<![.\w])\.\./(?!\.\.?/)([\w.-]+)/""")  # another dataset's folder a prepare.py names
USE = {"open": "any purpose, under the licence's conditions", "non-commercial": "non-commercial research only",
       "ask": "not redistributed: each user builds the cases from the provider's files, under the provider's terms"}
#: The legal code of the licences that are not Creative Commons'
LEGAL = {"PDDL-1.0": "https://opendatacommons.org/licenses/pddl/1-0/", "ODC-By-1.0": "https://opendatacommons.org/licenses/by/1-0/",
         "ODbL-1.0": "https://opendatacommons.org/licenses/odbl/1-0/"}
TCIA = ("Data from The Cancer Imaging Archive, under its Data Usage Policy "
        "(https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/): cite each collection as it asks, "
        "and do not use the data to identify or contact the participants.")


def legal(part: str) -> str:
    """Where the legal code of one SPDX licence is: Creative Commons' own page for a CC licence."""
    if part == "CC0-1.0":
        return "https://creativecommons.org/publicdomain/zero/1.0/legalcode"
    if found := re.fullmatch(r"CC-(BY(?:-NC)?(?:-SA|-ND)?)-(\d\.\d)", part):
        return f"https://creativecommons.org/licenses/{found[1].lower()}/{found[2]}/legalcode"
    return LEGAL.get(part, f"https://spdx.org/licenses/{part}.html")


def licence(name: str) -> str:
    """The dataset's LICENSE.md, written from its descriptor: what anyone who takes its files must know, as an
    attribution licence asks it (the creators and their citation, the licence's legal code, what was changed)."""
    info = descriptor(name)
    parts = info.get("spdx", "NOASSERTION").split(" AND ")
    terms = " AND ".join(p if p.startswith("LicenseRef-") or p == "NOASSERTION" else f"[{p}]({legal(p)})" for p in parts)
    lines = [f"# {info['title']}", "", f"Licence: {info.get('licence', 'not stated')}", "", f"SPDX: {terms}", "",
             f"Use in fidopt: {USE[info.get('use', 'ask')]}"]
    if credit := info.get("credit"):
        lines += ["", f"Credit: {credit}"]
    if note := info.get("licence_note"):
        lines += ["", note]
    if "from" in info:
        made = [f"Its cases are images of {info['from']['dataset']}'s, under its terms."]
    else:
        made = ["Changes: the provider's files are converted without loss to OME-Zarr, with a pyramid of reduced levels "
                "for viewing, and prepare.py's steps are applied to them (crops, pairing, a starting alignment, labels "
                "added, as it states). The result keeps the provider's terms."]
        if any("-SA-" in p for p in parts):
            made.append("What fidopt added (the pyramids, the alignment, the pairing, the labels it made) is shared under "
                        "the same licence.")
    if any("cancerimagingarchive.net" in u for u in info.get("origin", [])):
        made.append(TCIA)
    return "\n".join([*lines, "", *(x for m in made for x in (m, "")), "Source:", "",
                      *(f"- {u}" for u in info.get("origin", []))]) + "\n"


def unknown(info: dict) -> list[str]:
    """What is wrong with the modalities a descriptor or an app.json names: a method runs where the words are the same."""
    odd = set(info.get("modalities", [])) - MODALITIES
    return [f"its modalities hold {', '.join(sorted(odd))}: one of {', '.join(sorted(MODALITIES))} is expected (docs/contract.md)"] if odd else []


def dataset(name: str) -> list[str]:
    """What is wrong with the dataset, one sentence a problem."""
    # each file it reads, fetched alone from the hub (corpus.dataset_file), not the dataset's whole folder
    info, found, known, file = descriptor(name), [], set(datasets()), lambda relative: corpus.dataset_file(name, relative)
    registration = corpus.task(info) == "registration"
    if not file("LICENSE.md").exists() or file("LICENSE.md").read_text() != licence(name):
        found.append("its LICENSE.md is missing or not the one its descriptor writes (fidopt lint --fix)")
    if missing := ({"title", "anatomy", "modalities", "truth", "cases", "origin"} | ({"setting", "aligned"} if registration else set())) - info.keys():
        found.append(f"its descriptor lacks {', '.join(sorted(missing))}")
    if not info.get("spdx") or corpus.open_terms(info["spdx"]) != (info.get("use") == "open"):
        found.append("its spdx and its use disagree")
    if "from" not in info and re.search(r"(?i)\bBY\b", info.get("spdx", "")) and not info.get("credit"):
        found.append("its licence asks to credit the creators, and its descriptor names none (credit)")
    if info.get("dimension", 3) not in (2, 3) or not isinstance(info.get("unit", "mm"), str):
        found.append("its dimension is not 2 or 3, or its unit is not a word")
    found += unknown(info)
    if odd := {grade for key in ("truth", "development_source") for grade in info.get(key, {}).get("quality", {}).values()} - QUALITIES:
        found.append(f"its quality holds {', '.join(sorted(odd))}: one of {', '.join(sorted(QUALITIES))} is expected")
    found += build.unbuildable(info)
    tracks = info.get("tracks", {})
    if not isinstance(tracks, dict) or not all(isinstance(spec, dict) and spec.get("title") for spec in tracks.values()):
        found.append('its "tracks" is not {track: {"title": ...}}')
    else:
        for track, spec in tracks.items():
            whole = corpus.tracks()[track]
            if spec != {k: whole.get(k) for k in spec} or whole.keys() - spec.keys() - {"datasets", "task"}:
                found.append(f"its track {track} is not defined as the track's other datasets define it")
            if corpus.task(whole) != corpus.task(info):
                found.append(f"its track {track} is a {corpus.task(whole)} track, and the dataset is of {corpus.task(info)}")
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
    if "official" in info and (not file("official_zero.json").exists()
                               or set(json.loads(file("official_zero.json").read_text())["cases"]) != set(info.get("cases", []))):
        found.append("official_zero.json does not hold its test cases")
    script = file("prepare.py")
    if not script.exists() or not corpus.standard_prepare(script):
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
    return unknown(info) + (["its folder's name holds --, which separates the parts of a method's name in a path"] if "--" in name.rpartition(":")[2] else [])


def lint(names: list[str], fix: bool = False) -> int:
    """Print each problem, ``<what>: <problem>``; 1 when there is one."""
    if fix and not names:
        raise SystemExit("name the datasets whose LICENSE.md to write: fidopt lint --fix DATASET")
    for name in names if fix else []:
        (corpus.writable(name) / "LICENSE.md").write_text(licence(name))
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
