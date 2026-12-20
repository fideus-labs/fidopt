"""The site's pages, drawn under node from the repository's data: a page that throws is a page nobody can open."""
import base64
import hashlib
import io
import json
import re
import shutil
import subprocess
import unittest.mock
from pathlib import Path

import pytest

from conftest import described, hub, sample_hub
from fidopt import site
from fidopt.corpus import slug
from fidopt.site import SCRIPTS, WEB

DRAW = r"""
const fs = require("fs"), vm = require("vm");
const [data, ...scripts] = process.argv.slice(1);
globalThis.document = {getElementById: () => ({textContent: fs.readFileSync(data, "utf8")})};
for (const file of scripts) vm.runInThisContext(fs.readFileSync(file, "utf8"), {filename: file});
const calls = [["home"], ["datasets"], ["datasets", "segmentation+mr+head+people+open+3"], ["methods"], ["methods", "registration+gpu+3+ct+lung+open+name"], ["submit"],
  ["submit", "method"], ["submit", "dataset"], ["contribute"], ["contribute", "audit"], ["about"], ["contact"], ["privacy"],
  ...Object.keys(TASKS).map(t => [t]), ...Object.keys(TRACKS).map(t => [taskOf(t), t]), ["registration", "filter", "intra+ct+thorax+people"], ["registration", "filter", "all+cbct+thorax+all"],
  ...Object.keys(TASKS).flatMap(t => [[t, "filter", "all+all+all+people"], [t, "filter", "all+mr+head+program"], [t, "filter", "all+nothing+all+all"],
    [t, "together", [...Object.keys(SETS).filter(d => SETS[d].task === t).slice(0, 3), "Nope", Object.keys(SETS)[0]].join("+")], [t, "together"]]),
  ...Object.keys(SETS).flatMap(d => [["dataset", d], ["dataset", d, "truth"], ["dataset", d, "truth", SETS[d].cases[0]?.replaceAll("/", "__")]]), ...KNOWN.map(m => ["method", m]),
  ["contribute", "fidlab"], ...D.fidlab.map(e => ["contribute", "fidlab", e.experiment])];
const drawAll = board => { for (const [page, ...args] of calls) {
  const html = pages[page](...args);
  if (typeof html !== "string" || html.length < 200) throw new Error(`${board}: ${page} ${args.join(" ")} drew ${JSON.stringify(html).slice(0, 80)}`);
} };
drawAll("official"); vm.runInThisContext("RESEARCH = true"); drawAll("research");  // every page under both boards
for (const task of Object.keys(TASKS))  // no ranking mixes two kinds of problem: a task shows its featured problem's alone
  for (const table of pages[task]().split('class="places"').slice(1).map(t => t.split("</table>")[0]))
    if (new Set([...table.matchAll(/#\/dataset\/([^"]+)"/g)].map(m => trackOf(m[1]))).size > 1) throw new Error(`${task}: a ranking across its problems`);
// Scout's remarks go where they improve something: one that blames the result to the method's page, one that blames
// the reference to the dataset's
for (const r of D.scout) {
  const method = pages.method(known(r.method)), dataset = pages.dataset(r.dataset);
  if (!method.includes("a leak") || method.includes("the reference is off") || !dataset.includes("the reference is off") || dataset.includes("a leak"))
    throw new Error(`${r.method} on ${r.dataset}: a remark on the wrong page`);
}
console.log(calls.length);
"""


# FidLab's published experiments as its repositories hold them (the contract: experiments/<experiment>.json, .md and,
# for a reproduction, .fidelity.json), one of each kind: a tune its hidden test confirms, a develop with a null result,
# a rebuild that matches the authors' code, with its fidelity grid, and a reproduction whose claim does not hold.
PIN = {"fideus-labs/fidlab-registration": "a" * 40, "fideus-labs/fidlab-segmentation": "b" * 40, "fideus-labs/fidlab-synthesis": "c" * 40}
WALLS = {"runs": ["01M81AF52G4M94KVPSZZBPF3NJ"], "walls_up": True, "down": [], "reviews_replaced": [], "refusals": 0}
NOT_READ = {"read": False}
EXPERIMENTS = {  # the shapes the publisher writes (the tune and the develop are FidLab's own, abridged); the segmentation repository holds none
    "fideus-labs/fidlab-registration": [
        {"experiment": "2026-11-22-ultrasound-convexadam", "published": "2026-11-24T18:00:00Z", "task": "registration", "lever": "tune",
         "question": "Which ConvexAdam settings register prostate MR to ultrasound best?", "datasets": ["ProstateMRUS", "RESECT"],
         "reference": "VBoussot/ImpactReg:ConvexAdam#composite", "app": "fideus-labs/fidlab-registration:HippoConvex", "app_repo": "fideus-labs/fidlab-registration:HippoConvex",
         "app_digest": "9f2c" * 16, "protocol": {"frozen": "2026-11-22T10:12:00Z", "commit": "4be1c0ffee5eed"},
         "decision": {"verdict": "better", "pick": "nolinear-rw2.5", "measure": {"ProstateMRUS": "tre", "RESECT": "tre"}, "p_better": 0.97, "gain": 43.367},
         "dev": {"ProstateMRUS": {"pick": {"tre": 4.1, "sdlogj": 0.05}, "reference": {"tre": 4.5, "sdlogj": 0.06}, "cases": 20}},
         "test": {"read": True, "verdict": "confirmed", "means": {"ProstateMRUS": {"pick": {"tre": 4.0}, "reference": {"tre": 4.4}}}},
         "reproduction": None, "walls": {**WALLS, "walls_up": None}},
        {"experiment": "2026-11-09-hippo-develop2", "published": "2026-11-23T12:00:00Z", "task": "registration", "lever": "develop",
         "question": "Does a second version of the hippocampus method register the hippocampi better?", "datasets": ["L2R_HippocampusMR"],
         "reference": "fideus-labs/fidlab-registration:HippoBaseline", "app": "fideus-labs/fidlab-registration:HippoConvex", "app_repo": None, "app_digest": None,
         "protocol": {"frozen": None, "commit": "77aa00bb11cc"},
         "decision": {"verdict": "not better", "pick": "v2", "measure": "dice", "p_better": 0.41, "gain": -0.4509},
         "dev": {"L2R_HippocampusMR": {"pick": {"dice": 0.712, "hd95": 9.1}, "reference": {"dice": 0.708, "hd95": 8.7}, "cases": 12}},
         "test": NOT_READ, "reproduction": None, "walls": {**WALLS, "runs": ["01M81AF52G4M"], "reviews_replaced": ["codex: failed"]}},
        {"experiment": "2026-11-18-dinoreg-rebuild", "published": "2026-11-21T09:00:00Z", "task": "registration", "lever": "rebuild",
         "question": "Does DINO-Reg, made again from its paper alone, give what its authors' code gives?", "datasets": ["L2R_AbdomenMRCT"],
         "reference": "fideus-labs/fidlab-registration:DINORegAuthors", "app": "fideus-labs/fidlab-registration:DINOReg", "app_repo": "fideus-labs/fidlab-registration:DINOReg",
         "app_digest": "17ab" * 16, "protocol": {"frozen": "2026-11-18T08:00:00Z", "commit": "0d1e5eed4b1d"},
         "decision": {"verdict": "none", "pick": None, "measure": "dice", "p_better": None, "gain": None},
         "dev": {"L2R_AbdomenMRCT": {"pick": {"dice": 0.712}, "reference": {"dice": 0.715}, "cases": 5}}, "test": NOT_READ,
         "walls": {**WALLS, "walls_up": False, "down": ["coderabbit", "independent review"],
                   "reviews_replaced": ["coderabbit: Claude's built-in review", "codex: DeepSeek"]},
         "reproduction": {"paper": "https://papers.miccai.org/miccai-2024/paper/2230_paper.pdf", "held_to": "code", "outcome": "matches the code",
                          "parity": {"matches": True, "versions": 3, "datasets": {"L2R_AbdomenMRCT": {"matches": True, "tolerance": "0.01 of Dice", "measure": "dice"}}},
                          "fidelity": {"faithful": 3, "declared": 1, "missing": 1, "points": "experiments/2026-11-18-dinoreg-rebuild.fidelity.json"},
                          "missing": ["R5: the foreground threshold is not given"]}}],
    "fideus-labs/fidlab-segmentation": [],
    "fideus-labs/fidlab-synthesis": [  # held to a claim: documented, not produced yet; a plain port, with no rubric
        {"experiment": "2026-11-23-brats-t1gd-reproduce", "published": "2026-11-24T08:00:00Z", "task": "synthesis", "lever": "reproduce",
         "question": "Does the paper's synthesis of T1Gd from T1, T2 and FLAIR beat the reference, as it claims?", "datasets": ["BraTS2021_Syn"],
         "reference": "VBoussot/ImpactSynth:MR", "app": None, "app_repo": None, "app_digest": None,
         "protocol": {"frozen": "2026-11-23T06:00:00Z", "commit": "c0de5eed0001"},
         "decision": {"verdict": "not better", "pick": "paper", "measure": "mae", "p_better": 0.22, "gain": -1.2},
         "dev": {"BraTS2021_Syn": {"pick": {"mae": 61.2, "psnr": 26.1}, "reference": {"mae": 58.1, "psnr": 26.8}, "cases": 10}},
         "test": {"read": True, "verdict": "not confirmed", "means": {"BraTS2021_Syn": {"pick": {"mae": 60.4}, "reference": {"mae": 57.9}}}},
         "walls": WALLS, "reproduction": {"paper": "https://example.org/paper.pdf", "held_to": "claim", "outcome": "does not hold",
                                         "parity": {"matches": True, "versions": 2, "datasets": {}}, "fidelity": None, "missing": None}}]}
GRID = {"schema": 1, "points": [{"id": f"R{i}", "stage": stage, "verdict": verdict, "where": "Section 2.1; Fig. 1", "note": f"point {i}"}
                                for i, (stage, verdict) in enumerate([("input", "faithful"), ("features", "faithful"), ("optimiser", "faithful"),
                                                                     ("output", "declared"), ("input", "missing")], 1)],
        "counts": {"faithful": 3, "declared": 1, "missing": 1}}
APP, PAGE = "fideus-labs/fidlab-registration:HippoConvex", "fideus-labs--fidlab-registration--HippoConvex"  # an app, and its page
METHOD = {"title": "HippoConvex", "summary": "ConvexAdam at the settings FidLab chose for MR to ultrasound.",
          "by": "FidLab", "device": "gpu", "version": "fideus-labs/fidlab-registration HippoConvex", "licence": "Apache-2.0", "paper": "",
          "source": "https://huggingface.co/fideus-labs/fidlab-registration"}


def fidlab_repositories(root: Path) -> dict[str, Path]:
    """The three repositories as a snapshot of each holds them: {repository: its folder}."""
    folders = {}
    for repository, reports in EXPERIMENTS.items():
        folder = folders[repository] = root / PIN[repository]  # a snapshot's folder is named by its revision
        (folder / "experiments").mkdir(parents=True)
        for report in reports:
            name = report["experiment"]
            (folder / "experiments" / f"{name}.json").write_text(json.dumps({"schema": 1, **report, "report": f"experiments/{name}.md"}))
            (folder / "experiments" / f"{name}.md").write_text(f"# {name}\n\nWhat was asked, and what came of it.\n\n| a | b |\n|---|---|\n| 1 | <b>2</b> |\n")
            if "points" in ((report["reproduction"] or {}).get("fidelity") or {}):
                (folder / "experiments" / f"{name}.fidelity.json").write_text(json.dumps(GRID))
    return folders


@pytest.fixture
def fidlab(tmp_path, monkeypatch):
    """The repositories at their latest revision: site.fidlab() reads them as it reads Hugging Face's, without the network."""
    folders = fidlab_repositories(tmp_path / "hub")
    monkeypatch.setattr(site, "FIDLAB", list(PIN))
    monkeypatch.setattr(site, "_snapshot", lambda repository: folders[repository])
    return folders


@pytest.fixture(scope="module")
def drawn_data(tmp_path_factory) -> str:
    """The site's data of the sample hub, drawn once for the module, with none of FidLab's (the tests that need them
    bring their own)."""
    with pytest.MonkeyPatch.context() as patch, unittest.mock.patch.object(site, "fidlab", return_value=[]):
        root = tmp_path_factory.mktemp("hub")
        sample_hub(patch, root)
        hub(patch, root, {  # a second segmentation, and the datasets FidLab's experiments name
            "Seg2": described("Spleen CT", task="segmentation", modalities=["ct"], truth={"labels": {"1": "spleen"}, "quality": {"labels": "expert"}}),
            "ProstateMRUS": described("Prostate-MRI-US-Biopsy", setting="same patient", modalities=["mr", "us"], truth={"landmarks": "placed by people"}),
            "RESECT": described("RESECT", setting="same patient", modalities=["mr", "us"], truth={"landmarks": "placed by people"})})
        return json.dumps(site.data())


def test_fidlab_s_experiments_are_read_at_their_latest_revisions(fidlab, capsys, monkeypatch):
    """Each repository's reports, the latest first, with their report.md and their fidelity grid; a report of
    another schema, and a repository that cannot be read (offline, its revision not in the cache), are said and left out;
    a report not dated yet comes last."""
    found = site.fidlab()
    assert [e["experiment"] for e in found] == ["2026-11-22-ultrasound-convexadam", "2026-11-23-brats-t1gd-reproduce",
                                                "2026-11-09-hippo-develop2", "2026-11-18-dinoreg-rebuild"]
    rebuild = found[-1]
    assert rebuild["repo"] == "fideus-labs/fidlab-registration" and rebuild["revision"] == "a" * 40
    assert rebuild["markdown"].startswith("# 2026-11-18-dinoreg-rebuild") and rebuild["fidelity"] == GRID and found[0]["fidelity"] is None
    tune = EXPERIMENTS["fideus-labs/fidlab-registration"][0]
    (fidlab["fideus-labs/fidlab-registration"] / "experiments" / "2026-11-25-next.json").write_text(json.dumps({**tune, "schema": 2, "experiment": "2026-11-25-next"}))
    (fidlab["fideus-labs/fidlab-segmentation"] / "experiments" / "2026-11-25-local.json").write_text(
        json.dumps({**tune, "schema": 1, "experiment": "2026-11-25-local", "published": None, "task": None}))
    folder = fidlab["fideus-labs/fidlab-registration"] / "experiments"  # malformed reports are said and left out, the build goes on
    (folder / "2026-11-26-list.json").write_text("[]")
    (folder / "2026-11-26-nulltest.json").write_text(json.dumps({**tune, "schema": 1, "experiment": "2026-11-26-nulltest", "test": None}))
    (folder / "2026-11-26-badmd.json").write_text(json.dumps({**tune, "experiment": "2026-11-26-badmd"}))
    (folder / "2026-11-26-nowalls.json").write_text(json.dumps({k: v for k, v in {**tune, "schema": 1, "experiment": "2026-11-26-nowalls"}.items() if k != "walls"}))
    (folder / "2026-11-26-badmd.md").write_bytes(b"\xff\xfe not UTF-8")
    monkeypatch.setattr(site, "_snapshot", lambda repository: 1 / 0 if repository.endswith("synthesis") else fidlab[repository])  # offline
    found = site.fidlab()
    said = capsys.readouterr().err
    assert [e["experiment"] for e in found] == ["2026-11-22-ultrasound-convexadam", "2026-11-09-hippo-develop2", "2026-11-18-dinoreg-rebuild", "2026-11-25-local"]
    assert "fideus-labs/fidlab-synthesis could not be read" in said and "2026-11-25-next.json is not a report of schema 1" in said
    assert all(f"2026-11-26-{name}.json {what}" in said for name, what in
               (("list", "is not a report"), ("nulltest", "is not a report"), ("nowalls", "is not a report"), ("badmd", "could not be read")))


def test_a_fidlab_repository_not_made_yet_publishes_nothing(monkeypatch, capsys):
    from huggingface_hub.errors import RepositoryNotFoundError

    def absent(repository):
        raise RepositoryNotFoundError(repository, response=unittest.mock.Mock())
    monkeypatch.setattr(site, "_snapshot", absent)
    assert site.fidlab() == [] and capsys.readouterr().err == ""


def test_an_app_of_any_repository_is_on_the_boards_under_its_own_name(tmp_path, monkeypatch):
    """An app with rows is on the boards under its own name, whatever repository holds it; rows of a dataset its
    app.json does not apply to are kept off them."""
    from fidopt import run, tables
    hub(monkeypatch, tmp_path, {"ProstateMRUS": described("P", setting="same patient", modalities=["mr", "us"])},
        methods={"me/Apps:Elsewhere": {"licence": "Apache-2.0", "datasets": ["Another"]}, APP: METHOD})
    rows = {"a": {"case": "a", "tre": 4.0}, "b": {"case": "b", "tre": 4.2}}
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else {(APP, "m"): rows, ("me/Apps:Elsewhere", "m"): rows})
    monkeypatch.setattr(tables, "descriptor", lambda dataset: {"cases": ["a", "b"], "task": "registration"})
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {})
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [])
    assert [key for key, _ in tables.board("ProstateMRUS")] == [(APP, "m")]
    assert run.command(APP) == ([str(run.RUNNER / "konfai_app" / "run.sh")], {"FIDOPT_APP": APP, "FIDOPT_APP_SET": ""})


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_fidlab_s_experiments_are_drawn_under_contribute(fidlab, drawn_data):
    """Contribute lists FidLab's experiments, each answer in a word, and each has its page: the question, the answer
    and its numbers, how it was held, the app, the report and, for a reproduction, its outcome and its fidelity grid.
    The method FidLab's app is is tagged FidLab wherever it is named, the tag leading to the experiment that made it."""
    content = json.loads(drawn_data)
    content["methods"][APP] = {**METHOD, "open": True, "presets": {}}
    content["known"][PAGE] = {"app": APP, "runs": [APP]}
    cases = content["datasets"]["RegOpen"]["cases"]
    content["datasets"]["RegOpen"]["board"].append({"method": APP, "machine": "m", "cases": len(cases), "of": len(cases), "failed": 0,
                                                         "rank": 1.0, "seconds": 1.0, "notes": [], "rows": {c: {"tre": 4.0} for c in cases}, "tre": 4.0})
    empty = site.drawn(json.dumps(content), ["contribute", "dataset/RegOpen"])  # nothing published: the tag leads nowhere
    assert "Nothing is published yet" in empty["contribute"] and '<span class="tag " title="Made by FidLab' in empty["dataset/RegOpen"]
    content["fidlab"] = site.fidlab()
    content["fidlab"].append({**content["fidlab"][0], "experiment": "local", "published": None, "task": None})  # a report built locally
    rebuilt = next(e for e in content["fidlab"] if e["reproduction"])  # a report's paper that is not a web address is no link
    content["fidlab"].append({**rebuilt, "experiment": "evil", "reproduction": {**rebuilt["reproduction"], "paper": "javascript:alert(document.domain)"}})
    names = [e["experiment"] for e in content["fidlab"]]
    pages = site.drawn(json.dumps(content), ["contribute", *(f"contribute/fidlab/{n}" for n in names), "contribute/fidlab/nothing",
                                             "dataset/RegOpen", f"method/{PAGE}", "methods"])
    assert 'href="javascript:' not in pages["contribute/fidlab/evil"] and "javascript:alert(document.domain)" in pages["contribute/fidlab/evil"]
    listed = pages["contribute"].split('id="fidlab"')[1]
    assert "Nothing is published yet" not in listed and all(f'href="#/contribute/fidlab/{n}"' in listed for n in names)
    for word in (">better<", ">not better<", ">none<", ">confirmed<", ">not confirmed<", ">not read<", ">matches the code<", ">does not hold<"):
        assert word in listed, word
    tune, rebuild, develop, again = (pages[f"contribute/fidlab/{n}"] for n in ("2026-11-22-ultrasound-convexadam", "2026-11-18-dinoreg-rebuild",
                                                                               "2026-11-09-hippo-develop2", "2026-11-23-brats-t1gd-reproduce"))
    assert "<h1>Which ConvexAdam settings register prostate MR to ultrasound best?</h1>" in tune and 'href="#/dataset/ProstateMRUS"' in tune
    assert "0.97" in tune and "nolinear-rw2.5" in tune and "4be1c0ffee5e" in tune and "Not checked: these runs predate the check" in tune
    assert ">43.37 <" in tune and "noise floor" in tune and "Prostate-MRI-US-Biopsy: TRE mm<br>" in tune  # the gain in noise units; a measure a dataset
    assert f'href="#/method/{PAGE}"' in tune and ">4.10<" in tune and ">4.40<" in tune  # the app admitted; the means, development and test
    assert "Down: coderabbit, independent review." in rebuild and "codex: DeepSeek" in rebuild and ">none<" in rebuild and "Pick" not in rebuild
    assert "https://huggingface.co/fideus-labs/fidlab-registration/tree/" + "a" * 40 + "/DINOReg" in rebuild and ">not read<" in develop
    assert "a null result" in develop and "Every wall was up" in develop and "codex: failed" in develop and "date unknown" in develop
    assert "Best candidate" in develop and "HippoConvex: made, and not published" in develop and "This experiment made no app" in again
    assert ">does not hold<" in again and "not reproducible" in again and "the decision rule refuses the claimed gain" in again and "fidelity grid" not in again
    assert "published <b>" not in pages["contribute/fidlab/local"]
    assert ">matches the code<" in rebuild and rebuild.count("<tr><td class=\"name\">R") == 5 and "3 faithful, 1 declared, 1 missing" in rebuild
    assert "R5: the foreground threshold is not given" in rebuild and "The largest gaps" in rebuild
    assert 'id="report"><pre>What was asked' in rebuild and "&lt;b&gt;2&lt;/b&gt;" in rebuild  # its title is the page's; set in HTML in a browser, sanitized
    assert pages["contribute/fidlab/nothing"] == site.drawn(json.dumps(content), ["missing"])["missing"]
    linked = '<a class="tag" href="#/contribute/fidlab/2026-11-22-ultrasound-convexadam"'
    assert linked in pages["dataset/RegOpen"] and linked in pages["methods"]
    assert '<a href="#/contribute/fidlab/2026-11-22-ultrasound-convexadam">FidLab</a>' in pages[f"method/{PAGE}"]


def line(method: str, tre: float, rank: float | None = None, places: list | None = None) -> dict:
    """A line of a dataset's board on two pairs: ranked (its rank, the places it could hold) or not."""
    return {"method": method, "machine": "m", "cases": 2, "of": 2, "failed": 0, "seconds": 1.0, "notes": [], "rows": {},
            "tre": tre, "sdlogj": 0.1, **({"rank": rank, "places": places} if rank else {})}


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_challenge_answers_before_its_numbers(drawn_data):
    """A task's page is a gallery of its challenges, a dataset each, those a method is ranked on first and those that
    wait for one after them, small: a card says what the dataset is, how many are ranked, and its first three lines with
    the places each could hold and its score on the main measure, the best marked. The kinds of problem over several
    datasets follow, each with who leads it. The dataset's page opens on its leaderboard: who leads in a sentence, a tie
    as the places a line could hold ("1–2"), each measure's better way, an Images link a row, the reference marked, the
    other board one link under the table. A problem's page ranks its datasets together, each score leading to its
    dataset, the mean rank beside its range; a method's page gives its place on each dataset. No row opens images on a
    click."""
    content = json.loads(drawn_data)
    base = {k: v for k, v in next(s for s in content["datasets"].values() if s["task"] == "registration" and len(s["cases"]) > 1).items()
            if k not in ("official", "leaderboards", "unit", "unranked")}
    boards = {"SetA": [line("alpha", 2.0, 1.5, [1, 2]), line("beta", 2.1, 2.0, [1, 2]), line("gamma", 3.0, 2.5, [3, 3]), line("identity", 9.0)],
              "SetB": [line("pi", 2.0, 1.5, [1, 2]), line("rho", 2.1, 2.0, [1, 2]), line("sigma", 3.0, 2.5, [3, 3])],
              "SetC": [line("pi", 1.0, 1.0, [1, 1]), line("rho", 2.1, 2.25, [2, 3]), line("sigma", 2.0, 2.5, [2, 3])],
              "SetD": [line("identity", 9.0)]}
    for name, board in boards.items():
        content["datasets"][name] = {**base, "title": name, "admitted": True, "cases": base["cases"][:2], "previews": {}, "board": board}

    def mean(method, sets):  # a track's line: the method's rank on each dataset, and their mean
        ranks = {s: next(x["rank"] for x in boards[s] if x["method"] == method) for s in sets}
        return {"method": method, "rank": sum(ranks.values()) / len(sets), "ranks": ranks}
    content["tracks"] = {"one": {"title": "One", "datasets": ["SetA", "SetD"], "board": [mean(m, ["SetA"]) for m in ("alpha", "beta", "gamma")]},
                         "two": {"title": "Two", "datasets": ["SetB", "SetC"], "board": [mean(m, ["SetB", "SetC"]) for m in ("pi", "rho", "sigma")]}}
    content["methods"]["alpha"] = {**METHOD, "title": "alpha", "by": None, "open": True, "presets": {}}
    content["known"]["alpha"] = {"app": "alpha", "runs": ["alpha"]}
    content["thumbs"] = ["SetA", "SetC"]
    pages = site.drawn(json.dumps(content), ["registration", "registration/two", "dataset/SetA", "method/alpha"])
    # a reader's own ranking of datasets together: the mean of the places, as tables.track, not of the boards' ranks
    scripts = site.DRAW.split("process.stdout.write(")[0]
    with unittest.mock.patch.object(site, "DRAW", scripts + 'process.stdout.write(JSON.stringify(leaderboard(["SetB", "SetC"]).map(l => [l.method, l.rank])));'):
        assert site.drawn(json.dumps(content), []) == [["pi", 1], ["rho", 2], ["sigma", 3]]
    task, two, one, method = pages["registration"], pages["registration/two"], pages["dataset/SetA"], pages["method/alpha"]
    for page in pages.values():
        assert not re.search(r"<tr[^>]*data-view", page) and 'class="switch"' not in page
    lower = '<span role="img" aria-label="lower is better" title="Lower is better">↓</span>'
    # the gallery: a card a dataset, its picture where it has one, its first lines; no table of its own
    card = lambda d: task.split(f'<article class="shot challenge" data-dataset="{d}">')[1].split("</article>")[0]
    # its picture on top, its title the link that covers the card, its star a button of its own
    assert card("SetA").startswith('<img class="face" src="thumbs/SetA.webp" width="512" height="512" loading="lazy" alt="SetA: the fixed image of its first test pair">')
    assert '<a class="card-link" href="#/dataset/SetA">SetA</a>' in card("SetA")
    unstarred = '<button class="star" type="button" data-star="{}" aria-pressed="false" aria-label="Favorite" title="Favorite">'
    assert card("SetA").endswith(unstarred.format("SetA") + '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.6 5.3 5.8.8-4.2 4.1 1 5.8L12 16.9l-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/></svg></button>')
    podium = lambda d: re.findall(r'<li><span class="pos p\d">([^<]+)</span><span class="who">([^<]+)</span><b( class="best")?>([^<]+)</b></li>', card(d))
    assert f'<span class="of"><span>3 ranked</span><span>TRE mm {lower}</span></span>' in card("SetA")
    assert podium("SetA") == [("1–2", "alpha", ' class="best"', "2.00"), ("1–2", "beta", "", "2.10"), ("3", "gamma", "", "3.00")]
    assert podium("SetB")[0] == ("1–2", "pi", ' class="best"', "2.00") and "<img" not in card("SetB")
    assert "Waiting for a method" in card("SetD") and podium("SetD") == []
    # those a method is ranked on, then those that wait for one, small; then the kinds of problem over several datasets
    ranked, waiting = task.split('<div class="gallery challenges waiting">')
    assert all(f'data-dataset="{d}"' in ranked for d in ("SetA", "SetB", "SetC")) and 'data-dataset="SetD"' in waiting
    assert '<li><a href="#/registration/two">Two</a><p class="answer"><b>pi</b> leads, with the best mean rank over the 2 datasets.</p></li>' in task and "Its 2 datasets ranked together" not in task
    assert "<table" not in task.split("What has been run")[0]
    assert 'href="#/registration?research">Research board</a>' in task
    # a problem's page: its datasets ranked together
    assert "<b>pi</b> leads, with the best mean rank over the 2 datasets." in two and f"Mean rank {lower}" in two and f"TRE mm {lower}" in two
    assert '1.25 <small class="range">1.0–1.5</small>' in two and '<a href="#/dataset/SetB">2.00</a>' in two and '<a href="#/dataset/SetC">1.00</a>' in two
    assert 'href="#/registration/two?research"' in two and '<img class="face" src="thumbs/SetC.webp"' in two
    # a dataset's page: one table, its leaderboard, under how it is ordered and who leads; under it the places a tie
    # leaves, the other board and one fold on how it is ranked
    board = one.split("<h2>Leaderboard</h2>")[1].split('<section id="cases">')[0]
    ordered, said, table = (board.index(s) for s in ("Ordered by the mean of each method's ranks on TRE and SDlogJ: accuracy, and a smooth deformation.",
                                                       "<b>alpha</b> leads; <b>beta</b> is tied with it: the test cannot tell them apart.", "<table"))
    tie, other = board.index("1–2: tied, the test cannot tell these apart; each could hold any of these places."), board.index('href="#/dataset/SetA?research"')
    assert ordered < said < table < tie < other and board.count("<table") == 1 and 'class="sortable"' in board and "The whole table" not in one
    assert board.count("<summary>How it is ranked</summary>") == 1 and "How to read this table" not in one and 'class="ranking"' not in one
    assert '<img class="face" src="thumbs/SetA.webp"' in one and f'<div class="titled"><h1>SetA</h1>{unstarred.format("SetA")}' in one  # its star beside its title
    held = '<span class="pos p{}">{}</span><small class="ci" title="Tied with its neighbours: it could hold any of these places">{}</small>'
    assert held.format(1, 1, "1–2") in board and held.format(2, 2, "1–2") in board and '<span class="pos p3">3</span></td>' in board
    assert f"TRE mm {lower}" in board and f"SDlogJ {lower}" in board and board.count(">View</a>") == 4 and '<tr class="ref">' in board
    # a method's page: its place on each dataset, a tie as the places it could hold
    row = re.search(r'<tr class=""><td class="name"><a href="#/dataset/SetA">SetA</a>(.*?)</tr>', method, re.S)[1]
    assert '<span class="pos p1">1–2</span>' in row and ">of 3<" in row and ">2.00<" in row and f"TRE mm {lower}" in row
    content["thumbs"] = []  # no thumbnail: no picture, and nothing in its place
    assert 'class="face"' not in site.drawn(json.dumps(content), ["registration"])["registration"]


TASKS = ("registration", "segmentation", "synthesis")
# a browser that keeps the favorites FIDOPT_FAVORITES names, for site.drawn
KEEPS = "globalThis.localStorage = {getItem: k => k === 'fidopt-favorites' ? process.env.FIDOPT_FAVORITES : null, setItem() {}};\n"


def three_a_task(content: dict) -> str:
    """The site's data with three datasets of each task on two cases (registration0, ...), alpha leading the first two
    and beta the third: alpha has the best mean rank over the first two and over the three."""
    for task in TASKS:
        base = {k: v for k, v in next(s for s in content["datasets"].values() if s["task"] == task and len(s["cases"]) > 1).items()
                if k not in ("official", "leaderboards", "unit", "unranked")}
        for i in range(3):
            first, second = ("alpha", "beta") if i < 2 else ("beta", "alpha")
            content["datasets"][f"{task}{i}"] = {**base, "title": f"{task}{i}", "admitted": True, "cases": base["cases"][:2], "previews": {},
                                                 "board": [line(first, 2.0, 1.0, [1, 1]), line(second, 3.0, 2.0, [2, 2])]}
    content["thumbs"] = ["registration0"]
    return json.dumps(content)


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_reader_keeps_favorites_in_their_browser(drawn_data, monkeypatch):
    """A star on each card and beside a dataset's title keeps it as a favorite, in the reader's browser only, to find it
    again: the gallery opens on a row of the task's favorites, then every challenge as without them; a favorite of
    another task, or a name the corpus does not hold, is not among them. Favorites rank nothing together."""
    text = three_a_task(json.loads(drawn_data))
    cards = lambda page: re.findall(r'<a class="card-link" href="#/dataset/([^"]+)"', page)
    none = site.drawn(text, ["registration", "registration/favorites", "missing"])
    assert "Your favorites" not in none["registration"] and none["registration/favorites"] == none["missing"]  # no view of their own
    monkeypatch.setattr(site, "DRAW", KEEPS + site.DRAW)
    monkeypatch.setenv("FIDOPT_FAVORITES", json.dumps(["registration1", "registration0", "segmentation0", "Nope"]))
    kept = site.drawn(text, ["registration", "dataset/registration0"])
    gallery = kept["registration"].split('<div class="rows">')[1]
    first = gallery.split("<section>", 1)[1].split("</section>")[0]  # how many are shown, then the favorites' row
    assert first.startswith("<h2>Your favorites</h2>") and cards(first) == ["registration0", "registration1"]
    assert sorted(cards(gallery.split(first)[1])) == sorted(cards(none["registration"])) and "Rank these" not in gallery
    pressed = '<button class="star" type="button" data-star="registration0" aria-pressed="true" aria-label="Favorite"'  # its name stays, its state is pressed
    assert pressed in first and pressed in kept["dataset/registration0"]


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_few_datasets_of_one_task_are_ranked_together(drawn_data, monkeypatch):
    """Where a filter leaves a few datasets, a link ranks them together. That page holds the choice in
    its address and ranks it as a problem's page ranks its own, saying who leads; a name the corpus does not hold and a
    dataset of another task are said and left out, as two tasks are never ranked together."""
    text = three_a_task(json.loads(drawn_data))
    filters = ["registration/filter/all+cbct+thorax+all", "registration/filter/intra+ct+thorax+people"]
    every = site.drawn(text, ["registration", *filters])
    assert "Rank these" not in every["registration"]
    for route in filters:  # a filter: the link while it leaves 2 to 40 datasets
        shown = len(re.findall(r'<article class="shot challenge" data-dataset="[^"]+">', every[route]))
        assert (f"Rank these {shown} datasets together</a>" in every[route]) == (2 <= shown <= 40), route
    # ranked together, two and three datasets of each task
    routes = {task: [f"{task}/together/{task}0+{task}1", f"{task}/together/{task}0+{task}1+{task}2+Nope+{TASKS[TASKS.index(task) - 1]}0"] for task in TASKS}
    together = site.drawn(text, [r for pair in routes.values() for r in pair])
    for task, (two, three) in routes.items():
        two, three, other, word = together[two], together[three], TASKS[TASKS.index(task) - 1], "pair" if task == "registration" else "case"
        assert "<h1>2 datasets ranked together</h1>" in two and "<b>alpha</b> leads, with the best mean rank over the 2 datasets." in two
        assert "<b>alpha</b> leads, with the best mean rank over the 3 datasets." in three and "Ordered by the mean rank over the 3 datasets" in three
        assert f"a method is ranked here once it has a result on every {word} of every one of them" in three and f'href="#/{task}/together/{task}0+{task}1?research"' in two
        assert "No dataset is called “Nope”: left out." in three and f'<a href="#/dataset/{other}0">{other}0</a> is a {other} dataset: left out' in three
        table = three.split('class="places"')[1].split("</table>")[0]
        assert all(f'href="#/dataset/{task}{i}"' in table for i in range(3)) and f"{other}0" not in table and "Nope" not in table
    assert '<div class="faces"><a href="#/dataset/registration0" title="registration0"><img class="face" src="thumbs/registration0.webp"' in together[routes["registration"][0]]


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_the_home_window_shows_a_challenge_by_its_dataset(drawn_data):
    """The window under the home page's title shows one challenge's leaderboard, named by its dataset and not by a kind
    of problem: the first of those that rank three methods or more, which the app then shows in turn. None of them and
    no picture, and there is no window."""
    content = json.loads(drawn_data)
    assert 'id="featured"' not in site.drawn(drawn_data, ["home"])["home"]  # no dataset ranks three methods here
    base = next(s for s in content["datasets"].values() if s["task"] == "registration" and len(s["cases"]) > 1)
    content["datasets"]["Shown"] = {**{k: v for k, v in base.items() if k not in ("official", "leaderboards", "unit", "unranked")}, "title": "Shown & told",
                                    "admitted": True, "previews": {}, "board": [line("alpha", 2.0, 1.0, [1, 1]), line("beta", 3.0, 2.0, [2, 2]), line("pi", 4.0, 3.0, [3, 3])]}
    home = site.drawn(json.dumps(content), ["home"])["home"]
    assert '<span id="featured-name">fidopt · Shown &amp; told · official board</span>' in home
    card = home.split('<div id="featured" data-dataset="Shown">')[1].split("</article>")[0]
    assert '<h2><a href="#/dataset/Shown">Shown &amp; told</a></h2>' in card and re.findall(r'<span class="who">([^<]+)</span>', card) == ["alpha", "beta", "pi"]


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_dataset_shows_its_challenges_own_leaderboards(drawn_data):
    """A dataset's page shows each leaderboard its challenge keeps, as read from it: its title, its own columns and
    rows in its order, a linked cell kept a link, the day it was read and its source; none, and no such section."""
    content = json.loads(drawn_data)
    name = next(n for n, s in content["datasets"].items() if s["task"] == "registration")
    assert "challenge's own results" not in site.drawn(drawn_data, [f"dataset/{name}"])[f"dataset/{name}"]
    board = {"title": "Phase <one>", "url": "https://x.grand-challenge.org/evaluation/one/leaderboard/", "fetched": "2026-12-20", "note": "Its own <note>.",
             "columns": ["#", "User", "TRE"], "rows": [["1", {"text": "ann", "url": "https://x.org/ann"}, "1.83"], ["2", "bob", "1.85"]]}
    content["datasets"][name]["leaderboards"] = [board]
    page = site.drawn(json.dumps(content), [f"dataset/{name}"])[f"dataset/{name}"]
    section = page.split("<h2>Phase &lt;one&gt;</h2>")[1].split("</section>")[0]
    assert "Read on 2026-12-20. Its own &lt;note&gt;." in section and '<a href="https://x.org/ann" rel="noopener">ann</a>' in section
    assert re.findall(r"<th>([^<]+)</th>", section) == ["#", "User", "TRE"] and section.index("ann") < section.index("bob")
    assert f'<a href="{board["url"]}" rel="noopener">{board["url"]}</a>' in section
    del board["rows"]  # its rows come after the rest of the data: until then, no board
    assert "Phase &lt;one&gt;" not in site.drawn(json.dumps(content), [f"dataset/{name}"])[f"dataset/{name}"]


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_the_about_page_leaves_the_rules_to_the_documentation(drawn_data):
    """The about page says why the exchange exists, what it commits to and who keeps it: the rules in full are the
    documentation's, a link away, and the site's data does not carry them."""
    about = site.drawn(drawn_data, ["about"])["about"]
    assert '<a href="https://docs.fidopt.io/protocol.html" rel="noopener">read them in full</a>' in about
    assert "protocol" not in json.loads(drawn_data) and "<pre>" not in about
    assert "Valentin Boussot and Matt McCormick" in about and 'href="https://github.com/fideus-labs/fidopt/issues"' in about


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_reader_ticks_challenges_to_rank_them_together(drawn_data, monkeypatch):
    """The filter stands before the gallery, in sight (beside it on a wide screen): a search by name and a row of chips
    a facet, the address keeping both. A card the name leaves out is hidden (to come back as the search changes), and the count and the filter's own
    link follow. Each card has a Compare box beside its star; "Select all shown" ticks the cards shown, and a bar at the
    bottom of the screen says how many are ticked and, from two of them, ranks them together on the together page."""
    text = three_a_task(json.loads(drawn_data))
    pages = site.drawn(text, ["registration", "registration/filter/all+all+all+all/registration1", "registration/filter/intra+all+all+all/registration",
                              "registration/together/registration0+registration2", "datasets", "methods"])
    # the datasets and the methods are browsed the same way: the filter in its column, the search first in the datasets'
    for page, what, first in (("datasets", "datasets", '<label class="facet" data-script><span>Search</span><input id="find"'), ("methods", "methods", '<div class="facet">')):
        assert f'<div class="browse"><section id="filters"><search aria-label="Filter the {what}"><div class="facets">{first}' in pages[page]
    every, one, some = pages["registration"], pages["registration/filter/all+all+all+all/registration1"], pages["registration/filter/intra+all+all+all/registration"]
    shown = lambda page: re.findall(r'<article class="shot challenge" data-dataset="([^"]+)">', page)
    hidden = lambda page: re.findall(r'<article class="shot challenge" data-dataset="([^"]+)" hidden>', page)
    # the bar: before the line that says how to compare and the gallery; the name first, then a facet a row
    bar = every.split('<search aria-label="Filter the challenges">')[1].split("</search>")[0]
    assert every.index("<search") < every.index("Tick two or more challenges to rank the methods over them together.") < every.index('class="shot challenge"')
    assert "In blue: the contours and landmarks of the fixed image" in every  # what a card's picture shows
    assert re.findall(r'<div class="facet"><span>([^<]+)</span>', bar) == ["Setting", "Modalities", "Region", "Annotations"] and "<details" not in bar
    assert bar.startswith('<div class="facets"><label class="facet" data-script><span>Name</span><input id="named" type="search" value=""')
    assert '<a class="chip" href="#/registration/filter/intra+all+all+all">' in bar and hidden(every) == []
    assert f"<b>{len(shown(every))}</b> challenges shown" in every and "Rank these" not in every
    # a name: the cards it leaves shown, the others hidden; the chips and the other board keep the name
    assert shown(one) == ["registration1"] and sorted(hidden(one)) == sorted(set(shown(every)) - {"registration1"})
    assert 'value="registration1"' in one and "<b>1</b> challenge shown" in one and "Rank these" not in one
    assert '<a class="chip" href="#/registration/filter/intra+all+all+all/registration1">' in one and 'href="#/registration/filter/all+all+all+all/registration1?research"' in one
    n = len(shown(some))
    assert n == len(set(shown(some))) and {"registration0", "registration1", "registration2"} <= set(shown(some))
    assert f'<b>{n}</b> challenges shown</p>' in some and '<a class="btn" href="#/registration/together/' in some and f"Rank these {n} datasets together</a>" in some
    # a name typed in the address reaches no markup: what is not a letter, a digit, "_", "." or "-" is dropped
    evil = site.drawn(text, ['registration/filter/all+all+all+all/x"style="position:fixed"onmouseover="alert(1)'])
    evil = next(iter(evil.values()))
    assert 'onmouseover="' not in evil and 'style="position' not in evil and '"style=' not in evil
    # a Compare box a card, distinct from its star; Select all shown; the bar at the bottom hidden while nothing is ticked
    card = every.split('data-dataset="registration0">')[1].split("</article>")[0]
    assert '<label class="compare" data-script><input type="checkbox" name="compare" value="registration0">Compare</label>' in card and '<button class="star"' in card
    assert '<button class="link" type="button" id="select-shown" data-script>Select all shown</button>' in every
    assert '<aside class="tray" id="tray" aria-label="Challenges ticked" data-script hidden>' in every
    # ticked, by their boxes or by Select all shown over a name: the bar says how many and ranks them together from two
    scripts = site.DRAW.split("process.stdout.write(")[0]
    then = lambda code: scripts + code  # the page's scripts, then code that writes what it drew
    monkeypatch.setattr(site, "DRAW", then('PICKED.add("registration0"); PICKED.add("segmentation0"); const one = tray("registration"); '
                                           'PICKED.add("registration2"); process.stdout.write(JSON.stringify({one, ticked: pages.registration()}));'))
    drawn = site.drawn(text, [])
    assert '<p><b>1</b> selected</p><a class="btn primary" role="link" aria-disabled="true">Rank them together</a>' in drawn["one"]
    ticked = drawn["ticked"]
    assert '<aside class="tray" id="tray" aria-label="Challenges ticked" data-script><div class="wrap"><p><b>2</b> selected</p>' in ticked
    assert '<a class="btn primary" href="#/registration/together/registration0+registration2">Rank them together</a>' in ticked
    assert ticked.count('value="registration0" checked>') == 1 and ticked.count('value="registration1">') == 1
    monkeypatch.setattr(site, "DRAW", then('for (const d of shownBy({value: "Registration  1", dataset: {list: matching("registration", {}).join("+")}})) PICKED.add(d); '
                                           'PICKED.add("registration0"); process.stdout.write(JSON.stringify(tray("registration")));'))
    assert '<b>2</b> selected</p><a class="btn primary" href="#/registration/together/registration1+registration0">' in site.drawn(text, [])
    together = pages["registration/together/registration0+registration2"]  # where the bar leads
    assert "<h1>2 datasets ranked together</h1>" in together and "<b>alpha</b> and <b>beta</b> share the best mean rank over the 2 datasets." in together


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_dataset_s_page_ends_with_its_truth_to_audit(drawn_data):
    """No page of its own: a dataset's page ends with its truth. The cases where Scout blames the reference come first,
    the gravest first, each with the way to send a corrected file and, where the remark has a place on the workbench, to
    refine it there; a remark that blames the result is on the method's page, not here. The card judges the remarks of
    this truth alone; a case named in the address opens its correction form. Contribute lists the truths to audit, the
    most flagged first, then the challenges' datasets. Without a report, no page names Scout."""
    content = json.loads(drawn_data)
    (d1, s1), (d2, s2) = [(k, s) for k, s in content["datasets"].items() if s["task"] == "segmentation" and len(s["cases"]) > 1][:2]
    method = next(m for m, info in content["methods"].items() if info.get("task") == "segmentation")
    remark = {"severity": "major", "confidence": 0.8, "views": [], "judge": {}, "region": False, "box": None, "id": "o001"}
    report = lambda key, dataset, case, said: {"key": key, "method": method, "dataset": dataset, "case": case, "task": "segmentation", "structure": "liver",
                                               "verdict": "defective", "summary": "s", "model": "m", "scout": "1", "prompt": "1", "remarks": [{**remark, **said}]}
    content["scout"] = [report("k1", d1, s1["cases"][0], {"text": "the reference misses the tumour", "defect": "reference_error", "region": True}),
                        report("k2", d1, s1["cases"][1], {"text": "a leak", "defect": "leak", "region": True}),
                        report("k3", d1, s1["cases"][1], {"text": "the reference stops short", "defect": "reference_error", "severity": "critical", "confidence": 0.6}),
                        report("k4", d2, s2["cases"][0], {"text": "the other dataset's reference", "defect": "reference_error"})]
    case = s1["cases"][0].replace("/", "__")
    pages = site.drawn(json.dumps(content), [f"dataset/{d1}", f"dataset/{d1}/truth/{case}", "contribute", f"method/{slug(method)}"])
    truth = pages[f"dataset/{d1}"].split('<section id="truth">')[1]
    listed = truth.split('id="to-fix"')[1].split('id="correcting"')[0]
    assert "a leak" not in truth and "the other dataset's reference" not in truth
    assert listed.index("the reference stops short") < listed.index("the reference misses the tumour")  # critical before major
    assert listed.count("Refine it here") == 1 and '<a class="chip" href="#/retouch/k1/o001">Refine it here</a>' in listed
    assert f'href="#/dataset/{d1}/truth/{case}">Send a corrected file</a>' in listed
    assert 'id="judge"' in truth and "Remark 1 of 2" in truth and 'id="truth-case"' in truth and 'id="correction"' not in truth
    assert "One version so far: the ground truth as its provider released it." in truth
    assert 'id="correction"' in pages[f"dataset/{d1}/truth/{case}"] and f'value="{case}" selected' in pages[f"dataset/{d1}/truth/{case}"]
    audit = pages["contribute"].split('id="audit"')[1].split("</section>")[0]
    assert audit.index(f'href="#/dataset/{d1}/truth"') < audit.index(f'href="#/dataset/{d2}/truth"')  # two remarks before one
    on_method = pages[f"method/{slug(method)}"].split('<section id="scout">')[1]
    assert "a leak" in on_method and "the reference stops short" not in on_method and "Remark 1 of 1" in on_method
    content["scout"] = []  # without a report (site.SCOUT), no page names Scout
    silent = site.drawn(json.dumps(content), [f"dataset/{d1}", "contribute", "submit", f"method/{slug(method)}", "about"])
    assert not [page for page, drawn in silent.items() if "scout" in drawn.lower().replace('class="wrap scout"', "")]
    assert 'id="truth-case"' in silent[f"dataset/{d1}"] and 'id="audit"' in silent["contribute"]


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_truth_s_versions_are_shown_and_the_one_ranked_is_said(drawn_data):
    """A versioned truth lists its versions, the newest first, with what changed and its corrections; when no method
    has been scored on the newest, the page says the leaderboard ranks an older one."""
    content = json.loads(drawn_data)
    name = next(k for k, s in content["datasets"].items() if s["cases"])
    first, second = "0190d3a2-0000-7000-8000-000000000001", "0190d3a2-0001-7000-8000-000000000002"
    content["datasets"][name]["truth"] = {**content["datasets"][name]["truth"], "ranked": first, "versions": [
        {"id": first, "date": "2026-01-01", "what": "as released"},
        {"id": second, "date": "2026-02-01", "what": "the liver of case 3", "corrections": ["https://huggingface.co/datasets/fideus-labs/fidopt/discussions/7"]}]}
    truth = site.drawn(json.dumps(content), [f"dataset/{name}"])[f"dataset/{name}"].split('<section id="truth">')[1]
    assert truth.index(second) < truth.index(first) and '>#7</a>' in truth
    assert "The leaderboard ranks an older version" in truth


def test_screening_status_says_ground_truth(drawn_data):
    """The screening lists' status "truth to make" is shown as "ground truth to make", still marked as a warning; the
    other statuses are shown as the lists say them."""
    content = json.loads(drawn_data)
    content["screening"] = [{"domain": "brain", "name": "Unmade", "problem": "MR to MR", "status": "truth to make"},
                            {"domain": "brain", "name": "Sorted", "problem": "MR to MR", "status": "left out"}]
    page = site.drawn(json.dumps(content), ["datasets"])["datasets"]
    assert '<span class="tag warn">ground truth to make</span>' in page and '<span class="tag ">left out</span>' in page
    assert ">truth to make<" not in page


# A reader's browser under node, signed in with Hugging Face (its token held for the tab), @huggingface/hub and Hugging
# Face's API mocked: what a correction's pull request holds, and what the corpus's pull requests list.
BROWSER = r"""
const fs = require("fs"), vm = require("vm");
const [data, ...scripts] = process.argv.slice(1);
globalThis.document = {getElementById: () => ({textContent: fs.readFileSync(data, "utf8")})};
globalThis.sessionStorage = {getItem: key => key === "fidopt-hf-signed" ? JSON.stringify({token: "hf_oauth_reader", name: "jdoe", until: Date.now() + 3600e3}) : null};
for (const file of scripts) vm.runInThisContext(fs.readFileSync(file, "utf8"), {filename: file});
{  // a block: the page's scripts hold names of their own
const opened = [], asked = [];
globalThis.HUB_MOCK = {uploadFiles: async commit => { opened.push(commit); return {pullRequestUrl: `https://huggingface.co/datasets/fideus-labs/fidopt/discussions/${opened.length}`}; }};
vm.runInThisContext("loadHub = async () => globalThis.HUB_MOCK");
const json = text => ({ok: true, status: 200, json: async () => JSON.parse(text)});
const added = (path, text) => `diff --git a/${path} b/${path}\nnew file mode 100644\n--- /dev/null\n+++ b/${path}\n@@ -0,0 +1 @@\n${text.split("\n").map(l => `+${l}`).join("\n")}\n`;
const hub = JSON.parse(process.env.FIDOPT_HUB);  // {pulls, diffs}
globalThis.fetch = async (address, options = {}) => {
  asked.push([String(address), options.headers?.Authorization ?? ""]);
  const url = new URL(address, "https://fidopt.io/"), num = url.pathname.match(/discussions\/(\d+)$/)?.[1];
  if (url.host !== "huggingface.co") return {ok: false, status: 404};  // a static host: no votes kept
  if (!url.pathname.endsWith("/discussions") && !num) return {ok: false, status: 404};
  const repo = url.pathname.includes("/fidopt-restrictive/") ? hub.restrictive : hub;  // the corpus of each licence
  const per = hub.per ?? 50, at = per * (+url.searchParams.get("p") || 0);  // Hugging Face's pages of pull requests
  return num ? json(JSON.stringify({diff: repo.diffs[num].map(([path, text]) => added(path, text)).join("")}))
    : json(JSON.stringify({discussions: repo.pulls.slice(at, at + per), count: repo.pulls.length, start: at}));
};
const bytes = async commit => ({...commit, files: await Promise.all(commit.files.map(async f => ({path: f.path, bytes: [...new Uint8Array(await f.content.arrayBuffer())]})))});
(async () => {
  const urls = [await openCorrection({dataset: "Set", case: "pair/fixed", structure: "liver_tumour", kind: "retouch", remark: {id: "k1/o001", text: "ask @someone"}, note: "the mass\nis out"},
                                     {"retouch.json": JSON.stringify({shape: [1, 2, 2], start: [3, 4, 5], spacing: [1, 1, 2], key: "k1", remark: "o001"}), "retouch.bin": Uint16Array.from([0, 1024, 1024, 0])}),
                await openCorrection({dataset: "Set", case: "c2", structure: null, kind: "file", what: "labels", note: "n"}, {"labels.nii.gz": new Blob(["nifti"])})];
  vm.runInThisContext('SETS.Closed = {use: "non-commercial"}');  // a dataset under non-commercial terms
  urls.push(await openCorrection({dataset: "Closed", case: "c3", structure: null, kind: "file", what: "labels", note: "n"}, {"labels.nii.gz": new Blob(["nc"])}));
  const list = await corrections(), table = correctionsTable(list.filter(c => c.dataset === "Set"));
  const hand = byHand({dataset: "Set", case: "c2", structure: null, kind: "file", what: "labels", note: "wrong"}, {"labels.nii.gz": new Blob(["x"])});
  const named = ["correction.json", "../my labels.nii.gz", ".hidden"].map(packaged);
  vm.runInThisContext("made = null"); const reads = globalThis.fetch;  // the restrictive corpus unread: the open one's still listed
  globalThis.fetch = async (address, options) => String(address).includes("/fidopt-restrictive/") ? {ok: false, status: 503} : reads(address, options);
  const partial = await corrections();
  vm.runInThisContext("made = null"); globalThis.fetch = async () => ({ok: false, status: 401});
  console.log(JSON.stringify({opened: await Promise.all(opened.map(bytes)), urls, list, table, hand, named, asked, unread: correctionsTable(await corrections()),
                                partial: {datasets: partial.map(c => c.dataset), unread: partial.unread}}));
})();
}
"""


def correction_pr(num: int, status: str, by: str, dataset: str, case: str, note: str) -> tuple[dict, list]:
    """A pull request as Hugging Face lists it, and its diff's files: a correction.json under corrections/."""
    folder = f"corrections/{dataset}/{case}/20261120T100000-{by}"
    return ({"num": num, "status": status, "author": {"name": by}, "createdAt": "2026-11-20T10:00:00.000Z", "title": f"Correct the reference of {dataset}, case {case}", "isPullRequest": True},
            [[f"{folder}/correction.json", json.dumps({"dataset": dataset, "case": case, "kind": "file", "note": note, "by": "someone else", "files": ["labels.nii.gz"]}, indent=1)],
             [f"{folder}/labels.nii.gz", "version https://git-lfs.github.com/spec/v1"]])


@pytest.mark.skipif(not shutil.which("node"), reason="node runs the page's scripts")
def test_a_correction_is_a_pull_request_on_the_corpus_and_the_corpus_lists_them(tmp_path, monkeypatch, drawn_data):
    """A retouch and an uploaded file each open one commit as a pull request on fideus-labs/fidopt, under the reader's
    token: corrections/<dataset>/<case>/<timestamp>-<reader>/ holds correction.json and the correction, the workbench's
    region as the bytes it holds. The corpus's pull requests that add a correction are listed with their status
    (open, accepted once merged, not accepted once closed), every page of them, under their Hugging Face authors; one
    that corrects nothing is not listed, and pull requests that cannot be read are said to be so.
    By hand, the reader is told the exact name to give their file, the one correction.json lists."""
    pulls, diffs = zip(*[correction_pr(9, "merged", "jdoe", "Set", "c1", "the <b>liver</b>"), correction_pr(8, "open", "ann", "Set", "c2", "too short"),
                         correction_pr(7, "closed", "jdoe", "Other", "c9", "off")])
    restricted, restricted_diff = correction_pr(5, "open", "kim", "Closed", "c3", "the cyst")
    hub = {"pulls": [*pulls, {"num": 6, "status": "open", "author": {"name": "corpus"}, "createdAt": "2026-11-19T00:00:00Z", "title": "Add a dataset", "isPullRequest": True}],
           "diffs": {**{str(p["num"]): d for p, d in zip(pulls, diffs)}, "6": [["Set/test/c1/image.ome.zarr/zarr.json", "{}"]]},
           "per": 2,  # two pages of two
           "restrictive": {"pulls": [restricted], "diffs": {"5": restricted_diff}}}
    (tmp_path / "data.json").write_text(drawn_data)
    monkeypatch.setenv("FIDOPT_HUB", json.dumps(hub))
    done = subprocess.run(["node", "-e", BROWSER, "--", str(tmp_path / "data.json"), *(str(WEB / n) for n in SCRIPTS if n != "app.js")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    retouch, upload, closed = seen["opened"]
    assert closed["repo"] == {"type": "dataset", "name": "fideus-labs/fidopt-restrictive"}  # never the open corpus
    for commit in (retouch, upload):  # one commit, as a pull request, under the reader's token
        assert commit["repo"] == {"type": "dataset", "name": "fideus-labs/fidopt"} and commit["isPullRequest"] is True
        assert commit["accessToken"] == "hf_oauth_reader" and commit["useXet"] is False
    folder = retouch["files"][0]["path"].rsplit("/", 1)[0]
    assert re.fullmatch(r"corrections/Set/pair__fixed/\d{14}-jdoe", folder)
    files = {f["path"].removeprefix(folder + "/"): bytes(f["bytes"]) for f in retouch["files"]}
    assert list(files) == ["correction.json", "retouch.json", "retouch.bin"]
    assert json.loads(files["correction.json"]) == {"dataset": "Set", "case": "pair/fixed", "structure": "liver_tumour", "kind": "retouch",
                                                    "remark": {"id": "k1/o001", "text": "ask @someone"}, "note": "the mass\nis out", "by": "jdoe",
                                                    "files": ["retouch.json", "retouch.bin"]}
    assert json.loads(files["retouch.json"]) == {"shape": [1, 2, 2], "start": [3, 4, 5], "spacing": [1, 1, 2], "key": "k1", "remark": "o001"}
    assert files["retouch.bin"] == bytes([0, 0, 0, 4, 0, 4, 0, 0])  # 16 bits a voxel, little-endian, as corrections.apply reads them
    assert retouch["commitTitle"] == "Correct the reference of Set, case pair/fixed (liver tumour)"
    description = retouch["commitDescription"]
    assert "[pair/fixed](https://fidopt.io/#/dataset/Set/truth/pair__fixed)" in description and "> the mass\n> is out" in description
    assert "ask @\u200bsomeone" in description and "- By: jdoe, on Hugging Face" in description and f"`{folder}/retouch.bin`" in description
    assert upload["commitTitle"] == "Correct the reference of Set, case c2"
    paths = [f["path"] for f in upload["files"]]
    assert [p.rsplit("/", 1)[1] for p in paths] == ["correction.json", "labels.nii.gz"] and paths[0].startswith("corrections/Set/c2/")
    assert json.loads(bytes(upload["files"][0]["bytes"]))["kind"] == "file" and bytes(upload["files"][1]["bytes"]) == b"nifti"
    assert seen["urls"][:2] == ["https://huggingface.co/datasets/fideus-labs/fidopt/discussions/1", "https://huggingface.co/datasets/fideus-labs/fidopt/discussions/2"]
    # the corpus's correction pull requests, each where its path puts it and under its Hugging Face author
    assert [(c["pr"], c["dataset"], c["slug"], c["status"], c["by"]) for c in seen["list"]] == [
        (9, "Set", "c1", "merged", "jdoe"), (8, "Set", "c2", "open", "ann"), (7, "Other", "c9", "closed", "jdoe"), (5, "Closed", "c3", "open", "kim")]
    assert seen["list"][-1]["url"] == "https://huggingface.co/datasets/fideus-labs/fidopt-restrictive/discussions/5"
    table = seen["table"]
    assert ">accepted<" in table and ">open<" in table and ">not accepted<" not in table and "Other" not in table
    assert 'href="https://huggingface.co/datasets/fideus-labs/fidopt/discussions/9"' in table and "the &lt;b&gt;liver&lt;/b&gt;" in table
    pages = [a for a, _ in seen["asked"] if "/discussions?" in a]
    assert set(pages) == {f"https://huggingface.co/api/datasets/fideus-labs/{r}/discussions?type=pull_request&p={p}"
                          for r, p in (("fidopt", 0), ("fidopt", 1), ("fidopt-restrictive", 0))}
    to_hub = [a for a in seen["asked"] if a[0].startswith("https://huggingface.co/")]
    assert to_hub and all(token == "Bearer hf_oauth_reader" for _, token in to_hub)
    assert all("hf_oauth_reader" not in token for address, token in seen["asked"] if not address.startswith("https://huggingface.co/"))
    assert seen["unread"].startswith('<p class="small">The corrections cannot be read just now')
    assert seen["partial"] == {"datasets": ["Set", "Set", "Other"], "unread": ["fideus-labs/fidopt-restrictive"]}
    # without the app's client id: where to upload, and what
    hand = seen["hand"]
    assert re.search(r'href="https://huggingface.co/datasets/fideus-labs/fidopt/upload/main/corrections/Set/c2/\d{14}-reader"', hand)
    assert "&quot;kind&quot;: &quot;file&quot;" in hand and "&quot;labels.nii.gz&quot;" in hand and "Correct the reference of Set, case c2" in hand
    assert "your file renamed <code>labels.nii.gz</code>, and a <code>correction.json</code>" in hand
    assert seen["named"] == ["corrected.json", "my_labels.nii.gz", "hidden"]  # never correction.json, no path, no hidden file


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_correction_is_sent_signed_in_with_hugging_face_or_by_hand_without_a_client_id(drawn_data):
    """Without the OAuth app's client id the case's form shows how to open the pull request on Hugging Face, and the
    workbench says that what is drawn stays on the page; with one, both ask for the sign-in first. Each says where the
    correction goes and that the maintainers review it there. Nothing keeps a correction on the site's host any more."""
    content = json.loads(drawn_data)
    dataset, info = next((k, s) for k, s in content["datasets"].items() if s["task"] == "segmentation" and s["cases"])
    method = next(m for m, i in content["methods"].items() if i.get("task") == "segmentation")
    content["scout"] = [{"key": "k1", "method": method, "dataset": dataset, "case": info["cases"][0], "task": "segmentation", "structure": "liver", "verdict": "defective",
                         "summary": "s", "model": "m", "scout": "1", "prompt": "1", "remarks": [
                             {"id": "o001", "text": "the reference is off", "defect": "reference_error", "severity": "major", "confidence": 0.8, "views": [], "judge": {}, "region": True, "box": None}]}]
    routes = [f"dataset/{dataset}/truth/{info['cases'][0].replace('/', '__')}", "retouch/k1/o001", f"dataset/{dataset}"]
    alone, signing = site.drawn(json.dumps(content), routes), site.drawn(json.dumps({**content, "hf_client": "a-client-id"}), routes)
    case, bench, page = (alone[r] for r in routes)
    goes = ("It goes to the corpus repository of the dataset's licence on Hugging Face, <a href=\"https://huggingface.co/datasets/fideus-labs/fidopt\" rel=\"noopener\">fideus-labs/fidopt</a> or "
            "<a href=\"https://huggingface.co/datasets/fideus-labs/fidopt-restrictive\" rel=\"noopener\">fideus-labs/fidopt-restrictive</a>, as a pull request under your account.")
    assert goes in case and goes not in bench and "The maintainers review it there; no score changes before they accept it." in case  # nothing goes from the workbench without a client id
    assert 'id="correction-send">Show how to open it on Hugging Face</button>' in case and 'id="hf-sign-in"' not in case
    assert "This copy of the site cannot open a pull request: what you draw stays on this page." in bench and 'id="bench-submit"' not in bench
    assert 'id="corrections" data-dataset="' + dataset + '"' in page and "Pull requests on the corpus on Hugging Face: open, accepted, or not accepted." in page
    for drawn in (signing[routes[0]], signing[routes[1]]):
        assert 'id="hf-sign-in">Sign in with Hugging Face</button>' in drawn and goes in drawn and "Show how to open it" not in drawn
    assert "Signing in leaves this page for a moment: what you drew and wrote here comes back with you." in signing[routes[1]]
    for name in [*SCRIPTS, "../cli.py", "../site.py"]:  # the site's host keeps no correction: no record, no address for one
        assert "proposal" not in (WEB / name).read_text().lower(), name
    assert not (WEB.parent / "proposals.py").exists()


# The workbench under node: a region on the stage, drawn on; the reader's tab (sessionStorage) and @huggingface/hub mocked.
BENCH = r"""
const fs = require("fs"), vm = require("vm");
const [data, ...scripts] = process.argv.slice(1), tab = new Map(), form = {elements: {note: {value: "the mass is out"}}}, nodes = {"bench-send": form};
globalThis.document = {getElementById: id => id === "data" ? {textContent: fs.readFileSync(data, "utf8")} : nodes[id] ??= {}};
globalThis.sessionStorage = {getItem: k => tab.get(k) ?? null, setItem: (k, v) => tab.set(k, String(v)), removeItem: k => tab.delete(k)};
tab.set("fidopt-hf-signed", JSON.stringify({token: "t", name: "jdoe", until: Date.now() + 3600e3}));
for (const file of scripts) vm.runInThisContext(fs.readFileSync(file, "utf8"), {filename: file});
vm.runInThisContext(`benchDraw = () => {}; loadHub = async () => ({uploadFiles: async commit => { globalThis.SENT = commit; return {pullRequestUrl: ""}; }});
  const on = (labels, remark = "o001") => ({key: "k1", remark, syn: false, shape: [1, 2, 2], start: [3, 4, 5], spacing: [1, 1, 1], first: Uint16Array.from([0, 1, 1, 0]), labels, changed: 1});`);
(async () => {
  vm.runInThisContext("bench = on(Uint16Array.from([0, 1, 2, 2])); benchKeep()");  // drawn, then the sign-in leaves the page
  form.elements.note.value = "";
  vm.runInThisContext("bench = on(Uint16Array.from([0, 1, 1, 0]), 'o002')");
  const other = benchRestore();  // another remark's region: the draft waits
  vm.runInThisContext("bench = on(Uint16Array.from([0, 1, 1, 0]))");  // back on the same remark's region, as it was read
  const note = benchRestore(), labels = [...bench.labels], left = tab.has("fidopt-bench-draft");
  form.elements.note.value = note;
  await benchSend(form);
  const said = JSON.parse(await SENT.files[0].content.text()), bin = [...new Uint16Array(await SENT.files[2].content.arrayBuffer())];
  console.log(JSON.stringify({said, other, note, labels, left, bin}));
})();
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node runs the page's scripts")
def test_a_retouch_says_the_region_it_was_drawn_on_and_a_sign_in_keeps_it(tmp_path, drawn_data):
    """A retouch's correction.json gives as its base the revision of the published results whose region the reader drew
    on. What is drawn and written waits in the tab across a sign-in with Hugging Face, which leaves the page, and comes
    back on the same remark's region only."""
    content = json.loads(drawn_data)
    dataset, info = next((k, s) for k, s in content["datasets"].items() if s["task"] == "segmentation" and s["cases"])
    content["hf_client"] = "a-client-id"
    content["scout"] = [{"key": "k1", "revision": "f" * 40, "method": "m", "dataset": dataset, "case": info["cases"][0], "task": "segmentation",
                         "structure": "liver", "verdict": "defective", "summary": "s", "model": "m", "scout": "1", "prompt": "1", "remarks": [
                             {"id": "o001", "text": "the reference is off", "defect": "reference_error", "severity": "major", "confidence": 0.8,
                              "views": [], "judge": {}, "region": True, "box": None}]}]
    (tmp_path / "data.json").write_text(json.dumps(content))
    done = subprocess.run(["node", "-e", BENCH, "--", str(tmp_path / "data.json"), *(str(WEB / n) for n in SCRIPTS if n != "app.js")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    assert seen["said"]["base"] == "f" * 40 and seen["said"]["kind"] == "retouch" and seen["said"]["files"] == ["retouch.json", "retouch.bin"]
    assert seen["other"] is None and seen["note"] == "the mass is out" and seen["labels"] == [0, 1, 2, 2] and not seen["left"]
    assert seen["said"]["note"] == "the mass is out" and seen["bin"] == [0, 1, 2, 2]  # what was drawn before the sign-in is what is sent


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the bar")
def test_the_top_bar_names_five_sections_and_the_documentation():
    """The bar is the simplest way in: Leaderboards, Datasets, Methods, Contribute, About, then the documentation.
    Scout's remarks are reached from the method, dataset and Contribute pages, not from the bar; the plain pages' bar
    names the same six. The workbench, opened from a dataset's truth, lights Datasets."""
    five = ["Leaderboards", "Datasets", "Methods", "Contribute", "About", "Docs"]
    data = json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}})
    script = 'globalThis.document = {getElementById: () => ({textContent: process.argv[1]})};\n' + "".join(
        (WEB / name).read_text() for name in ("model.js", "view.js")) + '\nconsole.log(JSON.stringify(["home", "submit", "retouch"].map(topnav)));'
    drawn = subprocess.run(["node", "-e", script, "--", data], capture_output=True, text=True)
    assert drawn.returncode == 0, drawn.stderr
    for bar in json.loads(drawn.stdout):
        assert re.findall(r">([^<]+)</a>", bar) == five, bar
    assert 'aria-current="page">Contribute<' in json.loads(drawn.stdout)[1] and 'aria-current="page">Datasets<' in json.loads(drawn.stdout)[2]
    plain = re.search(r'<nav aria-label="Sections">(.*?)</nav>', (WEB / "page.html").read_text())[1]
    assert re.findall(r">([^<]+)</a>", plain) == five
    header = re.search(r'<header class="top">(.*?)</header>', (WEB / "index.html").read_text(), re.S)[1]
    assert "#/submit" not in header and "Sign in" not in header and "docs.fidopt.io" not in header


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_every_page_draws_for_every_task(tmp_path, fidlab, drawn_data):
    content = json.loads(drawn_data)
    content["fidlab"] = site.fidlab()
    # a result of each kind, so that the segmentation and synthesis columns are drawn before the first campaign lands
    for task, scores in (("segmentation", {"dice": 0.9, "sdice": 0.8, "hd95": 3.0}), ("synthesis", {"mae": 40.0, "psnr": 30.0, "ssim": 0.9})):
        name, dataset = next((k, s) for k, s in content["datasets"].items() if s["task"] == task and s["cases"])
        method = next(m for m, info in content["methods"].items() if info.get("task") == task)
        dataset["board"].append({"method": method, "machine": "m", "cases": len(dataset["cases"]), "of": len(dataset["cases"]), "failed": 0,
                                 "rank": 1.0, "seconds": 1.0, "notes": [], "rows": {c: scores for c in dataset["cases"]}, **scores})
        if task == "segmentation":  # a report of KonfAI Scout on it: one remark on the result, one on the reference
            remark = {"severity": "major", "confidence": 0.8, "views": [], "judge": {}, "region": False, "box": None}
            content["scout"] = [{"key": "k1", "method": method, "dataset": name,
                                 "case": dataset["cases"][0], "task": task, "structure": "liver", "verdict": "defective", "summary": "s",
                                 "model": "m", "scout": "1", "prompt": "1",
                                 "remarks": [{**remark, "id": "o001", "text": "a leak", "defect": "leak"},
                                             {**remark, "id": "o002", "text": "the reference is off", "defect": "reference_error"}]}]
    (tmp_path / "data.json").write_text(json.dumps(content))
    scripts = [str(WEB / name) for name in SCRIPTS if name != "app.js"]  # app.js wires the document: it needs a browser
    drawn = subprocess.run(["node", "-e", DRAW, "--", str(tmp_path / "data.json"), *scripts], capture_output=True, text=True)
    assert drawn.returncode == 0, drawn.stderr
    assert int(drawn.stdout) > len(content["datasets"]) + len(content["tracks"])


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_method_shows_the_picture_its_app_carries(monkeypatch, tmp_path, capsys):
    """A method's picture is its app's own, <app>/preview.webp in the app's repository: written beside the datasets'
    thumbnails, shown on the method's card and, on its page, beside the command that runs it. A method whose app carries
    none shows none, and a repository that cannot be read is said and left out."""
    sample_hub(monkeypatch, tmp_path / "hub")
    monkeypatch.setattr(site, "fidlab", lambda: [])
    (tmp_path / "held" / "Reg").mkdir(parents=True)
    (tmp_path / "held" / "Reg" / "preview.webp").write_bytes(b"RIFF")
    (tmp_path / "held" / "Reg" / "preview.webp").chmod(0o444)  # as the hub's cache keeps it
    (tmp_path / "held" / "Reg" / "manifest.json").write_text('{"konfai_edge_manifest": 6}')  # its graph: KonfAI Edge runs it
    monkeypatch.setattr(site, "_snapshot", lambda repository, patterns: tmp_path / "held")
    monkeypatch.setattr(site, "vendor", lambda out: None)  # nor the libraries
    out = tmp_path / "site"
    site.build(out)
    assert json.loads(next(out.glob("data.*.json")).read_text())["previews"] == {"me/Apps:Reg": False}
    assert json.loads(next(out.glob("data.*.json")).read_text())["edge"] == ["me/Apps:Reg"]
    assert (out / "thumbs/me/Apps/Reg.webp").read_bytes() == b"RIFF"
    cards = (out / "methods/index.html").read_text()  # the card of reg, of the three: the others show their name
    assert cards.count('<img src="../thumbs/me/Apps/Reg.webp"') == 2 and cards.count('class="scene none"') == 2
    page = (out / "method/me--Apps--Reg/index.html").read_text()  # the result, and the same in grey past the line: this app carries one picture
    assert page.count('<img src="../../thumbs/me/Apps/Reg.webp"') == 2 and 'class="scene' not in (out / "method/me--Apps--Seg/index.html").read_text()
    assert "konfai-apps infer me/Apps:Reg <span>-i fixed.nii.gz</span> <span>-i moving.nii.gz</span> <span>-o out</span>" in page  # an option with its value
    assert 'data-way="terminal"' in page and "data-script" not in page  # the choices are the app's: a plain page gives the command
    cards = json.loads(next(out.glob("data.*.json")).read_text())["known"]
    (tmp_path / "held" / "Reg" / "preview_input.webp").write_bytes(b"WEBP")  # what the result was made from, beside it
    assert site.previews(cards, out) == {"me/Apps:Reg": True}  # a build run again writes over the former one's
    assert (out / "thumbs/me/Apps/Reg.input.webp").read_bytes() == b"WEBP"
    monkeypatch.setattr(site, "_snapshot", lambda repository, patterns: 1 / 0)  # offline
    assert site.previews(cards, out) == {}
    assert "the pictures of the apps of me/Apps could not be read (ZeroDivisionError)" in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_the_logos_and_style_a_page_names_are_written(monkeypatch, tmp_path):
    sample_hub(monkeypatch, tmp_path / "hub")
    monkeypatch.setattr(site, "fidlab", lambda: [])  # none of FidLab's: the hub is never read
    monkeypatch.setattr(site, "previews", lambda methods, out: {})  # nor the apps' pictures
    monkeypatch.setattr(site, "vendor", lambda out: None)  # nor the libraries (test_the_libraries_are_the_sites_own)
    out = tmp_path / "site"
    for page in (site.build(out), out / "404.html"):  # the one page, and a plain one
        for name in re.findall(r'(?:src|href)="/?([\w.-]+\.(?:svg|css))"', page.read_text()):
            assert (out / name).is_file(), f"{page.name} names {name}, which the build did not write"
    # the page draws at once: home in it, no data; the data, the screening and the scripts named by their content,
    # each kept for good, and none of a former build's left behind
    index = (out / "index.html").read_text()
    data, app = re.search(r'href="(data\.\w{12}\.json)"', index)[1], re.search(r'href="(app\.\w{12}\.js)"', index)[1]
    assert "<h1" in index.split('<main id="page">')[1] and '"datasets":' not in index
    screening, theirs = (json.loads((out / data).read_text())[k] for k in ("screening", "leaderboards"))
    assert json.loads((out / screening).read_text()) == [] and json.loads((out / theirs).read_text()) == {} and (out / app).read_text().startswith("// ")
    assert all(f"/{kind}.*\n  Cache-Control: public, max-age=31536000, immutable" in (out / "_headers").read_text() for kind in ("data", "screening", "leaderboards", "app"))
    # every inline script of the page runs under its CSP, by its digest, and no other inline one would
    csp = re.search(r"Content-Security-Policy: (.*)", (out / "_headers").read_text())[1]
    inline = re.findall(r"<script>(.*?)</script>", index, flags=re.S)
    assert len(inline) == 3 and all(f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'" in csp for s in inline)
    assert "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0] and "frame-ancestors 'none'" in csp
    assert not re.search(r"<[^>]+ on[a-z]+=", index), "an inline handler the CSP refuses"
    kept = (out / data).read_text()
    (out / data).write_text("{}")
    (out / "data.000000000000.json").write_text("{}")  # a former build's
    site.build(out)
    assert sorted(p.name for p in out.glob("data.*.json")) == [data] and (out / data).read_text() == kept


def test_the_libraries_are_the_sites_own(monkeypatch, tmp_path):
    """Every library a script loads is one web/vendor.json names, served from the site's own /npm/; a fetched file that
    is not the one named, by its digest, stops the build, and the modules' imports of each other are kept to the site."""
    named = {f"/{site.served(path)}" for path in site.VENDOR}
    loaded = set(re.findall(r'"(/npm/[^"]+)"', "".join((site.WEB / name).read_text() for name in (*site.SCRIPTS, "style.css"))))
    assert loaded and loaded <= named
    assert not re.search(r"https://(cdn|unpkg|cdnjs)", "".join((site.WEB / name).read_text() for name in site.SCRIPTS))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    body = b'import "/npm/@s/a@1/+esm";'
    monkeypatch.setattr(site, "VENDOR", {"npm/b@1/+esm": hashlib.sha256(body).hexdigest()})
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))
    site.vendor(tmp_path / "out")
    assert (tmp_path / "out/npm/b-1/esm.js").read_bytes() == b'import "/npm/-s/a-1/esm.js";'
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: 1 / 0)  # kept: not fetched again
    site.vendor(tmp_path / "out")
    kept = tmp_path / "cache/fidopt/npm" / site.VENDOR["npm/b@1/+esm"]
    kept.write_bytes(body[:5])  # kept in part: fetched again
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))
    site.vendor(tmp_path / "out")
    assert kept.read_bytes() == body
    monkeypatch.setattr(site, "VENDOR", {"npm/c@1/x.js": "0" * 64})
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"another file"))
    with pytest.raises(SystemExit, match="digest"):
        site.vendor(tmp_path / "out")
    # KonfAI Edge's package, a file of web/: served as it is, checked against its digest as well
    (tmp_path / "web/edge").mkdir(parents=True)
    (tmp_path / "web/edge/a.js").write_bytes(b"x")
    monkeypatch.setattr(site, "WEB", tmp_path / "web")
    monkeypatch.setattr(site, "VENDOR", {"edge/a.js": hashlib.sha256(b"x").hexdigest()})
    site.vendor(tmp_path / "out")
    assert (tmp_path / "out/edge/a.js").read_bytes() == b"x"
    (tmp_path / "web/edge/a.js").write_bytes(b"y")
    with pytest.raises(SystemExit, match="digest"):
        site.vendor(tmp_path / "out")


def test_scouts_published_reports_are_shown_and_this_machines_are_read_over_them(tmp_path, monkeypatch):
    from fidopt import published

    def report(root, case, summary, dataset="Set"):
        folder = root / "box" / "m" / f"{dataset}.scout" / case
        (folder / "evidence").mkdir(parents=True)
        (folder / "evidence" / "v1.png").write_bytes(b"png")
        (folder / "evidence" / "v1.png").chmod(0o444)  # as the hub's cache holds it
        (folder / "report.json").write_text(json.dumps({
            "case": {"task": "segmentation", "inputs": {"image": {"path": "image.nii.gz"}}}, "provider": {"model": "a model"},
            "conclusion": {"verdict": "defective", "summary": summary},
            "observations": [{"id": "o001", "kind": "suspected_error", "description": "a leak", "defect": "leak", "severity": "major",
                              "confidence": 0.8, "views": ["v1"]}] * 2}))  # two remarks cite one view

    report(tmp_path / "hub", "a", "published"), report(tmp_path / "hub", "b", "published"), report(tmp_path / "local", "a", "mine")
    monkeypatch.setattr(site, "results", lambda: tmp_path / "local")
    monkeypatch.setattr(published, "reports", lambda: tmp_path / "hub")
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(published, "revision", lambda: "f" * 40)
    monkeypatch.setenv("FIDOPT_WORK", str(tmp_path))  # a local build: every report this machine can read
    found = {r["case"]: r for r in site.inspections(tmp_path / "out")}
    assert {case: r["summary"] for case, r in found.items()} == {"a": "mine", "b": "published"}
    assert found["b"]["revision"] == "f" * 40 and found["a"]["revision"] is None  # the published results' revision a report was read at
    assert (tmp_path / "out" / "scout" / found["b"]["remarks"][0]["views"][0]).read_bytes() == b"png"
    # the published site shows the reports of the openly licensed datasets alone: a slice is a part of the data
    report(tmp_path / "hub", "c", "open", "MSD_Spleen"), report(tmp_path / "hub", "d", "closed", "COVIDLungCT")
    monkeypatch.setattr(site, "admitted", lambda dataset: dataset == "MSD_Spleen")
    monkeypatch.setattr(site, "datasets", lambda: ["Set", "MSD_Spleen", "COVIDLungCT"])
    assert {r["dataset"] for r in site.inspections(tmp_path / "out")} == {"Set", "MSD_Spleen", "COVIDLungCT"}
    monkeypatch.delenv("FIDOPT_WORK")
    assert [(r["dataset"], r["summary"]) for r in site.inspections(tmp_path / "out")] == [("MSD_Spleen", "open")]
    assert not list((tmp_path / "out" / "scout").glob(f"{site.keyed(tmp_path / 'hub/box/m/COVIDLungCT.scout/d')}-*"))


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_method_s_page_says_what_its_weights_saw(monkeypatch, tmp_path):
    sample_hub(monkeypatch, tmp_path)
    hub(monkeypatch, tmp_path, methods={"me/Apps:Two": {"title": "Two", "device": "cpu", "summary": "", "source": "", "version": "1", "paper": "", "licence": "MIT",
                                                        "trained_on": [], "presets": {"a": {}, "b": {"trained_on": ["Seg"]}}}})
    monkeypatch.setattr(site, "fidlab", lambda: [])
    pages = site.drawn(json.dumps(site.data()), ["method/me--Apps--Reg", "method/me--Apps--Seg", "method/me--Apps--Two"])
    assert 'saw <a href="#/dataset/Seg">Liver CT</a>: never run there' in pages["method/me--Apps--Reg"]
    assert "not declared" in pages["method/me--Apps--Seg"]
    two = pages["method/me--Apps--Two"]  # the app's own, then the preset that says another
    assert "no test case of the corpus" in two and "b: saw" in two and "a: " not in two and "not declared" not in two


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_card_is_a_konfai_app_named_by_its_app_json_with_its_presets(monkeypatch, tmp_path):
    """A card of the catalogue is a KonfAI app, a folder that holds its app.json: it takes its name and its presets
    there, the app as it is and each preset being what the benchmark runs; an app that runs only through its presets
    offers no other choice."""
    sample_hub(monkeypatch, tmp_path / "hub")
    facts = {"device": "gpu", "source": "", "version": "1", "paper": "", "licence": "MIT", "trained_on": []}
    hub(monkeypatch, tmp_path / "hub", methods={
        "me/Apps:Lungs": {**facts, "title": "Lung mask, KonfAI port", "summary": "The lungs.", "masks": "required",
                          "presets": {"fast": {"description": "A coarser grid.", "set": ["grid=4"], "tier": 2}}},
        "me/Apps:Prompted": {**facts, "title": "Prompted", "summary": "A structure by its name.", "presets_only": True,
                             "presets": {"eye": {"description": "The eye.", "set": ["structure=eye"]}}}})
    monkeypatch.setattr(site, "fidlab", lambda: [])
    content = site.data()
    assert content["known"]["me--Apps--Lungs"] == {"app": "me/Apps:Lungs", "runs": ["me/Apps:Lungs", "me/Apps:Lungs#fast"]}
    assert content["known"]["me--Apps--Prompted"] == {"app": "me/Apps:Prompted", "runs": ["me/Apps:Prompted#eye"]}
    assert content["methods"]["me/Apps:Lungs"]["presets"]["fast"]["tier"] == 2  # what the preset says over its app
    assert ("Lung mask, KonfAI port", "method/me--Apps--Lungs", "The lungs.") in dict(site.listed(content))["Methods"]
    pages = site.drawn(json.dumps(content), ["methods", "method/me--Apps--Lungs", "method/me--Apps--Prompted", "method/me--Apps--Nope", "missing"])
    cards = pages["methods"]  # its app's name, how it is run in a tag
    assert '<h3><a href="#/method/me--Apps--Lungs">Lung mask</a></h3>' in cards and ">KonfAI port</span>" in cards
    lungs, prompted = pages["method/me--Apps--Lungs"], pages["method/me--Apps--Prompted"]  # a card's choices: the app as it is, and its presets
    assert "<h1>Lung mask</h1>" in lungs and 'data-config="me/Apps:Lungs#fast"' in lungs and ">Default</button>" in lungs
    assert 'aria-label="Preset"' not in prompted and "konfai-apps infer me/Apps:Prompted#eye" in prompted  # its one preset, no choice
    assert pages["method/me--Apps--Nope"] == pages["missing"]
    script = 'globalThis.document = {getElementById: () => ({textContent: process.argv[1]})};\n' + (WEB / "model.js").read_text() + \
        '\nconsole.log(appOf("me/Apps:Lungs#fast").command, "|", title("me/Apps:Lungs#fast"), "|", known("me/Apps@abc:Lungs#fast"));'
    said = subprocess.run(["node", "-e", script, "--", json.dumps(content)], capture_output=True, text=True)
    assert said.stdout.strip() == ("konfai-apps infer me/Apps:Lungs#fast -i fixed.nii.gz -i moving.nii.gz -i fixed_mask.nii.gz -i moving_mask.nii.gz -o out --gpu 0"
                                   " | Lung mask · fast | me--Apps--Lungs"), said.stderr


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_a_prompted_method_s_lines_are_on_its_page_and_its_dataset_s(drawn_data):
    """A method that runs only from prompts has its lines on each protocol's board of a dataset, and on its own page
    with its place there; the methods list counts it as ranked, and its page says no "No result yet"."""
    content = json.loads(drawn_data)
    content["methods"][APP] = {**METHOD, "open": True, "presets": {}}
    content["known"][PAGE] = {"app": APP, "runs": [APP]}
    cases = content["datasets"]["RegOpen"]["cases"]
    content["datasets"]["RegOpen"]["prompted"] = {"box": [{"method": APP, "machine": "m", "cases": len(cases), "of": len(cases), "failed": 0,
                                                           "rank": 1.0, "seconds": 1.0, "notes": [], "dice_auc": 3.512, "dice_first": 0.8, "dice": 0.9}]}
    pages = site.drawn(json.dumps(content), ["dataset/RegOpen", f"method/{PAGE}", "methods"])
    assert "From a box" in pages["dataset/RegOpen"] and "3.512" in pages["dataset/RegOpen"]
    page = pages[f"method/{PAGE}"]
    assert "From prompts" in page and "3.512" in page and "of 1" in page and "No result yet" not in page
    assert "Ranked on 1 dataset" in pages["methods"] and 'Preset' not in page.split("From prompts")[1]
    content["known"][PAGE]["runs"] = [APP, f"{APP}#fast"]  # two presets on one board: each row says which
    content["datasets"]["RegOpen"]["prompted"]["box"].append({**content["datasets"]["RegOpen"]["prompted"]["box"][0], "method": f"{APP}#fast", "rank": 2.0})
    page = site.drawn(json.dumps(content), [f"method/{PAGE}"])[f"method/{PAGE}"].split("From prompts")[1]
    assert "<th>Preset</th>" in page and "<td>fast</td>" in page and "<td>Default</td>" in page


def test_a_page_in_markdown_keeps_its_headings_lists_tables_and_links():
    """as_markdown: a page's words, its links whole from its address, a table's head of two rows its columns alone,
    and nothing a reader needs a script for."""
    from fidopt.as_markdown import markdown
    page = ('<div class="sub"><h1>Brain <span>MR</span></h1><p class="lede">One <b>test </b>set, <a href="../../dataset/X/">X</a>.</p></div>'
            '<ul class="plain"><li>a<small>3</small></li><li><a href="#/about">About</a><a href="../">Up</a></li></ul>'
            '<table><thead><tr><th colspan="2">Accuracy</th></tr><tr><th>Method</th><th>Dice | ↑</th></tr></thead>'
            '<tbody><tr><td><a href="../../method/m/">m</a></td><td>0.9<br>±0.1</td></tr><tr><td colspan="2">no result</td></tr></tbody></table>'
            '<button>Star</button><p hidden>secret</p><script>x()</script><svg viewBox="0 0 1 1"><path d="M0 0"/><circle r="1"/></svg>'
            '<pre>fidopt score m X\n  --dev</pre>')
    assert markdown(page, "https://fidopt.io/registration/brain/") == (
        "# Brain MR\n\nOne **test** set, [X](https://fidopt.io/dataset/X/).\n\n"
        "- a 3\n- [About](https://fidopt.io/registration/brain/#/about) [Up](https://fidopt.io/registration/)\n\n"
        "| Method | Dice \\| ↑ |\n| --- | --- |\n| [m](https://fidopt.io/method/m/) | 0.9 ±0.1 |\n| no result |  |\n\n"
        "```\nfidopt score m X\n  --dev\n```\n")


WORKER = r"""
const {default: worker, wantsMarkdown} = await import(process.argv[1]);
const files = {"/index.html": "<h1>home</h1>", "/index.md": "# home", "/about/index.html": "<h1>about</h1>", "/about/index.md": "# about",
               "/404.html": "<h1>missing</h1>", "/404.md": "# Nothing here", "/style.css": "body{}", "/api/v1/index.json": '{"name":"fidopt API"}',
               "/api/v1/datasets/ACDC.json": '{"name":"ACDC"}', "/api/catalog.json": '{"linkset":[]}'};
const type = path => path.endsWith(".md") ? "text/markdown" : path.endsWith(".css") ? "text/css" : path.endsWith(".json") ? "application/json" : "text/html";
const ASSETS = {async fetch(request) {  // the assets as Cloudflare serves them: html_handling's auto-trailing-slash
  const {pathname} = new URL(request.url ?? request);
  if (pathname === "/api/catalog.json" && request.headers?.get("If-None-Match") === '"kept"') return new Response(null, {status: 304, headers: {ETag: '"kept"'}});
  if (pathname === "/about") return new Response(null, {status: 307, headers: {Location: "/about/"}});
  const path = pathname.endsWith("/") ? `${pathname}index.html` : pathname === "/404" ? "/404.html" : pathname;
  return path in files ? new Response(files[path], {headers: {"Content-Type": type(path), "X-Kept": "1"}}) : new Response("", {status: 404});
}};
const said = {};
for (const [path, accept] of [["/", "text/markdown"], ["/", "text/html,*/*"], ["/", "text/markdown, text/html, */*"], ["/about/", "text/markdown"],
                              ["/about", "text/markdown"], ["/nope", "text/markdown"], ["/nope", "text/html"], ["/style.css", "text/markdown"]]) {
  const reply = await worker.fetch(new Request(`https://fidopt.io${path}`, {headers: {Accept: accept}}), {ASSETS});
  said[`${path} ${accept}`] = [reply.status, reply.headers.get("Content-Type"), reply.headers.get("Vary"), reply.headers.get("X-Kept"), await reply.text()];
}
// the API: its files as they are, its root its index, and every error a problem details object, never a page
for (const [method, path, kept] of [["GET", "/.well-known/api-catalog", true], ["GET", "/api/v1/datasets/ACDC.json"], ["GET", "/api/v1/datasets/Nope.json"], ["HEAD", "/api/v1/nope"],
                              ["POST", "/api/v1/datasets/ACDC.json"], ["DELETE", "/api/v1/index.json"], ["OPTIONS", "/api/v1/index.json"],
                              ["GET", "/api/v1/"], ["GET", "/api"], ["GET", "/.well-known/api-catalog"], ["HEAD", "/.well-known/api-catalog"],
                              ["POST", "/.well-known/api-catalog"]]) {
  const reply = await worker.fetch(new Request(`https://fidopt.io${path}`, {method, headers: {Accept: "text/html", ...(kept ? {"If-None-Match": '"kept"'} : {})}}), {ASSETS});
  said[`${method} ${path}${kept ? " kept" : ""}`] = [reply.status, reply.headers.get("Content-Type"), reply.headers.get("Allow"), reply.headers.get("Access-Control-Allow-Origin"), await reply.text(), reply.headers.get("Link")];
}
said.weights = ["text/markdown", "text/markdown;q=0.5, text/html", "text/html, text/markdown;q=0", "*/*", "text/*", ""].map(wantsMarkdown);
console.log(JSON.stringify(said));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node runs the Worker")
def test_the_worker_serves_markdown_to_a_reader_that_asks_and_html_to_the_others():
    """web/worker.mjs: a page's Markdown for Accept: text/markdown, its HTML otherwise, both saying they vary with
    Accept; an address that is no file gets 404.md or 404.html with the status 404; the assets' headers are kept."""
    run = subprocess.run(["node", "--input-type=module", "-e", WORKER, str(WEB / "worker.mjs")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    said = json.loads(run.stdout)
    markdown, html = "text/markdown; charset=utf-8", "text/html"
    assert said["/ text/markdown"] == [200, markdown, "Accept", "1", "# home"]
    assert said["/ text/html,*/*"] == [200, html, "Accept", "1", "<h1>home</h1>"]
    assert said["/ text/markdown, text/html, */*"][4] == "# home" and said["/about/ text/markdown"][4] == "# about"
    assert said["/about text/markdown"][0] == 307  # to the page's address, then its Markdown
    assert said["/nope text/markdown"] == [404, markdown, "Accept", "1", "# Nothing here"]
    assert said["/nope text/html"] == [404, html, "Accept", "1", "<h1>missing</h1>"]
    assert said["/style.css text/markdown"][:2] == [200, "text/css"]
    assert said["weights"] == [True, False, False, False, False, False]
    # the API (api.py): its files as they are, its root its index; an error is a problem details object (RFC 9457)
    assert said["GET /api/v1/datasets/ACDC.json"][:2] == [200, "application/json"] and said["GET /api/v1/datasets/ACDC.json"][4] == '{"name":"ACDC"}'
    assert said["GET /api/v1/"][4] == said["GET /api"][4] == '{"name":"fidopt API"}'
    problem = "application/problem+json"
    status, kind, _, anyone, body, _ = said["GET /api/v1/datasets/Nope.json"]
    assert (status, kind, anyone) == (404, problem, "*")
    body = json.loads(body)
    assert body["status"] == 404 and body["code"] == "not_found" and body["instance"] == "/api/v1/datasets/Nope.json" and "/openapi.json" in body["hint"]
    assert set(body) == set(site.api.SCHEMAS["Problem"]["required"])
    assert said["HEAD /api/v1/nope"][:2] == [404, problem] and said["HEAD /api/v1/nope"][4] == ""
    for method in ("POST", "DELETE"):
        status, kind, allow, _, body, _ = said[f"{method} /api/v1/{'datasets/ACDC' if method == 'POST' else 'index'}.json"]
        assert (status, kind, allow, json.loads(body)["code"]) == (405, problem, "GET, HEAD, OPTIONS", "method_not_allowed")
    assert said["OPTIONS /api/v1/index.json"][:4] == [204, None, "GET, HEAD, OPTIONS", "*"]
    # the catalogue (RFC 9727) at its well-known address, in its own media type
    catalog = site.api.CATALOG
    assert f"const CATALOG = '{catalog}';" in (WEB / "worker.mjs").read_text()  # the Worker's, and the Python's, one media type
    link = '</.well-known/api-catalog>; rel="api-catalog"'  # RFC 9727, section 2: on HEAD, and on GET
    assert said["GET /.well-known/api-catalog"] == [200, catalog, None, "*", '{"linkset":[]}', link]
    assert said["HEAD /.well-known/api-catalog"][:2] == [200, catalog] and said["HEAD /.well-known/api-catalog"][5] == link
    assert said["GET /.well-known/api-catalog kept"] == [304, catalog, None, "*", "", link]  # a revalidation keeps its headers
    assert said["POST /.well-known/api-catalog"][:3] == [405, "application/problem+json", "GET, HEAD, OPTIONS"]


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_an_agent_finds_what_the_site_is_who_keeps_it_and_when_to_use_it(monkeypatch, tmp_path):
    """The home page names its publisher with a way to reach it, in JSON-LD and on the contact page; the privacy page
    says what is kept; llms.txt says when to reach for the site and how; every page, the home page and the missing one
    are in Markdown too; and the picture the home page shares by is written."""
    sample_hub(monkeypatch, tmp_path / "hub")
    monkeypatch.setattr(site, "fidlab", lambda: [])
    monkeypatch.setattr(site, "previews", lambda methods, out: {})
    monkeypatch.setattr(site, "vendor", lambda out: None)
    out = tmp_path / "site"
    index = site.build(out).read_text()
    graph = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', index, re.S)[1])["@graph"]
    org = next(node for node in graph if node["@type"] == "Organization")
    assert org["contactPoint"]["email"] and org["address"]["@type"] == "PostalAddress"
    assert {node["@type"] for node in graph} == {"WebSite", "Organization", "SoftwareApplication", "WebAPI"}
    image = re.search(r'<meta property="og:image" content="https://fidopt.io/([\w.]+)">', index)[1]
    assert (out / image).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for route, words in (("contact", "info@fideus.io"), ("privacy", "no cookie"), ("about", "Fideus Labs")):
        text = (out / route / "index.md").read_text()
        assert words in text and len(text) > 500, route
    llms = (out / "llms.txt").read_text()
    assert "\n## When to use\n" in llms and "\n## How to use\n" in llms and "Accept: text/markdown" in llms
    assert (out / "index.md").read_text().startswith("# fidopt\n") and (out / "404.md").read_text().startswith("# Nothing here")
    assert '<link rel="alternate" type="text/markdown" href="index.md">' in (out / "datasets/index.html").read_text()


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_the_home_page_s_headings_go_down_one_level_at_a_time(monkeypatch, tmp_path):
    """One h1, the home page's title, and no heading more than one level below the one before it, the list a reader
    without scripts reads (noscript) included: an outline an agent can follow."""
    sample_hub(monkeypatch, tmp_path / "hub")
    monkeypatch.setattr(site, "fidlab", lambda: [])
    monkeypatch.setattr(site, "previews", lambda methods, out: {})
    monkeypatch.setattr(site, "vendor", lambda out: None)
    main = site.build(tmp_path / "site").read_text().split('<main id="page">')[1].split("</main>")[0]
    levels = [int(h) for h in re.findall(r"<h([1-6])\b", main)]
    assert levels[0] == 1 and levels.count(1) == 1 and len(levels) > 5
    assert all(b <= a + 1 for a, b in zip(levels, levels[1:])), levels


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the card")
def test_the_home_window_s_challenge_is_a_heading_under_the_title(drawn_data, tmp_path):
    """The challenge the home page's window shows (glance) comes right after the page's h1: its title is an h2."""
    (tmp_path / "data.json").write_text(drawn_data)
    script = ('const fs = require("fs"), vm = require("vm"); globalThis.document = {getElementById: () => ({textContent: fs.readFileSync(process.argv[1], "utf8")})};'
              'for (const f of process.argv.slice(2)) vm.runInThisContext(fs.readFileSync(f, "utf8"), {filename: f});'
              'process.stdout.write(glance(Object.keys(SETS)[0]));')
    scripts = [str(WEB / name) for name in SCRIPTS if name != "app.js"]
    run = subprocess.run(["node", "-e", script, str(tmp_path / "data.json"), *scripts], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith('<article class="card linked"><header><h2><a href="#/dataset/') and "<h3" not in run.stdout


def _schema_of(spec: dict, path: str) -> dict:
    """The JSON Schema of what GET path returns, as the OpenAPI description says, its $refs into the description."""
    for template, item in spec["paths"].items():
        if re.fullmatch(re.sub(r"\\{name\\}", "[^/]+", re.escape(template)), "/" + path):
            return {"$ref": "urn:fidopt:openapi#/paths/" + template.replace("~", "~0").replace("/", "~1")
                    + "/get/responses/200/content/application~1json/schema"}
    raise AssertionError(f"{path}: no operation of the description")


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_the_api_is_every_file_its_openapi_description_says_and_nothing_else(monkeypatch, tmp_path):
    """api.py: each file under api/v1/ is what its operation in openapi.json says it returns (its JSON Schema); every
    operation has a unique operationId, a description, typed parameters and a response schema, and an error response;
    every dataset, method and leaderboard of the pages has its file; the catalogue (RFC 9727) names the description;
    _headers gives the catalogue its media type and lets any origin read the API; llms.txt and the pages lead to it."""
    jsonschema = pytest.importorskip("jsonschema")
    referencing = pytest.importorskip("referencing")
    import referencing.jsonschema
    sample_hub(monkeypatch, tmp_path / "hub")
    monkeypatch.setattr(site, "fidlab", lambda: [])
    monkeypatch.setattr(site, "previews", lambda methods, out: {})
    monkeypatch.setattr(site, "vendor", lambda out: None)
    out = tmp_path / "site"
    site.build(out)
    spec = json.loads((out / "openapi.json").read_text())
    assert spec["openapi"] == "3.1.0" and spec["servers"] == [{"url": "https://fidopt.io"}]
    operations = [item["get"] for item in spec["paths"].values()]
    assert len({o["operationId"] for o in operations}) == len(operations) == len(site.api.OPERATIONS)
    for o in operations:
        assert o["description"] and o["summary"] and all(p["schema"]["type"] == "string" and p["required"] for p in o.get("parameters", []))
        assert "schema" in o["responses"]["200"]["content"]["application/json"] and "application/problem+json" in o["responses"]["404"]["content"]
    jsonschema.Draft202012Validator.check_schema({"$defs": spec["components"]["schemas"]})
    registry = referencing.Registry().with_resource("urn:fidopt:openapi", referencing.Resource.from_contents(
        spec, default_specification=referencing.jsonschema.DRAFT202012))
    written = sorted(p.relative_to(out).as_posix() for p in (out / "api/v1").rglob("*.json"))
    for path in written:
        validator = jsonschema.Draft202012Validator(_schema_of(spec, path), registry=registry)
        errors = [f"{list(e.absolute_path)}: {e.message}" for e in validator.iter_errors(json.loads((out / path).read_text()))]
        assert not errors, (path, errors[:3])
    content = json.loads(next(out.glob("data.*.json")).read_text())
    assert set(written) == {"api/v1/index.json", "api/v1/leaderboards.json", "api/v1/datasets.json", "api/v1/methods.json",
                            *(f"api/v1/datasets/{k}.json" for k in content["datasets"]), *(f"api/v1/methods/{k}.json" for k in content["known"]),
                            *(f"api/v1/leaderboards/{k}.json" for k in content["tracks"])}
    for path in written:  # every page a resource names is a page the site writes
        body = json.loads((out / path).read_text())
        for item in [body, *body.get("datasets", []), *body.get("methods", []), *body.get("leaderboards", [])]:
            if isinstance(item, dict) and "url" in item:
                route = item["url"][len(site.SITE):]
                assert (out / route / "index.html").is_file() and (out / route / "index.md").is_file(), item["url"]
                assert item["api"] == f"{site.SITE}{path}" if item is body else (out / item["api"][len(site.SITE):]).is_file()
    method = json.loads((out / "api/v1/methods.json").read_text())["methods"][0]
    results = json.loads((out / method["api"][len(site.SITE):]).read_text())["results"]
    assert method["datasets_ranked"] == len({r["dataset"] for r in results if r["rank"] is not None})
    catalog = json.loads((out / "api/catalog.json").read_text())["linkset"][0]  # served at /.well-known/api-catalog
    assert catalog["service-desc"] == [{"href": f"{site.SITE}openapi.json", "type": "application/openapi+json"}] and catalog["service-doc"]
    headers = (out / "_headers").read_text()
    # every file of the API, the catalogue's own address (api/catalog.json) included, read from any origin
    assert "/api/*\n  Access-Control-Allow-Origin: *" in headers and 'rel="api-catalog"' in headers
    assert f"{site.SITE}openapi.json" in (out / "llms.txt").read_text() and "/api/v1/index.json" in (out / "llms.txt").read_text()
    index = (out / "index.html").read_text()
    assert '<link rel="service-desc" type="application/openapi+json" href="/openapi.json"' in index and "https://github.com/fideus-labs\"" in index


def test_a_prompted_method_s_lines_are_in_the_api_on_the_board_of_their_protocol():
    """A prompted method's lines are on the board of their protocol (a box, a click), apart from the dataset's
    leaderboard as on the pages, and among the method's results each with its protocol; the datasets it is ranked on
    count the leaderboards only, as the pages count them; every file is what the description says."""
    jsonschema = pytest.importorskip("jsonschema")
    import referencing
    import referencing.jsonschema
    line = {"machine": "m", "cases": 2, "of": 2, "failed": 0, "date": "2026-12-17", "notes": [], "ci": {"dice": 0.01}}
    content = {"version": "0.1.0", "generated": "2026-12-18", "tracks": {},
               "datasets": {"Lesions": {"title": "Lesions", "task": "segmentation", "description": "d", "modalities": ["ct"], "spdx": "CC-BY-4.0",
                                        "licence": "CC BY 4.0", "admitted": True, "cases": ["a", "b"], "notes": "", "origin": "https://example.org",
                                        "board": [{**line, "method": "me/Apps:Seg", "dice": 0.8, "rank": 1.0, "places": [1, 1]}],
                                        "prompted": {"box": [{**line, "method": "me/Apps:Prompt", "dice": 0.9, "dice_first": 0.85, "rank": 1.0, "places": [1, 1]}],
                                                     "click": [{**line, "method": "me/Apps:Prompt", "dice": 0.7, "dice_auc": 0.6}]}}},
               "methods": {"me/Apps:Seg": {"title": "Seg", "task": "segmentation"}, "me/Apps:Prompt": {"title": "Prompt", "task": "segmentation"}},
               "known": {"me--Apps--Seg": {"app": "me/Apps:Seg"}, "me--Apps--Prompt": {"app": "me/Apps:Prompt"}}}
    files = site.api.files(content, site.SITE, site.DOCS)
    dataset, prompt = files["api/v1/datasets/Lesions.json"], files["api/v1/methods/me--Apps--Prompt.json"]
    assert [l["method"] for l in dataset["leaderboard"]] == ["me--Apps--Seg"] and set(dataset["prompted"]) == {"box", "click"}
    assert [(r["protocol"], r["scores"]) for r in prompt["results"]] == [("box", {"dice": 0.9, "dice_first": 0.85}), ("click", {"dice": 0.7, "dice_auc": 0.6})]
    assert prompt["datasets_ranked"] == 0 and files["api/v1/methods/me--Apps--Seg.json"]["datasets_ranked"] == 1
    assert dataset["notes"] == [] and dataset["source"] == ["https://example.org"]  # a descriptor's string, as a list
    spec = site.api.spec(site.SITE, site.DOCS)
    registry = referencing.Registry().with_resource("urn:fidopt:openapi", referencing.Resource.from_contents(
        spec, default_specification=referencing.jsonschema.DRAFT202012))
    for path, body in files.items():
        errors = list(jsonschema.Draft202012Validator(_schema_of(spec, path), registry=registry).iter_errors(body))
        assert not errors, (path, errors[0].message)


@pytest.mark.skipif(not shutil.which("node"), reason="node runs the page's scripts")
def test_a_method_s_page_says_how_many_times_faster_and_lighter_its_app_is_than_its_authors_code(drawn_data, tmp_path):
    """against_authors in an app.json: each measure's ratio, better or worse, a missing one left out, and nothing at all without it."""
    (tmp_path / "data.json").write_text(drawn_data)
    measured = {"machine": "RTX 3080", "cases": 5, "authors": {"seconds": 40, "ram_mb": 9000, "vram_mb": 2000},
                "app": {"seconds": 10, "ram_mb": 3000, "vram_mb": 4000}}
    script = ('const fs = require("fs"), vm = require("vm"); globalThis.document = {getElementById: () => ({textContent: fs.readFileSync(process.argv[1], "utf8")})};'
              'for (const f of process.argv.slice(3)) vm.runInThisContext(fs.readFileSync(f, "utf8"), {filename: f});'
              'const a = JSON.parse(process.argv[2]); delete a.app.ram_mb;'
              'process.stdout.write(JSON.stringify([portGain({against_authors: JSON.parse(process.argv[2])}), portGain({against_authors: a}), portGain({})]));')
    scripts = [str(WEB / name) for name in SCRIPTS if name != "app.js"]
    run = subprocess.run(["node", "-e", script, str(tmp_path / "data.json"), json.dumps(measured), *scripts], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    whole, partial, none = json.loads(run.stdout)
    assert whole == ('4.0× faster (40 s → 10 s a case) · 3.0× less RAM (8.8 GB → 2.9 GB) · 2.0× more VRAM (2.0 GB → 3.9 GB)'
                     ' <span class="dim">(on RTX 3080, 5 cases)</span>')
    assert partial.startswith("4.0× faster (40 s → 10 s a case) · 2.0× more VRAM") and none == ""
