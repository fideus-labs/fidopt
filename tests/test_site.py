"""The site's pages, drawn under node from the repository's data: a page that throws is a page nobody can open."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from fidopt import site
from fidopt.site import SCRIPTS, WEB

DRAW = r"""
const fs = require("fs"), vm = require("vm");
const [data, ...scripts] = process.argv.slice(1);
globalThis.document = {getElementById: () => ({textContent: fs.readFileSync(data, "utf8")})};
for (const file of scripts) vm.runInThisContext(fs.readFileSync(file, "utf8"), {filename: file});
const calls = [["home"], ["datasets"], ["datasets", "segmentation+mr+head+people+open+3"], ["methods"], ["methods", "registration+gpu+app+3+ct+lung+open+name"], ["submit"],
  ["submit", "method"], ["submit", "dataset"], ["contribute"], ["me"], ["scout"], ["reference"], ["about"],
  ...Object.keys(TASKS).flatMap(t => [[t], ["scout", t]]), ...Object.keys(TRACKS).map(t => [taskOf(t), t]), ["registration", "filter", "intra+CT-CT+thorax+people"], ["registration", "filter", "all+CBCT-CT+thorax+all"],
  ...Object.keys(TASKS).flatMap(t => [[t, "filter", "all+all+all+people"], [t, "filter", "all+MR+head+program"], [t, "filter", "all+nothing+all+all"]]),
  ...Object.keys(SETS).flatMap(d => [["dataset", d], ["scout", "dataset", d], ["reference", d]]), ...Object.keys(METHODS).flatMap(m => [["method", m], ["scout", "method", m]])];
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
  const method = pages.method(base(r.method)), dataset = pages.dataset(r.dataset);
  if (!method.includes("a leak") || method.includes("the reference is off") || !dataset.includes("the reference is off") || dataset.includes("a leak"))
    throw new Error(`${r.method} on ${r.dataset}: a remark on the wrong page`);
}
console.log(calls.length);
"""


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the pages")
def test_the_accounts_worker_keeps_votes_and_uses_under_a_signed_in_account():
    """fidopt.io's Worker (web/worker.mjs), without Cloudflare and without a provider: a sign-in with Hugging Face and
    with GitHub, a forged session refused, a reader's last answer kept, the boards of readers and of users."""
    done = subprocess.run(["node", "--no-warnings", str(Path(__file__).with_name("worker_check.mjs"))], capture_output=True, text=True)
    assert done.returncode == 0 and "accounts: ok" in done.stdout, done.stderr[-2000:]


@pytest.mark.skipif(not shutil.which("node"), reason="node draws the bar")
def test_the_top_bar_names_five_sections():
    """The bar is the simplest way in: Leaderboards, Datasets, Methods, Contribute, About. Scout's remarks and the
    documentation are reached from the method, dataset and Contribute pages, not from the bar; the plain pages' bar
    names the same five."""
    five = ["Leaderboards", "Datasets", "Methods", "Contribute", "About"]
    data = json.dumps({"datasets": {}, "tracks": {}, "methods": {}})
    script = 'globalThis.document = {getElementById: () => ({textContent: process.argv[1]})};\n' + "".join(
        (WEB / name).read_text() for name in ("model.js", "view.js")) + '\nconsole.log(JSON.stringify(["home", "scout", "reports", "me"].map(topnav)));'
    drawn = subprocess.run(["node", "-e", script, "--", data], capture_output=True, text=True)
    assert drawn.returncode == 0, drawn.stderr
    for bar in json.loads(drawn.stdout):
        assert re.findall(r">([^<]+)</a>", bar) == five, bar
    assert 'aria-current="page">Contribute<' in json.loads(drawn.stdout)[1]  # a remark to judge is a way to contribute
    plain = re.search(r'<nav aria-label="Sections">(.*?)</nav>', (WEB / "page.html").read_text())[1]
    assert re.findall(r">([^<]+)</a>", plain) == five
    header = re.search(r'<header class="top">(.*?)</header>', (WEB / "index.html").read_text(), re.S)[1]
    assert "#/submit" not in header and "Sign in" not in header and "docs.fidopt.io" not in header


def test_every_page_draws_for_every_task(tmp_path):
    content = site.data()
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
                                 "model": "m", "scout": "1", "prompt": "1", "volumes": [],
                                 "remarks": [{**remark, "id": "o001", "text": "a leak", "defect": "leak"},
                                             {**remark, "id": "o002", "text": "the reference is off", "defect": "reference_error"}]}]
    (tmp_path / "data.json").write_text(json.dumps(content))
    scripts = [str(WEB / name) for name in SCRIPTS if name != "app.js"]  # app.js wires the document: it needs a browser
    drawn = subprocess.run(["node", "-e", DRAW, "--", str(tmp_path / "data.json"), *scripts], capture_output=True, text=True)
    assert drawn.returncode == 0, drawn.stderr
    assert int(drawn.stdout) > len(content["datasets"]) + len(content["tracks"])


def test_scouts_published_reports_are_shown_and_this_machines_are_read_over_them(tmp_path, monkeypatch):
    from fidopt import published

    def report(root, case, summary):
        folder = root / "box" / "m" / "Set.scout" / case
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
    found = {r["case"]: r for r in site.inspections(tmp_path / "out")}
    assert {case: r["summary"] for case, r in found.items()} == {"a": "mine", "b": "published"}
    assert found["b"]["volumes"] == [] and (tmp_path / "out" / "scout" / found["b"]["remarks"][0]["views"][0]).read_bytes() == b"png"
