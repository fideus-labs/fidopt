"""The benchmark as a static site: one page that holds everything it shows, and its pages in plain HTML.

    fidopt site OUT      writes OUT/index.html, OUT/<route>/index.html, OUT/404.html, OUT/style.css, OUT/logo.svg,
                         OUT/robots.txt, OUT/sitemap.xml, OUT/llms.txt, OUT/thumbs/<dataset>.webp, and
                         OUT/previews -> $FIDOPT_PREVIEWS

The page is the results, the dataset and method descriptors, the machines and the protocol, read from the repository
at generation time: it is regenerated, never edited. Its sources are in web/: index.html, style.css, and the scripts in
the order SCRIPTS gives, inlined into the one page. OUT is a whole website for any static host (the routes are in the
fragment of the address, so it works under any path); `fidopt site OUT --serve 8090` also serves it locally.

A reader that runs no script (an agent, a crawler) gets the same pages from the server: each page of the app that needs
no script (PLAIN's, and each leaderboard, dataset and method) is also written at its route, #/dataset/NAME at
OUT/dataset/NAME/index.html, drawn by the app's own scripts under node and set in web/page.html, its links leading to
each other or into the app. index.html lists them where no script runs, robots.txt, sitemap.xml and llms.txt name them
at SITE, and an address that is no file gets 404.html with the status 404 (wrangler.jsonc). A dataset's or a method's
page carries its facts as JSON-LD, each one also in the page's words.

FidLab's published experiments come from its Hugging Face repositories, each read at the revision results/fidlab.json
pins (``{"fideus-labs/fidlab-registration": "<commit>", ...}``; absent or empty: nothing published yet), so that what
the site shows of FidLab is reviewed and dated like the scores. Contribute lists them, #/contribute/fidlab/NAME shows one.

The thumbnails are made by datasets/thumbs.py: those of the openly licensed datasets are kept in docs/thumbs, the
others in $FIDOPT_WORK/thumbs, for local builds only. Without a thumbnail a dataset's card shows its modalities.
"""
import datetime
import hashlib
import html
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from string import Template

from . import __version__, published, tables, truth
from .corpus import REPOSITORY, admitted, apart_reason, datasets, descriptor, results, task, tracks
from .run import applies

ROW = ("dice", "sdice", "hd95", "tre", "rtre", "sdlogj", "folds", "mae", "psnr", "ssim", "seg_dice", "seg_hd95", "seconds", "labels_lost", "error",
       "built")  # the case's build digest: the viewer draws a stored result of this build only
WEB = Path(__file__).with_name("web")
SCRIPTS = ("model.js", "view.js", "tables.js", "viewer.js", "pages.js", "scout.js", "bench.js", "app.js")
OWN = {"fixed", "moving", "labels_fixed", "labels_moving", "points_fixed", "points_moving"}  # a pair's own previews
SITE = "https://fidopt.io/"  # where wrangler.jsonc serves it: the addresses of the sitemap, robots.txt and llms.txt
# The app's pages also written plain besides each leaderboard, dataset and method, as (title, what it is).
PLAIN = {"registration": ("Registration", "Its leaderboards, one per kind of problem: align a moving image onto a fixed one."),
         "segmentation": ("Segmentation", "Its leaderboards, one per kind of problem: outline the structures of an image."),
         "synthesis": ("Synthesis", "Its leaderboards, one per kind of problem: make the image of another modality from a source image."),
         "datasets": ("The datasets", "Every dataset of the corpus by task, kind of image, region and licence, and the public datasets looked at."),
         "methods": ("Methods", "Every method with its version, its licence and the number of datasets it is ranked on."),
         "submit": ("Submit", "A method: the three ways onto the leaderboards (results, a KonfAI app, a container) and what a result is. A dataset: what it needs to rank methods on."),
         "about": ("About", "What the exchange is for and who keeps it, and the protocol in full: the datasets, the scoring, how each method is run.")}
FIDLAB = REPOSITORY / "results" / "fidlab.json"  # {repository: revision} of FidLab's published experiments
# what a page of one reads, and the type it reads it as (None: may be null)
NEEDS = {"experiment": str, "published": (str, type(None)), "lever": str, "question": (str, type(None)), "datasets": list,
         "decision": dict, "test": dict, "walls": (dict, type(None))}
PARTS = ("protocol", "data", "pairs", "scout", "truth")  # the parts of a page an address can name: #/about/protocol
# {route: HTML} of the routes on stdin, drawn from the data on stdin by the scripts named after "--".
DRAW = r"""
const fs = require("fs"), vm = require("vm"), {data, routes} = JSON.parse(fs.readFileSync(0, "utf8"));
globalThis.document = {getElementById: () => ({textContent: data})};
for (const file of process.argv.slice(1)) vm.runInThisContext(fs.readFileSync(file, "utf8"), {filename: file});
process.stdout.write(JSON.stringify(Object.fromEntries(routes.map(r => { const [page, ...args] = r.split("/"); return [r, pages[page](...args)]; }))));
"""


def finite(value):
    """JSON has no NaN and no infinity: they become null, at any depth."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite(v) for k, v in value.items()}
    return [finite(v) for v in value] if isinstance(value, (list, tuple)) else value


def previews(dataset: str) -> dict:
    """{case: {labels, points, moving, images, methods, carried}} of the preview images kept for the dataset: which
    images' label maps and landmarks can be drawn, whether there is a "before" image, which methods have an image
    (a warped or a synthetic one), which a label map (carried by a field, or a segmentation), and all of them."""
    if not os.environ.get("FIDOPT_PREVIEWS"):
        return {}
    root, out = Path(os.environ["FIDOPT_PREVIEWS"]) / dataset, {}
    for name in descriptor(dataset)["cases"]:
        files = {p.name[:-7] for p in (root / name.replace("/", "__")).glob("*.nii.gz")}  # a case's folder: its slug
        if "fixed" in files:
            carried = {f[7:] for f in files if f.startswith("labels_")} - {"fixed", "moving"}
            images = sorted(files - OWN - {f"labels_{m}" for m in carried})
            out[name] = {"labels": [s for s in ("fixed", "moving") if f"labels_{s}" in files],
                         "points": [s for s in ("fixed", "moving") if f"points_{s}" in files], "moving": "moving" in files,
                         "images": images, "methods": sorted(set(images) | carried), "carried": sorted(carried)}
    return out


def keyed(folder: Path) -> str:
    """A report's key, of its machine, method, dataset and case: two machines' reports of one result stay two."""
    return hashlib.sha1("/".join(folder.parts[-4:]).encode()).hexdigest()[:10]


def inspections(out: Path) -> list:
    """KonfAI Scout's reports as the site shows them: a result's verdict, and each error it wrote with the views it
    cites, copied to OUT/scout/. The published ones (published.reports), and this machine's beside its rows (scout.py),
    read over them as its rows are; ``revision``, the published results' revision a report was read at (None: this
    machine's), which a retouch drawn on its region records as its base (corrections.apply). A report's folder is a
    case, or a case and one of its structures (``<case>--<structure>``); a key names the result without saying whose it
    is, for a reader who judges a remark blind. A report shows slices of its case, which are a part of the data: as for
    the thumbnails, the reports of a dataset that is not openly licensed are shown by a local build only (one given
    $FIDOPT_WORK), never by the published site."""
    found, seen = [], set()
    local = bool(os.environ.get("FIDOPT_WORK"))
    shutil.rmtree(out / "scout", ignore_errors=True)
    roots = [(results(), None), (published.reports(), published.revision())]  # the revision a published report is read at
    for path, at in [(p, at) for root, at in roots if root for p in sorted(root.glob("*/*/*.scout/*/report.json"))]:
        report, folder = json.loads(path.read_text()), path.parent
        method, dataset = folder.parent.parent.name, folder.parent.name[:-6]
        case, _, structure = folder.name.partition("--")
        key = keyed(folder)
        if key in seen or not (local or (REPOSITORY / "datasets" / dataset / "dataset.json").exists() and admitted(dataset)):
            continue
        seen.add(key)
        remarks = []
        for o in report["observations"]:
            if o["kind"] == "measured_property":
                continue
            views = [v for v in o["views"] if (folder / "evidence" / f"{v}.png").exists()][:6]  # what Scout itself looked at
            for view in views:
                (out / "scout").mkdir(exist_ok=True)
                shutil.copyfile(folder / "evidence" / f"{view}.png", out / "scout" / f"{key}-{view}.png")
            # the remark's place as a reader needs it (scout.readers: judge/, when kept)
            shown = [p.stem.split("-", 1)[1] for p in (folder / "judge").glob(f"{o['id']}-*.png")]
            for mode in shown:
                (out / "scout").mkdir(exist_ok=True)
                shutil.copyfile(folder / "judge" / f"{o['id']}-{mode}.png", out / "scout" / f"{key}-{o['id']}-{mode}.png")
            region = folder / "judge" / f"{o['id']}.region"  # the place itself, for the workbench
            if region.exists():
                shutil.copyfile(region, out / "scout" / f"{key}-{o['id']}.region")
            remarks.append({"id": o["id"], "text": o["description"], "defect": o["defect"], "severity": o["severity"],
                            "confidence": o["confidence"], "views": [f"{key}-{v}.png" for v in views],
                            "judge": {m: f"{key}-{o['id']}-{m}.png" for m in shown}, "region": region.exists(), "box": o.get("box_mm")})
        conclusion = report.get("conclusion") or {}
        found.append({"key": key, "revision": at, "method": method, "dataset": dataset, "case": case, "task": report["case"]["task"],
                      "structure": structure or ", ".join((report["case"].get("labels") or {}).values()),
                      "verdict": conclusion.get("verdict"), "summary": conclusion.get("summary", ""),
                      "model": report["provider"].get("model"), "scout": report.get("scout_version"),
                      "prompt": (report.get("versions") or {}).get("prompt"), "remarks": remarks,
                      # the files a host that holds them can hand the viewer whole (volume): NIfTI only
                      "volumes": [role for role, held in report["case"]["inputs"].items()
                                  if str(held.get("path", "")).endswith((".nii", ".nii.gz")) and Path(held["path"]).is_file()]})
    return found


def volume(key: str, role: str) -> Path | None:
    """The file a report's case holds for a role, whole, for the site's viewer on a host that has it: a NIfTI of the
    corpus or a method's output still on disk. None for another role, another format or a file that is gone."""
    folder = next((f.parent for f in results().glob("*/*/*.scout/*/report.json") if keyed(f.parent) == key), None)
    held = json.loads((folder / "report.json").read_text())["case"]["inputs"].get(role) if folder else None
    path = Path(held["path"]) if held else None
    return path if path and path.name.endswith((".nii", ".nii.gz")) and path.is_file() else None


def _snapshot(repository: str, at: str) -> Path:
    """The experiments of a FidLab repository at the revision ``at``, from the local cache once fetched."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repository, revision=at, allow_patterns=["experiments/*.json", "experiments/*.md"]))


def fidlab() -> list:
    """FidLab's published experiments, the latest first: each report (schema 1) of the repositories results/fidlab.json
    pins, with its repository, its revision, its report.md and its fidelity grid. A repository that cannot be read, or
    a report this fidopt cannot read, is said and left out. The report's files are those of the contract's layout,
    ``experiments/<experiment>.md`` and ``.fidelity.json``, whatever paths it names."""
    found = []
    for repository, at in (json.loads(FIDLAB.read_text()) if FIDLAB.exists() else {}).items():
        try:
            folder = _snapshot(repository, at) / "experiments"
        except Exception as error:  # the network, offline without that revision in the cache, a repository gone
            print(f"fidopt: FidLab's experiments of {repository} could not be read ({type(error).__name__}): they are not shown.", file=sys.stderr)
            continue
        for path in sorted(p for p in folder.glob("*.json") if not p.name.endswith(".fidelity.json")):
            try:
                report = json.loads(path.read_text())
                grid = path.with_name(f"{path.stem}.fidelity.json")
                grid = json.loads(grid.read_text()) if grid.is_file() else None
                markdown = path.with_suffix(".md")
                markdown = markdown.read_text() if markdown.is_file() else None
            except (OSError, ValueError) as error:  # UnicodeDecodeError is a ValueError
                print(f"fidopt: {repository} {path.name} could not be read ({type(error).__name__}): it is not shown.", file=sys.stderr)
                continue
            if not (isinstance(report, dict) and report.get("schema") == 1 and report.get("experiment") == path.stem
                    and all(k in report and isinstance(report[k], kind) for k, kind in NEEDS.items())):
                print(f"fidopt: {repository} {path.name} is not a report of schema 1: it is not shown.", file=sys.stderr)
                continue
            found.append({**report, "repo": repository, "revision": at, "markdown": markdown,
                          "fidelity": grid if isinstance(grid, dict) and grid.get("schema") == 1 else None})
    return sorted(found, key=lambda e: e["published"] or "", reverse=True)  # null in a report built locally


def data() -> dict:
    sets = {}
    methods = sorted(p.parent.name for p in (REPOSITORY / "methods").glob("*/method.json")
                     if json.loads(p.read_text()).get("board", True))
    for name in datasets():
        info, loaded = descriptor(name), tables.load(name)
        board = []
        for (method, machine), line in tables.board(name):
            rows = loaded[(method, machine)]
            if all("error" in row for row in rows.values()):  # failed on every case it ran: it says nothing, and is not shown
                continue
            entry = {"method": method, "machine": machine, **line, "notes": tables.notes(method, name),
                     "rows": {case: {k: row[k] for k in ROW if k in row} for case, row in rows.items()}}
            if "official" in info:
                entry["official"] = tables.official(name, rows)
            board.append(entry)
        sets[name] = {**{k: v for k, v in info.items() if k != "source"}, "task": task(info), "admitted": admitted(name),
                      "board": board, "previews": previews(name), "not_applicable": [m for m in methods if not applies(m, name)]}
        if truth.versions(info):  # the version of the truth its leaderboard ranks
            sets[name]["truth"] = {**info["truth"], "ranked": truth.ranked(info, [row for rows in loaded.values() for row in rows.values()])}
        published = REPOSITORY / "datasets" / name / "published.json"  # what the challenge's organisers published
        if published.exists():
            sets[name]["published"] = json.loads(published.read_text())
    boards = tracks()
    for name, track in boards.items():
        track["board"] = [{"method": method, **line} for method, line in tables.track(name)]
    return finite({
        "version": __version__, "generated": datetime.date.today().isoformat(), "datasets": sets, "tracks": boards,
        "methods": {m: {**info, "open": apart_reason(info) is None}
                    for m in methods for info in [json.loads((REPOSITORY / "methods" / m / "method.json").read_text())]},
        "machines": {p.parent.name: json.loads(p.read_text()) for p in sorted((REPOSITORY / "results").glob("*/machine.json"))},
        "screening": json.loads((REPOSITORY / "datasets" / "screening.json").read_text()),
        "tools": json.loads((REPOSITORY / "datasets" / "truth_tools.json").read_text()), "thumbs": [], "scout": [],
        "fidlab": fidlab(), "protocol": (REPOSITORY / "PROTOCOL.md").read_text()})


def drawn(text: str, routes: list) -> dict:
    """{route: HTML} of the app's pages, drawn by its own scripts from the page's data (app.js wires a browser)."""
    scripts = [str(WEB / name) for name in SCRIPTS if name != "app.js"]
    run = subprocess.run(["node", "-e", DRAW, "--", *scripts], input=json.dumps({"data": text, "routes": routes}),
                         stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(run.stdout)


def said(pattern: str, page: str) -> str:
    """The words of the first element the pattern finds in a drawn page, without their tags (escaped already)."""
    found = re.search(pattern, page, re.S)
    return re.sub(r"<[^>]+>", "", found[1]).strip() if found else ""


def public(info: dict) -> list:
    """[(title, Hugging Face repository)] of a method's KonfAI apps that anyone can read, its own or a configuration's:
    fidopt's own repositories are private for now."""
    apps = [(info["title"], info.get("app")), *((v.get("title") or k, v.get("app")) for k, v in (info.get("variants") or {}).items())]
    return [(title, app.split(":")[0]) for title, app in apps if app and not app.startswith("fideus-labs/fidopt-")]


def described(content: dict, route: str) -> dict | None:
    """The schema.org facts of a dataset's or a method's page, each one also in its words as the app draws it (a
    dataset's licence and source under About the data)."""
    kind, _, name = route.partition("/")
    if kind == "dataset":
        d, spdx = content["datasets"][name], content["datasets"][name]["spdx"]
        single = re.fullmatch(r"[\w.+-]+", spdx) and spdx != "NOASSERTION" and not spdx.startswith("LicenseRef-")
        facts = {"@type": "Dataset", "name": d["title"], "description": d["description"], "isBasedOn": d["origin"],
                 "license": f"https://spdx.org/licenses/{spdx}.html" if single else {"@type": "CreativeWork", "name": d["licence"]}}
    elif kind == "method":
        m = content["methods"][name]
        facts = {"@type": "SoftwareApplication", "name": m["title"], "description": m["summary"], "softwareVersion": m["version"],
                 "license": {"@type": "CreativeWork", "name": m["licence"]}, "sameAs": m["source"], "citation": m["paper"]}
    else:
        return None
    return {"@context": "https://schema.org", **{k: v for k, v in facts.items() if v}, "url": f"{SITE}{route}/"}


def plain(template: Template, content: dict, route: str, page: str, root: str, written: set) -> str:
    """A drawn page set in web/page.html, its links from root, the folder it is written in: a route written plain
    links to its page (#/about/protocol to about/#protocol), any other opens the app on it. Named by its own heading
    and lede; a page that is no route of written (404.html) has no address of its own."""
    def address(m):
        route, (parent, _, part) = m[1], m[1].rpartition("/")
        return (f'href="{root}{route}/"' if route in written else f'href="{root}{parent}/#{part}"' if parent in written and part in PARTS
                else f'href="{root}#/{route}"')
    page = re.sub(r'href="#/([^"]*)"', address, page)
    page = page.replace('src="thumbs/', f'src="{root}thumbs/')
    # a favorite, a challenge ticked to compare and a search by name are kept by the app's script, which a plain page has not
    page = re.sub(r'<button class="star".*?</button>|<(button|label|p|aside)\b[^>]*\bdata-script\b.*?</\1>', "", page, flags=re.S)
    ld, (title, what) = described(content, route), PLAIN.get(route, ("", ""))
    head = (f'<link rel="canonical" href="{SITE}{route}/">\n' if route in written else "") + (
        f'<script type="application/ld+json">{json.dumps(ld).replace("</", "<\\/")}</script>\n' if ld else "")
    return template.substitute(title=said(r"<h1>(.*?)</h1>", page) or title, description=said(r'<p class="lede">(.*?)</p>', page) or what,
                               root=root, head=head, app=f"{root}#/{route if route in written else ''}", version=content["version"],
                               generated=content["generated"], main=page)


def listed(content: dict) -> list:
    """[(heading, [(title, address, what it is)])], an address a route or a whole URL: the plain pages and the public
    ways to run a method, as index.html lists them where no script runs and llms.txt for agents."""
    run = [("konfai-apps", "https://pypi.org/project/konfai-apps/", "The command line that runs a method's KonfAI app: "
            "`pip install konfai-apps`, then the `konfai-apps infer` command on the method's page.")]
    run += [(title, f"https://huggingface.co/{repo}", f"A public KonfAI app, {repo}.") for m in content["methods"].values() for title, repo in public(m)]
    return [("The benchmark", [(title, route, what) for route, (title, what) in PLAIN.items()]), ("Run a method", run),
            ("Leaderboards", [(t["title"], f"{t.get('task') or 'registration'}/{k}", f"{(t.get('task') or 'registration').capitalize()} leaderboard.")
                              for k, t in content["tracks"].items()]),
            ("Methods", [(m["title"], f"method/{k}", m["summary"]) for k, m in content["methods"].items()]),
            ("Datasets", [(d["title"], f"dataset/{k}", d["description"]) for k, d in content["datasets"].items()])]


def summary(content: dict) -> str:
    """What fidopt is, in a sentence."""
    return (f"A frictionless research exchange for biomedical image registration, segmentation and synthesis: {len(content['datasets'])} datasets, "
            "with the same test cases, the same scoring and the same rules for every method, classical or learned.")


WHEN = ("Use it to find the method that does best on a kind of problem (a leaderboard ranks one task, setting, pair of "
        "modalities and region), to read a method's scores on a dataset with what they are checked against, to find a test "
        "set with its licence and who made its annotations, or to run a method at the benchmark's settings with its KonfAI app.")
PRIVATE = ("The fidopt package and its `fidopt score` and `fidopt submit` commands, the corpus on Hugging Face and the apps "
           "of its fideus-labs/fidopt-* repositories are private for now: there is no public way to submit results yet.")


def index(content: dict, sections: list) -> str:
    """index.html's list of the plain pages, read where no script runs (the app draws over it)."""
    items = lambda rows: "".join(f'<li><a href="{html.escape(a if a.startswith("https:") else a + "/")}">{html.escape(t)}</a>: '
                                 f'{html.escape(w)}</li>' for t, a, w in rows)
    return (f'<div class="wrap static"><h1>fidopt</h1><p>{html.escape(summary(content))}</p><p>{html.escape(WHEN)} '
            f'{html.escape(PRIVATE)}</p><p>Every page below is plain HTML; <a href="llms.txt">llms.txt</a> lists them for agents.</p>'
            + "".join(f'<section><h2>{html.escape(h)}</h2><ul class="plain">{items(rows)}</ul></section>' for h, rows in sections) + "</div>")


def llms(content: dict, sections: list) -> str:
    """llms.txt (llmstxt.org): what the benchmark is, when to use it, and the plain pages, each with what it is."""
    return (f"# fidopt\n\n> {summary(content)}\n\n{WHEN} Every page below is plain HTML; {SITE} is the same data as an "
            f"interactive app. The results are a preview, generated on {content['generated']} by fidopt {content['version']}: "
            f"they can still change.\n\n{PRIVATE}\n"
            + "".join(f"\n## {h}\n\n" + "".join(f"- [{t}]({a if a.startswith('https:') else SITE + a + '/'}): {w}\n" for t, a, w in rows)
                      for h, rows in sections))


def build(out: Path, assist: str | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    content = data()
    folders = [REPOSITORY / "docs" / "thumbs"] + ([Path(os.environ["FIDOPT_WORK"]) / "thumbs"] if os.environ.get("FIDOPT_WORK") else [])
    (out / "thumbs").mkdir(exist_ok=True)
    for name in content["datasets"]:
        found = next((f / f"{name}.webp" for f in folders if (f / f"{name}.webp").exists()), None)
        if found:
            shutil.copy(found, out / "thumbs" / f"{name}.webp")
            content["thumbs"].append(name)
    content["assist"] = assist  # the prompted method the host draws with on the workbench (assist.py), when it has one
    # the Hugging Face OAuth app a reader signs in with to open a correction as a pull request (web/scout.js): a client
    # id is public; without one, the page says how to open it on Hugging Face by hand
    content["hf_client"] = os.environ.get("FIDOPT_HF_CLIENT_ID", "")
    content["scout"] = inspections(out)
    text, sections = json.dumps(content, separators=(",", ":")), listed(content)
    page = (WEB / "index.html").read_text().replace("/*STYLE*/", (WEB / "style.css").read_text())
    page = page.replace("/*SCRIPT*/", "\n".join((WEB / name).read_text() for name in SCRIPTS)).replace("__INDEX__", index(content, sections))
    # "</" inside the data would close the script element that carries it
    (out / "index.html").write_text(page.replace("__DATA__", text.replace("</", "<\\/")))
    written = [a for _, rows in sections for _, a, _ in rows if not a.startswith("https:")]  # the routes listed, written plain
    pages, template = drawn(text, [*written, "missing"]), Template((WEB / "page.html").read_text())
    for kind in (*PLAIN, "dataset", "method"):  # a page that has left leaves nothing behind
        shutil.rmtree(out / kind, ignore_errors=True)
    for route in written:
        (out / route).mkdir(parents=True, exist_ok=True)
        (out / route / "index.html").write_text(plain(template, content, route, pages[route], "../" * (route.count("/") + 1), set(written)))
    (out / "404.html").write_text(plain(template, content, "missing", pages["missing"], "/", set(written)))
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"<url><loc>{SITE}{r}</loc><lastmod>{content['generated']}</lastmod></url>\n"
                                               for r in ["", *(f"{r}/" for r in written)]) + "</urlset>\n")
    (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE}sitemap.xml\n")
    (out / "llms.txt").write_text(llms(content, sections))
    shutil.copy(WEB / "style.css", out / "style.css")
    shutil.copy(REPOSITORY / "docs" / "logo.svg", out / "logo.svg")
    link = out / "previews"
    if os.environ.get("FIDOPT_PREVIEWS") and (link.is_symlink() or not link.exists()):  # a link to a moved folder too
        link.unlink(missing_ok=True)
        link.symlink_to(Path(os.environ["FIDOPT_PREVIEWS"]).resolve(), target_is_directory=True)
    return out / "index.html"
