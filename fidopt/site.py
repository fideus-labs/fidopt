"""The benchmark as a static site: one page that shows everything, and its pages in plain HTML.

    fidopt site OUT      writes OUT/index.html, OUT/data.<hash>.json, OUT/app.<hash>.js, OUT/_headers, OUT/<route>/index.html,
                         OUT/404.html, OUT/style.css, OUT/logo.svg, OUT/logo-light.svg, OUT/logo-dark.svg, OUT/robots.txt,
                         OUT/sitemap.xml, OUT/llms.txt, OUT/llms-full.txt, OUT/og.png, OUT/npm/<library> (VENDOR), OUT/thumbs/<dataset>.webp and OUT/thumbs/<repository>/<app>[.input].webp,
                         and beside each page in HTML its Markdown, OUT/index.md, OUT/<route>/index.md and OUT/404.md,
                         and the API (api.py): OUT/api/v1/..., OUT/openapi.json and OUT/api/catalog.json

The page is the results, the dataset and method descriptors and the machines, read from Hugging Face
(the corpus, the apps and the scores repositories) at generation time: it is regenerated, never edited. Its sources are in web/: index.html, style.css, and the scripts in
the order SCRIPTS gives, joined in app.<hash>.js. index.html is drawn at once, home in it; it fetches the data and the
scripts after, two files named by their content that the browser keeps for good (_headers). OUT is a whole website for any static host (the routes are in the
fragment of the address, so it works under any path); `pixi run serve` also serves it locally.

A reader that runs no script (an agent, a crawler) gets the same pages from the server: each page of the app that needs
no script (PLAIN's, and each leaderboard, dataset and method) is also written at its route, #/dataset/NAME at
OUT/dataset/NAME/index.html, drawn by the app's own scripts under node and set in web/page.html, its links leading to
each other or into the app. index.html lists them where no script runs, robots.txt, sitemap.xml and llms.txt name them
at SITE, and an address that is no file gets 404.html with the status 404 (web/worker.mjs). A dataset's or a method's
page carries its facts as JSON-LD, each one also in the page's words. Each page is also written in Markdown beside its
HTML (as_markdown.py), which the site's Worker (web/worker.mjs) serves to a reader that asks for it, Accept: text/markdown.

FidLab's published experiments come from its Hugging Face repositories, ``fideus-labs/fidlab-<task>``, each read at
its latest revision (a repository not made yet: nothing published). Contribute lists them, #/contribute/fidlab/NAME
shows one.

A dataset's thumbnail is <name>/thumb.webp beside its descriptor. Without one its card shows its modalities.
A method's picture is the one its app carries of a result, <app>/preview.webp in the app's repository on Hugging Face,
with the picture of what that result was made from where the app carries it too, <app>/preview_input.webp.
The methods a reader sees are the KonfAI apps, one card a folder that holds its app.json: its name (display_name), its
presets and what the benchmark knows of it are read there.
"""
import base64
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
import urllib.request
from pathlib import Path
from string import Template

from . import SCOUT, __version__, api, as_markdown, published, tables, truth
from .corpus import LEADERBOARDS, admitted, restricted_licence, common, datasets, descriptor, folder, results, slug, task, tracks, unslug
from .run import applies, method_info, methods, split
from .prompted import PROTOCOLS, protocols

ROW = ("dice", "sdice", "hd95", "tre", "rtre", "sdlogj", "folds", "mae", "psnr", "ssim", "seg_dice", "seg_hd95", "seconds", "labels_lost", "error",
       "built", "date")  # the case's build and the run's date: the viewer draws a stored result of this row only
PROMPTED = ("dice_first", "dice_auc", "sdice_auc")  # a prompted row's own measures (prompted.py)
WEB = Path(__file__).with_name("web")
SCRIPTS = ("model.js", "view.js", "tables.js", "viewer.js", "pages.js", "scout.js", "bench.js", "app.js")
# The libraries the app loads and the fonts the pages are set in, served by the site itself, so that no script of another
# host runs where a reader's Hugging Face token is kept, and no reader is known to another host: {their path on
# cdn.jsdelivr.net, or in web/ for KonfAI Edge's package (web/edge/, built by KonfAI Edge's web/build.sh): their
# sha256}. Each is served at its path without @ or + (served), which Cloudflare would redirect to their escapes, a
# module's imports of the others written to match.
VENDOR = json.loads((WEB / "vendor.json").read_text())
# What a page may load and run (_headers): its own scripts and the inline ones of index.html by their digest (added at
# build), WebAssembly and eval (the codecs of the stores, built by emscripten, make their bindings with new Function), the
# hub library's workers, and Hugging Face, where the viewer reads the images and a correction is sent (its
# large files through Hugging Face's storage on Amazon S3). No other host is reached, and no inline script but these runs.
CSP = ("default-src 'self'; script-src 'self' 'unsafe-eval' 'wasm-unsafe-eval' {inline}; worker-src 'self' blob:; "
       "style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob: https://huggingface.co https://*.hf.co; "
       "connect-src 'self' data: blob: https://huggingface.co https://*.huggingface.co https://*.hf.co "
       "https://*.s3.amazonaws.com https://*.s3-accelerate.amazonaws.com; "
       "frame-ancestors 'none'; base-uri 'self'; form-action 'self'; object-src 'none'")
IMPACT_REG = "VBoussot/ImpactReg"  # the presets <impact-reg> runs, as impact-reg-konfai names their repository
SITE = "https://fidopt.io/"  # where wrangler.jsonc serves it: the addresses of the sitemap, robots.txt and llms.txt
DOCS = "https://docs.fidopt.io/"
# The app's pages also written plain besides each leaderboard, dataset and method, as (title, what it is).
PLAIN = {"registration": ("Registration", "Its leaderboards, one per kind of problem: align a moving image onto a fixed one."),
         "segmentation": ("Segmentation", "Its leaderboards, one per kind of problem: outline the structures of an image."),
         "synthesis": ("Synthesis", "Its leaderboards, one per kind of problem: make the image of another modality from a source image."),
         "datasets": ("The datasets", "Every dataset of the corpus by task, kind of image, region and licence, and the public datasets looked at."),
         "methods": ("Methods", "Every method with its version, its licence and the number of datasets it is ranked on."),
         "submit": ("Submit", "A method: how it comes onto the leaderboards, as a KonfAI app, and what a result is. A dataset: what it needs to rank methods on."),
         "about": ("About", "Why the exchange exists, the principles it holds to and who keeps it."),
         "contact": ("Contact", "Who keeps fidopt and how to reach them: an issue, a correction, or a message to Fideus Labs."),
         "privacy": ("Privacy", "What the site keeps of a visit: nothing but what a reader's own browser keeps, and what goes to Hugging Face.")}
FIDLAB = [f"fideus-labs/fidlab-{t}" for t in published.TASKS]  # the repositories of FidLab's published experiments
# what a page of one reads, and the type it reads it as (None: may be null)
NEEDS = {"experiment": str, "published": (str, type(None)), "lever": str, "question": (str, type(None)), "datasets": list,
         "decision": dict, "test": dict, "walls": (dict, type(None))}
PARTS = ("data", "pairs", "scout", "truth")  # the parts of a page an address can name: #/dataset/NAME/data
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
        method, dataset = unslug(folder.parent.parent.name), folder.parent.name[:-6]
        case, _, structure = folder.name.partition("--")
        key = keyed(folder)
        if key in seen or not (local or dataset in datasets() and admitted(dataset)):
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
            # the remark's place as a reader needs it (scout_readers.py: judge/, when kept)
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
                      "prompt": (report.get("versions") or {}).get("prompt"), "remarks": remarks})
    return found


def _snapshot(repository: str, patterns=("experiments/*.json", "experiments/*.md")) -> Path:
    """Files of a repository at its latest revision (a FidLab repository's experiments, unless told), from the local
    cache once fetched."""
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repository, allow_patterns=list(patterns)))


def fidlab() -> list:
    """FidLab's published experiments, the latest first: each report (schema 1) of the repositories of FIDLAB, with its
    repository, its revision, its report.md and its fidelity grid. A repository not made yet publishes nothing; one
    that cannot be read, or a report this fidopt cannot read, is said and left out. The report's files are those of the
    contract's layout, ``experiments/<experiment>.md`` and ``.fidelity.json``, whatever paths it names."""
    from huggingface_hub.errors import RepositoryNotFoundError
    found = []
    for repository in FIDLAB:
        try:
            root = _snapshot(repository)
        except RepositoryNotFoundError:  # not made yet: nothing published
            continue
        except Exception as error:  # the network, offline without it in the cache
            print(f"fidopt: FidLab's experiments of {repository} could not be read ({type(error).__name__}): they are not shown.", file=sys.stderr)
            continue
        folder, at = root / "experiments", root.name  # the snapshot's folder is named by its revision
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
    shown = methods()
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
                      "board": board, "applicable": [m for m in shown if applies(m, name) and not protocols(m)]}
        # the board of each protocol prompted methods ran under on it (prompted.py): their lines, never the board's
        prompts = {}
        for p in PROTOCOLS:  # each line with its cases' rows, as a board's: the viewer draws their result images
            ran = tables.load(name, protocol=p)
            prompts[p] = [{"method": method, "machine": machine, **line, "notes": tables.notes(method, name),
                           "rows": {case: {k: row[k] for k in (*ROW, *PROMPTED) if k in row} for case, row in ran[(method, machine)].items()}}
                          for (method, machine), line in tables.board(name, p)
                          if not all("error" in row for row in ran[(method, machine)].values())]
        if any(prompts.values()):
            sets[name]["prompted"] = {p: lines for p, lines in prompts.items() if lines}
        if truth.versions(info):  # the version of the truth its leaderboard ranks
            sets[name]["truth"] = {**info["truth"], "ranked": truth.ranked(info, [row for rows in loaded.values() for row in rows.values()])}
        theirs = folder(name) / LEADERBOARDS  # the challenge's own leaderboards, as it shows them
        if theirs.exists():
            sets[name]["leaderboards"] = json.loads(theirs.read_text())
    boards = {name: dict(track) for name, track in tracks().items()}
    for name, track in boards.items():
        track["board"] = [{"method": method, **line} for method, line in tables.track(name)]
    described = {}  # an app, with what each of its presets says where it is run through one
    for method in shown:
        app, _, preset = split(method)
        info = described.setdefault(app, {**method_info(app), "presets": {}})
        info["open"] = restricted_licence(info) is None
        if preset:
            info["presets"][preset] = method_info(method)
    return finite({
        "version": __version__, "generated": datetime.date.today().isoformat(), "datasets": sets, "tracks": boards,
        "methods": described, "known": known(described),
        "machines": published.machines(),
        "screening": json.loads(common("screening.json").read_text()),
        "tools": json.loads(common("truth_tools.json").read_text()), "thumbs": [], "previews": {}, "edge": [], "scout": [],
        "fidlab": fidlab()})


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


def repositories(cards: dict) -> list:
    """The Hugging Face repositories of the cards' KonfAI apps, each once."""
    return sorted({card["app"].split(":")[0] for card in cards.values() if card["app"]})


def _read(cards: dict, patterns: list, what: str):
    """(repository, its files that match) for each repository of the cards' apps. One that cannot be read is said and
    left out: the network, offline without it in the cache, a repository this account cannot read."""
    for repository in repositories(cards):
        try:
            yield repository, _snapshot(repository, patterns)
        except Exception as error:
            print(f"fidopt: the {what} of the apps of {repository} could not be read ({type(error).__name__}): they are not shown.", file=sys.stderr)


def previews(cards: dict, out: Path) -> dict:
    """The apps that carry a picture of a result, <app>/preview.webp in their repository ("<repository>:<app>"), each
    picture copied to OUT/thumbs/<repository>/<app>.webp; and for each, whether it also carries the picture of what
    that result was made from, <app>/preview_input.webp, copied to <app>.input.webp."""
    found = {}
    for repository, root in _read(cards, ["*/preview.webp", "*/preview_input.webp"], "pictures"):
        for picture in sorted(root.glob("*/preview.webp")):
            (out / "thumbs" / repository).mkdir(parents=True, exist_ok=True)
            shutil.copyfile(picture, out / "thumbs" / repository / f"{picture.parent.name}.webp")
            before = picture.with_name("preview_input.webp")
            if before.exists():
                shutil.copyfile(before, out / "thumbs" / repository / f"{picture.parent.name}.input.webp")
            found[f"{repository}:{picture.parent.name}"] = before.exists()
    return found


def edged(cards: dict) -> list:
    """The apps KonfAI Edge runs in the browser from Hugging Face: one whose folder holds the graph and the manifest
    that konfai-apps bundle --onnx writes, and the presets of IMPACT_REG, which <impact-reg> runs with no graph."""
    found = {card["app"] for card in cards.values() if card["app"].split(":")[0] == IMPACT_REG}
    for repository, root in _read(cards, ["*/manifest.json"], "graphs"):
        found |= {f"{repository}:{p.parent.name}" for p in root.glob("*/manifest.json") if "konfai_edge_manifest" in p.read_text()}
    return sorted(found & {card["app"] for card in cards.values()})


def known(methods: dict) -> dict:
    """The methods a reader knows, one a KonfAI app, a folder that holds its app.json: {address: {"app": the app
    ("<repository>:<App>"), "runs": the app as it is and each of its presets, as the benchmark runs them}}, the address
    being the app's name as a folder's (corpus.slug)."""
    return {slug(app): {"app": app, "runs": [*([] if info.get("presets_only") else [app]), *(f"{app}#{preset}" for preset in info["presets"])]}
            for app, info in methods.items()}


def about(content: dict, key: str) -> dict:
    """What the app of a card of content["known"] says of itself."""
    return content["methods"][content["known"][key]["app"]]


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
        m = about(content, name)
        facts = {"@type": "SoftwareApplication", "name": m["title"], "description": m.get("summary"), "softwareVersion": m.get("version"),
                 "license": m.get("licence") and {"@type": "CreativeWork", "name": m["licence"]}, "sameAs": m.get("source"), "citation": m.get("paper")}
    else:
        return None
    return {"@context": "https://schema.org", **{k: v for k, v in facts.items() if v}, "url": f"{SITE}{route}/"}


def rooted(page: str, root: str, written: set) -> str:
    """A drawn page's links from root, the folder it is written in: a route written plain links to its page
    (#/dataset/NAME/data to dataset/NAME/#data), any other opens the app on it."""
    def address(m):
        route, (parent, _, part) = m[1], m[1].rpartition("/")
        return (f'href="{root}{route}/"' if route in written else f'href="{root}{parent}/#{part}"' if parent in written and part in PARTS
                else f'href="{root}#/{route}"')
    page = re.sub(r'href="#/([^"]*)"', address, page)
    page = page.replace('src="thumbs/', f'src="{root}thumbs/')
    # a favorite, a challenge ticked to compare and a search by name are kept by the app's script, which a plain page has not
    return re.sub(r'<button class="star".*?</button>|<(button|label|p|aside)\b[^>]*\bdata-script\b.*?</\1>', "", page, flags=re.S)


def plain(template: Template, content: dict, route: str, page: str, root: str, written: set) -> str:
    """A drawn page set in web/page.html, its links from root (rooted). Named by its own heading and lede; a page that
    is no route of written (404.html) has no address of its own, nor Markdown beside it."""
    page = rooted(page, root, written)
    ld, (title, what) = described(content, route), PLAIN.get(route, ("", ""))
    data = json.dumps(ld).replace("</", "<\\/")  # outside the f-string: Python 3.11 refuses a backslash in one
    head = (f'<link rel="canonical" href="{SITE}{route}/">\n<link rel="alternate" type="text/markdown" href="index.md">\n'
            if route in written else "") + (
        f'<script type="application/ld+json">{data}</script>\n' if ld else "")
    return template.substitute(title=said(r"<h1>(.*?)</h1>", page) or title, description=said(r'<p class="lede">(.*?)</p>', page) or what,
                               root=root, head=head, app=f"{root}#/{route if route in written else ''}", version=content["version"],
                               generated=content["generated"], main=page)


def plain_markdown(content: dict, route: str, page: str, written: set) -> str:
    """A plain page in Markdown, from its address, and where its HTML and the rest are."""
    url = f"{SITE}{route}/"
    return (as_markdown.markdown(rooted(page, "../" * (route.count("/") + 1), written), url)
            + f"\n---\n\nThis page in HTML: {url}. Every page: {SITE}llms.txt. fidopt {content['version']}, generated on {content['generated']}.\n")


MISSING = (f"# Nothing here\n\nNo page of fidopt is at this address. Every page is listed in [llms.txt]({SITE}llms.txt) and "
           f"[the sitemap]({SITE}sitemap.xml); the documentation is at {DOCS}, the home page at {SITE}.\n")


def listed(content: dict) -> list:
    """[(heading, [(title, address, what it is)])], an address a route or a whole URL: the plain pages and the public
    ways to run a method, as index.html lists them where no script runs and llms.txt for agents."""
    run = [("konfai-apps", "https://pypi.org/project/konfai-apps/", "The command line that runs a method's KonfAI app: "
            "`pip install konfai-apps`, then the `konfai-apps infer` command on the method's page."),
           ("fidopt", "https://pypi.org/project/fidopt/", "The benchmark's own command line: `pip install fidopt`, then "
            f"`fidopt score` to score your method on a dataset's development cases ({DOCS}evaluate.html).")]
    run += [(repo, f"https://huggingface.co/{repo}", "KonfAI apps of the methods here.") for repo in repositories(content["known"])]
    docs = [("The documentation", DOCS, "How to evaluate a method, add a method or a dataset and correct a reference; the "
             "protocol, the run contract and every command."), ("Its llms.txt", f"{DOCS}llms.txt", "Every page of the documentation."),
            ("The fidopt CLI", f"{DOCS}commands", "Every command of `fidopt` and its options.")]
    # llmstxt.org's shape, as agentready.org reads it: a Docs section, then an API one
    apis = [("The fidopt API", f"{SITE}{api.ROOT}/index.json", "The leaderboards, datasets and methods as JSON, read-only "
             f"and with no key ({DOCS}api)."), ("Its OpenAPI description", f"{SITE}openapi.json", "OpenAPI 3.1: every operation, "
             "its parameters and the JSON Schema of what it returns."),
            ("Its catalogue", f"{SITE}.well-known/api-catalog", "RFC 9727: the API, its description and its documentation.")]
    return [("The benchmark", [(title, route, what) for route, (title, what) in PLAIN.items()]), ("Docs", docs), ("API", apis), ("Run a method", run),
            ("Leaderboards", [(t["title"], f"{t.get('task') or 'registration'}/{k}", f"{(t.get('task') or 'registration').capitalize()} leaderboard.")
                              for k, t in content["tracks"].items()]),
            ("Methods", [(m["title"], f"method/{k}", m["summary"]) for k in content["known"] for m in [about(content, k)]]),
            ("Datasets", [(d["title"], f"dataset/{k}", d["description"]) for k, d in content["datasets"].items()])]


def summary(content: dict) -> str:
    """What fidopt is, in a sentence."""
    return (f"A frictionless research exchange for biomedical image registration, segmentation and synthesis: {len(content['datasets'])} datasets, "
            "with the same test cases, the same scoring and the same rules for every method, classical or learned.")


# When an agent reaches for fidopt, and how (llms.txt)
USES = ["Which method to use for a registration, segmentation or synthesis problem: a leaderboard ranks the methods on one "
        "task, setting, pair of modalities and region, on test cases they never saw.",
        "How well a published method does on a dataset, with every score's method version, machine and date, and what it "
        "is checked against.",
        "A test set for biomedical images: each dataset's licence, its source and who made its annotations.",
        "How to run a method at the benchmark's settings: each method's page gives the `konfai-apps infer` command of its KonfAI app.",
        "How a method of your own compares with the published ones: `pip install fidopt`, score it on a dataset's "
        f"development cases, then read the leaderboard ({DOCS}evaluate.html)."]
HOW = (f"Every page is plain HTML, and Markdown for a request with `Accept: text/markdown` (or at `index.md` beside "
       f"it). The same data is JSON in the API, {SITE}{api.ROOT}/index.json, described by {SITE}openapi.json (OpenAPI "
       f"3.1) and named by {SITE}.well-known/api-catalog. Start from a task's page, {SITE}registration/, "
       f"{SITE}segmentation/ or {SITE}synthesis/, or "
       f"{SITE}llms-full.txt, which names every leaderboard, method and dataset. The pages need no key or "
       f"account; the data behind them is on Hugging Face, https://huggingface.co/datasets/fideus-labs/fidopt.")
WHEN = ("Use it to find the method that does best on a kind of problem (a leaderboard ranks one task, setting, pair of "
        "modalities and region), to read a method's scores on a dataset with what they are checked against, to find a test "
        "set with its licence and who made its annotations, or to run a method at the benchmark's settings with its KonfAI app.")


def index(content: dict, sections: list, top: int = 1) -> str:
    """index.html's list of the plain pages, read where no script runs (the app draws over it), its heading at level
    top: under the home page's own title (2), or alone (1, index.md)."""
    items = lambda rows: "".join(f'<li><a href="{html.escape(a if a.startswith("https:") else a + "/")}">{html.escape(t)}</a>: '
                                 f'{html.escape(w)}</li>' for t, a, w in rows)
    return (f'<div class="wrap static"><h{top}>{"fidopt" if top == 1 else "Every page"}</h{top}><p>{html.escape(summary(content))}</p><p>{html.escape(WHEN)}</p>'
            f'<p>Every page below is plain HTML; for agents, <a href="llms.txt">llms.txt</a> lists the key ones, '
            f'<a href="llms-full.txt">llms-full.txt</a> all of them.</p>'
            + "".join(f'<section><h{top + 1}>{html.escape(h)}</h{top + 1}><ul class="plain">{items(rows)}</ul></section>' for h, rows in sections)
            + "</div>")


def llms(content: dict, sections: list, full: bool) -> str:
    """llms.txt (llmstxt.org): what the benchmark is, when to use it, and its key pages, each with what it is; llms-full.txt:
    every plain page, each leaderboard, method and dataset."""
    rows = lambda h, rows: f"\n## {h}\n\n" + "".join(f"- [{t}]({a if a.startswith('https:') else SITE + a + '/'}): {w}\n" for t, a, w in rows)
    every = [("Every page", f"{SITE}llms-full.txt", "This list with each leaderboard, method and dataset, and what it is.")]
    return (f"# fidopt\n\n> {summary(content)}\n\n{WHEN} Every page below is plain HTML; {SITE} is the same data as an "
            f"interactive app. The results are a preview, generated on {content['generated']} by fidopt {content['version']}: "
            f"they can still change.\n\n## When to use\n\nReach for fidopt to answer:\n\n" + "".join(f"- {u}\n" for u in USES)
            + f"\n## How to use\n\n{HOW}\n"
            + "".join(rows(h, r) for h, r in (sections if full else sections[:3])) + ("" if full else rows("Optional", every)))


def fetched(path: str, digest: str) -> bytes:
    """A file of VENDOR checked against its digest: one of web/ as it is, one of cdn.jsdelivr.net kept in the user's
    cache once fetched."""
    if not path.startswith("npm/"):
        if hashlib.sha256(body := (WEB / path).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{path}: not the file its digest names")
        return body
    kept = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "fidopt" / "npm" / digest
    body = kept.read_bytes() if kept.exists() else b""
    if hashlib.sha256(body).hexdigest() != digest:  # not kept yet, or kept in part
        body = urllib.request.urlopen(f"https://cdn.jsdelivr.net/{path}", timeout=120).read()
        if hashlib.sha256(body).hexdigest() != digest:
            raise SystemExit(f"{path}: not the file its digest names")
        kept.parent.mkdir(parents=True, exist_ok=True)
        (part := kept.with_suffix(f".{os.getpid()}")).write_bytes(body)  # its own: two builds may fetch it at once
        part.replace(kept)
    return body


def served(path: str) -> str:
    """Where a file of jsdelivr is served here: npm/@scope/name@1.0/+esm at npm/-scope/name-1.0/esm.js (.js: its type)."""
    return re.sub(r"/\+esm$", "/esm.js", path).replace("@", "-")


def vendor(out: Path) -> None:
    """OUT/npm/ and OUT/edge/: the libraries and fonts of VENDOR, a module's imports of the others to where they are served."""
    for top in {path.split("/")[0] for path in VENDOR}:
        shutil.rmtree(out / top, ignore_errors=True)
    for path, digest in VENDOR.items():
        body = fetched(path, digest)
        if path.endswith("/+esm"):
            body = re.sub(rb'"/(npm/[^"]+)"', lambda m: f'"/{served(m[1].decode())}"'.encode(), body)
        (target := out / served(path)).parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)


def headers(page: str) -> str:
    """_headers: the immutable files kept for good, and on every address the headers of safety, CSP among them."""
    inline = " ".join(f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'"
                      for s in re.findall(r"<script>(.*?)</script>", page, flags=re.S))
    return ("".join(f"/{kind}\n  Cache-Control: public, max-age=31536000, immutable\n" for kind in ("data.*", "screening.*", "leaderboards.*", "app.*", "npm/*"))
            # the API: read from anywhere (CORS), kept a few minutes; its catalogue's media type is the Worker's (RFC 9727)
            + "/api/*\n  Access-Control-Allow-Origin: *\n  Cache-Control: public, max-age=300\n"  # every version, and catalog.json
            + "/openapi.json\n  Access-Control-Allow-Origin: *\n  Content-Type: application/openapi+json\n"
            + '/\n  Link: </.well-known/api-catalog>; rel="api-catalog", </openapi.json>; rel="service-desc"; type="application/openapi+json"\n'
            + "/*\n  Strict-Transport-Security: max-age=31536000; includeSubDomains\n  X-Content-Type-Options: nosniff\n"
            "  Referrer-Policy: strict-origin-when-cross-origin\n  Permissions-Policy: camera=(), microphone=(), geolocation=()\n"
            f"  Content-Security-Policy: {CSP.format(inline=inline)}\n")


def build(out: Path, assist: str | None = None) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    content = data()
    (out / "thumbs").mkdir(exist_ok=True)
    for name in content["datasets"]:
        if (found := folder(name) / "thumb.webp").exists():
            shutil.copyfile(found, out / "thumbs" / f"{name}.webp")  # its content: the cache's file is read-only, a build is run again
            content["thumbs"].append(name)
    content["previews"] = previews(content["known"], out)
    content["edge"] = edged(content["known"])
    content["assist"] = assist  # the prompted method the host draws with on the workbench (assist.py), when it has one
    # the Hugging Face OAuth app a reader signs in with to open a correction as a pull request (web/scout.js): a client
    # id is public; without one, the page says how to open it on Hugging Face by hand
    content["hf_client"] = os.environ.get("FIDOPT_HF_CLIENT_ID", "")
    if SCOUT:  # without a report, no page names Scout (web/scout.js)
        content["scout"] = inspections(out)
    text, sections = json.dumps(content, separators=(",", ":")), listed(content)
    script = "\n".join((WEB / name).read_text() for name in SCRIPTS)
    for former in [*out.glob("data.*.json"), *out.glob("screening.*.json"), *out.glob("leaderboards.*.json"), *out.glob("app.*.js")]:  # a former build's
        former.unlink()
    # named by their content, kept by the browser for good (_headers): a reader who comes back fetches none again. The
    # screening, a third of the data that the datasets page alone shows, and the rows of the challenges' own leaderboards,
    # which a dataset's page alone shows, come after the rest (app.js)
    named = lambda kind, body, suffix: f"{kind}.{hashlib.sha256(body.encode()).hexdigest()[:12]}.{suffix}"
    screening = json.dumps(content["screening"], separators=(",", ":"))
    theirs = {n: s["leaderboards"] for n, s in content["datasets"].items() if s.get("leaderboards")}
    boards = json.dumps({n: [b["rows"] for b in each] for n, each in theirs.items()}, separators=(",", ":"))
    files = {"screening": named("screening", screening, "json"), "leaderboards": named("leaderboards", boards, "json")}
    datasets = {n: {**s, "leaderboards": [{k: v for k, v in b.items() if k != "rows"} for b in theirs[n]]} if n in theirs else s
                for n, s in content["datasets"].items()}
    light = json.dumps({**content, "datasets": datasets, **{k: files[k] for k in ("screening", "leaderboards")}}, separators=(",", ":"))
    files |= {"__DATAFILE__": named("data", light, "json"), "__APPFILE__": named("app", script, "js")}
    for name, body in ((files["screening"], screening), (files["leaderboards"], boards), (files["__DATAFILE__"], light), (files["__APPFILE__"], script)):
        (out / name).write_text(body)
    written = [a for _, rows in sections for _, a, _ in rows if not a.startswith("https:")]  # the routes listed, written plain
    pages, template = drawn(text, ["home", *written, "missing"]), Template((WEB / "page.html").read_text())
    # home drawn in the page, so that it shows before the data comes; the plain pages listed where no script runs
    page = (WEB / "index.html").read_text().replace("/*STYLE*/", (WEB / "style.css").read_text())
    page = page.replace("__INDEX__", pages["home"] + f"<noscript>{index(content, sections, 2)}</noscript>")
    for key in ("__DATAFILE__", "__APPFILE__"):
        page = page.replace(key, files[key])
    (out / "index.html").write_text(page)
    (out / "_headers").write_text(headers(page))
    vendor(out)
    for kind in (*PLAIN, "dataset", "method"):  # a page that has left leaves nothing behind
        shutil.rmtree(out / kind, ignore_errors=True)
    for route in written:
        (out / route).mkdir(parents=True, exist_ok=True)
        (out / route / "index.html").write_text(plain(template, content, route, pages[route], "../" * (route.count("/") + 1), set(written)))
        (out / route / "index.md").write_text(plain_markdown(content, route, pages[route], set(written)))
    (out / "404.html").write_text(plain(template, content, "missing", pages["missing"], "/", set(written)))
    (out / "404.md").write_text(MISSING)
    (out / "index.md").write_text(as_markdown.markdown(index(content, sections), SITE) + f"\n---\n\n{HOW}\n")
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"<url><loc>{SITE}{r}</loc><lastmod>{content['generated']}</lastmod></url>\n"
                                               for r in ["", *(f"{r}/" for r in written)]) + "</urlset>\n")
    (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\n\nSitemap: {SITE}sitemap.xml\n")
    for name, full in (("llms.txt", False), ("llms-full.txt", True)):
        (out / name).write_text(llms(content, sections, full))
    for name in ("style.css", "logo.svg", "logo-light.svg", "logo-dark.svg", "og.png"):
        shutil.copy(WEB / name, out / name)
    shutil.rmtree(out / api.ROOT, ignore_errors=True)  # a resource that has left leaves nothing behind
    for path, body in api.files(content, SITE, DOCS).items():
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        (out / path).write_text(json.dumps(body, ensure_ascii=False, separators=(",", ":")))
    (out / "openapi.json").write_text(json.dumps(api.spec(SITE, DOCS), ensure_ascii=False, indent=1))
    (out / "api" / "catalog.json").write_text(json.dumps(api.catalog(SITE, DOCS), indent=1))  # at /.well-known/api-catalog
    return out / "index.html"
