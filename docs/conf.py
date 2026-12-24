"""Sphinx configuration: the Markdown files of the repository, rendered as they are."""
import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))  # the commands page documents this checkout's command line

from fidopt import __version__ as release

project = "fidopt"
author = "Fideus Labs"
copyright = "2026, Fideus Labs"

extensions = ["myst_parser"]
html_baseurl = "https://docs.fidopt.io/"  # served without .html (cloudflare.config.ts)
html_extra_path = ["robots.txt", "_headers"]  # _headers: the headers of safety, as fidopt.io's
myst_enable_extensions = ["colon_fence", "html_image"]
myst_heading_anchors = 3
exclude_patterns = ["_build"]
smartquotes = False  # an option's two hyphens and a JSON example's quotes stay as written
# the README opens with an HTML title and links to files of the repository, which the rendered pages do not hold
suppress_warnings = ["myst.xref_missing", "myst.header"]

html_theme = "shibuya"
templates_path = ["_templates"]  # partials: extra-head.html, the links for agents; webfonts.html, in place of the theme's, which loads its font from another host
html_static_path = ["../fidopt/web/logo-light.svg", "../fidopt/web/logo-dark.svg"]  # the logo with its name, for each theme
html_title = project
html_favicon = "../fidopt/web/logo.svg"
html_theme_options = {
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "accent_color": "blue",  # Fideus Labs blue, as fidopt.io
    "github_url": "https://github.com/fideus-labs/fidopt",
    "nav_links": [
        {"title": "Guides", "children": [
            {"title": "Choose a method", "url": "read", "summary": "Read a leaderboard, look at a result, run a method on your images"},
            {"title": "Evaluate your method", "url": "evaluate", "summary": "Development cases, scores, the boards"},
            {"title": "Add a method", "url": "add-method", "summary": "A KonfAI app, and what its app.json says"},
            {"title": "Add a dataset", "url": "add-dataset", "summary": "The descriptor, the build, the pull request"},
            {"title": "Correct a reference", "url": "review", "summary": "Send a corrected file, or say what is wrong"},
        ]},
        {"title": "Reference", "children": [
            {"title": "Protocol", "url": "protocol", "summary": "The rules behind every number"},
            {"title": "The run contract", "url": "contract", "summary": "What an app is given and returns"},
            {"title": "What each file says", "url": "files", "summary": "Every key of a descriptor, an app.json and the rest"},
            {"title": "Commands", "url": "commands", "summary": "Every command and its options"},
            {"title": "The site's data", "url": "api", "summary": "The boards as JSON, for a program"},
            {"title": "Environment variables", "url": "environment", "summary": "Where fidopt reads and writes"},
            {"title": "Result images", "url": "results-format", "summary": "The stores the site's viewer reads"},
            {"title": "Skills", "url": "skills", "summary": "For Claude Code, Codex or another agent"},
        ]},
        {"title": "Leaderboards", "url": "https://fidopt.io", "external": True},
    ],
}

# The commands page, in the order a reader meets them. A command the parser gains must be given its group here.
COMMANDS = {
    "The corpus": ["datasets", "catalog", "get", "build", "draw", "verify", "lint"],
    "Methods": ["setup", "check", "run", "score"],
    "Boards": ["table", "publish", "site"],
    "References": ["corrections", "truth"],
}


def cell(text: str) -> str:
    """A help text as one cell of a Markdown table."""
    return text.replace("|", "\\|").replace("<", "&lt;").replace("\n", " ")


def commands() -> str:
    """Every command of the parser as Markdown: what it does, its usage, its arguments."""
    os.environ.update(COLUMNS="80")  # one width
    from fidopt.cli import arguments
    listed = next(a for a in arguments()._actions if isinstance(a, argparse._SubParsersAction))
    assert sorted(sum(COMMANDS.values(), [])) == sorted(listed.choices), "COMMANDS does not list the parser's commands"
    said = {a.dest: a.help for a in listed._choices_actions}
    out = []
    for group, names in COMMANDS.items():
        out.append(f"## {group}")
        for name in names:
            parser, form = listed.choices[name], listed.choices[name]._get_formatter()
            rows = [f"| `{form._format_action_invocation(a)}` | {cell(form._expand_help(a)) if a.help else ''} |"
                    for a in parser._actions if not isinstance(a, argparse._HelpAction) and a.help is not argparse.SUPPRESS]
            out += [f"### fidopt {name}", cell(said[name]), f"```text\n{parser.format_usage().strip()}\n```",
                    "\n".join(["| Argument | What it is |", "|---|---|", *rows])]
    return "\n\n".join(out) + "\n"


def files() -> str:
    """Every JSON file people write, as a table of its keys (fidopt/contract.json)."""
    defs = json.loads((ROOT / "fidopt" / "contract.json").read_text())["$defs"]
    shown = set()  # what is described once ($ref) has its keys under the first key that takes it

    def rows(spec: dict, path: str = "") -> list[str]:
        shared = defs[spec["$ref"].rpartition("/")[2]].get("properties", {}) if "$ref" in spec else {}
        out = []
        for key, value in {**spec.get("properties", {}), **shared}.items():
            if value is True:  # KonfAI's own
                continue
            values = (defs[value["$ref"].rpartition("/")[2]] if "$ref" in value else value.get("items", {}) if value.get("type") == "array" else value)
            choice = " One of " + ", ".join(f"`{v}`" for v in values["enum"]) + "." if len(values.get("enum", [])) > 1 else ""
            needed = " **Required.**" if key in spec.get("required", ()) else ""
            inner = "properties" in value or ("$ref" in value and value["$ref"] not in shown)
            shown.add(value.get("$ref"))
            out += [f"| `{path}{key}` | {value.get('description', '').replace('|', chr(92) + '|')}{choice}{needed} |", *(rows(value, f"{path}{key}.") if inner else [])]
        return out
    out = []
    for name in ("dataset", "app", "preset", "license", "machine", "note", "leaderboard"):
        out.append(f"## {defs[name]['description'].rstrip('.')}\n\n" + "\n".join(["| Key | What it says |", "|---|---|", *rows(defs[name])]))
        if name == "app":
            out.append("Beside these, an `app.json` holds KonfAI's own keys, " + ", ".join(f"`{k}`" for k, v in defs["app"]["properties"].items() if v is True)
                       + ": [its documentation](https://konfai.readthedocs.io) says what they are.")
    return "\n\n".join(out) + "\n"


WRITTEN = {"commands": commands, "files": files}  # the pages that end with what the code says


def whole(name: str) -> str:
    """A page's Markdown with what it takes from elsewhere written in: the files it includes, the commands."""
    def included(found):
        text, options = (ROOT / "docs" / found[1]).read_text(), dict(re.findall(r"^:([\w-]+): *(.*)$", found[2], re.M))
        return text.split(options["start-after"], 1)[1] if "start-after" in options else text
    text = re.sub(r"```\{include\} (\S+)\n((?::.*\n)*)```", included, (ROOT / "docs" / f"{name}.md").read_text())
    return text + "\n" + WRITTEN[name]() if name in WRITTEN else text


def served(name):
    """Where a page is served: without .html (cloudflare.config.ts)."""
    return html_baseurl + ("" if name == "index" else name)


def for_agents(app, error):
    """sitemap.xml and llms.txt (llmstxt.org) of the pages built, each in llms.txt with its summary in the menu, or its
    first sentence."""
    if error or app.builder.name != "html":
        return
    pages = sorted(app.env.found_docs, key=lambda name: (name != "index", name))
    said = {c["url"]: c["summary"] + "." for group in html_theme_options["nav_links"] for c in group.get("children", [])}
    first = lambda name: said.get(name) or next((p.astext().replace("\n", " ").split(". ")[0].rstrip(".") + "."
                               for p in app.env.get_doctree(name).findall(lambda n: n.tagname == "paragraph" and n.parent.tagname != "entry")), "")
    out = Path(app.outdir)
    for name in pages:  # the Markdown each page links (extra-head.html)
        (out / "_sources" / f"{name}.md.txt").write_text(whole(name))
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"<url><loc>{served(name)}</loc></url>\n" for name in pages) + "</urlset>\n")
    (out / "llms.txt").write_text(f"# fidopt documentation\n\n> {first('index')}\n\nThe leaderboards: https://fidopt.io (its llms.txt: "
                                  "https://fidopt.io/llms.txt).\n\n## Pages\n\n"
                                  + "".join(f"- [{app.env.titles[name].astext()}]({served(name)}): {first(name)}\n" for name in pages))


def heads(app, name, template, context, doctree):
    """A page's canonical address is the one it is served at, as in sitemap.xml."""
    context["pageurl"] = served(name)


def setup(app):
    app.connect("source-read", lambda app, name, source: name in WRITTEN and source.__setitem__(0, source[0] + "\n" + WRITTEN[name]()))
    app.connect("html-page-context", heads)
    app.connect("build-finished", for_agents)
