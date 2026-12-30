"""Sphinx configuration: the Markdown files of the repository, rendered as they are."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))  # the commands page documents this checkout's command line

from fidopt import __version__ as release

project = "fidopt"
author = "Fideus Labs"
copyright = "2026, Fideus Labs"

extensions = ["myst_parser"]
html_baseurl = "https://docs.fidopt.io/"  # served without .html (cloudflare.config.ts)
html_extra_path = ["robots.txt", "_headers", "skill.md"]  # _headers: the headers of safety, as fidopt.io's; skill.md: fidopt for an agent
myst_enable_extensions = ["colon_fence", "html_image"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "skill.md"]  # skill.md is served as it is, no page
smartquotes = False  # an option's two hyphens and a JSON example's quotes stay as written
# the README opens with an HTML title and links to files of the repository, which the rendered pages do not hold
suppress_warnings = ["myst.xref_missing", "myst.header"]

html_theme = "shibuya"
templates_path = ["_templates"]  # partials: extra-head.html and banner.html, the links for agents; webfonts.html, in place of the theme's, which loads its font from another host
html_static_path = ["../fidopt/web/logo-light.svg", "../fidopt/web/logo-dark.svg"]  # the logo with its name, for each theme
html_title = project
html_favicon = "../fidopt/web/logo.svg"
html_theme_options = {
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "accent_color": "blue",  # Fideus Labs blue, as fidopt.io
    "github_url": "https://github.com/fideus-labs/fidopt",
    "nav_links": [
        {"title": "Leaderboards", "url": "https://fidopt.io", "external": True},
        {"title": "Privacy", "url": "https://fidopt.io/privacy/", "external": True},  # these pages are measured too
    ],
}

# The commands page, in the order a reader meets them. A command the parser gains must be given its group here.
COMMANDS = {
    "The corpus": ["datasets", "catalog", "get", "build", "draw", "verify", "lint"],
    "Methods": ["setup", "check", "run", "score"],
    "Boards": ["table", "publish", "site"],
    "References": ["corrections", "truth", "scout"],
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


# What llms.txt says of a page that opens on commands or a table, where the others give their first sentence.
SAID = {
    "evaluate": "Development cases, scores, the boards.",
    "add-method": "A KonfAI app, and what its app.json says.",
    "add-dataset": "The descriptor, the build, the pull request.",
    "review": "Send a corrected file, or say what is wrong.",
    "commands": "Every command and its options.",
    "environment": "Where fidopt reads and writes.",
}


def portable(name):
    """A page's Markdown for a reader away from the site: whole, each link to another page the address of its Markdown,
    without what only Sphinx reads (the menu's lists, the target of a link)."""
    text = re.sub(r"^```\{toctree\}.*?^```\n|^\([\w-]+\)=\n", "", whole(name), flags=re.M | re.S)
    return re.sub(r"\]\((?!\w+:)(?:[\w./-]*/)?([\w-]+\.md(?:#[^)]*)?)\)", rf"]({html_baseurl}\1)", text).strip() + "\n"


def for_agents(app, error):
    """What an agent reads: each page's Markdown at its address with .md, all of them in llms-full.txt, their list, each
    with its line of SAID or its first sentence, in llms.txt (llmstxt.org), and the index of skill.md (agentskills.io), which worker.mjs serves under /.well-known/; and sitemap.xml."""
    if error or app.builder.name != "html":
        return
    pages = sorted(app.env.found_docs, key=lambda name: (name != "index", name))
    first = lambda name: SAID.get(name) or next((p.astext().replace("\n", " ").split(". ")[0].rstrip(".") + "."
                               for p in app.env.get_doctree(name).findall(lambda n: n.tagname == "paragraph" and n.parent.tagname != "entry")), "")
    out = Path(app.outdir)
    text = {name: portable(name) for name in pages}
    for name in pages:
        page = f"> Every page of this documentation, in Markdown: [llms.txt]({html_baseurl}llms.txt). This page in HTML: {served(name)}\n\n{text[name]}"
        (out / f"{name}.md").write_text(page)
        (out / "_sources" / f"{name}.md.txt").write_text(page)  # what the theme's "Copy page" copies
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"<url><loc>{served(name)}</loc></url>\n" for name in pages) + "</urlset>\n")
    head = f"# fidopt documentation\n\n> {first('index')}\n\n"
    # addresses, not links: a list's links are its pages
    (out / "llms.txt").write_text(f"{head}The leaderboards: https://fidopt.io (its llms.txt: https://fidopt.io/llms.txt). For agents: every page below in "
                                  f"one file, {html_baseurl}llms-full.txt; what fidopt does and when to use it, as a skill, {html_baseurl}skill.md; "
                                  f"these pages to search and read over MCP, {html_baseurl}mcp.\n\n## Pages\n\n"
                                  + "".join(f"- [{app.env.titles[name].astext()}]({html_baseurl}{name}.md): {first(name)}\n" for name in pages))
    # worker.mjs searches it: a page opens with a rule and the line of its address
    (out / "llms-full.txt").write_text(head + "\n".join(f"---\n\nSource: {html_baseurl}{name}.md\n\n{text[name]}" for name in pages))
    skill = (ROOT / "docs/skill.md").read_text()
    front = yaml.safe_load(skill.split("---\n")[1])
    (out / "agent-skills.json").write_text(json.dumps({"$schema": "https://schemas.agentskills.io/discovery/0.2.0/schema.json", "skills": [
        {"name": front["name"], "type": "skill-md", "description": front["description"], "url": "/skill.md",
         "digest": f"sha256:{hashlib.sha256((out / 'skill.md').read_bytes()).hexdigest()}"}]}, indent=1))


def heads(app, name, template, context, doctree):
    """A page's canonical address is the one it is served at, as in sitemap.xml."""
    context["pageurl"] = served(name)


def setup(app):
    app.connect("source-read", lambda app, name, source: name in WRITTEN and source.__setitem__(0, source[0] + "\n" + WRITTEN[name]()))
    app.connect("html-page-context", heads)
    app.connect("build-finished", for_agents)
