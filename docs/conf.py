"""Sphinx configuration: the Markdown files of the repository, rendered as they are."""
import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))  # the commands page documents this checkout's command line

project = "fidopt"
author = "Fideus Labs"
copyright = "2026, Fideus Labs"
release = re.search(r'__version__ = "(.*)"', (ROOT / "fidopt" / "__init__.py").read_text()).group(1)

extensions = ["myst_parser"]
html_baseurl = "https://docs.fidopt.io/"  # served without .html (wrangler.jsonc)
html_extra_path = ["robots.txt", "_headers"]  # _headers: the headers of safety, as fidopt.io's
myst_enable_extensions = ["colon_fence", "html_image"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "scout.md"]  # KonfAI Scout's page, built once Scout is out (SCOUT, fidopt/__init__.py)
smartquotes = False  # an option's two hyphens and a JSON example's quotes stay as written
# the README opens with an HTML title and links to files of the repository, which the rendered pages do not hold
suppress_warnings = ["myst.xref_missing", "myst.header"]

html_theme = "shibuya"
templates_path = ["_templates"]  # partials/extra-head.html: the links for agents
html_static_path = ["../fidopt/web/logo-light.svg", "../fidopt/web/logo-dark.svg"]  # the logo with its name, for each theme
html_title = project
html_theme_options = {
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
    "accent_color": "blue",  # Fideus Labs blue, as fidopt.io
    "github_url": "https://github.com/fideus-labs/fidopt",
    "nav_links": [
        {"title": "Guides", "children": [
            {"title": "Evaluate your method", "url": "evaluate", "summary": "Development cases, scores, a test line"},
            {"title": "Add a method", "url": "add-method", "summary": "A KonfAI app, and what its app.json says"},
            {"title": "Add a dataset", "url": "add-dataset", "summary": "The descriptor, the build, the pull request"},
            {"title": "Correct a reference", "url": "review", "summary": "A correction, from its pull request to a new version"},
        ]},
        {"title": "Reference", "children": [
            {"title": "Protocol", "url": "protocol", "summary": "The rules behind every number"},
            {"title": "The run contract", "url": "contract", "summary": "What an app is given and returns"},
            {"title": "Commands", "url": "commands", "summary": "Every command and its options"},
            {"title": "Environment variables", "url": "environment", "summary": "Where fidopt reads and writes"},
            {"title": "Result images", "url": "results-format", "summary": "The stores the site's viewer reads"},
            {"title": "Skills", "url": "skills", "summary": "For Claude Code, Codex or another agent"},
        ]},
        {"title": "Leaderboards", "url": "https://fidopt.io", "external": True},
    ],
}

# The commands page, in the order a reader meets them. A command the parser gains must be given its group here.
COMMANDS = {
    "The corpus": ["datasets", "get", "build", "draw", "verify", "lint"],
    "Methods": ["setup", "check", "run", "tune", "score"],
    "Boards": ["table", "publish", "site"],
    "References": ["corrections", "truth"],
}


def cell(text: str) -> str:
    """A help text as one cell of a Markdown table."""
    return text.replace("|", "\\|").replace("<", "&lt;").replace("\n", " ")


def commands() -> str:
    """Every command of the parser as Markdown: what it does, its usage, its arguments."""
    os.environ.update(FIDOPT_MACHINE="this machine's hostname", COLUMNS="80")  # no builder's name, one width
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


def served(name):
    """Where a page is served: without .html (wrangler.jsonc)."""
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
    (out / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                                     + "".join(f"<url><loc>{served(name)}</loc></url>\n" for name in pages) + "</urlset>\n")
    (out / "llms.txt").write_text(f"# fidopt documentation\n\n> {first('index')}\n\nThe leaderboards: https://fidopt.io (its llms.txt: "
                                  "https://fidopt.io/llms.txt).\n\n## Pages\n\n"
                                  + "".join(f"- [{app.env.titles[name].astext()}]({served(name)}): {first(name)}\n" for name in pages))


def heads(app, name, template, context, doctree):
    """A page's canonical address is the one it is served at, as in sitemap.xml."""
    context["pageurl"] = served(name)


def setup(app):
    app.connect("source-read", lambda app, name, source: name == "commands" and source.__setitem__(0, source[0] + "\n" + commands()))
    app.connect("html-page-context", heads)
    app.connect("build-finished", for_agents)
