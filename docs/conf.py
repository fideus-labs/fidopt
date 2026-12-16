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
myst_enable_extensions = ["colon_fence", "html_image"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "scout.md"]  # KonfAI Scout's page, built once Scout is out (SCOUT, fidopt/__init__.py)
smartquotes = False  # an option's two hyphens and a JSON example's quotes stay as written
# the README opens with an HTML title and links to files of the repository, which the rendered pages do not hold
suppress_warnings = ["myst.xref_missing", "myst.header"]

html_theme = "shibuya"
html_static_path = ["../fidopt/web/logo-light.svg", "../fidopt/web/logo-dark.svg"]  # the logo with its name, for each theme
html_title = project
html_theme_options = {
    "light_logo": "_static/logo-light.svg",
    "dark_logo": "_static/logo-dark.svg",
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
        ]},
        {"title": "Leaderboards", "url": "https://fidopt.io", "external": True},
    ],
}

# The commands page, in the order a reader meets them. A command the parser gains must be given its group here.
COMMANDS = {
    "The corpus": ["datasets", "get", "build", "draw", "verify", "lint"],
    "Methods": ["check", "run", "tune", "score"],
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


def setup(app):
    app.connect("source-read", lambda app, name, source: name == "commands" and source.__setitem__(0, source[0] + "\n" + commands()))
