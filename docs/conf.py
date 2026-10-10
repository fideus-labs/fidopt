"""Sphinx configuration: the Markdown files of the repository, rendered as they are."""
import re
from pathlib import Path

project = "ImagingBenchmarks"
author = "Fideus Labs"
copyright = "2026, Fideus Labs"
release = re.search(r'__version__ = "(.*)"', (Path(__file__).parents[1] / "imbench" / "__init__.py").read_text()).group(1)

extensions = ["myst_parser"]
myst_enable_extensions = ["colon_fence", "html_image"]
myst_heading_anchors = 3
exclude_patterns = ["_build"]
# the README opens with an HTML title and links to files of the repository, which the rendered pages do not hold yet
suppress_warnings = ["myst.xref_missing", "myst.header"]

html_theme = "shibuya"
html_logo = "logo.svg"
html_title = project
html_theme_options = {
    "github_url": "https://github.com/fideus-labs/ImagingBenchmarks",
    "nav_links": [
        {"title": "Protocol", "url": "protocol"},
        {"title": "Contributing", "url": "contributing"},
        {"title": "Roadmap", "url": "roadmap"},
    ],
}
