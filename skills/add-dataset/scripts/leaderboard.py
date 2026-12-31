"""A challenge's public leaderboard, as the challenge shows it, into the dataset's leaderboards.json: what the site
shows under "The challenge's leaderboard". Read without an account.

    python leaderboard.py DATASET URL [URL ...]    each URL a leaderboard page; written to $FIDOPT_DATASETS/DATASET

A Grand Challenge leaderboard (https://<challenge>.grand-challenge.org/evaluation/<phase>/leaderboard/) is read from
the page's own table: its title, its columns and every row, a cell as the page shows it (a link kept with its text).
The file's boards replace those of the same address; a board of another kind (a paper's table, written by hand in the
same form) is kept.
"""
import datetime
import json
import os
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter, Retry

PAGE = 100  # rows a request


class Cells(HTMLParser):
    """The text of an HTML fragment, its whitespace folded, and the first link it holds."""

    def __init__(self):
        super().__init__()
        self.text, self.url, self.skip = [], None, 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and self.url is None and attrs.get("href", "").startswith("http"):
            self.url = attrs["href"]
        if tag in ("script", "style"):
            self.skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.text.append(data)


def cell(fragment: str) -> str | dict:
    parsed = Cells()
    parsed.feed(fragment)
    text = re.sub(r"\s+", " ", "".join(parsed.text)).strip()
    return {"text": text or "link", "url": parsed.url} if parsed.url else text  # an icon that is a link has no text


def grand_challenge(url: str) -> dict:
    """The board of a Grand Challenge leaderboard page: its title, its columns, its rows in the page's order."""
    session = requests.Session()  # the page's cookie, whose token its table's requests carry
    session.mount("https://", HTTPAdapter(max_retries=Retry(3, backoff_factor=5, status_forcelist=(502, 503, 504), allowed_methods=None)))
    page = session.get(url, timeout=60)
    page.raise_for_status()
    if not (title := re.search(r"<h2>(.*?)</h2>", page.text, re.S)):
        sys.exit(f"{url} shows no leaderboard")
    head = re.search(r"<thead.*?</thead>", page.text, re.S).group(0)
    columns = [cell(c) for c in re.findall(r"<th[^>]*>(.*?)</th>", head, re.S)]
    rows, start = [], 0
    while True:
        reply = session.post(url, timeout=60, data={"draw": 1, "start": start, "length": PAGE,
                                                    "order[0][column]": 0, "order[0][dir]": "asc"},
                             headers={"X-CSRFToken": session.cookies.get("_csrftoken", ""), "Referer": url,
                                      "X-Requested-With": "XMLHttpRequest"})
        reply.raise_for_status()
        found = reply.json()
        rows += [[cell(c) for c in row] for row in found["data"]]
        start += len(found["data"])  # the page may give fewer rows than asked
        if not found["data"] or start >= found["recordsFiltered"]:
            break
    keep = [i for i, c in enumerate(columns) if any(row[i] for row in rows)]  # a column no row fills says nothing
    return {"title": cell(re.sub(r"</?a\b[^>]*>", "", title.group(1))), "url": url, "fetched": datetime.date.today().isoformat(),
            "columns": [columns[i] for i in keep], "rows": [[row[i] for i in keep] for row in rows]}


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    dataset, urls = sys.argv[1], sys.argv[2:]
    folder = Path(os.environ.get("FIDOPT_DATASETS", ".").split(os.pathsep)[0]) / dataset
    if not (folder / "dataset.json").exists():
        raise SystemExit(f"{folder} holds no dataset.json: FIDOPT_DATASETS names the folder the dataset's own is in")
    path = folder / "leaderboards.json"
    boards = json.loads(path.read_text()) if path.exists() else []
    for url in urls:
        if "grand-challenge.org" not in url:
            raise SystemExit(f"{url}: only Grand Challenge leaderboards are read; write another board by hand")
        board = grand_challenge(url)
        boards = [b for b in boards if b.get("url") != url] + [board]
        print(f"{dataset}: {board['title']}, {len(board['rows'])} rows, {len(board['columns'])} columns")
    path.write_text(json.dumps(boards, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
