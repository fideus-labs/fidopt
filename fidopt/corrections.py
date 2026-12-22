"""The corrections readers propose to a reference: pull requests on the corpus repository of the dataset's licence on
Hugging Face (corpus.CORPORA), each opened on the site under its reader's own account (web/contribute.js), read here with
yours.

    fidopt corrections                   the open correction pull requests, one line each

A pull request adds one folder, corrections/<dataset>/<case>/<id>/: correction.json (the dataset, the case,
what is corrected, the reader's note and Hugging Face name, the files beside it) and the correction itself, the file the reader
made in their own tool, sent as it is.

A pull request is a reader's: what it holds is read as data and checked before it is used. That file is not the
reference yet. Accepting a correction is merging its pull request on Hugging Face and versioning the new reference in
the corpus; the scores that follow are the corpus's to rescore. A pull request closed without merging is a correction
not accepted, and says why.
"""
import re
import sys
from pathlib import PurePosixPath

from .corpus import CORPORA

ADDED = re.compile(r"^\+\+\+ b/(corrections/\S+/correction\.json)$", re.M)  # a correction a diff adds


def _pulls(repository: str):
    """A corpus repository's open pull requests, the latest first."""
    from huggingface_hub import HfApi
    return HfApi().get_repo_discussions(repository, discussion_type="pull_request", discussion_status="open", repo_type="dataset")


def _diff(repository: str, number: int) -> str:
    from huggingface_hub import HfApi
    return HfApi().get_discussion_details(repository, number, repo_type="dataset").diff or ""


def folders(diff: str) -> list[str]:
    """The folders of the corrections a pull request's diff adds, corrections/<dataset>/<case>/<id>."""
    return sorted({str(PurePosixPath(path).parent) for path in ADDED.findall(diff)})


#: The corpus repositories the last ``listed`` could not read
UNREAD: list[str] = []


def listed() -> list[dict]:
    """The open pull requests that add a correction, of each corpus repository, the first one of each first; a
    repository that cannot be read is said, and named in UNREAD."""
    found = []
    UNREAD.clear()
    for repository in CORPORA.values():
        mine = []
        try:
            for pull in _pulls(repository):
                added = folders(_diff(repository, pull.num))
                if added:
                    mine.append({"repository": repository, "pr": pull.num, "title": pull.title, "by": pull.author,
                                 "at": pull.created_at.isoformat(), "corrections": added, "url": pull.url})
        except Exception as error:  # the network (huggingface_hub 2 raises httpx2 errors, not OSError), an account that cannot read it: said, never taken for none
            UNREAD.append(repository)
            print(f"fidopt: the corrections of {repository} could not be read ({type(error).__name__})", file=sys.stderr)
            continue
        found += mine[::-1]
    return found
