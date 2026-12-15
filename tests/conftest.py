"""What every test starts from: the hub's descriptors, methods and notes read afresh, never a former test's. A test
never reads the hub: it makes its own (``hub``), the datasets and methods it needs and no others."""
import json

import pytest

from fidopt import corpus, published, run


@pytest.fixture(autouse=True)
def _afresh():
    yield
    for cached in (corpus.folders, corpus._index, corpus.tracks, run._methods, published.notes, published._table):
        cached.cache_clear()


def local_hub(monkeypatch, root):
    """A repository of the test's own, laid out as the hub's: the datasets of root/datasets and the methods of
    root/methods, nothing from the hub."""
    monkeypatch.setattr(corpus, "folders", lambda: [root / "datasets"])
    monkeypatch.setattr(corpus, "_index", lambda: {p.parent.name: p.parent for p in (root / "datasets").glob("*/dataset.json")})
    monkeypatch.setattr(run, "_methods", lambda: {p.parent.name: p.parent for p in (root / "methods").glob("*/method.json")})


def methods_in(monkeypatch, folder):
    """The methods of ``folder`` (<name>/method.json), nothing from the hub."""
    monkeypatch.setattr(run, "_methods", lambda: {p.parent.name: p.parent for p in folder.glob("*/method.json")})


def hub(monkeypatch, root, datasets=None, methods=None):
    """local_hub with these descriptors and method.json written under root, {name: content}."""
    for kind, file, given in (("datasets", "dataset.json", datasets or {}), ("methods", "method.json", methods or {})):
        for name, content in given.items():
            (root / kind / name).mkdir(parents=True, exist_ok=True)
            (root / kind / name / file).write_text(json.dumps(content))
    local_hub(monkeypatch, root)


def described(title, **info):
    """A descriptor with every field a page reads, of an open dataset of two test cases and one development case."""
    return {"title": title, "description": f"{title}, made up for a test.", "anatomy": "abdomen", "aligned": True,
            "split": "2 test cases.", "origin": ["https://example.org"], "access": "open", "licence": "CC BY 4.0",
            "spdx": "CC-BY-4.0", "use": "open", "notes": "", "cases": ["c1", "c2"], "development": ["d1"],
            "source": {"layout": {}}, **info}


#: A hub of each kind of dataset and method, for what reads them all (the site, the boards): a registration track of an
#: open and a non-commercial dataset, a segmentation and a synthesis dataset, and a method of each task.
SAMPLE = {
    "datasets": {
        "RegOpen": described("Abdomen CT pairs", setting="same patient", modalities=["ct", "ct"],
                             truth={"labels": {"1": "liver"}, "landmarks": "placed by people", "quality": {"labels": "expert", "landmarks": "expert"}},
                             tracks={"abdomen": {"title": "Abdomen CT, same patient"}}),
        "RegClosed": described("Abdomen CT pairs, closed", setting="same patient", modalities=["ct", "ct"], spdx="CC-BY-NC-4.0",
                               use="non-commercial", truth={"labels": {"1": "liver"}, "quality": {"labels": "expert"}},
                               tracks={"abdomen": {"title": "Abdomen CT, same patient"}}),
        "Seg": described("Liver CT", task="segmentation", modalities=["ct"],
                         truth={"labels": {"1": "liver", "2": "spleen"}, "quality": {"labels": "expert"}},
                         tracks={"seg-ct": {"title": "CT, segmentation", "task": "segmentation"}}),
        "Syn": described("MR to CT", task="synthesis", anatomy="pelvis", modalities=["mr", "ct"],
                         truth={"target": "the CT", "quality": {"target": "provider"}},
                         tracks={"syn-mr-ct": {"title": "MR to CT, synthesis", "task": "synthesis"}}),
    },
    "methods": {
        "reg": {"title": "A registration", "device": "cpu", "summary": "Made up.", "source": "https://example.org", "version": "1.0", "paper": "", "licence": "MIT",
                "app": "me/Apps:Reg", "trained_on": ["Seg"]},
        "seg": {"title": "A segmentation", "task": "segmentation", "device": "gpu", "summary": "Made up.", "source": "https://example.org", "version": "1.0", "paper": "",
                "licence": "MIT", "app": "me/Apps:Seg", "structures": ["liver", "spleen"]},
        "syn": {"title": "A synthesis", "task": "synthesis", "device": "gpu", "summary": "Made up.", "source": "https://example.org", "version": "1.0", "paper": "",
                "licence": "MIT", "app": "me/Apps:Syn", "modalities": ["mr", "ct"]},
    },
}


def sample_hub(monkeypatch, root):
    """SAMPLE as the hub, with the maintainers' surveys (empty)."""
    hub(monkeypatch, root, **SAMPLE)
    for survey in ("screening.json", "truth_tools.json"):
        (root / "datasets" / survey).write_text("[]")
