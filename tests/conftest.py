"""What every test starts from: the hub's descriptors, apps and notes read afresh, never a former test's. A test
never reads the hub: it makes its own (``hub``), the datasets and methods it needs and no others."""
import json
import os
import tempfile

# before anything imports huggingface_hub, which reads them once: no network, and nothing this machine fetched before
os.environ.update(HF_HUB_OFFLINE="1", HF_HOME=(_empty := tempfile.TemporaryDirectory()).name)

import pytest

from fidopt import corpus

# the licenses the test hub lists (licenses.json): set before the modules below take them by name
LICENSES = {k: {"name": k.replace("-", " ").replace("CC BY NC", "CC BY-NC"), "url": f"https://example.org/{k}", "use": use} for use, ids in {
    "open": ("CC0-1.0", "CC-BY-4.0", "CC-BY-SA-4.0", "MIT", "Apache-2.0", "BSD-3-Clause"), "restricted": ("CC-BY-NC-4.0", "GPL-3.0"),
    "ask": ("LicenseRef-no-redistribution",)}.items() for k in ids}
corpus.licenses = lambda: LICENSES
corpus.archives = lambda: [{"name": "The Archive", "doi": r"10\.5555/[\w./-]*\w", "page": r"(www\.)?archive\.example/(collection/[\w-]+)",
                            "terms": "Images of The Archive, under its policy (\"https://archive.example/policy/\"): cite their collection."}]

from fidopt import run  # noqa: E402
from fidopt.boards import published, tables  # noqa: E402
from fidopt.corpus import structures  # noqa: E402

# a vocabulary of structures laid out as the hub's structures.json
VOCABULARY = {
    "reader": {"repo_id": "me/Apps", "model_name": "Seg"},
    "aliases": {"esophagus": ["oesophagus"]},
    "merges": {"kidneys": ["kidney_left", "kidney_right"], "lungs": ["lung_left", "lung_right"],
               "lung_left": ["lung_upper_lobe_left", "lung_lower_lobe_left"],
               "lung_right": ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"],
               "cerebral_cortex": ["cerebral_cortex_left", "cerebral_cortex_right"],
               **{f"cerebral_cortex_{side}": [f"insula_{side}", f"cuneus_{side}"] for side in ("left", "right")}}}
structures.vocabulary = lambda: VOCABULARY


@pytest.fixture(autouse=True)
def _afresh():
    yield
    for cached in (corpus.folders, corpus._index, corpus.tracks, run._apps_of, run._fetched, published.notes, published._table):
        cached.cache_clear()
    corpus.UNREAD.clear(), published.UNREAD.clear(), run.UNREAD.clear()


def local_hub(monkeypatch, root):
    """A repository of the test's own, laid out as the hub's: the datasets of root/datasets and the apps of root/apps,
    nothing from the hub."""
    monkeypatch.setattr(corpus, "folders", lambda: [root / "datasets"])
    monkeypatch.setattr(corpus, "_index", lambda: {p.parent.name: p.parent for p in (root / "datasets").glob("*/dataset.json")})
    methods_in(monkeypatch, root / "apps")


def methods_in(monkeypatch, folder):
    """The apps of ``folder`` (<name>/app.json) as the benchmark's, nothing from the hub: each named by its folder, a
    name with -- an app's own (me--Apps--Reg is me/Apps:Reg)."""
    monkeypatch.setattr(run, "_apps", lambda: {corpus.unslug(p.parent.name): p for p in folder.glob("*/app.json")})
    monkeypatch.setattr(run, "_fetched", lambda app: None)


def manifest(info: dict) -> dict:
    """The app.json that says ``info`` of a method, as run.method_info reads it back: its title, summary, license and
    task in the app's own words, the rest under its own name; ``presets``, {name: what the preset says}, as it is."""
    info = {"device": "cpu", **info}  # what makes an app a method; "device": None writes an app that is not one
    if info["device"] is None:
        del info["device"]
    presets = info.pop("presets", {})
    own = {new: info.pop(old) for old, new in (("title", "display_name"), ("summary", "short_description"), ("about", "description"), ("task", "task")) if old in info}
    if masks := info.pop("masks", None):  # as an app says it: its fixed mask is an input, required or not
        own["inputs"] = {"FixedMask": {"required": masks == "required"}}
    if "structures" in info:  # the names of the labels it writes
        own["terminology"] = {str(i): name for i, name in enumerate(info.pop("structures"), 1)}
    return {**own, **info, **({"presets": presets} if presets else {})}


#: What run.method_info says of a method whose app.json says all it must (contract.json)
APP = {"title": "A method", "summary": "Made up.", "about": "Made up.", "task": "registration", "license": "MIT", "training_license": "NONE", "trained_on": [], "device": "cpu",
       "version": "1", "dimensions": [3], "tta": 0, "mc_dropout": 0, "models": [], "inputs": {}, "outputs": {}}


def hub(monkeypatch, root, datasets=None, methods=None):
    """local_hub with these descriptors written under root, {name: content}, and these methods, {name: what
    run.method_info says of it} (``manifest``)."""
    for name, content in (datasets or {}).items():
        (root / "datasets" / name).mkdir(parents=True, exist_ok=True)
        (root / "datasets" / name / "dataset.json").write_text(json.dumps(content))
    for name, info in (methods or {}).items():
        (root / "apps" / corpus.slug(name)).mkdir(parents=True, exist_ok=True)
        (root / "apps" / corpus.slug(name) / "app.json").write_text(json.dumps(manifest(info)))
    local_hub(monkeypatch, root)


def boarded(monkeypatch, root, info, methods, dataset="x"):
    """hub with one dataset of descriptor ``info`` as the boards read it, without a reference nor a note, and these methods."""
    hub(monkeypatch, root, {dataset: info}, methods)
    monkeypatch.setattr(tables, "descriptor", lambda dataset: info)
    monkeypatch.setattr(tables, "reference", lambda dataset, cases=None: {})
    monkeypatch.setattr(tables, "notes", lambda method, dataset: [])


def scripted(monkeypatch, scripts: dict):
    """Each of these methods run by the test's own script, {method: path}, in place of the runner of its task."""
    by_runner = run.command
    monkeypatch.setattr(run, "command", lambda method: ([str(scripts[method])], {}) if method in scripts else by_runner(method))


def described(title, **info):
    """A descriptor with every field a page reads, of an open dataset of two test cases and one development case."""
    return {"title": title, "description": f"{title}, made up for a test.", "anatomy": ["abdomen"],
            **({"alignment": "provider"} if info.get("task", "registration") == "registration" else {}),  # a pair's start, a registration's alone
            "split": "2 test cases.", "origin": ["https://example.org"], "dimension": 3, "unit": "mm",
            "license": "CC-BY-4.0", "notes": [], "cases": ["c1", "c2"], "development": ["d1"],
            "source": {"layout": {}}, **info}


#: A hub of each kind of dataset and method, for what reads them all (the site, the boards): a registration track of an
#: open and a non-commercial dataset, a segmentation and a synthesis dataset, and a method of each task.
SAMPLE = {
    "datasets": {
        "RegOpen": described("Abdomen CT pairs", setting="same patient", modalities=["ct", "ct"],
                             truth={"labels": {"1": "liver"}, "landmarks": "placed by people", "quality": {"labels": "expert", "landmarks": "expert"}},
                             tracks={"abdomen": {"title": "Abdomen CT, same patient"}}),
        "RegClosed": described("Abdomen CT pairs, closed", setting="same patient", modalities=["ct", "ct"], license="CC-BY-NC-4.0",
                               truth={"labels": {"1": "liver"}, "quality": {"labels": "expert"}},
                               tracks={"abdomen": {"title": "Abdomen CT, same patient"}}),
        "Seg": described("Liver CT", task="segmentation", modalities=["ct"],
                         truth={"labels": {"1": "liver", "2": "spleen"}, "quality": {"labels": "expert"}},
                         tracks={"seg-ct": {"title": "CT, segmentation", "task": "segmentation"}}),
        "Syn": described("MR to CT", task="synthesis", anatomy=["pelvis"], modalities=["mr", "ct"],
                         truth={"target": "the CT", "quality": {"target": "provider"}},
                         tracks={"syn-mr-ct": {"title": "MR to CT, synthesis", "task": "synthesis"}}),
    },
    "methods": {
        "me/Apps:Reg": {"title": "A registration", "device": "cpu", "summary": "Made up.", "source": "https://example.org", "version": "1.0", "paper": "",
                        "license": "MIT", "trained_on": ["Seg"]},
        "me/Apps:Seg": {"title": "A segmentation", "task": "segmentation", "device": "gpu", "summary": "Made up.", "source": "https://example.org", "version": "1.0",
                        "paper": "", "license": "MIT", "structures": ["liver", "spleen"]},
        "me/Apps:Syn": {"title": "A synthesis", "task": "synthesis", "device": "gpu", "summary": "Made up.", "source": "https://example.org", "version": "1.0",
                        "paper": "", "license": "MIT", "modalities": ["mr", "ct"]},
    },
}


def sample_hub(monkeypatch, root):
    """SAMPLE as the hub."""
    hub(monkeypatch, root, **SAMPLE)


@pytest.fixture(scope="session")
def sample_site(tmp_path_factory):
    """The site of the sample hub, built once for the session and only read, without the apps'
    pictures or the libraries: the hub is never read."""
    from fidopt import site
    with pytest.MonkeyPatch.context() as patch:
        sample_hub(patch, tmp_path_factory.mktemp("hub"))
        patch.setattr(site, "previews", lambda methods, out: {})
        patch.setattr(site, "vendor", lambda out: None)
        site.build(out := tmp_path_factory.mktemp("site"))
    return out
