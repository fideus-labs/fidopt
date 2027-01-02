"""The site's pages, drawn under node from the repository's data: a page that throws is a page nobody can open."""
import base64
import hashlib
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import types
import unittest.mock
from urllib.parse import unquote

import jsonschema
import pytest
import referencing.jsonschema

from conftest import SAMPLE, boarded, described, hub, sample_hub
from fidopt.boards import published, tables
from fidopt import evaluation, run, site
from fidopt.corpus import slug
from fidopt.site import SCRIPTS, WEB

DRAW = r"""
const calls = [["home"], ["datasets"], ["datasets", "segmentation+mr+head+people+open+3"], ["methods"], ["methods", "registration+gpu+3+ct+lung+open+name"],
  ["contribute"], ["about"], ["contact"], ["privacy"],
  ...Object.keys(TASKS).map(t => [t]), ...Object.keys(TRACKS).map(t => [taskOf(t), t]), ["registration", "filter", "intra+ct+thorax+people"], ["registration", "filter", "all+cbct+thorax+all"],
  ...Object.keys(TASKS).flatMap(t => [[t, "filter", "all+all+all+people"], [t, "filter", "all+mr+head+program"], [t, "filter", "all+nothing+all+all"],
    [t, "together", [...Object.keys(SETS).filter(d => SETS[d].task === t).slice(0, 3), "Nope", Object.keys(SETS)[0]].join("+")], [t, "together"]]),
  ...Object.keys(SETS).flatMap(d => [["dataset", d], ["dataset", d, "truth"], ["dataset", d, "truth", SETS[d].cases[0]?.replaceAll("/", "__")]]), ...KNOWN.map(m => ["method", m])];
const drawAll = board => { for (const [page, ...args] of calls) {
  const html = pages[page](...args);
  if (typeof html !== "string" || html.length < 200) throw new Error(`${board}: ${page} ${args.join(" ")} drew ${JSON.stringify(html).slice(0, 80)}`);
} };
drawAll("official"); vm.runInThisContext("RESEARCH = true"); drawAll("research");  // every page under both boards
for (const task of Object.keys(TASKS))  // no ranking mixes two kinds of problem: a task shows its featured problem's alone
  for (const table of pages[task]().split('class="places"').slice(1).map(t => t.split("</table>")[0]))
    if (new Set([...table.matchAll(/#\/dataset\/([^"]+)"/g)].map(m => trackOf(m[1]))).size > 1) throw new Error(`${task}: a ranking across its problems`);
"""


APP, PAGE = "someone/their-apps:HippoConvex", "someone--their-apps--HippoConvex"  # an app of a repository of its own, and its page
METHOD = {"title": "HippoConvex", "summary": "ConvexAdam at other settings.", "device": "gpu", "version": "1", "license": "Apache-2.0", "paper": "", "source": ""}


def value(text: str, expression: str, before: str = ""):
    """What an expression of the pages' scripts gives on this page data, after the statements ``before``."""
    scripts = site.DRAW.split("process.stdout.write(")[0]
    with unittest.mock.patch.object(site, "DRAW", f"{scripts}{before} process.stdout.write(JSON.stringify({expression}));"):
        return site.drawn(text, [])


@pytest.fixture(scope="module")
def drawn_data(tmp_path_factory) -> str:
    """The site's data of the sample hub, drawn once for the module."""
    with pytest.MonkeyPatch.context() as patch:
        root = tmp_path_factory.mktemp("hub")
        sample_hub(patch, root)
        hub(patch, root, {  # a second segmentation, and two registrations of the same problem
            "Seg2": described("Spleen CT", task="segmentation", modalities=["ct"], truth={"labels": {"1": "spleen"}, "quality": {"labels": "expert"}}),
            "ProstateMRUS": described("Prostate-MRI-US-Biopsy", setting="same patient", modalities=["mr", "us"], truth={"landmarks": "placed by people"}),
            "RESECT": described("RESECT", setting="same patient", modalities=["mr", "us"], truth={"landmarks": "placed by people"})})
        return json.dumps(site.data())


def test_an_app_of_any_repository_is_on_the_boards_under_its_own_name(tmp_path, monkeypatch):
    """An app with rows is on the boards under its own name, whatever repository holds it; rows of a dataset its
    app.json does not apply to are kept off them."""
    boarded(monkeypatch, tmp_path, {**described("P", setting="same patient", modalities=["mr", "us"]), "cases": ["a", "b"], "task": "registration"},
            {"me/Apps:Elsewhere": {"license": "Apache-2.0", "datasets": ["Another"]}, APP: METHOD}, "ProstateMRUS")
    rows = {"a": {"case": "a", "tre": 4.0}, "b": {"case": "b", "tre": 4.2}}
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: {} if protocol else {(APP, "m"): rows, ("me/Apps:Elsewhere", "m"): rows})
    assert [key for key, _ in tables.board("ProstateMRUS")] == [(APP, "m")]
    assert run.command(APP) == ([run.python(), str(run.RUNNER / "app.py"), "registration"], {"FIDOPT_APP": APP, "FIDOPT_APP_SET": ""})


def test_a_method_the_machine_could_not_hold_on_any_case_is_on_its_board(tmp_path, monkeypatch):
    """Its line says it failed on them all, where a line that failed for another reason says nothing and is left out."""
    sample_hub(monkeypatch, tmp_path)
    failed = lambda why: {case: {"case": case, "error": why} for case in ("c1", "c2")}  # noqa: E731
    rows = {("me/Apps:Reg", "large"): {"c1": {"case": "c1", "error": "out of GPU memory: it needs 40 GiB"}, "c2": {"case": "c2", "error": "out of RAM: it held 60 GiB"}},
            ("me/Apps:Reg", "broken"): failed("no such file")}
    monkeypatch.setattr(tables, "load", lambda dataset, cases=None, protocol=None: rows if dataset == "RegOpen" and not protocol else {})
    board = site.data()["datasets"]["RegOpen"]["board"]
    assert [(line["machine"], line["failed"], line["of"]) for line in board] == [("large", 2, 2)]


def line(method: str, tre: float, rank: float | None = None, places: list | None = None) -> dict:
    """A line of a dataset's board on two pairs: ranked (its rank, the places it could hold) or not."""
    return {"method": method, "machine": "m", "cases": 2, "of": 2, "failed": 0, "seconds": 1.0, "notes": [], "rows": {},
            "tre": tre, "sdlogj": 0.1, **({"rank": rank, "places": places} if rank else {})}


def plain(content: dict, task: str) -> dict:
    """The site's first dataset of a task with several cases, without an official leaderboard nor a unit of its own."""
    return {k: v for k, v in next(s for s in content["datasets"].values() if s["task"] == task and len(s["cases"]) > 1).items()
            if k not in ("challenge_measures", "leaderboards", "unit", "unranked")}


def test_a_challenge_answers_before_its_numbers(drawn_data):
    """A task's page is a gallery of its challenges, a dataset each, those a method is ranked on first and those that
    wait for one after them, small: a card says what the dataset is, how many are ranked, and its first three lines with
    the places each could hold and its score on the main measure, the best marked. The kinds of problem over several
    datasets follow, each with who leads it. The dataset's page opens on its leaderboard: who leads in a sentence, a tie
    as the places a line could hold ("1–2"), each measure's better way, an Images link a row, the reference marked, the
    other board one link under the table. A problem's page ranks its datasets together, each score leading to its
    dataset, the mean rank beside its range; a method's page gives its place on each dataset. No row opens images on a
    click."""
    content = json.loads(drawn_data)
    base = plain(content, "registration")
    boards = {"SetA": [line("alpha", 2.0, 1.5, [1, 2]), line("beta", 2.1, 2.0, [1, 2]), line("gamma", 3.0, 2.5, [3, 3]), line("identity", 9.0)],
              "SetB": [line("pi", 2.0, 1.5, [1, 2]), line("rho", 2.1, 2.0, [1, 2]), line("sigma", 3.0, 2.5, [3, 3])],
              "SetC": [line("pi", 1.0, 1.0, [1, 1]), line("rho", 2.1, 2.25, [2, 3]), line("sigma", 2.0, 2.5, [2, 3])],
              "SetD": [line("identity", 9.0)]}
    boards["SetA"][0]["rows"] = {base["cases"][0]: {"tre": 2.0, "image": True}}  # one result's image is kept
    for name, board in boards.items():
        content["datasets"][name] = {**base, "title": name, "admitted": True, "cases": base["cases"][:2], "previews": {}, "board": board}
    content["tracks"] = {"one": {"title": "One", "datasets": ["SetA", "SetD"]}, "two": {"title": "Two", "datasets": ["SetB", "SetC"]}}
    content["methods"]["alpha"] = {**METHOD, "title": "alpha", "presets": {}}
    content["known"]["alpha"] = {"app": "alpha", "runs": ["alpha"]}
    content["thumbs"] = ["SetA", "SetC"]
    content["datasets"]["SetA"]["applicable"] = ["alpha", "me/Reg:New#one", "me/Reg:New#two"]
    pages = site.drawn(json.dumps(content), ["registration", "registration/two", "dataset/SetA", "method/alpha"])
    # a reader's own ranking of datasets together: the mean of the places, as tables.track, not of the boards' ranks
    assert value(json.dumps(content), 'leaderboard(["SetB", "SetC"]).map(l => [l.method, l.rank])') == [["pi", 1], ["rho", 2], ["sigma", 3]]
    task, two, one, method = pages["registration"], pages["registration/two"], pages["dataset/SetA"], pages["method/alpha"]
    lower = '<span role="img" aria-label="lower is better" title="Lower is better">↓</span>'
    # the gallery: a card a dataset, its picture where it has one, its first lines; no table of its own
    card = lambda d: task.split(f'<article class="shot challenge" data-dataset="{d}">')[1].split("</article>")[0]
    # its picture on top, its title the link that covers the card, its star a button of its own
    assert card("SetA").startswith('<img class="face" src="thumbs/SetA.webp" width="512" height="512" loading="lazy" alt="SetA: the fixed image of its first test pair">')
    assert '<a class="card-link" href="#/dataset/SetA">SetA</a>' in card("SetA")
    unstarred = '<button class="star" type="button" data-star="{0}" aria-pressed="false" aria-label="Favorite: {0}" title="Favorite">'
    assert ">" + (unstarred.format("SetA") + '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.6 5.3 5.8.8-4.2 4.1 1 5.8L12 16.9l-5.2 2.7 1-5.8-4.2-4.1 5.8-.8z"/></svg></button>') + "<div>" in card("SetA")  # its star comes before its link, for who goes through by the keyboard
    podium = lambda d: re.findall(r'<li><span class="pos[^>]*>([^<]+)</span><span class="who">([^<]+)</span><b( class="best")?>([^<]+)</b></li>', card(d))
    assert f'<span class="of"><span>3 ranked</span><span>TRE mm {lower}</span></span>' in card("SetA")
    assert podium("SetA") == [("1–2", "alpha", ' class="best"', "2.00"), ("1–2", "beta", "", "2.10"), ("3", "gamma", "", "3.00")]
    assert podium("SetB")[0] == ("1–2", "pi", ' class="best"', "2.00") and "<img" not in card("SetB")
    assert "Waiting for a method" in card("SetD") and podium("SetD") == []
    # those a method is ranked on, then those that wait for one, small; then the kinds of problem over several datasets
    ranked, waiting = task.split('<div class="gallery challenges waiting">')
    assert all(f'data-dataset="{d}"' in ranked for d in ("SetA", "SetB", "SetC")) and 'data-dataset="SetD"' in waiting
    assert '<li><a href="#/registration/two">Two</a><p class="answer"><b>pi</b> leads, with the best mean rank over the 2 datasets.</p></li>' in task and "Its 2 datasets ranked together" not in task
    assert "<table" not in task
    assert re.search(r'The official board leaves out \d+ registration datasets?, .*?href="#/registration\?research">The research board</a> ranks (it|them) too', task)
    # a problem's page: its datasets ranked together
    assert "<b>pi</b> leads, with the best mean rank over the 2 datasets." in two and f"Mean rank {lower}" in two and f"TRE mm {lower}" in two
    assert '1.00 <small class="range">1.0–1.5</small>' in two and '<a href="#/dataset/SetB">2.00</a>' in two and '<a href="#/dataset/SetC">1.00</a>' in two
    assert 'href="#/registration/two?research"' in two and '<img class="face" src="thumbs/SetC.webp"' in two
    # a dataset's page: one table, its leaderboard, under what it is checked against, how it is ordered and who leads;
    # under it the places a tie leaves and one fold on how it is ranked
    board = one.split("<h2>Leaderboard</h2>")[1].split('<section id="cases">')[0]
    ordered, said, table = (board.index(s) for s in ("Ordered by the mean of each method's ranks on TRE and SDlogJ: accuracy, and a smooth deformation.",
                                                       "<b>alpha</b> comes first, over 2 pairs: too few for the test to tell any two methods apart.", "<table"))
    content["datasets"]["SetA"]["board"].append(line("me/Reg@0a1b:New#one", 8.0))  # run at a revision of its repository: run all the same
    waiting = value(json.dumps(content), 'notRunYet("SetA")')
    assert ": me/Reg:New (two)." in waiting  # its other preset still is
    content["datasets"]["SetA"]["cases"] = [f"p{i}" for i in range(6)]  # enough for the test to tell two methods apart
    assert "<b>alpha</b> leads; <b>beta</b> is tied with it: the test does not find it better." in value(json.dumps(content), 'answer(SETS.SetA.board, "SetA")')
    tie = board.index("1–2: the places it could hold, from the first to the last of the methods that a test on their ranks, case by case, does not tell from it.")
    assert board.index("Checked against") < ordered < said < table < tie and "?research" not in board  # one dataset: the same lines on both boards
    assert board.count("<table") == 1 and 'class="sortable"' in board
    assert re.search(r"No result here yet: me/Reg:New \(2 settings\)\.", board)
    assert board.count("<summary>How it is ranked</summary>") == 1
    assert '<img class="face" src="thumbs/SetA.webp"' in one and f'<div class="titled"><h1>SetA</h1>{unstarred.format("SetA")}' in one  # its star beside its title
    held = '<span class="pos p{}">{}</span><small class="ci" title="The places it could hold: a test does not tell it from the methods at both ends">{}</small>'
    assert held.format(1, 1, "1–2") in board and held.format(2, 2, "1–2") in board and '<span class="pos p3">3</span></td>' in board
    assert f"TRE mm {lower}" in board and f"SDlogJ {lower}" in board and board.count(">View</a>") == 2 and '<tr class="ref">' in board  # alpha's and the reference's
    # a method's page: its place on each dataset, a tie as the places it could hold
    row = re.search(r'<tr class=""><td class="name"><a href="#/dataset/SetA">SetA</a>(.*?)</tr>', method, re.S)[1]
    assert '>1–2</span>' in row and ">of 3<" in row and ">2.00<" in row and f"TRE mm {lower}" in row
    # a choice of datasets never mixes one ranked apart (its truth made by a program) with the others
    content["tracks"]["apart"] = {"title": "Apart", "truth": "automatic", "datasets": ["SetB"]}
    content["tracks"]["two"]["datasets"] = ["SetC"]
    mixed = site.drawn(json.dumps(content), [route := "registration/together/SetA+SetB+SetC"])[route]
    assert "is ranked apart, never mixed with the others: left out here." in mixed and "2 datasets ranked together" in mixed
    content["thumbs"] = []  # no thumbnail: no picture, and nothing in its place
    assert 'class="face"' not in site.drawn(json.dumps(content), ["registration"])["registration"]


TASKS = ("registration", "segmentation", "synthesis")
# a browser that keeps the favorites FIDOPT_FAVORITES names, for site.drawn
KEEPS = "globalThis.localStorage = {getItem: k => k === 'fidopt-favorites' ? process.env.FIDOPT_FAVORITES : null, setItem() {}};\n"


def three_a_task(content: dict) -> str:
    """The site's data with three datasets of each task on two cases (registration0, ...), alpha leading the first two
    and beta the third: alpha has the best mean rank over the first two and over the three."""
    for task in TASKS:
        base = plain(content, task)
        for i in range(3):
            first, second = ("alpha", "beta") if i < 2 else ("beta", "alpha")
            content["datasets"][f"{task}{i}"] = {**base, "title": f"{task}{i}", "admitted": True, "cases": base["cases"][:2], "previews": {},
                                                 "board": [line(first, 2.0, 1.0, [1, 1]), line(second, 3.0, 2.0, [2, 2])]}
    content["thumbs"] = ["registration0"]
    return json.dumps(content)


def test_a_board_says_what_a_method_left_off_it_lacks(drawn_data):
    """A line that does not write what the ranked ones do names it, and its Dice on each structure stands beside theirs;
    the methods whose weights saw the dataset are named; a synthesis is checked against a real image, not people's
    annotations; an app titled by its task and a kind of image alone goes by its repository's name."""
    content = json.loads(drawn_data)
    seg = {"method": "", "machine": "m", "cases": 2, "of": 2, "failed": 0, "notes": [], "rows": {}, "dice": 0.9}
    content["datasets"]["Seg"].update(saw=["me/Synth:MR"], board=[
        {**seg, "method": "whole", "rank": 1, "places": [1, 1], "coverage": [1, 2], "structures": {"liver": [0.9, 2.0]}},
        {**seg, "method": "part", "coverage": [1, 2], "structures": {"spleen": [0.5, 9.0]}}])
    content["methods"]["me/Synth:MR"] = {**METHOD, "title": "Synthesis: MR", "presets": {}}
    page = site.drawn(json.dumps(content), ["dataset/Seg"])["dataset/Seg"]
    assert "does not write liver, which the methods ranked do" in page and "Synth MR" in page.split("their weights saw its cases:")[1][:300]
    table = page.split("Structure by structure")[1]
    assert "liver" in table and "spleen" in table and "0.500" in table
    assert value(json.dumps(content), '["Seg", "Syn"].map(d => BROWSE.truth.of(d)[0]).concat(label("mae", "Syn"), shown("mae", 0.0312), shown("mae", 37.71))') == ["people", "image", "MAE HU", "0.031", "37.7"]
    content["datasets"]["Syn"]["truth"]["dynamic_range"] = 255  # a CT on a scale of its own is not in Hounsfield units
    assert value(json.dumps(content), 'label("mae", "Syn") + ci({mae: 45.3, ci: {mae: 0.912}}, "mae")').split(">")[0].startswith("MAE<small") \
        and "±0.9<" in value(json.dumps(content), 'ci({mae: 45.3, ci: {mae: 0.912}}, "mae")')
    # what a comparison leaves out: a structure one image lacks, not one the method's field erased; or one never written
    names = '{task: "registration", truth: {labels: {1: "liver", 2: "spleen"}}}'
    assert value(json.dumps(content), f'[[...uncounted({names}, new Set([0, 1, 2]), new Set([0, 1]))], [...uncounted({names}, new Set([0, 1, 2]), new Set([0, 1, 2]))], '
                 '[...uncounted({...' + names + ', task: "segmentation"}, new Set([0, 1, 2]), new Set([0]), {liver: [0, null]})]]') == [[2], [], [2]]
    # an organ typed in the datasets' search finds the sets that hold it, not those named by it alone
    assert value(json.dumps(content), '["Seg", "Syn"].map(d => /data-find="[^"]*\\bspleen\\b/.test(setCard(d)))') == [True, False]
    # the source as given is a floor, no rival: one method above it leads nobody, and it alone is no method
    said = 'answer([{method: "whole", rank: 1}, {method: "identity", rank: 2}], "Syn") + answer([{method: "identity", rank: 1}], "Syn")'
    only, none = value(json.dumps(content), said).split("</p>")[:2]
    assert "is the only method ranked here" in only and "but the source as given" in only and "No method is ranked here yet" in none


def test_an_address_names_a_page_of_the_site_only(drawn_data):
    """An address whose first part is what every object has (constructor) opens no page: the router finds none."""
    assert value(drawn_data, '["constructor", "toString", "__proto__", "methods"].map(k => !!pages[k])') == [False, False, False, True]


def test_a_reader_keeps_favorites_in_their_browser(drawn_data, monkeypatch):
    """A star on each card and beside a dataset's title keeps it as a favorite, in the reader's browser only, to find it
    again: the gallery opens on a row of the task's favorites, then every challenge as without them; a favorite of
    another task, or a name the corpus does not hold, is not among them. Favorites rank nothing together."""
    text = three_a_task(json.loads(drawn_data))
    cards = lambda page: re.findall(r'<a class="card-link" href="#/dataset/([^"]+)"', page)
    none = site.drawn(text, ["registration", "registration/favorites", "missing"])
    assert "Your favorites" not in none["registration"] and none["registration/favorites"] == none["missing"]  # no view of their own
    monkeypatch.setattr(site, "DRAW", KEEPS + site.DRAW)
    monkeypatch.setenv("FIDOPT_FAVORITES", json.dumps(["registration1", "registration0", "segmentation0", "Nope"]))
    kept = site.drawn(text, ["registration", "dataset/registration0"])
    gallery = kept["registration"].split('<div class="rows">')[1]
    first = gallery.split("<section>", 1)[1].split("</section>")[0]  # how many are shown, then the favorites' row
    assert first.startswith("<h2>Your favorites</h2>") and cards(first) == ["registration0", "registration1"]
    assert sorted(cards(gallery.split(first)[1])) == sorted(cards(none["registration"])) and "Rank these" not in gallery
    pressed = '<button class="star" type="button" data-star="registration0" aria-pressed="true" aria-label="Favorite: registration0"'  # its name stays, its state is pressed
    assert pressed in first and pressed in kept["dataset/registration0"]


def test_a_few_datasets_of_one_task_are_ranked_together(drawn_data, monkeypatch):
    """Where a filter leaves a few datasets, a link ranks them together. That page holds the choice in
    its address and ranks it as a problem's page ranks its own, saying who leads; a name the corpus does not hold and a
    dataset of another task are said and left out, as two tasks are never ranked together."""
    text = three_a_task(json.loads(drawn_data))
    filters = ["registration/filter/all+cbct+thorax+all", "registration/filter/intra+ct+thorax+people"]
    every = site.drawn(text, ["registration", *filters])
    assert "Rank these" not in every["registration"]
    for route in filters:  # a filter: the link while it leaves 2 to 40 datasets
        shown = len(re.findall(r'<article class="shot challenge" data-dataset="[^"]+">', every[route]))
        assert (f"Rank these {shown} datasets together</a>" in every[route]) == (2 <= shown <= 40), route
    # ranked together, two and three datasets of each task
    routes = {task: [f"{task}/together/{task}0+{task}1", f"{task}/together/{task}0+{task}1+{task}2+Nope+{TASKS[TASKS.index(task) - 1]}0"] for task in TASKS}
    together = site.drawn(text, [r for pair in routes.values() for r in pair])
    for task, (two, three) in routes.items():
        two, three, other, word = together[two], together[three], TASKS[TASKS.index(task) - 1], "pair" if task == "registration" else "case"
        assert "<h1>2 datasets ranked together</h1>" in two and "<b>alpha</b> leads, with the best mean rank over the 2 datasets." in two
        assert "<b>alpha</b> leads, with the best mean rank over the 3 datasets." in three and "Ordered by the mean rank over the 3 datasets" in three
        assert f"a method is ranked here once it has a result on every {word} of every one of them" in three
        assert (f'href="#/{task}/together/{task}0+{task}1?research"' in two) == (task == "registration")  # the one task with a dataset the official board leaves out
        assert "No dataset is called “Nope”: left out." in three and f'<a href="#/dataset/{other}0">{other}0</a> is a {other} dataset: left out' in three
        table = three.split('class="places"')[1].split("</table>")[0]
        assert all(f'href="#/dataset/{task}{i}"' in table for i in range(3)) and f"{other}0" not in table and "Nope" not in table
    assert '<div class="faces"><a href="#/dataset/registration0" title="registration0"><img class="face" src="thumbs/registration0.webp"' in together[routes["registration"][0]]


def test_the_home_window_shows_a_challenge_by_its_dataset(drawn_data):
    """The window under the home page's title shows one challenge's leaderboard, named by its dataset and not by a kind
    of problem: the first of those that rank three methods or more, which the app then shows in turn. None of them and
    no picture, and there is no window."""
    content = json.loads(drawn_data)
    assert 'id="featured"' not in site.drawn(drawn_data, ["home"])["home"]  # no dataset ranks three methods here
    content["datasets"]["Shown"] = {**plain(content, "registration"), "title": "Shown & told",
                                    "admitted": True, "previews": {}, "board": [line("alpha", 2.0, 1.0, [1, 1]), line("beta", 3.0, 2.0, [2, 2]), line("pi", 4.0, 3.0, [3, 3])]}
    home = site.drawn(json.dumps(content), ["home"])["home"]
    assert "<span id=\"featured-name\">fidopt's leaderboard · Shown &amp; told</span>" in home
    card = home.split('<div id="featured" data-dataset="Shown">')[1].split("</article>")[0]
    assert '<h2><a href="#/dataset/Shown">Shown &amp; told</a></h2>' in card and re.findall(r'<span class="who">([^<]+)</span>', card) == ["alpha", "beta", "pi"]


def test_a_dataset_shows_its_challenges_own_leaderboards(drawn_data):
    """A dataset's page shows each leaderboard its challenge keeps, as read from it: its title, its own columns and
    rows in its order, a linked cell kept a link, the day it was read and its source; then fidopt's lines with the
    challenge's measures, then its paper's table, folded. None, and no such section."""
    content = json.loads(drawn_data)
    name = next(n for n, s in content["datasets"].items() if s["task"] == "registration")
    assert "The challenge's official leaderboard" not in site.drawn(drawn_data, [f"dataset/{name}"])[f"dataset/{name}"]
    board = {"title": "Phase <one>", "url": "https://x.grand-challenge.org/evaluation/one/leaderboard/", "fetched": "2026-12-20", "note": "Its own <note>.",
             "columns": ["#", "User", "TRE"], "rows": [["1", {"text": "ann", "url": "https://x.org/ann"}, "1.83"], ["2", "bob", "1.85"]]}
    paper = {"title": "Its paper", "url": "https://x.org/paper", "on": "its test set", "columns": ["Method"], "rows": [["carl"]]}
    content["datasets"][name].update(leaderboards=[paper, board], challenge_measures={"board": "Its 2021 task"}, cases=content["datasets"][name]["cases"][:2], previews={},
                                     board=[{**line("alpha", 2.0, 1, [1, 1]), "challenge_measures": {"TRE": {"mean": 2, "std": 1}}}])
    page = site.drawn(json.dumps(content), [f"dataset/{name}"])[f"dataset/{name}"]
    head = '<h2>Phase &lt;one&gt; <span class="dim">The challenge\'s official leaderboard.</span></h2>'
    assert page.index(head) < page.index("scored as Its 2021 task scores") < page.index('<details class="more"><summary>Its paper</summary>') < page.index("carl")
    section = page.split(head)[1].split("</section>")[0]
    assert "2 entries, copied from its page on 2026-12-20." in section and "Its own &lt;note&gt;." in section and '<a href="https://x.org/ann" rel="noopener">ann</a>' in section
    assert re.findall(r"<th>([^<]+)</th>", section) == ["#", "User", "TRE"] and section.index("ann") < section.index("bob")
    assert f'<a href="{board["url"]}" rel="noopener">{board["url"]}</a>' in section
    del board["rows"]  # its rows come after the rest of the data: until then, no board
    assert "Phase &lt;one&gt;" not in site.drawn(json.dumps(content), [f"dataset/{name}"])[f"dataset/{name}"]


def test_an_address_in_quotes_is_a_link_that_leaves_them(drawn_data):
    assert value(drawn_data, """linked('Read "https://a.example/p/?x=1&y=2" & cite.')""") == (
        'Read &quot;<a href="https://a.example/p/?x=1&amp;y=2" rel="noopener">a.example/p/?x=1&amp;y=2</a>&quot; &amp; cite.')


def test_a_license_that_is_not_open_is_marked_wherever_its_method_is_ranked(drawn_data):
    """The license a method's line is marked with is beside its name in its dataset's table, in the first lines of a
    card and in a ranking over several datasets; the days its lines ran are on its page; what lines measured on two
    machines cost is not compared."""
    content = json.loads(drawn_data)
    base, app = plain(content, "registration"), next(iter(content["known"]))
    mine = {**line(content["known"][app]["app"], 1.0, 1, [1, 1]), "restriction": "CC BY-NC 4.0", "date": "2026-12-01"}
    content["datasets"] = {n: {**base, "title": n, "admitted": True, "previews": {}, "board": [mine, {**line("beta", 2.0, 2, [2, 2]), "machine": second}]}
                           for n, second in (("SetA", "m"), ("SetB", "other"))}
    a, b, together, home, method = (site.drawn(json.dumps(content), ["dataset/SetA", "dataset/SetB", "registration/together/SetA+SetB", "registration", f"method/{app}"]).values())
    for page in (a, b, together, home):
        assert page.count("CC BY-NC 4.0") >= 1
    assert "CC BY-NC 4.0" in home.split('<ol class="podium">')[1].split("</li>")[0] and "2026-12-01" in method and "Run from 2026-12-01 to 2026-12-01." in a
    assert '<td class="n best">1.0</td>' in a and '<td class="n best">1.0</td>' not in b


def test_how_a_method_learned_is_under_its_name_and_filters_its_boards(drawn_data):
    """A board says under each method how it learned, in its app.json's words or as not declared, and offers the choice of
    one way where it holds several; the zero field learned nothing and is not counted."""
    content = json.loads(drawn_data)
    base, app = plain(content, "registration"), next(iter(content["known"]))
    of, said = content["known"][app]["app"], lambda page: re.findall(r'<small class="learning">([^<]+)</small>', page)
    content["methods"][of]["learning"] = "training-free"
    content["datasets"] = {n: {**base, "title": n, "admitted": True, "previews": {}, "board": [line(of, 1.0, 1, [1, 1]), *more]}
                           for n, more in (("SetA", [line("beta", 2.0, 2, [2, 2])]), ("SetB", [line("beta", 2.0, 2, [2, 2])]), ("Alone", [line("identity", 9.0, None, None)]))}
    a, together, alone = site.drawn(json.dumps(content), ["dataset/SetA", "registration/together/SetA+SetB", "dataset/Alone"]).values()
    for page in (a, together):
        assert said(page) == ["training-free", "not declared"]
        assert '<select id="learning"><option value="">all</option><option>not declared</option><option>training-free</option></select>' in page
        assert 'id="learning"' not in site.rooted(page, "../", set())  # a page without script cannot filter
    assert said(alone) == ["training-free"] and 'id="learning"' not in alone


def test_the_ranks_on_each_case_are_one_of_the_measures_case_by_case(drawn_data):
    content = json.loads(drawn_data)
    base = plain(content, "registration")
    ranks = lambda *values: {"rows": {pair: {"tre": 1.0, "case_rank": v} for pair, v in zip(("p0", "p1"), values)}}
    content["datasets"] = {"SetA": {**base, "title": "SetA", "admitted": True, "previews": {}, "cases": ["p0", "p1"], "board": [
        {**line("alpha", 2.0, 1, [1, 2]), **ranks(1, 2.5)}, {**line("beta", 3.0, 2, [1, 2]), **ranks(2, 1.5)}]}}
    page = site.drawn(json.dumps(content), ["dataset/SetA"])["dataset/SetA"]
    assert '<option value="tre">TRE mm</option><option value="case_rank">Rank</option>' in page
    table = value(json.dumps(content), 'pairTable("SetA", "case_rank")')
    assert re.findall(r">([\d.]+)</a></td>", table) == ["1.0", "2.5", "2.0", "1.5"] and "--good" in table and "--bad" in table
    assert "The mean of a method's ranks on TRE and SDlogJ, on each pair alone: the lower the better." in table


def test_a_line_no_better_than_the_zero_field_is_shown_marked_and_not_ranked(drawn_data):
    content = json.loads(drawn_data)
    name = next(n for n, s in content["datasets"].items() if s["task"] == "registration" and len(s["cases"]) > 1)
    content["datasets"][name].update(cases=content["datasets"][name]["cases"][:2], previews={},
                                     board=[line("alpha", 2.0, 1, [1, 1]), {**line("shift", 9.5), "below_zero": True}, line("identity", 9.0)])
    page = site.drawn(json.dumps(content), [f"dataset/{name}"])[f"dataset/{name}"]
    assert "no better than no registration" in page


def test_the_about_page_leaves_the_rules_to_the_documentation(drawn_data):
    """The about page says why the exchange exists, what it commits to and who keeps it: the rules in full are the
    documentation's, a link away, and the site's data does not carry them."""
    about = site.drawn(drawn_data, ["about"])["about"]
    assert '<a href="https://docs.fidopt.io/protocol.html" rel="noopener">read them in full</a>' in about
    assert "protocol" not in json.loads(drawn_data) and "<pre>" not in about
    assert "Valentin Boussot and Matt McCormick" in about


def test_a_reader_ticks_challenges_to_rank_them_together(drawn_data):
    """A search by name stands before the gallery, in sight, and beside it the filters, folded: a row of chips a facet,
    the address keeping both. A card the name leaves out is hidden (to come back as the search changes), and the count and the filter's own
    link follow. Each card has a box beside its star, and a bar at the
    bottom of the screen says how many are ticked and, from two of them, ranks them together on the together page."""
    text = three_a_task(json.loads(drawn_data))
    pages = site.drawn(text, ["registration", "registration/filter/all+all+all+all/registration1", "registration/filter/intra+all+all+all/registration",
                              "registration/together/registration0+registration2", "datasets", "methods"])
    # the datasets and the methods are browsed the same way: a search in sight, the filters folded beside it
    for page in ("datasets", "methods"):
        assert '<div class="browse"><div id="filters"><label class="seek" data-script><input id="find" type="search"' in pages[page]
        assert f'<details><summary class="btn">Filters</summary><search aria-label="Filter the {page}"><div class="facets"><div class="facet">' in pages[page]
    every, one, some = pages["registration"], pages["registration/filter/all+all+all+all/registration1"], pages["registration/filter/intra+all+all+all/registration"]
    shown = lambda page: re.findall(r'<article class="shot challenge" data-dataset="([^"]+)">', page)
    hidden = lambda page: re.findall(r'<article class="shot challenge" data-dataset="([^"]+)" hidden>', page)
    # the bar: before the gallery and the line that says how to compare; the name, then a facet a row
    bar = every.split('<search aria-label="Filter the challenges">')[1].split("</search>")[0]
    assert every.index("<search") < every.index('class="shot challenge"') < every.index("Tick two or more challenges to rank the methods over them together.")
    assert "In blue: the contours and landmarks of the fixed image" in every  # what a card's picture shows
    assert re.findall(r'<div class="facet"><span>([^<]+)</span>', bar) == ["Modalities", "Ground truth"] and "<details" not in bar  # a facet all the datasets share is not offered
    assert '<div id="filters"><label class="seek" data-script><input id="named" type="search"' in every and 'class="chip on"' not in every.split('<div id="filters">')[1].split("<details>")[0]
    assert '<a class="chip on" href="#/registration/filter/all+all+all+all/registration" title="Leave out this filter">' in some  # a filter in force stays in sight, and is left out from there
    assert 'href="#/registration/filter/all+all+all+program">' in bar and hidden(every) == []
    assert f"<b>{len(shown(every))}</b> challenges shown" in every and "Rank these" not in every
    # a name: the cards it leaves shown, the others hidden; the chips and the other board keep the name
    assert shown(one) == ["registration1"] and sorted(hidden(one)) == sorted(set(shown(every)) - {"registration1"})
    assert 'value="registration1"' in one and "<b>1</b> challenge shown" in one and "Rank these" not in one
    assert '<a class="chip" href="#/registration/filter/all+all+all+program/registration1">' in one and 'href="#/registration/filter/all+all+all+all/registration1?research"' in one
    n = len(shown(some))
    assert n == len(set(shown(some))) and {"registration0", "registration1", "registration2"} <= set(shown(some))
    assert f'<b>{n}</b> challenges shown</p>' in some and '<a class="btn" href="#/registration/together/' in some and f"Rank these {n} datasets together</a>" in some
    # a name typed in the address reaches no markup: what is not a letter, a digit, "_", "." or "-" is dropped
    evil = site.drawn(text, ['registration/filter/all+all+all+all/x"style="position:fixed"onmouseover="alert(1)'])
    evil = next(iter(evil.values()))
    assert 'onmouseover="' not in evil and 'style="position' not in evil and '"style=' not in evil
    # a box a card to rank it with others, distinct from its star; the bar at the bottom hidden while nothing is ticked
    card = every.split('data-dataset="registration0">')[1].split("</article>")[0]
    assert '<label class="compare" data-script><input type="checkbox" name="compare" aria-label="Rank registration0 with others" value="registration0">Rank with others</label>' in card and '<button class="star"' in card
    assert '<aside class="tray" id="tray" aria-label="Challenges ticked" data-script hidden>' in every
    # ticked, the bar says how many and ranks them together from two
    drawn = value(text, '{one, ticked: pages.registration()}',
                  'PICKED.add("registration0"); PICKED.add("segmentation0"); const one = tray("registration"); PICKED.add("registration2");')
    assert '<p><b>1</b> selected</p><a class="btn primary" role="link" aria-disabled="true">Rank them together</a>' in drawn["one"]
    ticked = drawn["ticked"]
    assert '<aside class="tray" id="tray" aria-label="Challenges ticked" data-script><div class="wrap"><p><b>2</b> selected</p>' in ticked
    assert '<a class="btn primary" href="#/registration/together/registration0+registration2">Rank them together</a>' in ticked
    assert ticked.count('value="registration0" checked>') == 1 and ticked.count('value="registration1">') == 1
    bar = value(text, 'tray("registration")',
                'for (const d of shownBy({value: "Registration  1", dataset: {list: matching("registration", {}).join("+")}})) PICKED.add(d); PICKED.add("registration0");')
    assert '<b>2</b> selected</p><a class="btn primary" href="#/registration/together/registration1+registration0">' in bar
    together = pages["registration/together/registration0+registration2"]  # where the bar leads
    assert "<h1>2 datasets ranked together</h1>" in together and "<b>alpha</b> and <b>beta</b> share the best mean rank over the 2 datasets." in together


def test_a_dataset_s_page_ends_with_its_truth_to_audit(drawn_data):
    """No page of its own: a dataset's page ends with its truth, its versions and the case to correct; a case named in
    the address opens its correction form, and offers to draw it. No page names KonfAI Scout where it found nothing."""
    content = json.loads(drawn_data)
    d1, s1 = next((k, s) for k, s in content["datasets"].items() if s["task"] == "segmentation" and len(s["cases"]) > 1)
    method = next(m for m, info in content["methods"].items() if info.get("task") == "segmentation")
    case = s1["cases"][0].replace("/", "__")
    pages = site.drawn(json.dumps(content), [f"dataset/{d1}", f"dataset/{d1}/truth/{case}", "contribute", f"method/{slug(method)}", "about"])
    truth = pages[f"dataset/{d1}"].split('<section id="truth">')[1]
    assert 'id="truth-case"' in truth and 'id="correction"' not in truth
    assert "One version so far: no correction has been taken yet." in truth
    assert 'id="correction"' in pages[f"dataset/{d1}/truth/{case}"] and f'value="{case}" selected' in pages[f"dataset/{d1}/truth/{case}"]
    assert 'data-retouch="labels"' in pages[f"dataset/{d1}/truth/{case}"]
    assert not [page for page, drawn in pages.items() if "scout" in drawn.lower()]


def test_what_scout_found_is_on_the_contribute_page_alone(drawn_data):
    """A dataset's page and a method's say nothing of it. The Contribute page counts the places of a ground truth, each
    once however many results it was seen on, and opens their cards, with the way to correct each."""
    content = json.loads(drawn_data)
    name, entry = next((k, s) for k, s in content["datasets"].items() if s["task"] == "segmentation" and len(s["cases"]) > 1)
    of, info = next((k, m) for k, m in content["methods"].items() if m.get("task") == "segmentation")
    method, case = of, entry["cases"][0]
    entry.update(admitted=True, board=[{**line(method, 0.0, 1, [1, 1]), "dice": 0.8}])
    remark = {"case": case, "method": method, "structure": "liver_tip", "date": "2026-11-24", "truth": True, "severity": "moderate", "confidence": 0.7, "defect": "reference_error", "text": "The top is cut <flat> (m001, v02; 12 mm). It goes on for three slices (l04).",
              "report": "fideus-labs/fidopt-results/resolve/main/scout/m/a method/x.scout/c--liver_tip", "id": "o002", "box": [[0, 0, 0], [10, 10, 10]]}
    entry["scout"] = [remark, {**remark, "box": [[1, 1, 1], [12, 12, 12]], "text": "the same again"}, {**remark, "truth": False, "defect": "under_segmentation", "text": "the result misses a part"}]
    pages = site.drawn(json.dumps(content), [f"dataset/{name}", f"dataset/{name}/truth/{slug(case)}", f"method/{slug(of)}", "contribute"])
    assert [page for page, drawn in pages.items() if "scout" in drawn.lower()] == ["contribute"]
    assert re.search(rf'data-play="{name}">[^<]*<small>1</small>', pages["contribute"])
    draw = site.DRAW.split("process.stdout")[0] + "process.stdout.write(vm.runInThisContext('n => JSON.stringify([findings(n, places().map(([, ...line]) => line)), findings(n, [[2, SETS[n].scout[2]]])])')(routes[0]));"
    done = subprocess.run(["node", "-e", draw, "--", *(str(WEB / n) for n in site.SCRIPTS if n != "app.js")], input=json.dumps({"data": json.dumps(content), "routes": [name]}), capture_output=True, text=True, check=True)
    truth, result = json.loads(done.stdout)
    assert "<h4>The top is cut &lt;flat&gt; (12 mm)</h4>" in truth and "<p>It goes on for three slices.</p>" in truth and "seen on 2 results" in truth and "liver tip" in truth and "the same again" not in truth and "misses a part" not in truth
    assert truth.count("data-correct") == 1 and "The result misses a part" in result and "data-correct" not in result and "liver tip · a part is missed" in result
    assert "/datasets/fideus-labs/fidopt-results/resolve/main/scout/m/a%20method/x.scout/c--liver_tip/judge/o002-contours.png" in truth and truth.count("data-report") == 1 and 'data-shot="whole"' in truth
    assert "Is the ground truth wrong here?" in truth and "Is the result wrong here?" in result and truth.count("data-say") == 3


def test_the_page_never_says_a_shown_measure_is_ranked():
    assert set(re.findall(r'"([a-z_0-9]+)"', (WEB / "model.js").read_text().split("const SHOWN")[1].split(";")[0])) == set(tables.SHOWN)


def test_no_script_takes_the_name_of_another_s_function():
    """The scripts are joined in one: a function defined twice would silently replace the first."""
    names = re.findall(r"^(?:async )?function (\w+)", "\n".join((WEB / name).read_text() for name in SCRIPTS), re.M)
    assert not {name for name in names if names.count(name) > 1}


def test_a_table_kept_and_what_beats_the_leader_name_each_method_as_it_ran(drawn_data):
    """csvOf gives the version a line's results are of, not the method's now; beyond names a method once, by its best run
    over at least half of the structures."""
    content = json.loads(drawn_data)
    run = lambda method, value, version, **more: {**line(method, value), "rank": None, "version": version, **more}
    content["datasets"]["SetA"] = {**plain(content, "registration"), "title": "SetA", "admitted": True, "previews": {}, "board": [
        {**line("alpha", 3.0, 1.0, [1, 1]), "version": "1.0"}, run("beta", 2.0, "2.0"), run("beta", 1.5, "2.1", machine="other"), run("pi", 2.5, "3.0"), run("beta", 1.2, "2.2", coverage=[1, 5])]}
    csv, best = value(json.dumps(content), '[csvOf(["SetA"]).split("\\n").map(l => l.split(",").slice(2, 4).join(" ")), beyond("SetA")]')
    assert csv[1:5] == ["alpha 1.0", "beta 2.0", "beta 2.1", "pi 3.0"]
    assert best.count("beta") == 1 and "1.5" in best and "pi" in best
    content["datasets"]["SetA"]["cases"], content["datasets"]["SetA"]["board"][0]["rows"] = ["p0", "p1"], {"p0": {"tre": 2.5, "sdlogj": 0.1, "case_rank": 1.5, "date": "2026-12-16"}, "p1": {"error": "out of memory", "date": "2026-12-18"}}
    assert [row.split(",")[6:] for row in value(json.dumps(content), 'csvOf(["SetA"], true)').splitlines()] == [
        ["date", "case", "TRE mm", "SDlogJ", "Rank", "error"], ["2026-12-16", "p0", "2.5", "0.1", "1.5", ""], ["2026-12-18", "p1", "", "", "", "out of memory"]]


def test_a_round_of_practice_is_scored_and_only_an_accepted_correction_earns_points():
    """damage harms one structure at its rim, and says how many voxels it changed; the score is how much of it is gone.
    Points for real are of the merged corrections alone, by the severity each says, an unknown one the least."""
    empty = json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}})
    ask = """const n = 20, whole = Uint8Array.from({length: n ** 3}, (_, i) => { const [x, y, z] = [i % n, Math.floor(i / n) % n, Math.floor(i / n / n)]; return x > 4 && x < 15 && y > 4 && y < 15 && z > 4 && z < 15 ? 7 : x === 2 && y === 2 && z === 2 ? 3 : 0; });
      const round = rolls => { const drawn = whole.slice(), done = damage(drawn, [n, n, n], [1, 1, 2], () => rolls.length > 1 ? rolls.shift() : rolls[0]), off = [...drawn.keys()].filter(i => drawn[i] !== whole[i]);
        return [done.structure, done.adds, done.changed === off.length && off.length > 20, off.every(i => done.adds ? whole[i] === 0 && drawn[i] === 7 : whole[i] === 7 && drawn[i] === 0), repaired(drawn, whole, done.changed), repaired(whole, whole, done.changed)]; };
      const sent = [["ana", "merged", "major"], ["ana", "open", "critical"], ["bo", "merged", "constructor"], ["bo", "merged"], ["cy", "closed", "major"]].map(([by, status, severity]) => ({by, status, severity}));"""
    lost, added, who, levels = value(empty, "[round([0.9]), round([0.2]), repairers(sent), [0, 99, 100, 400, 1600].map(level)]", ask)
    assert lost == [7, False, True, True, 0, 100] and added == [7, True, True, True, 0, 100]
    assert who == [{"by": "ana", "points": 30, "accepted": 1, "waiting": 1}, {"by": "bo", "points": 20, "accepted": 2, "waiting": 0}]
    assert levels == [1, 1, 2, 3, 5]


def test_a_model_s_click_changes_only_the_part_pointed_at():
    """patch (retouch.js): what a model's answer adds to a structure, or takes from it, where the reader clicked."""
    source = (site.WEB / "retouch.js").read_text()
    patch = source[source.index("function patch("):source.index("// What is drawn, as the corrected file of")]
    said = """const row = s => Uint8Array.from(s, c => +c), on = (drawn, said, x, adds) => { const d = row(drawn), n = patch(d, [10, 1, 1], row(said), [x, 0, 0], 1, adds, [1, 1, 1]); return d.join("") + " " + n; };
      const cube = new Uint8Array(27);
      // a structure of 60 x 60 with a square of 9 too many on its side; the model leaves out the square and the structure's whole edge
      const w = 80, inside = (i, x, y, side) => i % w >= x && i % w < x + side && Math.floor(i / w) >= y && Math.floor(i / w) < y + side, all = f => Uint8Array.from({length: w * w}, (_, i) => +f(i));
      const drawn = all(i => inside(i, 5, 5, 60) || inside(i, 65, 30, 9)), model = all(i => inside(i, 6, 6, 58)), square = d => d.reduce((n, v, i) => n + (v && inside(i, 65, 30, 9)), 0);
      const taken = [[69, 34], [66, 31]].map(at => { const d = drawn.slice(), n = patch(d, [w, w, 1], model, [...at, 0], 1, false, [1, 1, 5]); return [square(d), n - 81 + square(d)]; });
      console.log(JSON.stringify([on("0011002200", "0011110110", 4, true), on("1111000011", "1100000000", 3, false), on("0000000000", "0011100000", 8, true),
                                  on("0022200000", "0011110000", 3, true), patch(cube, [3, 3, 3], new Uint8Array(27).fill(1), [1, 1, 1], 7, true), taken]))"""
    ran = subprocess.run(["node", "-e", patch + said], capture_output=True, text=True, check=True)
    assert json.loads(ran.stdout) == ["0011112200 2", "1100000011 2", "0000000000 0", "0011110000 4", 27, [[0, 29], [0, 29]]]  # 29 of the 236 voxels of its edge


def test_a_truth_s_versions_are_shown_and_the_one_ranked_is_said(drawn_data):
    """A versioned truth lists its versions, the newest first, with what changed and its corrections; when no method
    has been scored on the newest, the page says the leaderboard ranks an older one."""
    content = json.loads(drawn_data)
    name = next(k for k, s in content["datasets"].items() if s["cases"])
    first, second = "0190d3a2-0000-7000-8000-000000000001", "0190d3a2-0001-7000-8000-000000000002"
    content["datasets"][name]["truth"] = {**content["datasets"][name]["truth"], "ranked": first, "versions": [
        {"id": first, "date": "2026-01-01", "what": "as released"},
        {"id": second, "date": "2026-02-01", "what": "the liver of case 3", "corrections": ["https://huggingface.co/datasets/fideus-labs/fidopt/discussions/7"]}]}
    truth = site.drawn(json.dumps(content), [f"dataset/{name}"])[f"dataset/{name}"].split('<section id="truth">')[1]
    assert truth.index(second) < truth.index(first) and '>#7</a>' in truth
    assert "The leaderboard ranks an older version" in truth


# A reader's browser under node, signed in with Hugging Face (its token held for the tab), @huggingface/hub and Hugging
# Face's API mocked: what a correction's pull request holds, and what the corpus's pull requests list.
BROWSER = r"""
const fs = require("fs"), vm = require("vm");
const [data, ...scripts] = process.argv.slice(1);
globalThis.FIDOPT_DATA = fs.readFileSync(data, "utf8");
globalThis.sessionStorage = {getItem: key => key === "fidopt-hf-signed" ? JSON.stringify({token: "hf_oauth_reader", name: "jdoe", until: Date.now() + 3600e3}) : null};
for (const file of scripts) vm.runInThisContext(fs.readFileSync(file, "utf8"), {filename: file});
{  // a block: the page's scripts hold names of their own
const opened = [], asked = [];
globalThis.HUB_MOCK = {uploadFiles: async commit => { opened.push(commit); return {pullRequestUrl: `https://huggingface.co/datasets/fideus-labs/fidopt/discussions/${opened.length}`}; }};
vm.runInThisContext("loadHub = async () => globalThis.HUB_MOCK");
const json = text => ({ok: true, status: 200, json: async () => JSON.parse(text)});
const hub = JSON.parse(process.env.FIDOPT_HUB);  // {pulls, files: what each one's head holds}
globalThis.fetch = async (address, options = {}) => {
  asked.push([String(address), options.headers?.Authorization ?? ""]);
  const url = new URL(address, "https://fidopt.io/"), [, num, path] = url.pathname.match(/refs%2Fpr%2F(\d+)\/(.+)$/) ?? [];
  if (url.host !== "huggingface.co") return {ok: false, status: 404};  // a static host: no votes kept
  if (!url.pathname.endsWith("/discussions") && !num) return {ok: false, status: 404};
  const repo = url.pathname.includes("/fidopt-restrictive/") ? hub.restrictive : hub;  // the corpus of each license
  const per = hub.per ?? 50, at = per * (+url.searchParams.get("p") || 0);  // Hugging Face's pages of pull requests
  if (num && url.pathname.startsWith("/datasets/")) return json(Object.fromEntries(repo.files[num])[path]);
  const under = num && repo.files[num].filter(([file]) => file.startsWith(`${path}/`));
  return under ? (under.length ? json(JSON.stringify(under.map(([file]) => ({type: "file", path: file})))) : {ok: false, status: 404})
    : json(JSON.stringify({discussions: repo.pulls.slice(at, at + per), count: repo.pulls.length, start: at}));
};
const bytes = async commit => ({...commit, files: await Promise.all(commit.files.map(async f => ({path: f.path, bytes: [...new Uint8Array(await f.content.arrayBuffer())]})))});
(async () => {
  const urls = [await openCorrection({dataset: "Set", case: "pair/fixed", what: "labels", note: "the mass\nis out, ask @someone"},
                                     {"labels.nii.gz": new Blob(["fixed"])}, "12 pixels: liver (+12)"),
                await openCorrection({dataset: "Set", case: "c2", what: "labels", note: "n"}, {"labels.nii.gz": new Blob(["nifti"])})];
  vm.runInThisContext('SETS.Closed = {restriction: "CC BY-NC 4.0"}');  // a dataset under non-commercial terms
  urls.push(await openCorrection({dataset: "Closed", case: "c3", what: "labels", note: "n"}, {"labels.nii.gz": new Blob(["nc"])}));
  const list = await corrections(), table = correctionsTable(list.filter(c => c.dataset === "Set"));
  const hand = byHand({dataset: "Set", case: "c2", what: "landmarks", note: "wrong"}, {"labels.nii.gz": new Blob(["x"]), "liver_1_.nii.gz": new File(["x"], "liver (1).nii.gz")});
  const points = (name, text) => new File([text], name), pair = (a, b) => checked("Set", "c1", "landmarks", [points("moving_landmarks.csv", b), points("fixed_landmarks.csv", a)]);
  vm.runInThisContext('SETS.Set = {task: "registration", truth: {}, cases: ["c1"]}');
  const checks = [await pair("1,2,3\n4,5,6\n", "1,2,3\nnan,nan,nan\n"), await pair("x,y,z\n1,2,3", "1,2,3"), await pair("1,2,3", "1,2,3\n4,5,6"),
                  await checked("Set", "c1", "landmarks", [points("fixed_landmarks.csv", "1,2,3")]), await checked("Set", "c1", "labels", [points("labels.mha", "x")])];
  vm.runInThisContext('SETS.Half = {task: "segmentation", from: {dataset: "Set", images: ["fixed"]}, truth: {}, cases: ["c1"]}');  // made of the fixed images alone
  const concerned = [["Set", "fixed_labels"], ["Set", "moving_labels"], ["Set", "landmarks"], ["Half", "labels"]].map(([dataset, what]) => ["Half", "Set"].filter(d => concerns({dataset, what, case: "c1"}, d)));
  const slice = data => ({data: Float32Array.from(data), dims: [2, 1], spacing: [1, 1], origin: [0, 0], direction: [1, 0, 0, 1]});
  globalThis.readWhole = async () => slice([1, 0]);  // the reference, then the reader's: interpolated, then whole values
  for (const made of [[0.5, 0], [1, 1]]) { globalThis.readMade = async () => slice(made); checks.push(await checked("Set", "c1", "labels", [points("labels.nii.gz", "x")])); }
  const named = ["correction.json", "../my labels.nii.gz", ".hidden"].map(packaged);
  vm.runInThisContext("made = null"); const reads = globalThis.fetch;  // the restrictive corpus unread: the open one's still listed
  globalThis.fetch = async (address, options) => String(address).includes("/fidopt-restrictive/") ? {ok: false, status: 503} : reads(address, options);
  const partial = await corrections();
  vm.runInThisContext("made = null"); globalThis.fetch = async () => ({ok: false, status: 401});
  console.log(JSON.stringify({opened: await Promise.all(opened.map(bytes)), urls, list, table, hand, named, checks, concerned, asked, unread: correctionsTable(await corrections()),
                                partial: {datasets: partial.map(c => c.dataset), unread: partial.unread}}));
})();
}
"""


@pytest.mark.parametrize("left", [{}, {"y": ["b"]}])
def test_a_result_scored_in_the_page_has_the_rows_of_fidopt_score(left):
    """own.js's ownRows is the twin of rows_segmentation and on_own: a structure missed on a case counts 0 and has no
    distance, one written where the truth has none counts 0 (unless the case does not annotate it), one no result holds is left out."""
    labels = {"1": "a", "2": "b", "3": "c"}
    case = {"Result:Truth:Dice:1": [0.8, 0.0], "Result:Truth:Dice:2": [0.6, None], "Result:Truth:Dice:3": [0.0, 0.0],
            "Result:Truth:HD95:1": [2.0, 99.0], "Result:Truth:HD95:2": [4.0, None], "Result:Truth:HD95:3": [99.0, 99.0],
            "Result:Truth:SurfaceDice:1": [0.5, 0.0], "Result:Truth:SurfaceDice#2:2": [0.7, None], "Result:Truth:SurfaceDice:3": [0.0, 0.0],
            "Result:Truth:MissingLabels": [0, 1], "Result:Truth:MissingLabels#2": [0, 0], "Result:Truth:MissingLabels#3": [1, 1],
            "Truth:Result:MissingLabels": [0, 0], "Truth:Result:MissingLabels#2": [0, 1], "Truth:Result:MissingLabels#3": [0, 0]}
    report = {"case": {key: dict(zip(("P000", "P001"), values)) for key, values in case.items()}}
    script = (WEB / "own.js").read_text() + f"\nconsole.log(JSON.stringify(ownRows({json.dumps({'truth': {'labels': labels, 'not_annotated': left}})}, {json.dumps(report)}, ['x', 'y'])))"
    rows = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True).stdout)
    present, written = {"P000": [1, 2, 3], "P001": [1, 3]}, {"P000": [1, 2], "P001": [2]}
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(evaluation, "descriptor", lambda _: {"truth": {"labels": labels}})
        scored = evaluation.rows_segmentation("Set", report, {c: {"present": present[c], "written": written[c]} for c in present})
    own = {n for row in scored.values() for n in row["per_structure"] if n not in row["missing"]}
    assert own == {"a", "b"}
    assert list(rows) == ["x", "y"]
    for page, row in zip(rows.values(), (tables.on_own(tables.annotated({**row, "case": case}, {"truth": {"not_annotated": left}}), own) for case, row in zip("xy", scored.values()))):
        structures = {labels[i]: [v["dice"], v["hd95"], v["sdice"]] for i, v in page.pop("structures").items()}
        assert structures == {name: values for name, values in row["per_structure"].items() if name in own and name not in row["spurious"]}
        assert page == {k: row[k] if row[k] is None else pytest.approx(row[k]) for k in ("dice", "sdice", "hd95")}


def correction_pr(num: int, status: str, by: str, dataset: str, case: str, note: str) -> tuple[dict, list]:
    """A pull request as Hugging Face lists it, and its files: a correction.json under corrections/."""
    folder = f"corrections/{dataset}/{case}/20261120T100000-{by}"
    return ({"num": num, "status": status, "author": {"name": by}, "createdAt": "2026-11-20T10:00:00.000Z", "title": f"Correct the reference of {dataset}, case {case}", "isPullRequest": True},
            [[f"{folder}/correction.json", json.dumps({"dataset": dataset, "case": case, "what": "labels", "note": note, "by": "someone else", "files": ["labels.nii.gz"]}, indent=1)],
             [f"{folder}/labels.nii.gz", "version https://git-lfs.github.com/spec/v1"]])


def test_a_correction_is_a_pull_request_on_the_corpus_and_the_corpus_lists_them(tmp_path, monkeypatch, drawn_data):
    """An uploaded file opens one commit as a pull request on fideus-labs/fidopt, under the reader's token:
    corrections/<dataset>/<case>/<timestamp>-<reader>/ holds correction.json and the correction. The corpus's pull requests that add a correction are listed with their status
    (open, accepted once merged, not accepted once closed), every page of them, under their Hugging Face authors; one
    that corrects nothing is not listed, and pull requests that cannot be read are said to be so.
    By hand, the reader is told the exact name to give their file, the one correction.json lists."""
    pulls, files = zip(*[correction_pr(9, "merged", "jdoe", "Set", "c1", "the <b>liver</b>"), correction_pr(8, "open", "ann", "Set", "c2", "too short"),
                         correction_pr(7, "closed", "jdoe", "Other", "c9", "off")])
    restricted, restricted_files = correction_pr(5, "open", "kim", "Closed", "c3", "the cyst")
    hub = {"pulls": [*pulls, {"num": 6, "status": "open", "author": {"name": "corpus"}, "createdAt": "2026-11-19T00:00:00Z", "title": "Add a dataset", "isPullRequest": True}],
           "files": {**{str(p["num"]): f for p, f in zip(pulls, files)}, "9": [*files[0], *files[2]], "6": [["Set/test/c1/image.ome.zarr/zarr.json", "{}"]]},
           "per": 2,  # two pages of two
           "restrictive": {"pulls": [restricted], "files": {"5": restricted_files}}}
    (tmp_path / "data.json").write_text(drawn_data)
    monkeypatch.setenv("FIDOPT_HUB", json.dumps(hub))
    done = subprocess.run(["node", "-e", BROWSER, "--", str(tmp_path / "data.json"), *(str(WEB / n) for n in SCRIPTS if n != "app.js")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    seen = json.loads(done.stdout)
    first, upload, closed = seen["opened"]
    assert "- Changes: 12 pixels: liver (+12)" in first["commitDescription"] and "Changes" not in upload["commitDescription"]
    assert closed["repo"] == {"type": "dataset", "name": "fideus-labs/fidopt-restrictive"}  # never the open corpus
    for commit in (first, upload):  # one commit, as a pull request, under the reader's token
        assert commit["repo"] == {"type": "dataset", "name": "fideus-labs/fidopt"} and commit["isPullRequest"] is True
        assert commit["accessToken"] == "hf_oauth_reader" and commit["useXet"] is False
    folder = first["files"][0]["path"].rsplit("/", 1)[0]
    assert re.fullmatch(r"corrections/Set/pair__fixed/\d{14}-jdoe", folder)
    files = {f["path"].removeprefix(folder + "/"): bytes(f["bytes"]) for f in first["files"]}
    assert list(files) == ["correction.json", "labels.nii.gz"] and files["labels.nii.gz"] == b"fixed"
    assert json.loads(files["correction.json"]) == {"dataset": "Set", "case": "pair/fixed", "what": "labels",
                                                    "note": "the mass\nis out, ask @someone", "by": "jdoe", "files": ["labels.nii.gz"]}
    assert first["commitTitle"] == "Correct the reference of Set, case pair/fixed"
    description = first["commitDescription"]
    assert "[pair/fixed](https://fidopt.io/#/dataset/Set/truth/pair__fixed)" in description and "> the mass\n> is out, ask @\u200bsomeone" in description
    assert "- What: corrected labels" in description and "- By: jdoe, on Hugging Face" in description and f"`{folder}/labels.nii.gz`" in description
    assert upload["commitTitle"] == "Correct the reference of Set, case c2"
    paths = [f["path"] for f in upload["files"]]
    assert [p.rsplit("/", 1)[1] for p in paths] == ["correction.json", "labels.nii.gz"] and paths[0].startswith("corrections/Set/c2/")
    assert json.loads(bytes(upload["files"][0]["bytes"]))["what"] == "labels" and bytes(upload["files"][1]["bytes"]) == b"nifti"
    assert seen["urls"][:2] == ["https://huggingface.co/datasets/fideus-labs/fidopt/discussions/1", "https://huggingface.co/datasets/fideus-labs/fidopt/discussions/2"]
    # the corpus's correction pull requests, each where its path puts it and under its Hugging Face author; one that also
    # holds what was merged before it (9, with 7's) takes none of it
    assert [(c["pr"], c["dataset"], c["slug"], c["status"], c["by"]) for c in seen["list"]] == [
        (9, "Set", "c1", "merged", "jdoe"), (8, "Set", "c2", "open", "ann"), (7, "Other", "c9", "closed", "jdoe"), (5, "Closed", "c3", "open", "kim")]
    assert seen["list"][-1]["url"] == "https://huggingface.co/datasets/fideus-labs/fidopt-restrictive/discussions/5"
    # a correction counts for the datasets on the file it replaces, and for no other
    assert seen["concerned"] == [["Half", "Set"], ["Set"], ["Set"], ["Half", "Set"]]
    table = seen["table"]
    assert ">accepted<" in table and ">open<" in table and "<td>labels</td>" in table and ">not accepted<" not in table and "Other" not in table
    assert 'href="https://huggingface.co/datasets/fideus-labs/fidopt/discussions/9"' in table and "the &lt;b&gt;liver&lt;/b&gt;" in table
    pages = [a for a, _ in seen["asked"] if "/discussions?" in a]
    assert set(pages) == {f"https://huggingface.co/api/datasets/fideus-labs/{r}/discussions?type=pull_request&p={p}"
                          for r, p in (("fidopt", 0), ("fidopt", 1), ("fidopt-restrictive", 0))}
    to_hub = [a for a in seen["asked"] if a[0].startswith("https://huggingface.co/")]
    assert to_hub and all(token == "Bearer hf_oauth_reader" for _, token in to_hub)
    assert all("hf_oauth_reader" not in token for address, token in seen["asked"] if not address.startswith("https://huggingface.co/"))
    assert seen["unread"].startswith('<p class="small">The corrections cannot be read just now')
    assert seen["partial"] == {"datasets": ["Set", "Set", "Other"], "unread": ["fideus-labs/fidopt-restrictive"]}
    # without the sign-in: where to upload, and what
    hand = seen["hand"]
    assert re.search(r'href="https://huggingface.co/datasets/fideus-labs/fidopt/upload/main/corrections/Set/c2/\d{14}-reader"', hand)
    said = json.loads(unquote(re.search(r'download="correction.json" href="data:application/json,([^"]+)"', hand)[1]))
    assert said == {"dataset": "Set", "case": "c2", "what": "landmarks", "note": "wrong", "files": ["labels.nii.gz", "liver_1_.nii.gz"]}
    assert re.findall(r'<a download="([^"]+)" href="blob:', hand) == said["files"] and "Correct the reference of Set, case c2" in hand
    # a file is read before it is sent: what it holds, or why it cannot go
    *others, between, whole = seen["checks"]
    assert between == {"wrong": "it holds 0.5, between two labels: it was interpolated. Resample a label map with the nearest neighbor"} and whole["changes"] == "1 pixel: 1 (+1)"
    assert [next(iter(c.items())) for c in others] == [
        ("said", "2 points in each image."), ("wrong", "fixed_landmarks.csv, row 1: a row is x,y,z, numbers alone, with no header"),
        ("wrong", "the fixed image has 1 points, the moving one 2: a row is the same point in both"),
        ("wrong", "choose the two files together, fixed_landmarks.csv and moving_landmarks.csv"), ("wrong", "save it as a .nii.gz file")]
    assert seen["named"] == ["corrected.json", "my_labels.nii.gz", "hidden"]  # never correction.json, no path, no hidden file


def test_a_corrected_file_is_compared_on_the_voxels_whatever_the_order_of_its_axes():
    """A tool may write the same image with an axis reversed or two swapped: the same voxels, read in the corpus's order
    before they are compared. An image moved by a voxel, or on other voxels, is not on the same grid."""
    grid = {"data": list(range(6)), "dims": [3, 2], "spacing": [1, 2], "origin": [0, 0], "direction": [1, 0, 0, 1]}
    turned = {"data": [2, 5, 1, 4, 0, 3], "dims": [2, 3], "spacing": [2, 1], "origin": [2, 0], "direction": [0, -1, 1, 0]}  # y first, then x backward
    moved = {**turned, "origin": [3, 0]}
    held = lambda image: f"{{...{json.dumps(image)}, data: Int16Array.from({image['data']})}}"
    empty = json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}})
    assert value(empty, f"[sameVoxels({held(turned)}, {held(grid)}), sameVoxels({held(moved)}, {held(grid)}), [...inOrder({held(grid)}, {held(turned)})]]") == [True, False, grid["data"]]


def test_a_point_is_found_in_a_tilted_volume():
    """A point of the world, back to its voxel in a volume no axis of which is the world's: what every registered image, label and
    landmark is drawn with."""
    tilted = {"dims": [40, 40, 40], "spacing": [1, 2, 3], "origin": [5, -7, 11], "direction": [v / 3 for v in (2, -1, 2, 2, 2, -1, -1, 2, 2)]}
    voxel = [10, 20, 30]
    point = [o + sum(tilted["direction"][3 * r + c] * tilted["spacing"][c] * v for c, v in enumerate(voxel)) for r, o in enumerate(tilted["origin"])]
    empty = json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}})
    assert value(empty, f"toIndex({json.dumps(tilted)}, {point})") == pytest.approx(voxel)


def test_an_image_is_drawn_on_another_grid_where_the_field_sends_each_voxel():
    """An image whose value is a sum of the world's coordinates, read back on a tilted grid: each voxel holds that sum at
    its own point, moved by the field."""
    image = {"dims": [20, 20, 20], "spacing": [2, 3, 1], "origin": [-20, -30, -10], "direction": [1, 0, 0, 0, 1, 0, 0, 0, 1]}
    grid = {"dims": [3, 2, 2], "spacing": [1, 2, 3], "origin": [1, -2, 0], "direction": [v / 3 for v in (2, -1, 2, 2, 2, -1, -1, 2, 2)]}
    total = lambda p: p[0] + 10 * p[1] + 100 * p[2]
    world = lambda g, index: [g["origin"][r] + sum(g["direction"][3 * r + c] * g["spacing"][c] * v for c, v in enumerate(index)) for r in range(3)]
    voxels = lambda g: [(i, j, k) for k in range(g["dims"][2]) for j in range(g["dims"][1]) for i in range(g["dims"][0])]
    held = f"{{...{json.dumps(image)}, components: 1, data: Float32Array.from({[total(world(image, v)) for v in voxels(image)]})}}"
    field = "{u: Float32Array.from([-1, 0.5, 2]), size: [1, 1, 1], step: [1, 1, 1], low: [0, 0, 0]}"  # z, y, x: (2, 0.5, -1) everywhere
    empty = json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}})
    still, moved = value(empty, f"[null, fieldSampler({field})].map(by => [...resample({json.dumps(grid)}, {held}, false, by).data])")
    assert still == pytest.approx([total(world(grid, v)) for v in voxels(grid)], rel=1e-5)
    assert moved == pytest.approx([v + total((2, 0.5, -1)) for v in still], rel=1e-5)


def test_the_viewer_keeps_the_last_images_read():
    """A cache with a limit forgets what was asked for the longest ago, and a read that failed is tried again."""
    empty = json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}})
    ask = 'const kept = recent(2); for (const key of ["a", "b", "a", "c"]) once(kept, key, async () => key);'
    assert value(empty, "[[...kept.keys()], [...distinct([0, 0, 3, 3, 0, 1])]]", ask) == [["a", "c"], [0, 3, 1]]


def test_a_correction_is_sent_signed_in_with_hugging_face_or_by_hand_without_a_client_id(drawn_data):
    """Without a client the case's form shows how to open the pull request on Hugging Face; with one, it asks for the
    sign-in first, at the site's own address alone: Hugging Face sends a reader back nowhere else. Each says where the
    correction goes and that the maintainers review it there. Nothing keeps a correction on the site's host any more."""
    content = json.loads(drawn_data)
    dataset, info = next((k, s) for k, s in content["datasets"].items() if s["task"] == "segmentation" and s["cases"])
    routes = [f"dataset/{dataset}/truth/{info['cases'][0].replace('/', '__')}", f"dataset/{dataset}"]
    alone, signing = site.drawn(json.dumps(content), routes), site.drawn(json.dumps({**content, "hf_client": "a-client-id"}), routes)
    case, page = (alone[r] for r in routes)
    goes = 'It goes to <a href="https://huggingface.co/datasets/fideus-labs/fidopt" rel="noopener">fideus-labs/fidopt</a> on Hugging Face, as a pull request under your account.'
    assert goes in case and "The maintainers review it there; no score changes before they accept it." in case
    assert 'id="correction-send">See how to propose it</button>' in case and 'id="hf-sign-in"' not in case
    assert 'id="corrections" data-dataset="' + dataset + '"' in page and "Pull requests on the corpus on Hugging Face: open, accepted, or not accepted." in page
    assert 'id="hf-sign-in">Sign in with Hugging Face</button>' in signing[routes[0]] and goes in signing[routes[0]] and "See how to propose it" not in signing[routes[0]]
    client, kept = f"{site.SITE}oauth-client.json", []
    for origin in (site.SITE.rstrip("/"), f"{site.SITE.rstrip('/')}.example.org", "http://localhost:8000"):
        with unittest.mock.patch.object(site, "DRAW", f"globalThis.location = {{origin: '{origin}', hash: '', search: ''}}; {site.DRAW}"):
            kept.append(value(json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}, "hf_client": client}), "D.hf_client"))
    assert kept == [client, "", ""]


def test_a_line_s_structures_are_its_method_s_own_and_its_kept_images_are_listed(monkeypatch):
    """A segmentation's score on each structure is the mean over the cases that hold it, of the structures its method
    writes; a distance is over the cases that have one. The result images kept are those of the published rows, asked for by path."""
    rows = {"c1": {"per_structure": {"liver": [0.9, 2.0, 0.8], "spleen": [0.0, None, 0.0]}},
            "c2": {"per_structure": {"liver": [0.7, 4.0, 0.6], "kidney": [0.5, 9.0, 0.5]}},
            "c4": {"per_structure": {"liver": [0.8, 3.0, 0.7], "spleen": [0.0, None, 0.0]}, "spurious": ["spleen"]}, "c3": {"error": "out of memory"}}
    assert tables.by_structure(rows, {"liver", "spleen"}) == {"liver": [0.8, 3.0], "spleen": [0.0, None]}
    assert tables.by_structure(rows, {"liver"}, failed=1) == {"liver": [0.6, 3.0]}  # c3 is an empty map
    held = dict(zip(published.REPOS.values(), ({"m/me--A--R/Seg/c1"}, {"m/me--A--R/Seg/a__b"})))
    monkeypatch.setattr(published, "_table", lambda name: {"Seg": {("me/A:R", "m"): dict.fromkeys(["c1", "a/b", "c2"], "{}")}} if name == "segmentation" else {})
    monkeypatch.setattr("huggingface_hub.HfApi.get_paths_info", lambda self, repository, paths, repo_type:
                        [types.SimpleNamespace(path=p) for p in paths if p in held[repository]])
    monkeypatch.setattr(published, "ASKED", 2)
    assert published.images() == {"m/me--A--R/Seg/c1", "m/me--A--R/Seg/a__b"}
    held[published.REPOS["open"]] = set()  # a repository that answers nothing: no image is known, never half of them
    assert published.images() == set()


def test_the_top_bar_names_five_sections_and_the_documentation():
    """The bar is the simplest way in: Leaderboards, Datasets, Methods, Contribute, About, then the documentation.
    The plain pages' bar names the same six."""
    five = ["Leaderboards", "Datasets", "Methods", "Contribute", "About", "Docs"]
    home, contribute = value(json.dumps({"datasets": {}, "tracks": {}, "methods": {}, "known": {}}), '["home", "contribute"].map(topnav)')
    for bar in (home, contribute):
        assert re.findall(r">([^<]+)</a>", bar) == five, bar
    assert 'aria-current="page">Contribute<' in contribute
    plain = re.search(r'<nav aria-label="Sections">(.*?)</nav>', (WEB / "page.html").read_text())[1]
    assert re.findall(r">([^<]+)</a>", plain) == five
    header = re.search(r'<header class="top">(.*?)</header>', (WEB / "index.html").read_text(), re.S)[1]
    assert "Sign in" not in header and "docs.fidopt.io" not in header and "preview" not in header
    style = (WEB / "style.css").read_text()
    narrow = style.split("@media (max-width: 1020px) {")[1].split("\n}")[0]
    margins = re.findall(r"\.top button\.theme \{[^}]*margin-left: ([^;]+);", narrow)
    assert margins == ["auto"], "on a narrow screen the theme button keeps to the right of the bar"


def test_every_page_draws_for_every_task(drawn_data):
    content = json.loads(drawn_data)
    # a result of each kind, so that the segmentation and synthesis columns are drawn before the first campaign lands
    for task, scores in (("segmentation", {"dice": 0.9, "sdice": 0.8, "hd95": 3.0}), ("synthesis", {"mae": 40.0, "psnr": 30.0, "ssim": 0.9})):
        name, dataset = next((k, s) for k, s in content["datasets"].items() if s["task"] == task and s["cases"])
        method = next(m for m, info in content["methods"].items() if info.get("task") == task)
        dataset["board"].append({"method": method, "machine": "m", "cases": len(dataset["cases"]), "of": len(dataset["cases"]), "failed": 0,
                                 "rank": 1.0, "seconds": 1.0, "notes": [], "rows": {c: scores for c in dataset["cases"]}, **scores})
    assert value(json.dumps(content), "calls.length", DRAW) > len(content["datasets"]) + len(content["tracks"])


def test_an_app_runs_in_the_browser_by_its_graph_or_the_element_its_app_json_names(monkeypatch, tmp_path):
    for name, file, held in (("Graph", "manifest.json", '{"konfai_edge_manifest": 6}'), ("Element", "app.json", '{"edge": "impact-reg"}'), ("Neither", "app.json", "{}")):
        (tmp_path / name).mkdir()
        (tmp_path / name / file).write_text(held)
    (tmp_path / "Neither" / "labels.json").write_text('[{"edge": 1}, 2]')  # another file of the app: not read
    monkeypatch.setattr(site, "_snapshot", lambda repository, patterns: tmp_path)
    assert site.edged({app: {"app": f"me/Apps:{app}"} for app in ("Graph", "Element", "Neither")}) == ["me/Apps:Element", "me/Apps:Graph"]


def test_the_catalog_takes_the_tasks_in_turn(drawn_data):
    """Every task on the first row of the methods, though a registration is ranked on far more datasets; one task, or a
    list by name, keeps its plain order. The line of a picture takes the color of its task."""
    content = json.loads(drawn_data)
    content["methods"] = {name: {**METHOD, "title": name, "task": task, "presets": {}}
                          for name, task in (("a", "registration"), ("b", "registration"), ("c", "segmentation"), ("d", "synthesis"), ("e", "segmentation"))}
    content["known"] = {name: {"app": name, "runs": [name]} for name in content["methods"]}
    content["previews"] = dict.fromkeys(content["methods"], False)
    del content["methods"]["a"]["task"]  # a registration, as everywhere it is not said
    text = json.dumps(content)
    order = lambda place: re.findall(r'data-method="(\w)"', site.drawn(text, [place])[place])
    assert order("methods") == ["a", "c", "d", "b", "e"]
    assert order("methods/all+all+all+all+all+all+name") == ["a", "b", "c", "d", "e"] and order("methods/segmentation") == ["c", "e"]
    assert '<div class="scene" data-task="segmentation">' in site.drawn(text, ["methods"])["methods"]


def test_a_method_shows_the_picture_its_app_carries(monkeypatch, tmp_path, capsys):
    """A method's picture is its app's own, <app>/preview.webp in the app's repository: written beside the datasets'
    thumbnails, shown on the method's card and, on its page, beside the command that runs it. A method whose app carries
    none shows none, and a repository that cannot be read is said and left out."""
    sample_hub(monkeypatch, tmp_path / "hub")
    (tmp_path / "held" / "Reg").mkdir(parents=True)
    (tmp_path / "held" / "Reg" / "preview.webp").write_bytes(b"RIFF")
    (tmp_path / "held" / "Reg" / "preview.webp").chmod(0o444)  # as the hub's cache keeps it
    (tmp_path / "held" / "Reg" / "manifest.json").write_text('{"konfai_edge_manifest": 6}')  # its graph: KonfAI Edge runs it
    monkeypatch.setattr(site, "_snapshot", lambda repository, patterns: tmp_path / "held")
    monkeypatch.setattr(site, "vendor", lambda out: None)  # nor the libraries
    out = tmp_path / "site"
    site.build(out)
    assert json.loads(next(out.glob("data.*.json")).read_text())["previews"] == {"me/Apps:Reg": False}
    assert json.loads(next(out.glob("data.*.json")).read_text())["edge"] == ["me/Apps:Reg"]
    assert (out / "thumbs/me/Apps/Reg.webp").read_bytes() == b"RIFF"
    cards = (out / "methods/index.html").read_text()  # the card of reg, of the three: the others show their name
    assert cards.count('<img src="../thumbs/me/Apps/Reg.webp"') == 2 and cards.count('class="scene none"') == 2
    preload = '<link rel="preload" as="image" href="../thumbs/me/Apps/Reg.webp" media="(min-width: 600px)" fetchpriority="high">'
    assert cards.split("</head>")[0].count(preload) == 1 and 'as="image"' not in (out / "about/index.html").read_text()  # the list's first picture, early on a wide screen
    page = (out / "method/me--Apps--Reg/index.html").read_text()  # the result, and the same in gray past the line: this app carries one picture
    assert page.count('<img src="../../thumbs/me/Apps/Reg.webp"') == 2 and 'class="scene' not in (out / "method/me--Apps--Seg/index.html").read_text()
    # a registration app through konfai-reg, the others through konfai-apps; an option with its value
    assert "pip install konfai-reg\nkonfai-reg register me/Apps:Reg <span>-f fixed.nii.gz</span> <span>-m moving.nii.gz</span> <span>-o out</span>" in page
    assert "pip install konfai-apps\nkonfai-apps infer me/Apps:Seg <span>-i image.nii.gz</span>" in (out / "method/me--Apps--Seg/index.html").read_text()
    # a plain page has no script: it gives the commands, and links to the app at work where KonfAI Edge runs the method
    assert '<details name="way" open><summary>Browser</summary>' in page and page.count('href="../../#/method/me--Apps--Reg/run"') == 1 and "data-script" not in page
    seg = (out / "method/me--Apps--Seg/index.html").read_text()
    assert '<details name="way" open><summary>Terminal</summary>' in seg and "Run it in your browser" not in seg
    cards = json.loads(next(out.glob("data.*.json")).read_text())["known"]
    (tmp_path / "held" / "Reg" / "preview_input.webp").write_bytes(b"WEBP")  # what the result was made from, beside it
    assert site.previews(cards, out) == {"me/Apps:Reg": True}  # a build run again writes over the former one's
    assert (out / "thumbs/me/Apps/Reg.input.webp").read_bytes() == b"WEBP"
    monkeypatch.setattr(site, "_snapshot", lambda repository, patterns: 1 / 0)  # offline
    assert site.previews(cards, out) == {}
    assert "the pictures of the apps of me/Apps could not be read (ZeroDivisionError)" in capsys.readouterr().err


def test_a_plain_page_asks_early_for_its_first_lazy_picture_only():
    """The preload names the address the picture itself has, from the page's folder, or the file would be fetched twice; a
    picture that is not lazy is asked for by the page already, and a page without a lazy one asks for nothing."""
    eager, first, second = '<img class="face" src="thumbs/A.webp" alt="A">', '<img src="thumbs/B.webp" alt="B" loading="lazy">', '<img src="thumbs/C.webp" loading="lazy" alt="C">'
    head = lambda page, root="../": site.plain(site.Template("$head"), "", {"licenses": {}}, "methods", page, root, set())
    hint = '<link rel="preload" as="image" href="{}thumbs/B.webp" media="(min-width: 600px)" fetchpriority="high">\n'
    for root in ("../", "../../", "/"):  # a list's page, one a folder deeper, and 404.html
        assert head(eager + first + second, root) == hint.format(root)
    assert head("") == head(eager) == head(f'{eager}<p>loading="lazy"</p>') == ""


def test_the_logos_and_style_a_page_names_are_written(monkeypatch, tmp_path):
    sample_hub(monkeypatch, tmp_path / "hub")
    monkeypatch.setattr(site, "previews", lambda methods, out: {})  # nor the apps' pictures
    monkeypatch.setattr(site, "vendor", lambda out: None)  # nor the libraries (test_the_libraries_are_the_sites_own)
    content = site.data()  # with lines, each with its rows
    line = lambda method, dice: {"method": method, "machine": "m", "cases": 2, "of": 2, "rank": None, "dice": dice, "notes": [], "rows": {"c1": {"dice": dice}, "c2": {"dice": dice}}}
    content["datasets"]["RegOpen"]["board"] = [line("me/Apps:Reg", 0.8), line("identity", 0.5)]
    content["datasets"]["Seg"].update(board=[line("me/Apps:Seg", 0.9)], prompted={"box": [line("me/Apps:Seg", 0.7)]})
    monkeypatch.setattr(site, "data", lambda: content)
    out = tmp_path / "site"
    for page in (site.build(out), out / "404.html"):  # the one page, and a plain one
        for name in re.findall(r'(?:src|href)="/?([\w.-]+\.(?:svg|css))"', page.read_text()):
            assert (out / name).is_file(), f"{page.name} names {name}, which the build did not write"
    # the page draws at once: home in it, no data; the data and the scripts named by their content,
    # each kept for good, and none of a former build's left behind
    index = (out / "index.html").read_text()
    data, app = re.search(r'"(data\.\w{12}\.json)"', index)[1], re.search(r'"(app\.\w{12}\.js)"', index)[1]
    assert "<h1" in index.split('<main id="page">')[1] and '"datasets":' not in index
    # the rows, case by case, in a file of their own, each line of the data holding its place there
    light = json.loads((out / data).read_text())
    rows = json.loads((out / light["rows"]).read_text())
    lines = lambda content: [line for s in content["datasets"].values() for line in [*s["board"], *itertools.chain(*s.get("prompted", {}).values())]]
    assert [rows[line["rows"]] for line in lines(light)] == [line["rows"] for line in lines(content)] and len(rows) == 4
    assert json.loads((out / light["leaderboards"]).read_text()) == {} and f'"{light["rows"]}"' in index and (out / app).read_text().startswith("// ")
    assert all(f"/{kind}.*\n  Cache-Control: public, max-age=31536000, immutable" in (out / "_headers").read_text() for kind in ("data", "rows", "leaderboards", "app"))
    # every inline script of the page runs under its CSP, by its digest, and no other inline one would
    csp = re.search(r"Content-Security-Policy: (.*)", (out / "_headers").read_text())[1]
    inline = re.findall(r"<script>(.*?)</script>", index, flags=re.S)
    assert len(inline) == 3 and all(f"'sha256-{base64.b64encode(hashlib.sha256(s.encode()).digest()).decode()}'" in csp for s in inline)
    assert "'unsafe-inline'" not in csp.split("script-src")[1].split(";")[0] and "frame-ancestors 'none'" in csp
    assert not re.search(r"<[^>]+ on[a-z]+=", index), "an inline handler the CSP refuses"
    kept = (out / data).read_text()
    (out / data).write_text("{}")
    (out / "data.000000000000.json").write_text("{}")  # a former build's
    site.build(out)
    assert sorted(p.name for p in out.glob("data.*.json")) == [data] and (out / data).read_text() == kept


def test_a_font_has_its_stand_in():
    """Each stand-in a stack of style.css names is a face it declares, and the other way round, as tall as the font it
    stands for once its size is adjusted; and no column is as wide as a font's own 0."""
    css = (site.WEB / "style.css").read_text()
    faces = re.findall(r'@font-face { font-family: "([^"]*Stand-in[^"]*)";.*?src: local\(.*?size-adjust: ([\d.]+)%; ascent-override: ([\d.]+)%; descent-override: ([\d.]+)%; line-gap-override: 0%', css)
    stacks = re.findall(r"--(?:display|sans|mono): (.*?);", css)
    assert len(stacks) == 3 and set(re.findall(r'"([^"]*Stand-in[^"]*)"', " ".join(stacks))) == {name for name, *_ in faces}
    tall = {"Plex": (1.025, 0.275), "Archivo": (0.878, 0.210)}  # their ascent and descent, in em
    for name, size, up, down in faces:
        assert [float(size) * float(x) / 1e4 for x in (up, down)] == pytest.approx(tall[name.split()[0]], abs=0.002), name
    bold = re.findall(r'@font-face { ([^}]*local\("Arial Bold"\)[^}]*)}', css)
    assert len(bold) == 4 and any('"Plex Stand-in"' in face for face in bold)
    assert all('local("Arial-BoldMT")' in face for face in bold)  # Safari finds a font by its family or its PostScript name only
    for face in re.findall(r'@font-face { (font-family: "[^"]*Stand-in[^}]*)}', css):
        # a bold font says it is bold, or the browser thickens it again; a regular one says 500 at most, or bold text stays thin
        weights = re.search(r"font-weight: ([\d ]+);", face)
        assert (int(weights[1].split()[-1] if weights else 400) >= 600) == (face in bold), face
    for stack, font in zip(stacks, ("Archivo", "IBM Plex Sans", "IBM Plex Mono"), strict=True):  # the font, its stand-ins, then any other
        names = [name.strip(' "') for name in stack.split(",")]
        stand_ins = [name for name in names if "Stand-in" in name]
        assert names[:1 + len(stand_ins)] == [font, *stand_ins] and stand_ins, stack
    for face in re.findall(r'@font-face { (font-family: "[^"]*Stand-in[^}]*)}', css):
        assert "url(" not in face and "unicode-range: U+0000-00FF,U+2010-2026;" in face, face  # on the reader's machine; Latin alone
    for name in ("Archivo Stand-in", "Archivo Stand-in Roboto"):  # the narrower headings, a page's title, the home page's
        assert re.findall(rf'"{name}";[^}}]*?font-stretch: ([^;]+);', css) == ["62% 109%", "110% 113%", "114% 125%"], name
    assert not re.search(r"\d(ch|ex)\b", css), "a width that changes when the font comes"
    phone = "".join(re.findall(r"^@media \(max-width: 600px\) \{\n(.*?)^\}", css, re.S | re.M))
    # the sort of the methods takes 357 px, and a phone 390 px wide leaves it 358: a chip would go to a line of its own and back
    assert re.search(r"^  \.sortby > span:last-child \{ display: block;", phone, re.M)


def test_the_libraries_are_the_sites_own(monkeypatch, tmp_path):
    """Every library a script loads is one web/vendor.json names, served from the site's own /npm/; a fetched file that
    is not the one named, by its digest, stops the build, and the modules' imports of each other are kept to the site."""
    named = {f"/{site.served(path)}" for path in site.VENDOR}
    loaded = set(re.findall(r'"(/npm/[^"]+)"', "".join((site.WEB / name).read_text() for name in (*site.SCRIPTS, "style.css"))))
    assert loaded and loaded <= named
    assert not re.search(r"https://(cdn|unpkg|cdnjs)", "".join((site.WEB / name).read_text() for name in site.SCRIPTS))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    body = b'import "/npm/@s/a@1/+esm";'
    monkeypatch.setattr(site, "VENDOR", {"npm/b@1/+esm": hashlib.sha256(body).hexdigest()})
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))
    site.vendor(tmp_path / "out")
    assert (tmp_path / "out/npm/b-1/esm.js").read_bytes() == b'import "/npm/-s/a-1/esm.js";'
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: 1 / 0)  # kept: not fetched again
    site.vendor(tmp_path / "out")
    kept = tmp_path / "cache/fidopt/npm" / site.VENDOR["npm/b@1/+esm"]
    kept.write_bytes(body[:5])  # kept in part: fetched again
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))
    site.vendor(tmp_path / "out")
    assert kept.read_bytes() == body
    monkeypatch.setattr(site, "VENDOR", {"npm/c@1/x.js": "0" * 64})
    monkeypatch.setattr(site.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"another file"))
    with pytest.raises(SystemExit, match="digest"):
        site.vendor(tmp_path / "out")


def test_a_method_s_page_says_what_its_weights_saw(monkeypatch, tmp_path):
    sample_hub(monkeypatch, tmp_path)
    hub(monkeypatch, tmp_path, methods={"me/Apps:Two": {"title": "Two", "device": "cpu", "summary": "", "source": "javascript:alert(1)", "version": "1", "paper": "Someone (doi:10.1002/(SICI)1097<1::A&B>3;2-2), arXiv:2612.48856v1, 10.5555/a, https://doi.org/10.5555/b%23c, arXiv:hep-th/9901001v3.", "license": "MIT", "original": {"result": "The same labels."}, "cost": {"machine": "A <GPU>", "case": "A chest CT", "runs": {
                                                            "authors": {"device": "gpu", "seconds": 30, "seconds_next": 12, "ram_gb": 4, "vram_gb": 2}, "konfai": {"device": "gpu", "seconds": 10, "seconds_next": 4, "ram_gb": 6, "vram_gb": 2}}},
                                                        "trained_on": [], "presets": {"a": {}, "b": {"trained_on": ["Seg"]}},
                                                        "related": [{"title": "Before <two>", "url": "https://doi.org/1", "note": "the network it starts from"}, {"title": "Odd", "url": "javascript:alert(1)"}]}})
    pages = site.drawn(json.dumps(site.data()), ["method/me--Apps--Reg", "method/me--Apps--Seg", "method/me--Apps--Two"])
    assert 'saw <a href="#/dataset/Seg">Liver CT</a>: never run there' in pages["method/me--Apps--Reg"]
    assert "not declared" in pages["method/me--Apps--Seg"]
    two = pages["method/me--Apps--Two"]  # the app's own, then the preset that says another
    assert 'href="javascript:' not in two  # a source that is not a web address is no link
    assert '<dt>Related publications</dt><dd><a href="https://doi.org/1" rel="noopener">Before &lt;two&gt;</a>: the network it starts from<br>Odd</dd>' in two
    assert "Related publications" not in pages["method/me--Apps--Reg"]
    assert 'href="https://doi.org/10.1002/(SICI)1097%3C1%3A%3AA%26B%3E3%3B2-2" rel="noopener">doi:10.1002/(SICI)1097&lt;1::A&amp;B&gt;3;2-2</a>), <a href="https://arxiv.org/abs/2612.48856v1"' in two
    assert '<a href="https://doi.org/10.5555/a" rel="noopener">10.5555/a</a>, <a href="https://doi.org/10.5555/b%23c" rel="noopener">https://doi.org/10.5555/b%23c</a>, <a href="https://arxiv.org/abs/hep-th/9901001v3" rel="noopener">arXiv:hep-th/9901001v3</a>.' in two
    assert "The same labels" not in two and "Beside its authors" not in pages["method/me--Apps--Reg"]  # a port's trace stays with its files
    beside = re.sub(r"<[^>]+>", " ", two[two.index("Beside its authors"):]).split("On each dataset")[0]
    assert "A &lt;GPU&gt;" in beside and re.search(r"KonfAI\s+graphics card\s+10.0\s+3.0× faster\s+4.0\s+3.0× faster\s+6.0\s+1.5× more\s+2.0\s+the same", beside), beside
    assert "no test case of the corpus" in two and "b: saw" in two and "a: " not in two and "not declared" not in two


def test_a_page_says_what_its_app_needs_and_which_starts_were_redone(monkeypatch, tmp_path):
    """A method's page shows its app's own description, with the markup it knows and the rest as written; a dataset's, how many of its test pairs start
    from an alignment redone with the ground truth."""
    sample_hub(monkeypatch, tmp_path)
    hub(monkeypatch, tmp_path, {"RegOpen": {**SAMPLE["datasets"]["RegOpen"], "alignment": "elastix-rigid"}},
        {"me/Apps:Reg": {**SAMPLE["methods"]["me/Apps:Reg"], "about": "Needs <b>make</b><br>&plusmn;1 <a href='HTTPS://a.b/?c&d'>it\nis</a> <a href='javascript:x'>no</a> <img src=x onerror=y> <b onclick=z>"}})
    checked = tmp_path / "checked.json"
    checked.write_text(json.dumps({"c1": {"correction": "translation"}, "c2": {}, "d1": {"correction": "translation"}}))
    read = tables.dataset_file
    monkeypatch.setattr(tables, "dataset_file", lambda name, file: checked if (name, file) == ("RegOpen", "alignment/checked.json") else read(name, file))
    pages = site.drawn(json.dumps(site.data()), ["method/me--Apps--Reg", "dataset/RegOpen"])
    assert ('Needs <b>make</b><br>&plusmn;1 <a href="HTTPS://a.b/?c&amp;d" rel="noopener">it\nis</a> &lt;a href=\'javascript:x\'&gt;no&lt;/a&gt; '
            "&lt;img src=x onerror=y&gt; &lt;b onclick=z&gt;</p>") in pages["method/me--Apps--Reg"]
    assert "; 1 of 2 redone from the ground truth" in pages["dataset/RegOpen"]


def test_a_card_is_a_konfai_app_named_by_its_app_json_with_its_presets(monkeypatch, tmp_path):
    """A card of the catalog is a KonfAI app, a folder that holds its app.json: it takes its name and its presets
    there, the app as it is and each preset being what the benchmark runs; an app that runs only through its presets
    offers no other choice."""
    sample_hub(monkeypatch, tmp_path / "hub")
    facts = {"device": "gpu", "source": "", "version": "1", "paper": "", "license": "MIT", "trained_on": []}
    hub(monkeypatch, tmp_path / "hub", methods={
        "me/Apps:Lungs": {**facts, "title": "Lung mask, KonfAI port", "summary": "The lungs.", "masks": "required",
                          "presets": {"fast": {"description": "A coarser grid.", "set": ["grid=4"], "tuned": True, "license": "CC-BY-NC-4.0"}}},
        "me/Apps:Prompted": {**facts, "title": "Prompted", "summary": "A structure by its name.", "presets_only": True,
                             "presets": {"eye": {"display_name": "Eye finder", "description": "The eye.", "set": ["structure=eye"]}}},
        "me/Apps:Flat": {**facts, "title": "Flat", "summary": "Pairs of photographs.", "dimensions": [2]}})
    content = site.data()
    assert content["known"]["me--Apps--Lungs"] == {"app": "me/Apps:Lungs", "runs": ["me/Apps:Lungs", "me/Apps:Lungs#fast"]}
    assert content["known"]["me--Apps--Prompted"] == {"app": "me/Apps:Prompted", "runs": ["me/Apps:Prompted#eye"]}
    fast = content["methods"]["me/Apps:Lungs"]["presets"]["fast"]  # what the preset says over its app, less what nothing reads
    assert fast["summary"] == "A coarser grid." and "tuned" not in fast
    assert ("Lung mask, KonfAI port", "method/me--Apps--Lungs", "The lungs.") in dict(site.listed(content))["Methods"]
    pages = site.drawn(json.dumps(content), ["methods", "method/me--Apps--Lungs", "method/me--Apps--Prompted", "method/me--Apps--Nope", "missing"])
    cards = pages["methods"]  # its app's name, and how it is run
    assert '<h3><a href="#/method/me--Apps--Lungs">Lung mask</a></h3>' not in cards and '">Lung mask</a> <small>KonfAI port</small></h3>' in cards
    lungs, prompted = pages["method/me--Apps--Lungs"], pages["method/me--Apps--Prompted"]  # a card's choices: the app as it is, and its presets
    assert "<h1>Lung mask</h1>" in lungs and '<option value="me/Apps:Lungs#fast">fast</option>' in lungs and ">Default</option>" in lungs
    assert 'aria-label="Preset"' not in prompted and "konfai-reg register me/Apps:Prompted#eye" in prompted  # its one preset, no choice
    assert pages["method/me--Apps--Nope"] == pages["missing"]
    assert value(json.dumps(content), '[appOf("me/Apps:Lungs#fast").command, title("me/Apps:Lungs#fast"), title("me/Apps:Prompted#eye"), known("me/Apps@abc:Lungs#fast")]') == [
        "konfai-reg register me/Apps:Lungs#fast -f fixed.nii.gz -m moving.nii.gz --fixed-mask fixed_mask.nii.gz --moving-mask moving_mask.nii.gz -o out --gpu 0",
        "Lung mask · fast", "Eye finder · eye", "me--Apps--Lungs"]  # a preset may name its app its own way
    boxes = value(json.dumps(content), '["", "#fast"].map(preset => runBox("me--Apps--Lungs", "me/Apps:Lungs" + preset))')
    assert ["CC BY-NC" in box for box in boxes] == [False, True]  # the license of the preset it shows
    assert value(json.dumps(content), '[appOf("me/Apps:Flat").pip, appOf("me/Apps:Flat").command]') == [  # register refuses an app of 2D images only
        "konfai-apps", "konfai-apps infer me/Apps:Flat -i fixed.png -i moving.png -o out --gpu 0"]
    content["methods"]["me/Apps:Flat"]["set"] = ["a=1", "Window.modality={modality}", "fixed={fixed_modality}"]  # a pair's is the app's own default
    assert value(json.dumps(content), 'appOf("me/Apps:Flat").command').endswith(" --set=a=1 --set=Window.modality=CT")
    assert "write its modality in place of <code>CT</code>" in value(json.dumps(content), 'runBox("me--Apps--Flat", "me/Apps:Flat")')
    del content["methods"]["me/Apps:Flat"]["set"]
    content["methods"]["me/Apps:Flat"]["tta"] = 7  # its test-time copies, which konfai-apps runs only when told, as fidopt run tells it
    assert value(json.dumps(content), '[appOf("me/Apps:Flat").command.endsWith("--gpu 0 --tta 7"), appOf("me/Apps:Flat").python.includes("tta=7,")]') == [True, True]


def test_a_prompted_method_s_lines_are_on_its_page_and_its_dataset_s(drawn_data):
    """A method that runs only from prompts has its lines on each protocol's board of a dataset, and on its own page
    with its place there; the methods list counts it as ranked, and its page says no "No result yet"."""
    content = json.loads(drawn_data)
    content["methods"][APP] = {**METHOD, "presets": {}}
    content["known"][PAGE] = {"app": APP, "runs": [APP]}
    cases = content["datasets"]["RegOpen"]["cases"]
    content["datasets"]["RegOpen"]["prompted"] = {"box": [{"method": APP, "machine": "m", "cases": len(cases), "of": len(cases), "failed": 0,
                                                           "rank": 1.0, "seconds": 1.0, "notes": [], "dice_auc": 3.512, "dice_first": 0.8, "dice": 0.9}]}
    pages = site.drawn(json.dumps(content), ["dataset/RegOpen", f"method/{PAGE}", "methods"])
    assert "From a box" in pages["dataset/RegOpen"] and "3.512" in pages["dataset/RegOpen"]
    page = pages[f"method/{PAGE}"]
    assert "From prompts" in page and "3.512" in page and "of 1" in page and "No result yet" not in page
    assert "Ranked on 1 dataset" in pages["methods"] and 'Preset' not in page.split("From prompts")[1]
    content["known"][PAGE]["runs"] = [APP, f"{APP}#fast"]  # two presets on one board: each row says which
    content["datasets"]["RegOpen"]["prompted"]["box"].append({**content["datasets"]["RegOpen"]["prompted"]["box"][0], "method": f"{APP}#fast", "rank": 2.0})
    page = site.drawn(json.dumps(content), [f"method/{PAGE}"])[f"method/{PAGE}"].split("From prompts")[1]
    assert "<th>Preset</th>" in page and "<td>fast</td>" in page and "<td>Default</td>" in page


def test_a_page_in_markdown_keeps_its_headings_lists_tables_and_links():
    """as_markdown: a page's words, its links whole from its address, a table's head of two rows its columns alone,
    and nothing a reader needs a script for."""
    from fidopt.site.as_markdown import markdown
    page = ('<div class="sub"><h1>Brain <span>MR</span></h1><p class="lede">One <b>test </b>set, <a href="../../dataset/X/">X</a>.</p></div>'
            '<ul class="plain"><li>a<small>3</small></li><li><a href="#/about">About</a><a href="../">Up</a></li></ul>'
            '<table><thead><tr><th colspan="2">Accuracy</th></tr><tr><th>Method</th><th>Dice | ↑</th></tr></thead>'
            '<tbody><tr><td><a href="../../method/m/">m</a></td><td>0.9<br>±0.1</td></tr><tr><td colspan="2">no result</td></tr></tbody></table>'
            '<button>Star</button><p hidden>secret</p><script>x()</script><svg viewBox="0 0 1 1"><path d="M0 0"/><circle r="1"/></svg>'
            '<pre>fidopt score m X\n  --dev</pre>')
    assert markdown(page, "https://fidopt.io/registration/brain/") == (
        "# Brain MR\n\nOne **test** set, [X](https://fidopt.io/dataset/X/).\n\n"
        "- a 3\n- [About](https://fidopt.io/registration/brain/#/about) [Up](https://fidopt.io/registration/)\n\n"
        "| Method | Dice \\| ↑ |\n| --- | --- |\n| [m](https://fidopt.io/method/m/) | 0.9 ±0.1 |\n| no result |  |\n\n"
        "```\nfidopt score m X\n  --dev\n```\n")


WORKER = r"""
const {default: worker, wantsMarkdown} = await import(process.argv[1]);
const files = {"/index.html": "<h1>home</h1>", "/index.md": "# home", "/about/index.html": "<h1>about</h1>", "/about/index.md": "# about",
               "/404.html": "<h1>missing</h1>", "/404.md": "# Nothing here", "/style.css": "body{}", "/api/v2/index.json": '{"name":"fidopt API"}',
               "/api/v2/datasets/ACDC.json": '{"name":"ACDC"}', "/api/catalog.json": '{"linkset":[]}'};
const type = path => path.endsWith(".md") ? "text/markdown" : path.endsWith(".css") ? "text/css" : path.endsWith(".json") ? "application/json" : "text/html";
const ASSETS = {async fetch(request) {  // the assets as Cloudflare serves them: html_handling's auto-trailing-slash
  const {pathname} = new URL(request.url ?? request);
  if (pathname === "/api/catalog.json" && request.headers?.get("If-None-Match") === '"kept"') return new Response(null, {status: 304, headers: {ETag: '"kept"'}});
  if (pathname === "/about") return new Response(null, {status: 307, headers: {Location: "/about/"}});
  const path = pathname.endsWith("/") ? `${pathname}index.html` : pathname === "/404" ? "/404.html" : pathname;
  return path in files ? new Response(files[path], {headers: {"Content-Type": type(path), "X-Kept": "1"}}) : new Response("", {status: 404});
}};
const said = {};
for (const [path, accept] of [["/", "text/markdown"], ["/", "text/html,*/*"], ["/", "text/markdown, text/html, */*"], ["/about/", "text/markdown"],
                              ["/about", "text/markdown"], ["/nope", "text/markdown"], ["/nope", "text/html"], ["/style.css", "text/markdown"],
                              ["//about/", "text/markdown"], ["//a:b/", "text/markdown"]]) {
  const reply = await worker.fetch(new Request(`https://fidopt.io${path}`, {headers: {Accept: accept}}), {ASSETS});
  said[`${path} ${accept}`] = [reply.status, reply.headers.get("Content-Type"), reply.headers.get("Vary"), reply.headers.get("X-Kept"), await reply.text()];
}
// the API: its files as they are, its root its index, and every error a problem details object, never a page
for (const [method, path, kept] of [["GET", "/.well-known/api-catalog", true], ["GET", "/api/v2/datasets/ACDC.json"], ["GET", "/api/v2/datasets/Nope.json"], ["HEAD", "/api/v2/nope"],
                              ["POST", "/api/v2/datasets/ACDC.json"], ["DELETE", "/api/v2/index.json"], ["OPTIONS", "/api/v2/index.json"],
                              ["GET", "/api/v2/"], ["GET", "/api"], ["GET", "/.well-known/api-catalog"], ["HEAD", "/.well-known/api-catalog"],
                              ["POST", "/.well-known/api-catalog"]]) {
  const reply = await worker.fetch(new Request(`https://fidopt.io${path}`, {method, headers: {Accept: "text/html", ...(kept ? {"If-None-Match": '"kept"'} : {})}}), {ASSETS});
  said[`${method} ${path}${kept ? " kept" : ""}`] = [reply.status, reply.headers.get("Content-Type"), reply.headers.get("Allow"), reply.headers.get("Access-Control-Allow-Origin"), await reply.text(), reply.headers.get("Link")];
}
said.weights = ["text/markdown", "text/markdown;q=0.5, text/html", "text/html, text/markdown;q=0", "*/*", "text/*", ""].map(wantsMarkdown);
console.log(JSON.stringify(said));
"""


def test_the_worker_serves_markdown_to_a_reader_that_asks_and_html_to_the_others():
    """web/worker.mjs: a page's Markdown for Accept: text/markdown, its HTML otherwise, both saying they vary with
    Accept; an address that is no file gets 404.md or 404.html with the status 404; the assets' headers are kept."""
    run = subprocess.run(["node", "--input-type=module", "-e", WORKER, str(WEB / "worker.mjs")], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    said = json.loads(run.stdout)
    markdown, html = "text/markdown; charset=utf-8", "text/html"
    assert said["/ text/markdown"] == [200, markdown, "Accept", "1", "# home"]
    assert said["/ text/html,*/*"] == [200, html, "Accept", "1", "<h1>home</h1>"]
    assert said["/ text/markdown, text/html, */*"][4] == "# home" and said["/about/ text/markdown"][4] == "# about"
    assert said["/about text/markdown"][0] == 307  # to the page's address, then its Markdown
    assert said["/nope text/markdown"] == [404, markdown, "Accept", "1", "# Nothing here"]
    assert said["/nope text/html"] == [404, html, "Accept", "1", "<h1>missing</h1>"]
    assert said["/style.css text/markdown"][:2] == [200, "text/css"]
    assert said["//about/ text/markdown"] == said["//a:b/ text/markdown"] == said["/nope text/markdown"]  # a path, not another host's
    assert said["weights"] == [True, False, False, False, False, False]
    # the API (api.py): its files as they are, its root its index; an error is a problem details object (RFC 9457)
    assert said["GET /api/v2/datasets/ACDC.json"][:2] == [200, "application/json"] and said["GET /api/v2/datasets/ACDC.json"][4] == '{"name":"ACDC"}'
    assert said["GET /api/v2/"][4] == said["GET /api"][4] == '{"name":"fidopt API"}'
    problem = "application/problem+json"
    status, kind, _, anyone, body, _ = said["GET /api/v2/datasets/Nope.json"]
    assert (status, kind, anyone) == (404, problem, "*")
    body = json.loads(body)
    assert body["status"] == 404 and body["code"] == "not_found" and body["instance"] == "/api/v2/datasets/Nope.json" and "/openapi.json" in body["hint"]
    assert set(body) == set(site.api.SCHEMAS["Problem"]["required"])
    assert said["HEAD /api/v2/nope"][:2] == [404, problem] and said["HEAD /api/v2/nope"][4] == ""
    for method in ("POST", "DELETE"):
        status, kind, allow, _, body, _ = said[f"{method} /api/v2/{'datasets/ACDC' if method == 'POST' else 'index'}.json"]
        assert (status, kind, allow, json.loads(body)["code"]) == (405, problem, "GET, HEAD, OPTIONS", "method_not_allowed")
    assert said["OPTIONS /api/v2/index.json"][:4] == [204, None, "GET, HEAD, OPTIONS", "*"]
    # the catalog (RFC 9727) at its well-known address, in its own media type
    catalog = 'application/linkset+json; profile="https://www.rfc-editor.org/info/rfc9727"'
    assert f"const CATALOG = '{catalog}';" in (WEB / "worker.mjs").read_text()  # the Worker's media type
    link = '</.well-known/api-catalog>; rel="api-catalog"'  # RFC 9727, section 2: on HEAD, and on GET
    assert said["GET /.well-known/api-catalog"] == [200, catalog, None, "*", '{"linkset":[]}', link]
    assert said["HEAD /.well-known/api-catalog"][:2] == [200, catalog] and said["HEAD /.well-known/api-catalog"][5] == link
    assert said["GET /.well-known/api-catalog kept"] == [304, catalog, None, "*", "", link]  # a revalidation keeps its headers
    assert said["POST /.well-known/api-catalog"][:3] == [405, "application/problem+json", "GET, HEAD, OPTIONS"]


def test_an_agent_finds_what_the_site_is_who_keeps_it_and_when_to_use_it(sample_site):
    """The home page names its publisher with a way to reach it, in JSON-LD and on the contact page; the privacy page
    says what is kept; both footers lead to the terms of use; llms.txt says when to reach for the site and how; every
    page, the home page and the missing one are in Markdown too; and the picture the home page shares by is written."""
    out = sample_site
    index = (out / "index.html").read_text()
    graph = json.loads(re.search(r'<script type="application/ld\+json">(.*?)</script>', index, re.S)[1])["@graph"]
    org = next(node for node in graph if node["@type"] == "Organization")
    assert org["contactPoint"]["email"] and org["address"]["@type"] == "PostalAddress"
    assert {node["@type"] for node in graph} == {"WebSite", "Organization", "SoftwareApplication", "WebAPI"}
    image = re.search(r'<meta property="og:image" content="https://fidopt.io/([\w.]+)">', index)[1]
    assert (out / image).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    for route, words in (("contact", "info@fideus.io"), ("privacy", "no cookie"), ("about", "Fideus Labs")):
        text = (out / route / "index.md").read_text()
        assert words in text and len(text) > 500, route
    # the one script of another host the pages may run is the one the privacy page names
    script = re.search(r"script-src ([^;]*)", (out / "_headers").read_text())[1]
    assert re.findall(r"https://\S+", script) == ["https://static.cloudflareinsights.com"] and "Cloudflare Web Analytics" in (out / "privacy/index.md").read_text()
    privacy = (out / "privacy/index.md").read_text()
    assert "standard EU exception is enabled" in privacy
    assert "https://fideus.io/privacy" in privacy and "cloudflare.com/privacypolicy" not in privacy  # one policy: Fideus Labs'
    stays = privacy.split("## What stays in the browser")[1].split("\n## ")[0]
    assert "all its data, input and output, stays in the browser" in stays
    assert "Only a correction drawn with a model leaves it" in stays  # what a model draws goes into the file sent (retouch.js)
    assert "The file of answers holds the reader's username or, without a sign-in on fidopt.io, a random identifier" in privacy  # sendAnswers (scout.js)
    connect = re.search(r"connect-src ([^;]*)", (out / "_headers").read_text())[1].split()
    assert "'self'" in connect and not any("cloudflare" in host for host in connect)  # it reports to the site's own address
    for headers in (out / "_headers", site.WEB.parents[1] / "docs/_headers"):  # a report's Referer: Cloudflare asks for one, and it holds no search and no sign-in's code
        assert re.findall(r"^  Referrer-Policy: (.*)$", headers.read_text(), re.M) == ["strict-origin"], headers
    llms = (out / "llms.txt").read_text()
    assert "\n## When to use\n" in llms and "\n## How to use\n" in llms and "Accept: text/markdown" in llms
    assert (out / "index.md").read_text().startswith("# fidopt\n") and (out / "404.md").read_text().startswith("# Nothing here")
    assert '<link rel="alternate" type="text/markdown" href="index.md">' in (out / "datasets/index.html").read_text()


# The built app started in a page that holds the build's home, then led to each address: what the page shows, how many
# times it went back to the top, and the files asked for, with the `priority` last given for each, and `parsed`, after each. The reader has a task and a favorite of their own. The
# files are those beside the data; SLOW names the kinds that come only at the step LATER, where the reader does nothing,
# LOST those that never do. The page has loaded at the step LOADED (before the app with READY), the browser has nothing
# else to do at IDLE, and a new site has taken the place of this one's files at DEPLOYED. An address DATASET|CASE|METHOD is a click on the link that opens the viewer on it, over the
# page; SHUT closes it. `address` is the one in the bar, which the viewer changes without the router. No image is on Hugging Face, but the case's own with CASE: `images` is those the viewer asked for,
# `words` those under the view of one structure, chosen, `uploads` how many times NiiVue was given its voxels again.
# A frame is painted after what was asked to run before it, its promises too, and before any later task: `under` is the page
# last painted when each file was parsed.
START = r"""
const fs = require("fs"), vm = require("vm"), path = require("path"), [data, app, home, ...addresses] = process.argv.slice(1);
const element = () => ({innerHTML: "", dataset: {}, style: {}, options: [], classList: {add() {}, remove() {}, toggle() {}}, setAttribute() {},
                        append() {}, addEventListener() {}, showModal() { this.open = true; }, close() { if (this.open) setTimeout(() => this.onclose?.()); this.open = false; },
                        querySelector: () => ({firstChild: {textContent: "A page"}})});
const parts = {page: Object.assign(element(), {innerHTML: fs.readFileSync(home, "utf8"), prepend(note) { this.innerHTML = note.textContent + this.innerHTML; }})}, heard = {}, asked = [], parsed = [], kinds = new Map(), images = [], idle = [], seen = [], under = {}, priority = {};
const {SLOW = "", LOST = "", READY = ""} = process.env, root = element();
let deployed = false, onScreen = null, uploads = 0, tops = 0, routing = addresses[0].length > 2, box = null, come;
const later = new Promise(done => come = done);
root.classList.remove = name => { if (name === "routing") routing = false; };
const parse = JSON.parse;
JSON.parse = (text, ...rest) => { if (kinds.has(text)) { parsed.push(kinds.get(text)); under[kinds.get(text)] = onScreen; } return parse(text, ...rest); };
// the section of the challenge's own leaderboards, once a dataset's page holds it
const challenge = () => { const set = parts.page.innerHTML.match(/<div id="challenge"[^>]* data-set="([^"]+)"/)?.[1];
                          return set ? box ??= Object.assign(element(), {dataset: {set}}) : null; };
for (const id of ["nav", "menu", "look", "search", "search-list"]) parts[id] = element();
parts["look-row"] = {innerHTML: "", querySelector(which) { return this.innerHTML.includes(`<${which}>`) || null; }, get textContent() { return this.innerHTML.replace(/<[^>]+>/g, ""); }};
const wired = new Proxy(parts, {get: (all, id) => id === "challenge" ? challenge() : all[id] ?? (/^(look|draw)-/.test(id) ? all[id] = element() : null)});
Object.assign(globalThis, {window: globalThis, FIDOPT_DATA: fs.readFileSync(data, "utf8"), location: {hash: addresses[0], search: "", pathname: "/"},
  localStorage: {getItem: key => ({"fidopt-task": "segmentation", "fidopt-favorites": '["Seg"]'})[key] ?? null, setItem() {}, removeItem() {}},
  sessionStorage: {getItem: () => null, setItem() {}, removeItem() {}}, history: {past: [], replaceState(state, title, address) { location.hash = address.replace(/^[^#]*/, ""); }, pushState(...entry) { this.past.push(location.hash); this.replaceState(...entry); }, back() { location.hash = this.past.pop(); route(); }}, matchMedia: () => ({matches: false}), scrollTo: () => { tops++; }, cancelAnimationFrame() {},
  requestAnimationFrame: run => setTimeout(() => { setTimeout(() => { onScreen = parts.page.innerHTML; }); run(); }),
  addEventListener: (type, hears) => (heard[type] ??= []).push(hears), requestIdleCallback: run => idle.push(run),
  fetch: async (address, options) => {
    const kind = address.split(".")[0];
    asked.push(address);
    priority[kind] = options?.priority ?? "auto";
    if (LOST.includes(kind)) throw new Error("no connection");
    if (deployed) return {ok: false, status: 404, text: async () => "<!doctype html>"};
    if (SLOW.includes(kind)) await later;
    const text = fs.readFileSync(path.join(path.dirname(data), address), "utf8");
    kinds.set(text, kind);
    return {ok: true, text: async () => text};
  },
  document: {title: "fidopt", readyState: READY ? "complete" : "interactive", documentElement: root, body: element(), getElementById: id => wired[id], querySelector: () => null, querySelectorAll: () => [],
             addEventListener: (type, hears) => (heard[`page ${type}`] ??= []).push(hears), createElement: element}});
vm.runInThisContext(fs.readFileSync(app, "utf8"), {filename: app});
globalThis.readStore = async (from, path) => { images.push(path); return process.env.CASE && path.endsWith("/image.ome.zarr") ? {level: 0} : null; };
const real = vm.runInThisContext("({structure, look})");
globalThis.nifti = () => new Blob([]);
globalThis.draw = async () => {  // a label map of one voxel, its only structure chosen
  Object.assign(real.look, {labels: [{values: [1], img: [0]}], words: ["the ground truth"], uncounted: new Set(), nv: {volumes: [], updateGLVolume() { uploads++; }, colormap: () => []}});
  Object.assign(wired["look-structure"], {value: "1", options: [{value: "1", text: "1 liver"}], selectedOptions: [{text: "1 liver"}]});
  real.structure();
};
(async () => {
  for (const [i, address] of addresses.entries()) {
    const link = address.includes("|") && {dataset: {view: address}};
    if (address === "LATER") come();
    else if (address === "LOADED") for (const hears of heard.load ?? []) hears();
    else if (address === "IDLE") for (const run of idle.splice(0)) run();
    else if (address === "DEPLOYED") deployed = true;
    else if (address === "SHUT") parts["look-close"].onclick();
    else if (link) for (const hears of heard["page click"]) hears({target: {closest: which => which === "a[data-view]" ? link : null}, preventDefault() {}});
    else {
      location.hash = address;
      if (i) for (const hears of heard.hashchange) if (hears.name === "route") hears();
    }
    for (let turn = 0; turn < 10; turn++) await new Promise(done => setTimeout(done, 2));  // ten turns, not 20 ms: a busy computer may skip them all
    seen.push({page: parts.page.innerHTML, address: location.hash, tops, asked: [...asked], priority: {...priority}, parsed: [...parsed], under: {...under}, routing, challenge: box?.innerHTML ?? null,
               viewer: {open: !!parts.look.open, scores: parts["look-row"]?.innerHTML ?? "", note: parts["look-note"]?.hidden ? "" : parts["look-note"]?.textContent ?? "",
                                                         words: parts["look-mode"]?.innerHTML ?? "", images: [...images], uploads}});
  }
  process.stdout.write(JSON.stringify({seen, home: vm.runInThisContext("RESEARCH = false; pages.home()")}), () => process.exit());
})();
"""


def visited(folder, *addresses, **files):
    """What the reader sees at each address of the site built in `folder`, home as the build drew it first (START)."""
    data, app = (str(next(folder.glob(name))) for name in ("data.*.json", "app.*.js"))
    done = subprocess.run(["node", "-e", START, "--", data, app, str(folder / "home.html"), *addresses], capture_output=True, text=True, env={**os.environ, **files})
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


@pytest.fixture
def opened(sample_site, tmp_path):
    """A copy of the sample site's scripts and data, and the home page the build drew, for `visited`."""
    for name in ("data.*.json", "app.*.js", "leaderboards.*.json", "rows.*.json"):
        shutil.copy(next(sample_site.glob(name)), tmp_path)
    built = (sample_site / "index.html").read_text().split('<main id="page">')[1].split("</main>")[0]
    (tmp_path / "home.html").write_text(built)
    return tmp_path


def resulted(folder, **boards):
    """The site's copy with these methods' lines on each dataset's board, {dataset: [method]}, an image of each first case kept."""
    data, rows = next(folder.glob("data.*.json")), next(folder.glob("rows.*.json"))
    content, kept = json.loads(data.read_text()), []
    for dataset, methods in boards.items():
        content["datasets"][dataset]["board"] = [{"machine": "m", "cases": 2, "of": 2, "failed": 0, "notes": [], "method": method, "dice": 0.9, "rows": len(kept) + i}
                                                 for i, method in enumerate(methods)]
        kept += [{"c1": {"dice": 0.875, "image": True}} for _ in methods]
    data.write_text(json.dumps(content))
    rows.write_text(json.dumps(kept))


def test_home_stays_as_the_build_drew_it_and_reads_no_rows(opened):
    """The app starts under the home page the build drew: it neither draws it again, which would paint its title later,
    nor takes a reader who has begun to scroll back to the top, nor reads the rows of the results and of the challenges'
    leaderboards, which home does not show. Home under the research board, or come back to, is drawn."""
    built = (opened / "home.html").read_text()
    told = visited(opened, "", "#/about", "#/", "#/datasets")
    start, about, back, datasets = told["seen"]
    assert (start["page"], start["tops"], start["asked"]) == (built, 0, [])
    assert built.split("<noscript>")[0] == told["home"]  # what it would have drawn, whatever the reader's browser keeps
    assert "<h1>About" in about["page"] and about["tops"] == 1
    assert back["page"] == told["home"] and back["tops"] == 2
    assert "The datasets" in datasets["page"] and datasets["asked"] == []
    research, official = visited(opened, "#/?research", "#/?official")["seen"]
    assert research["page"] != built and official["page"] == told["home"]


def test_only_what_shows_the_rows_parses_them(opened):
    """The rows and the challenges' leaderboards are megabytes: parsed at a click, they hold back what it shows. Fetched
    ahead, they stay text until something shows them, and are parsed once: the rows for a dataset's page, a ranking of one
    dataset or the viewer, the leaderboards for the page of a dataset whose challenge has some."""
    resulted(opened, Seg=["me/Apps:Seg"])
    ahead = ("", "LOADED", "IDLE")
    parsed = lambda *addresses: visited(opened, *ahead, *addresses)["seen"][-1]["parsed"]
    for address in ("#/about", "#/methods", "#/datasets", "#/segmentation", "#/registration/abdomen?research"):
        *_, idle, page = visited(opened, *ahead, address)["seen"]
        assert page["page"] != idle["page"] and len(idle["asked"]) == 2 and page["asked"] == idle["asked"] and page["parsed"] == [], address
    for shows in ("#/dataset/Seg", "#/segmentation/together/Seg", "Seg|c1|identity"):
        assert parsed("#/datasets", shows) == parsed("#/datasets", shows, "#/about", "#/dataset/Seg") == ["rows"], shows

    data = next(opened.glob("data.*.json"))
    content = json.loads(data.read_text())
    content["datasets"]["Seg"]["leaderboards"] = [{"title": "Phase one", "url": "https://x.org/", "fetched": "2026-12-20", "columns": ["User"]}]
    data.write_text(json.dumps(content))
    next(opened.glob("leaderboards.*.json")).write_text(json.dumps({"Seg": [[["ann"]]]}))
    assert parsed("#/about", "Seg|c1|identity") == ["rows"]
    assert sorted(parsed("#/dataset/Seg", "#/about", "#/dataset/Seg")) == ["leaderboards", "rows"]


def test_a_tab_left_on_home_keeps_the_rows_a_deployment_takes_away(opened):
    """A build takes away the files of the former one. Home fetches the rows and the challenges' leaderboards once it has
    loaded and the browser has nothing else to do, not before, so that a dataset's page opened after a deployment has
    them: they are not asked for again. When that fetch failed, the page that needs them asks again."""
    lost = "The results case by case could not be loaded"
    later = sorted(next(opened.glob(name)).name for name in ("leaderboards.*.json", "rows.*.json"))
    _, loaded, idle, _, page = visited(opened, "", "LOADED", "IDLE", "DEPLOYED", "#/dataset/Seg")["seen"]
    assert loaded["asked"] == [] and sorted(idle["asked"]) == later
    assert page["asked"] == idle["asked"] and "<h2>Leaderboard</h2>" in page["page"] and lost not in page["page"]
    start, idle = visited(opened, "", "IDLE", READY="1")["seen"]  # the page had loaded before the app came
    assert start["asked"] == [] and sorted(idle["asked"]) == later

    *_, idle, page = visited(opened, "", "LOADED", "DEPLOYED", "IDLE", "#/dataset/Seg")["seen"]  # gone before: the 404 page is not kept as the rows
    assert sorted(idle["asked"]) == later and page["asked"][2:] == later[1:] and lost in page["page"]
    *_, idle, page = visited(opened, "", "LOADED", "IDLE", "#/dataset/Seg", LOST="rows")["seen"]
    assert sorted(idle["asked"]) == later and len(page["asked"]) == 3 and lost in page["page"]
    page, _, after = visited(opened, "#/dataset/Seg", "LOADED", "IDLE")["seen"]  # the rows are read already, by the page
    assert page["asked"] == later[1:] and sorted(after["asked"]) == later
    page, _, after = visited(opened, "#/datasets", "LOADED", "IDLE")["seen"]  # another page than home fetches them ahead too
    assert page["asked"] == [] and sorted(after["asked"]) == later


def test_a_dataset_s_page_waits_for_the_rows_and_says_when_they_are_lost(opened):
    """A dataset's page, opened from home, is drawn once the rows are here, and says so when they could not be read; a
    reader who goes back to home before they are keeps the home the build drew, in sight and where they were. The
    challenge's own leaderboards come into their section after the page, and their loss alone says nothing."""
    built, lost = (opened / "home.html").read_text(), "The results case by case could not be loaded"
    data, theirs = next(opened.glob("data.*.json")), next(opened.glob("leaderboards.*.json"))
    content = json.loads(data.read_text())
    content["datasets"]["Seg"]["leaderboards"] = [{"title": "Phase one", "url": "https://x.org/", "fetched": "2026-12-20", "columns": ["User"]}]
    data.write_text(json.dumps(content))
    theirs.write_text(json.dumps({"Seg": [[["ann"]]]}))

    home, page = visited(opened, "", "#/dataset/Seg")["seen"]
    assert home["page"] == built and "<h2>Leaderboard</h2>" in page["page"] and lost not in page["page"] and page["tops"] == 1
    assert lost in visited(opened, "", "#/dataset/Seg", LOST="rows")["seen"][1]["page"]
    assert lost not in visited(opened, "", "#/dataset/Seg", LOST="leaderboards")["seen"][1]["page"]

    waiting, left, after = visited(opened, "#/dataset/Seg", "#/", "LATER", SLOW="rows")["seen"]
    assert waiting["page"] == built and waiting["routing"]  # the style hides it: another page was asked for
    for seen in (left, after):
        assert (seen["page"], seen["tops"], seen["routing"]) == (built, 0, False)

    _, before, then = visited(opened, "", "#/dataset/Seg", "LATER", SLOW="leaderboards")["seen"]
    assert "Phase one" not in before["page"] and before["challenge"] is None
    assert "Phase one" in then["challenge"] and "<td>ann</td>" in then["challenge"] and then["page"] == before["page"]

    # both files fetched ahead: the page is painted before the leaderboards, which it does not wait for, are parsed
    *_, idle, page = visited(opened, "", "LOADED", "IDLE", "#/dataset/Seg")["seen"]
    assert page["asked"] == idle["asked"] and page["parsed"] == ["rows", "leaderboards"]
    assert page["under"]["leaderboards"] == page["page"] and "Phase one" not in page["page"] and "Phase one" in page["challenge"]
    # asked for beside the rows, and here before them: still parsed after the page they draw, or the one that says they are lost
    _, waiting, page = visited(opened, "", "#/dataset/Seg", "LATER", SLOW="rows")["seen"]
    assert sorted(name.split(".")[0] for name in waiting["asked"]) == ["leaderboards", "rows"] and waiting["parsed"] == []
    assert waiting["priority"] == {"rows": "auto", "leaderboards": "low"}  # the page waits for the rows alone
    assert page["parsed"] == ["rows", "leaderboards"] and page["under"]["leaderboards"] == page["page"] and "Phase one" in page["challenge"]
    page = visited(opened, "", "#/dataset/Seg", LOST="rows")["seen"][1]
    assert lost in page["page"] and page["under"]["leaderboards"] == page["page"] and "Phase one" in page["challenge"]


def test_a_ranking_of_one_dataset_waits_for_the_rows(opened):
    """A ranking of one dataset, a leaderboard's or a choice's, is that dataset's table: it links to the image of each
    method's result the rows say was kept, so it waits for them, and says when they are lost. A ranking of several does not
    wait, nor does one no method has a result in: it has no image to look up."""
    lost = "The results case by case could not be loaded"
    alone = ("#/segmentation/seg-ct", "#/segmentation/together/Seg")
    for methods in ([], ["identity"]):
        resulted(opened, Seg=methods)
        for address in alone:
            home, page = visited(opened, "", address, SLOW="rows")["seen"]
            assert page["page"] != home["page"] and "No method has a result" in page["page"] and page["asked"] == [], (address, methods)
            assert visited(opened, "", address, LOST="rows")["seen"][1]["page"] == page["page"], (address, methods)

    resulted(opened, Seg=["me/Apps:Seg"], RegOpen=["me/Apps:Reg"])
    for address in alone:
        home, waiting, page = visited(opened, "", address, "LATER", SLOW="rows")["seen"]
        assert waiting["page"] == home["page"], address
        assert 'data-view="Seg|c1|me/Apps:Seg"' in page["page"] and "none kept" not in page["page"] and lost not in page["page"], address
        assert lost in visited(opened, "", address, LOST="rows")["seen"][1]["page"], address
    # the research board ranks both datasets of this leaderboard, the official one a single one
    for board, waits in (("research", False), ("official", True)):
        home, page = visited(opened, "", f"#/registration/abdomen?{board}", SLOW="rows")["seen"]
        assert (page["page"] == home["page"]) == waits, board
    home, page = visited(opened, "", "#/segmentation", SLOW="rows")["seen"]
    assert page["page"] != home["page"]


def test_a_page_asked_for_before_the_viewer_opened_is_drawn_once_it_closes(opened):
    """While a page waits for the rows, the former one stays in use: the viewer opened from it takes the address, then gives
    back the one asked for. That page is drawn then, or when the rows come if they are later, and once; a viewer closed over
    the page it was opened from draws nothing. Back, or another address, closes the viewer at once, before the page it
    leads to is here."""
    resulted(opened, Seg=["me/Apps:Seg"])
    for address in ("#/segmentation/seg-ct", "#/dataset/Seg"):
        there = visited(opened, address)["seen"][0]["page"]
        former, _, looking, come, shut = visited(opened, "#/datasets", address, "Seg|c1|identity", "LATER", "SHUT", SLOW="rows")["seen"]
        assert looking["address"] == come["address"] == "#/dataset/Seg/view/c1/identity" and come["viewer"]["open"], address
        assert come["page"] == former["page"] != there, address
        assert (shut["page"], shut["address"], shut["tops"], shut["viewer"]["open"]) == (there, address, former["tops"] + 1, False), address

        *_, shut, come = visited(opened, "#/datasets", address, "Seg|c1|identity", "SHUT", "LATER", SLOW="rows")["seen"]
        assert shut["page"] == former["page"] and shut["address"] == address, address
        assert come["page"] == there and come["tops"] == former["tops"] + 1, address

        # Back to it with the viewer open: its close button has nothing left to close, nor an address to give back
        *_, looking, back, shut, come = visited(opened, "", address, "#/datasets", "Seg|c1|identity", address, "SHUT", "LATER", SLOW="rows")["seen"]
        assert looking["viewer"]["open"] and looking["page"] == former["page"], address
        for seen in (back, shut):
            assert (seen["page"], seen["address"], seen["viewer"]["open"]) == (former["page"], address, False), address
        assert (come["page"], come["address"], come["tops"]) == (there, address, looking["tops"] + 1), address

    # the address of another result, while one is looked at: the viewer stays open, on that one, and so does its address
    *_, other = visited(opened, "#/datasets", "Seg|c1|identity", "#/dataset/Seg/view/c2/identity")["seen"]
    assert other["viewer"]["open"] and other["address"] == "#/dataset/Seg/view/c2/identity"

    former, _, shut = visited(opened, "#/datasets", "Seg|c1|identity", "SHUT")["seen"]
    assert (shut["page"], shut["address"], shut["tops"]) == (former["page"], "#/datasets", former["tops"])
    # back on the former page before the rows came: it is the one asked for
    *_, shut = visited(opened, "#/datasets", "#/dataset/Seg", "#/datasets", "Seg|c1|identity", "LATER", "SHUT", SLOW="rows")["seen"]
    assert (shut["page"], shut["address"], shut["tops"]) == (former["page"], "#/datasets", former["tops"])


def test_a_result_of_no_dataset_leaves_its_page_drawn(opened):
    """An address that names a result to look at in a dataset the site has not, or in what every object has (constructor),
    draws its page and opens no viewer."""
    for name in ("nowhere", "constructor"):
        page, = visited(opened, f"#/about/{name}/view/c1")["seen"]
        assert "<h1>About" in page["page"] and not page["routing"] and not page["viewer"]["open"], name


def test_the_viewer_opened_before_the_rows_are_here(opened):
    """The viewer opens at a click on a page that does not wait for the rows. The case alone is read at once, its scores
    said when they come. A method's result is read once the rows say whether an image of it was kept, and not at all for a
    reader who closed the viewer meanwhile."""
    data, rows = next(opened.glob("data.*.json")), next(opened.glob("rows.*.json"))
    content = json.loads(data.read_text())
    line = {"machine": "m", "cases": 2, "of": 2, "failed": 0, "notes": []}
    content["datasets"]["Seg"]["board"] = [{**line, "method": "me/Apps:Seg", "dice": 0.9, "rows": 0}, {**line, "method": "identity", "dice": 0.1, "rows": 1}]
    data.write_text(json.dumps(content))
    rows.write_text(json.dumps([{"c1": {"dice": 0.875, "image": True}}, {"c1": {"dice": 0.125}}]))
    case, result = "Seg/test/c1/image.ome.zarr", "m/me--Apps--Seg/Seg/c1/labels.ome.zarr"

    page, waiting, after = visited(opened, "#/datasets", "Seg|c1|identity", "LATER", SLOW="rows")["seen"]
    assert not page["viewer"]["open"] and not page["viewer"]["images"]
    assert waiting["viewer"]["open"] and case in waiting["viewer"]["images"] and not waiting["viewer"]["scores"]
    assert after["viewer"]["open"] and "<b>0.125</b>" in after["viewer"]["scores"]
    assert after["viewer"]["images"] == waiting["viewer"]["images"]  # read once

    # the case is on screen before the scores: the words under it speak of them once they come, and its voxels, which they do
    # not change, are not gone through nor sent to the graphics card again
    _, waiting, after = visited(opened, "#/datasets", "Seg|c1|identity", "LATER", SLOW="rows", CASE="1")["seen"]
    assert "liver" in waiting["viewer"]["words"] and "scores" not in waiting["viewer"]["words"] and waiting["viewer"]["uploads"] == 1
    assert "The scores are the means" in after["viewer"]["words"] and "<b>0.125</b>" in after["viewer"]["scores"] and after["viewer"]["uploads"] == 1
    *_, shut, after = visited(opened, "#/datasets", "Seg|c1|identity", "SHUT", "LATER", SLOW="rows", CASE="1")["seen"]
    assert not after["viewer"]["open"] and after["viewer"] == shut["viewer"]  # closed: nothing is written

    page, waiting, after = visited(opened, "#/datasets", "Seg|c1|me/Apps:Seg", "LATER", SLOW="rows")["seen"]
    assert waiting["viewer"]["open"] and not waiting["viewer"]["scores"] and not waiting["viewer"]["images"]
    assert waiting["viewer"]["note"].startswith("Reading the case")
    assert after["viewer"]["open"] and "<b>0.875</b>" in after["viewer"]["scores"] and {case, result} <= set(after["viewer"]["images"])
    assert page["asked"] == [] and len(after["asked"]) == 1 and after["page"] == page["page"]  # the rows are read once, the page under it stays

    *_, shut, after = visited(opened, "#/datasets", "Seg|c1|me/Apps:Seg", "SHUT", "LATER", SLOW="rows")["seen"]
    assert not shut["viewer"]["open"] and not after["viewer"]["open"] and not after["viewer"]["images"]


def test_the_viewer_says_that_the_rows_are_lost(opened):
    """When the rows could not be read, the viewer says so where the scores would be, and shows the case. It does not say
    of a method's result that no image of it was kept, which only the rows know, nor call what it says scores."""
    lost, kept = "The results case by case could not be loaded", "No image of this result was kept"
    data = next(opened.glob("data.*.json"))
    content = json.loads(data.read_text())
    line = {"machine": "m", "cases": 2, "of": 2, "failed": 0, "notes": [], "dice": 0.9}
    content["datasets"]["Seg"]["board"] = [{**line, "method": "me/Apps:Seg", "rows": 0}, {**line, "method": "identity", "rows": 1}]
    data.write_text(json.dumps(content))
    next(opened.glob("rows.*.json")).write_text(json.dumps([{"c1": {"dice": 0.875}}, {"c1": {"dice": 0.125}}]))

    for method, note in (("me/Apps:Seg", "The image of this result could not be looked up: what you see is the case and its ground truth."), ("identity", "")):
        viewer = visited(opened, "#/datasets", f"Seg|c1|{method}", LOST="rows", CASE="1")["seen"][1]["viewer"]
        assert viewer["open"] and viewer["scores"].startswith(lost) and "Seg/test/c1/image.ome.zarr" in viewer["images"], method
        assert viewer["note"] == note and "liver" in viewer["words"] and "scores" not in viewer["words"], method
    read = visited(opened, "#/datasets", "Seg|c1|me/Apps:Seg", CASE="1")["seen"][1]["viewer"]  # the rows are read, and name no image
    assert "<b>0.875</b>" in read["scores"] and read["note"].startswith(kept) and "The scores are the means" in read["words"]


def test_the_home_page_s_title_is_painted_first(sample_site):
    """What the loading of the home page is measured by (its largest text, LCP) waits for nothing: its title and the
    paragraph under it show without a fade, their fonts are asked for first, the data and the scripts leave them the
    connection, and the rows are not asked for."""
    index = (sample_site / "index.html").read_text()
    style = index.split("<style>")[1].split("</style>")[0]
    band = index.split('<div class="band">')[1].split('<div class="wrap">')[1]
    assert re.match(r"\s*<h1>[^<]+</h1>\s*<p>", band)
    assert re.findall(r"\.band \.wrap > ([^{]+?) \{ animation: enter", style) == [":nth-child(n + 3)"]
    links = [dict(re.findall(r'([\w-]+)="([^"]*)"', link)) for link in re.findall(r'<link (rel="pre[^>]+)>', index)]
    assert [(link["rel"], link["as"]) for link in links] == [("preload", "font")] * 2
    served = {f"/{site.served(path)}" for path in site.VENDOR}
    for link in links:  # the files the style names, or they would be fetched twice
        assert link["href"] in served and f'url("{link["href"]}")' in style and link["type"] == "font/woff2"
    for address in ("", "#/"):
        assert {link["href"].split(".")[0]: link["fetchPriority"] for link in hinted(index, address)["links"]} == {"data": "low", "app": "low"}
    # until Archivo is here, the title is in its stand-in, before any other font (test_a_font_has_its_stand_in)
    assert re.search(r"\.band h1 \{ font: [^;]*? var\(--display\);", style) and '--display: "Archivo", "Archivo Stand-in",' in style


HEAD = r"""
const vm = require("vm"), [hash, ...scripts] = process.argv.slice(1), links = [], names = new Set(), asked = [];
Object.assign(globalThis, {location: {hash}, localStorage: {getItem: () => null, removeItem() {}},
  fetch: (address, {priority}) => { asked.push([address, priority]); return new Promise(() => {}); },
  document: {documentElement: {dataset: {}, classList: {add: name => names.add(name), contains: name => names.has(name)}},
             head: {append: link => links.push({...link})}, createElement: kind => ({kind})}});
for (const script of scripts) vm.runInThisContext(script);
process.stdout.write(JSON.stringify({links, asked, names: [...names]}));
"""


def hinted(index, address):
    """What the inline scripts of the page ask the browser for at `address`, before the app is there."""
    done = subprocess.run(["node", "-e", HEAD, "--", address, *re.findall(r"<script>(.*?)</script>", index, flags=re.S)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_page_opened_by_its_own_address_comes_before_the_rest(sample_site):
    """Another page than home is hidden until the app draws it: the data and the scripts are asked for first there, and the
    rows beside them where the page waits for them, or may (a leaderboard, which can rank one dataset), not after. Each hint
    is what the page then fetches, or the file would be fetched twice; its priority is set before the link is in the page,
    when the browser reads it."""
    index = (sample_site / "index.html").read_text()
    data, app, rows = (next(sample_site.glob(name)).name for name in ("data.*.json", "app.*.js", "rows.*.json"))
    first = [{"kind": "link", "rel": "preload", "href": data, "as": "fetch", "crossOrigin": "", "fetchPriority": "high"},
             {"kind": "link", "rel": "preload", "href": app, "as": "script", "crossOrigin": None, "fetchPriority": "high"}]
    beside = {"kind": "link", "rel": "preload", "href": rows, "as": "fetch", "crossOrigin": "", "fetchPriority": "low"}
    alone = ("#/datasets", "#/?research", "#/method/me", "#/segmentation", "#/segmentation?research", "#/segmentation/filter/all+ct", "#/segmentation/filter/all/liver", "#/segmentation/together/Seg+Other")
    waits = ("#/dataset/Seg", "#/dataset/Seg/view/c1/identity", "#/segmentation/seg-ct", "#/registration/abdomen?research", "#/synthesis/mr-ct", "#/segmentation/together/Seg")
    for address, links in (*((address, first) for address in alone), *((address, [*first, beside]) for address in waits)):
        assert hinted(index, address) == {"links": links, "asked": [[data, "high"]], "names": ["routing"]}, address
    assert hinted(index, "")["asked"] == [[data, "low"]] and hinted(index, "")["names"] == []


def test_the_home_page_s_headings_go_down_one_level_at_a_time(sample_site):
    """One h1, the home page's title, and no heading more than one level below the one before it, the list a reader
    without scripts reads (noscript) included: an outline an agent can follow."""
    main = (sample_site / "index.html").read_text().split('<main id="page">')[1].split("</main>")[0]
    assert ".json" not in re.sub(r"<[^>]*>", "", main)  # its files' names replace no word of it
    levels = [int(h) for h in re.findall(r"<h([1-6])\b", main)]
    assert levels[0] == 1 and levels.count(1) == 1 and len(levels) > 5
    assert all(b <= a + 1 for a, b in zip(levels, levels[1:])), levels


def _validator(spec: dict, path: str) -> jsonschema.Draft202012Validator:
    """The validator of what GET path returns, as the OpenAPI description says, its $refs into the description."""
    for template, item in spec["paths"].items():
        if re.fullmatch(re.sub(r"\\{name\\}", "[^/]+", re.escape(template)), "/" + path):
            schema = {"$ref": "urn:fidopt:openapi#/paths/" + template.replace("~", "~0").replace("/", "~1")
                      + "/get/responses/200/content/application~1json/schema"}
            return jsonschema.Draft202012Validator(schema, registry=referencing.Registry().with_resource(
                "urn:fidopt:openapi", referencing.Resource.from_contents(spec, default_specification=referencing.jsonschema.DRAFT202012)))
    raise AssertionError(f"{path}: no operation of the description")


def test_the_api_is_every_file_its_openapi_description_says_and_nothing_else(sample_site):
    """api.py: each file under api/v2/ is what its operation in openapi.json says it returns (its JSON Schema); every
    operation has a unique operationId, a description, typed parameters and a response schema, and an error response;
    every dataset, method and leaderboard of the pages has its file; the catalog (RFC 9727) names the description;
    _headers gives the catalog its media type and lets any origin read the API; llms.txt and the pages lead to it."""
    out = sample_site
    spec = json.loads((out / "openapi.json").read_text())
    assert spec["openapi"] == "3.1.0" and spec["servers"] == [{"url": "https://fidopt.io"}]
    operations = [item["get"] for item in spec["paths"].values()]
    assert len({o["operationId"] for o in operations}) == len(operations) == len(site.api.OPERATIONS)
    for o in operations:
        assert o["description"] and o["summary"] and all(p["schema"]["type"] == "string" and p["required"] for p in o.get("parameters", []))
        assert "schema" in o["responses"]["200"]["content"]["application/json"] and "application/problem+json" in o["responses"]["404"]["content"]
    jsonschema.Draft202012Validator.check_schema({"$defs": spec["components"]["schemas"]})
    written = sorted(p.relative_to(out).as_posix() for p in (out / "api/v2").rglob("*.json"))
    for path in written:
        validator = _validator(spec, path)
        errors = [f"{list(e.absolute_path)}: {e.message}" for e in validator.iter_errors(json.loads((out / path).read_text()))]
        assert not errors, (path, errors[:3])
    content = json.loads(next(out.glob("data.*.json")).read_text())
    assert set(written) == {"api/v2/index.json", "api/v2/leaderboards.json", "api/v2/datasets.json", "api/v2/methods.json",
                            *(f"api/v2/datasets/{k}.json" for k in content["datasets"]), *(f"api/v2/methods/{k}.json" for k in content["known"]),
                            *(f"api/v2/leaderboards/{k}.json" for k in content["tracks"])}
    for path in written:  # every page a resource names is a page the site writes
        body = json.loads((out / path).read_text())
        for item in [body, *body.get("datasets", []), *body.get("methods", []), *body.get("leaderboards", [])]:
            if isinstance(item, dict) and "url" in item:
                route = item["url"][len(site.SITE):]
                assert (out / route / "index.html").is_file() and (out / route / "index.md").is_file(), item["url"]
                assert item["api"] == f"{site.SITE}{path}" if item is body else (out / item["api"][len(site.SITE):]).is_file()
    method = json.loads((out / "api/v2/methods.json").read_text())["methods"][0]
    results = json.loads((out / method["api"][len(site.SITE):]).read_text())["results"]
    assert method["datasets_ranked"] == len({r["dataset"] for r in results if r["rank"] is not None})
    catalog = json.loads((out / "api/catalog.json").read_text())["linkset"][0]  # served at /.well-known/api-catalog
    assert catalog["service-desc"] == [{"href": f"{site.SITE}openapi.json", "type": "application/openapi+json"}] and catalog["service-doc"]
    # what Hugging Face reads when a reader signs in: its own address as the client's id, and 5 KB at most
    client = json.loads((out / "oauth-client.json").read_text())
    assert client["client_id"] == f"{site.SITE}oauth-client.json" == content["hf_client"] and client["redirect_uris"] == [site.SITE]
    assert client["token_endpoint_auth_method"] == "none" and (out / "oauth-client.json").stat().st_size < 5120
    headers = (out / "_headers").read_text()
    # every file of the API, the catalog's own address (api/catalog.json) included, read from any origin
    assert "/api/*\n  Access-Control-Allow-Origin: *" in headers and 'rel="api-catalog"' in headers
    assert f"{site.SITE}openapi.json" in (out / "llms.txt").read_text() and "/api/v2/index.json" in (out / "llms.txt").read_text()
    index = (out / "index.html").read_text()
    assert '<link rel="service-desc" type="application/openapi+json" href="/openapi.json"' in index and "https://github.com/fideus-labs\"" in index


def test_a_prompted_method_s_lines_are_in_the_api_on_the_board_of_their_protocol():
    """A prompted method's lines are on the board of their protocol (a box, a click), apart from the dataset's
    leaderboard as on the pages, and among the method's results each with its protocol; the datasets it is ranked on
    count the leaderboards only, as the pages count them; every file is what the description says."""
    line = {"machine": "m", "cases": 2, "of": 2, "failed": 0, "date": "2026-12-17", "notes": [], "ci": {"dice": 0.01}}
    content = {"version": "0.1.0", "generated": "2026-12-18",
               "tracks": {"t": {"title": "T", "task": "segmentation", "datasets": ["Lesions"], "board": [{"method": "me/Apps:Seg#theirs", "rank": 1.0, "ranks": {"Lesions": 1.0}}]}},
               "datasets": {"Lesions": {"title": "Lesions", "task": "segmentation", "description": "d", "modalities": ["ct"], "license": "CC-BY-4.0",
                                        "admitted": True, "cases": ["a", "b"], "notes": [], "origin": ["https://example.org"],
                                        "board": [{**line, "method": "me/Apps:Seg#theirs", "restriction": "GPL 3.0", "dice": 0.8, "rank": 1.0, "places": [1, 1]}],
                                        "prompted": {"box": [{**line, "method": "me/Apps:Prompt", "dice": 0.9, "dice_first": 0.85, "rank": 1.0, "places": [1, 1]}],
                                                     "click": [{**line, "method": "me/Apps:Prompt", "dice": 0.7, "dice_auc": 0.6}]}}},
               "methods": {"me/Apps:Seg": {"title": "Seg", "task": "segmentation"}, "me/Apps:Prompt": {"title": "Prompt", "task": "segmentation"}},
               "known": {"me--Apps--Seg": {"app": "me/Apps:Seg"}, "me--Apps--Prompt": {"app": "me/Apps:Prompt"}}}
    files = site.api.files(content, site.SITE, site.DOCS)
    dataset, prompt = files["api/v2/datasets/Lesions.json"], files["api/v2/methods/me--Apps--Prompt.json"]
    assert [l["method"] for l in dataset["leaderboard"]] == ["me--Apps--Seg"] and set(dataset["prompted"]) == {"box", "click"}
    assert [(r["protocol"], r["scores"]) for r in prompt["results"]] == [("box", {"dice": 0.9, "dice_first": 0.85}), ("click", {"dice": 0.7, "dice_auc": 0.6})]
    assert prompt["datasets_ranked"] == 0 and files["api/v2/methods/me--Apps--Seg.json"]["datasets_ranked"] == 1
    assert files["api/v2/leaderboards/t.json"]["ranking"][0]["restriction"] == "GPL 3.0"  # the preset's license, not its app's
    assert dataset["notes"] == [] and dataset["source"] == ["https://example.org"]  # a descriptor's string, as a list
    spec = site.api.spec(site.SITE, site.DOCS)
    for path, body in files.items():
        errors = list(_validator(spec, path).iter_errors(body))
        assert not errors, (path, errors[0].message)


def test_a_closed_pull_request_deletes_the_previews_of_the_workers_deployed():
    """website.yml's cleanup names each Worker as cloudflare.config.ts does: under another name its preview is not found."""
    root = WEB.parents[1]
    named = re.findall(r'\bname: "([^"]+)"', (root / "cloudflare.config.ts").read_text())
    assert re.findall(r"for worker in (.+); do", (root / ".github/workflows/website.yml").read_text()) == [" ".join(named)]
