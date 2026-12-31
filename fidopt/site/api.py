"""fidopt's API: the leaderboards, the datasets and the methods of https://fidopt.io as JSON, read-only, with no key.

`fidopt site OUT` writes it with the pages, from the same data: OUT/api/v2/index.json, the lists (leaderboards.json,
datasets.json, methods.json) and one file a leaderboard, a dataset and a method (leaderboards/NAME.json, ...). It is
described by OUT/openapi.json (OpenAPI 3.1, SPEC) and named by the catalog at /.well-known/api-catalog (RFC 9727),
which the site's Worker (web/worker.mjs) serves from OUT/api/catalog.json: the workflow's artifact holds no hidden
folder. An address under /api/ that is no file, or a request that is no GET, gets a problem details object (RFC 9457)
from the Worker. SPEC describes each field.

A line of a dataset's leaderboard is the one the site shows: its rank (the mean of its ranks on the dataset's
measures), the places it could hold, its scores and their intervals, its cost. A prompted method's lines are on the
board of their protocol (a box, a click), apart from the leaderboard as on the pages; a method's results are its lines
on every dataset, each saying its protocol. The scores of each case are not here: they are in the results repositories on Hugging Face."""
from ..boards.published import NUMBERS
from ..corpus import slug

VERSION = "2.0.0"  # the API's, in info.version; its paths say v2, which a change that breaks a reader would move
ROOT = "api/v2"
COST = ("seconds", "ram_mb", "vram_mb")
SCORES = [k for k in NUMBERS if k not in COST]
PROBLEM = "application/problem+json"


def _method(ref: str, known: dict) -> str | None:
    """The name a method's line goes by in the API (its page's), None for a line of no method (the zero field)."""
    name = slug(ref.split("#")[0])
    return name if name in known else None


def _place(line: dict, lines: list[dict]) -> int | None:
    """The place a line holds among those of its board, as the pages number it (model.js, `place`); None when it is not ranked."""
    if (rank := line.get("rank")) is None:
        return None
    return 1 + sum(other["rank"] < rank - 1e-9 for other in lines if other.get("rank") is not None)


def _line(line: dict, known: dict, lines: list[dict], protocol: str | None = None) -> dict:
    return {"method": _method(line["method"], known), "run": line["method"], "protocol": protocol, "machine": line.get("machine"), "date": line.get("date"),
            "cases": line.get("cases"), "of": line.get("of"), "failed": line.get("failed"), "coverage": line.get("coverage"), "place": _place(line, lines), "rank": line.get("rank"),
            "places": line.get("places"), "tied": bool(line.get("tied")), "tuned": bool(line.get("tuned")),
            "below_zero": bool(line.get("below_zero")), "restriction": line.get("restriction"), "scores": {k: line[k] for k in SCORES if line.get(k) is not None},
            "intervals": {k: v for k, v in (line.get("ci") or {}).items() if v is not None},
            "cost": {k: line[k] for k in COST if line.get(k) is not None}, "notes": line.get("notes") or []}


def _links(site: str, route: str, path: str) -> dict:
    return {"url": f"{site}{route}/", "markdown": f"{site}{route}/index.md", "api": f"{site}{ROOT}/{path}.json"}


def _dataset(site: str, name: str, d: dict) -> dict:
    return {"name": name, "title": d["title"], "task": d["task"], "description": d.get("description", ""),
            "modalities": d.get("modalities", []), "region": d.get("anatomy", []), "setting": d.get("setting"),
            "license": d.get("license"), "restriction": d.get("restriction"), "admitted": bool(d.get("admitted")), "unit": d.get("unit", "mm"),
            "test_cases": len(d.get("cases", [])), "leaderboards": list(d.get("tracks") or {}),
            **_links(site, f"dataset/{name}", f"datasets/{name}")}


def _app(content: dict, name: str) -> tuple[str, dict]:
    app = content["known"][name]["app"]
    return app, content["methods"][app]


def _method_summary(site: str, content: dict, name: str, ranked: int) -> dict:
    app, m = _app(content, name)
    return {"name": name, "app": app, "title": m.get("title", name), "summary": m.get("summary", ""),
            "task": m.get("task") or "registration", "license": m.get("license"), "training_license": m.get("training_license"),
            "restriction": m.get("restriction"),
            "version": m.get("version"), "device": m.get("device"), "modalities": m.get("modalities", []),
            "source": m.get("source"), "paper": m.get("paper"), "related": m.get("related", []), "presets": list(m.get("presets") or {}), "datasets_ranked": ranked,
            **_links(site, f"method/{name}", f"methods/{name}")}


def _track(site: str, name: str, t: dict) -> dict:
    task = t.get("task") or "registration"
    return {"name": name, "title": t["title"], "task": task, "datasets": t.get("datasets", []),
            **_links(site, f"{task}/{name}", f"leaderboards/{name}")}


def files(content: dict, site: str, docs: str) -> dict[str, object]:
    """{path under OUT: its JSON}: the API's files, from the site's data."""
    known = content["known"]
    results: dict[str, list] = {name: [] for name in known}
    for dataset, d in content["datasets"].items():
        boards = [(None, d["board"]), *(d.get("prompted") or {}).items()]  # the leaderboard, then each protocol's board
        for protocol, lines in boards:
            for line in lines:
                if (name := _method(line["method"], known)) is not None:
                    results[name].append({"dataset": dataset, "dataset_title": d["title"], **_line(line, known, lines, protocol)})
    # ranked on a dataset's leaderboard, as the pages count it: a protocol's board is apart
    ranked = {name: len({r["dataset"] for r in rows if r["rank"] is not None and r["protocol"] is None}) for name, rows in results.items()}
    out: dict[str, object] = {f"{ROOT}/index.json": {
        "name": "fidopt API", "version": VERSION, "fidopt": content["version"], "generated": content["generated"],
        "openapi": f"{site}openapi.json", "documentation": f"{docs}api",
        "leaderboards": f"{site}{ROOT}/leaderboards.json", "datasets": f"{site}{ROOT}/datasets.json", "methods": f"{site}{ROOT}/methods.json"}}
    out[f"{ROOT}/leaderboards.json"] = {"generated": content["generated"], "leaderboards": [_track(site, k, t) for k, t in content["tracks"].items()]}
    closed = {line["method"]: line.get("restriction") for d in content["datasets"].values() for line in d["board"]}  # a preset's own
    for k, t in content["tracks"].items():
        out[f"{ROOT}/leaderboards/{k}.json"] = {
            **_track(site, k, t), "note": t.get("note"), "truth": t.get("truth"),
            "ranking": [{"method": _method(line["method"], known), "run": line["method"], "place": _place(line, t["board"]), "rank": line.get("rank"), "ranks": line.get("ranks", {}),
                         "restriction": closed.get(line["method"])} for line in t.get("board", [])]}
    out[f"{ROOT}/datasets.json"] = {"generated": content["generated"], "datasets": [_dataset(site, k, d) for k, d in content["datasets"].items()]}
    for k, d in content["datasets"].items():
        out[f"{ROOT}/datasets/{k}.json"] = {
            **_dataset(site, k, d), "split": d.get("split"), "cases": d.get("cases", []), "development": d.get("development", []),
            "source": d.get("origin", []), "truth": d.get("truth") or {}, "notes": d.get("notes", []),
            "leaderboard": [_line(line, known, d["board"]) for line in d["board"]],
            "prompted": {p: [_line(line, known, lines, p) for line in lines] for p, lines in (d.get("prompted") or {}).items()}}
    out[f"{ROOT}/methods.json"] = {"generated": content["generated"], "methods": [_method_summary(site, content, k, ranked[k]) for k in known]}
    for k in known:
        _, m = _app(content, k)
        out[f"{ROOT}/methods/{k}.json"] = {**_method_summary(site, content, k, ranked[k]), "structures": m.get("structures", []),
                                           "trained_on": m.get("trained_on"), "results": results[k]}
    return out


def catalog(site: str, docs: str) -> dict:
    """/.well-known/api-catalog (RFC 9727): a linkset of the API, its description and its documentation."""
    return {"linkset": [{"anchor": f"{site}{ROOT}/",
                         "service-desc": [{"href": f"{site}openapi.json", "type": "application/openapi+json"}],
                         "service-doc": [{"href": f"{docs}api", "type": "text/html"}],
                         "service-meta": [{"href": f"{site}llms.txt", "type": "text/plain"}]}]}


# The JSON Schemas of what the API returns (OpenAPI 3.1 is JSON Schema 2020-12), each file checked against its own in
# the tests.
_str, _num, _int, _bool = {"type": "string"}, {"type": "number"}, {"type": "integer"}, {"type": "boolean"}
_nullable = lambda schema: {**schema, "type": [schema["type"], "null"]} if isinstance(schema.get("type"), str) else schema  # noqa: E731
_url = {"type": "string", "format": "uri"}
_strings = {"type": "array", "items": _str}
_numbers = {"type": "object", "additionalProperties": _num}
_ref = lambda name: {"$ref": f"#/components/schemas/{name}"}  # noqa: E731
_links_schema = {"url": {**_url, "description": "The page, in HTML."}, "markdown": {**_url, "description": "The page, in Markdown."},
                 "api": {**_url, "description": "This resource in the API."}}
_object = lambda properties, required=None, description="": {  # noqa: E731
    "type": "object", "description": description, "properties": properties, "required": required or list(properties)}
TASK = {"type": "string", "enum": ["registration", "segmentation", "synthesis"]}
LICENSE = {"type": ["string", "null"], "description": "The license, as SPDX identifiers joined by AND."}
RESTRICTION = {"type": ["string", "null"], "description": "What is not open in its license, or in that of the data it learned from; null when nothing known restricts it."}
SCHEMAS = {
    "Index": _object({"name": _str, "version": _str, "fidopt": {**_str, "description": "The version of fidopt that wrote the site."},
                      "generated": {**_str, "format": "date"}, "openapi": _url, "documentation": _url,
                      "leaderboards": _url, "datasets": _url, "methods": _url}, description="Where everything is."),
    "LeaderboardSummary": _object({"name": _str, "title": _str, "task": TASK, "datasets": _strings, **_links_schema},
                                  description="A kind of problem: one task, setting, pair of modalities and region, ranked over its datasets."),
    "Leaderboard": {"allOf": [_ref("LeaderboardSummary"), _object({
        "note": _nullable(_str), "truth": {"type": ["string", "null"]},
        "ranking": {"type": "array", "items": _ref("Standing")}}, ["ranking"])]},
    "Standing": _object({"method": _nullable(_str), "run": _str,
                         "place": {"type": ["integer", "null"], "description": "Its place on the leaderboard, as the page numbers it; null when not ranked."},
                         "rank": {"type": ["number", "null"], "description": "The mean of its places on the leaderboard's official datasets; null when it has no result on every one."},
                         "ranks": {**_numbers, "description": "Its place on each dataset it is ranked on, of those of the official board (a dataset's `admitted`); the leaderboard's other datasets are on the research board."},
                         "restriction": RESTRICTION},
                        description="A method on a leaderboard, best first: the methods ranked on every dataset, then the others."),
    "DatasetSummary": _object({
        "name": _str, "title": _str, "task": TASK, "description": _str, "modalities": _strings,
        "region": _strings, "setting": _nullable(_str), "license": LICENSE, "restriction": RESTRICTION,
        "admitted": {**_bool, "description": "Ranked on the official leaderboards (an open license); otherwise on the research board only."},
        "unit": {**_str, "description": "What its distances are in: mm, µm, nm or m, or px where the provider gives no pixel size."},
        "test_cases": _int, "leaderboards": _strings, **_links_schema}),
    "Dataset": {"allOf": [_ref("DatasetSummary"), _object({
        "split": _nullable(_str), "cases": {**_strings, "description": "The test cases."},
        "development": {**_strings, "description": "The cases to tune a method on."},
        "source": {**_strings, "description": "Where the images come from."},
        "truth": {"type": "object", "description": "What a result is checked against: the labels, the landmarks, who made them."},
        "notes": {**_strings, "description": "What to read before comparing."},
        "leaderboard": {"type": "array", "items": _ref("Line")},
        "prompted": {"type": "object", "additionalProperties": {"type": "array", "items": _ref("Line")},
                     "description": "The board of each prompt protocol prompted methods ran under (box, click): their lines, apart from the leaderboard."}})]},
    "Line": _object({
        "method": {"type": ["string", "null"], "description": "The method's name in this API; null for the zero field, the reference."},
        "run": {**_str, "description": "The app that ran, and its preset after #."},
        "protocol": {"type": ["string", "null"], "description": "The prompt protocol of a prompted method's line (box, click); null on the leaderboard."},
        "machine": {**_nullable(_str), "description": "The machine it ran on: times and memory compare on one machine only."},
        "date": {**_nullable(_str), "description": "The day of its last case."},
        "cases": {**_nullable(_int), "description": "The cases it is scored on."},
        "of": {**_nullable(_int), "description": "The cases the dataset scores."},
        "failed": {**_nullable(_int), "description": "The cases it failed."},
        "coverage": {"type": ["array", "null"], "items": _int, "description": "The number of structures a segmentation is scored on, those it writes, and the number the dataset has."},
        "place": {"type": ["integer", "null"], "description": "Its place on the board: 1 for the lowest `rank`; null when it is not ranked on every dataset, the order then being provisional."},
        "rank": {"type": ["number", "null"], "description": "What `place` orders by, not a place: the mean of its ranks on the measures every ranked line has; null when not ranked: a case is missing, it is "
                                                            "tuned or below_zero, another machine's run of it is ranked, or the lines ranked are of other structures (coverage)."},
        "places": {"type": ["array", "null"], "items": _int, "description": "The best and worst place it could hold: its own and those of every line it is tied with: of the two, the test does not find the higher better on the main measure."},
        "tied": {**_bool, "description": "Tied with the line above: the test does not find that line better on the main measure."},
        "tuned": {**_bool, "description": "Run with settings chosen for the task: shown, never ranked."},
        "below_zero": {**_bool, "description": "A registration whose main measure does not beat the zero field's: shown, never ranked."},
        "restriction": RESTRICTION,
        "scores": {**_numbers, "description": "The mean of each measure: dice, sdice, hd95 and tre (in the dataset's unit), rtre, sdlogj, folds (a share, "
                                               "0 to 1), mae, psnr, ssim; for a synthesis with a CT target, seg_dice and seg_hd95 (mm), the Dice and HD95 of its organs, shown and "
                                               "never ranked; for a prompted method, dice_first (from the first prompt), dice_auc and sdice_auc (over its "
                                               "corrections)."},
        "intervals": {**_numbers, "description": "The half-width of each mean's interval."},
        "cost": {**_numbers, "description": "seconds a case, ram_mb and vram_mb at their peak."},
        "notes": {"type": "array", "description": "What a reader should know of this line."}},
        description="A method's result on a dataset, as its leaderboard shows it."),
    "MethodSummary": _object({
        "name": _str, "app": {**_str, "description": "Its KonfAI app: repository:App on Hugging Face."}, "title": _str, "summary": _str,
        "task": TASK, "license": LICENSE, "restriction": RESTRICTION,
        "training_license": {"type": ["string", "null"], "description": "The license of the data it learned from, written as license is: NONE when it learned from none, NOASSERTION for a part whose terms nobody established, which restricts nothing here."},
        "version": _nullable(_str), "device": _nullable(_str), "modalities": _strings, "source": _nullable(_str), "paper": _nullable(_str),
        "related": {"type": "array", "description": "Other publications and pages about the method.", "items": _object({"title": _str, "url": _url, "note": _str}, required=["title", "url"])},
        "presets": _strings, "datasets_ranked": _int, **_links_schema}),
    "Method": {"allOf": [_ref("MethodSummary"), _object({
        "structures": _strings, "trained_on": _nullable({**_strings, "description": "The datasets its weights learned from; null when it does not say."}),
        "results": {"type": "array", "description": "Its lines on every dataset: on its leaderboard, or on a protocol's board.",
                    "items": {"allOf": [_ref("Line"), _object({"dataset": _str, "dataset_title": _str})]}}})]},
    "Problem": _object({"type": _url, "title": _str, "status": _int, "detail": _str, "instance": _str,
                        "code": {"type": "string", "enum": ["not_found", "method_not_allowed"]}, "hint": _str},
                       description="A problem details object (RFC 9457)."),
}
_name = {"name": "name", "in": "path", "required": True, "schema": {"type": "string", "pattern": "^[A-Za-z0-9_.-]+$"}}
_ok = lambda schema, description: {"200": {"description": description, "content": {"application/json": {"schema": schema}}}}  # noqa: E731
_missing = {"404": {"description": "No such resource.", "content": {PROBLEM: {"schema": _ref("Problem")}}}}
_list = lambda key, item: _object({"generated": {**_str, "format": "date"}, key: {"type": "array", "items": _ref(item)}})  # noqa: E731
OPERATIONS = [  # (path, operationId, tag, summary, description, parameter's description or None, response schema)
    ("index.json", "getIndex", "API", "Where everything is",
     "The API's version, the site's date, and the addresses of its lists and of this description.", None, _ref("Index")),
    ("leaderboards.json", "listLeaderboards", "Leaderboards", "List the leaderboards",
     "Every leaderboard, one a kind of problem (task, setting, pair of modalities, region), with its datasets.", None, _list("leaderboards", "LeaderboardSummary")),
    ("leaderboards/{name}.json", "getLeaderboard", "Leaderboards", "Get a leaderboard's ranking",
     "The methods of one leaderboard, best first, with their place on each of its datasets.",
     "The leaderboard's name, as listLeaderboards gives it (for example heart-mr-same).", _ref("Leaderboard")),
    ("datasets.json", "listDatasets", "Datasets", "List the datasets",
     "Every dataset of the corpus: its task, kind of image, region, license and number of test cases.", None, _list("datasets", "DatasetSummary")),
    ("datasets/{name}.json", "getDataset", "Datasets", "Get a dataset and its leaderboard",
     "One dataset: its test and development cases, where it comes from, what checks a result, and every method's line on it, "
     "a prompted method's on the board of its protocol.",
     "The dataset's name, as listDatasets gives it (for example ACDC).", _ref("Dataset")),
    ("methods.json", "listMethods", "Methods", "List the methods",
     "Every method: its KonfAI app, version, license, task, and the number of datasets it is ranked on.", None, _list("methods", "MethodSummary")),
    ("methods/{name}.json", "getMethod", "Methods", "Get a method and its results",
     "One method: what it is, what its weights learned from, and its line on every dataset it ran on, each with its protocol.",
     "The method's name, as listMethods gives it (for example fideus-labs--fidopt-registration--ANTs_SyN).", _ref("Method")),
]


def spec(site: str, docs: str) -> dict:
    """openapi.json: the API in OpenAPI 3.1."""
    paths = {}
    for path, operation, tag, summary, description, parameter, schema in OPERATIONS:
        paths[f"/{ROOT}/{path}"] = {"get": {
            "operationId": operation, "tags": [tag], "summary": summary, "description": description,
            **({"parameters": [{**_name, "description": parameter}]} if parameter else {}),
            "responses": {**_ok(schema, summary + "."), **_missing}}}
    return {"openapi": "3.1.0",
            "info": {"title": "fidopt API", "version": VERSION,
                     "summary": "The leaderboards, datasets and methods of fidopt, read-only.",
                     "description": "The leaderboards of biomedical image registration, segmentation and synthesis at "
                                    f"{site}, as static JSON: no key, no account, GET only, the same data as the pages and "
                                    "regenerated with them. An error is a problem details object (RFC 9457).",
                     "contact": {"name": "Fideus Labs", "email": "info@fideus.io", "url": f"{site}contact/"},
                     "license": {"name": "Apache-2.0", "identifier": "Apache-2.0"}},
            "externalDocs": {"description": "The fidopt API", "url": f"{docs}api"},
            "servers": [{"url": site.rstrip("/")}],
            "tags": [{"name": "API", "description": "The API itself."},
                     {"name": "Leaderboards", "description": "One a kind of problem."},
                     {"name": "Datasets", "description": "The corpus, and each dataset's leaderboard."},
                     {"name": "Methods", "description": "The methods, each a KonfAI app, and their results."}],
            "paths": paths, "components": {"schemas": SCHEMAS}}
