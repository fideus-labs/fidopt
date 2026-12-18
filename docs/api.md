# The fidopt API

The leaderboards, the datasets and the methods of [fidopt.io](https://fidopt.io) as JSON: read-only, with no key and no
account, the same data as the pages and written with them each time the site is generated. The API is described in
OpenAPI 3.1 at [fidopt.io/openapi.json](https://fidopt.io/openapi.json) and named by the API catalogue (RFC 9727) at
[fidopt.io/.well-known/api-catalog](https://fidopt.io/.well-known/api-catalog).

```bash
curl https://fidopt.io/api/v1/index.json
curl https://fidopt.io/api/v1/leaderboards/heart-mr-same.json
```

Every resource is a file: a request is a GET (or a HEAD), and a response can be kept for five minutes. The API can be
read from any web page: its responses allow any origin.

## Resources

| Operation | Path | What it gives |
|---|---|---|
| `getIndex` | `/api/v1/index.json` | The API's version, the site's date, and where the rest is. |
| `listLeaderboards` | `/api/v1/leaderboards.json` | Every leaderboard: one a kind of problem (task, setting, pair of modalities, region), with its datasets. |
| `getLeaderboard` | `/api/v1/leaderboards/{name}.json` | Its methods, best first, with their place on each of its datasets. |
| `listDatasets` | `/api/v1/datasets.json` | Every dataset: its task, kind of image, region, licence and number of test cases. |
| `getDataset` | `/api/v1/datasets/{name}.json` | Its test and development cases, where it comes from, what checks a result, and every method's line on it (`leaderboard`), a prompted method's on the board of its protocol (`prompted`). |
| `listMethods` | `/api/v1/methods.json` | Every method: its KonfAI app, version, licence, task, and the number of datasets it is ranked on. |
| `getMethod` | `/api/v1/methods/{name}.json` | What it is, what its weights learnt from, and its line on every dataset it ran on, each with its `protocol`. |

A resource names its page in HTML (`url`), the same page in Markdown (`markdown`) and itself (`api`). A name is the
one its page's address uses: `ACDC` for <https://fidopt.io/dataset/ACDC/>.

## A line

A method's result on a dataset, as the dataset's leaderboard shows it ([Protocol](protocol.md) says how it is computed):

- `rank`: the mean of its ranks on the dataset's measures, lower is better; null when the line is not ranked.
- `places`: the best and the worst place it could hold, counting the lines the test cannot tell it from (`tied`).
- `scores`: the mean of each measure: `dice`, `sdice`, `hd95` (mm), `tre` (mm), `rtre`, `sdlogj`, `folds` (%), `mae`,
  `psnr`, `ssim`, and for a prompted method `dice_first` (from its first prompt), `dice_auc` and `sdice_auc` (over its
  corrections); `intervals`: the half-width of each mean's interval.
- `cost`: `seconds` a case, `ram_mb` and `vram_mb` at their peak.
- `cases` of `of` scored, `failed` of them failed; `machine` and `date` say where and when it ran.
- `tuned`: run with settings chosen for the task, shown and never ranked; `licence`: why the method's licence is not an
  open one, when it is not.
- `method`: the method's name in the API, null for the zero field; `run`: the app that ran, its preset after `#`.
- `protocol`: for a prompted method, the prompts it was given (`box`, `click`); its line is on that protocol's board,
  apart from the leaderboard, as on the pages. Null on the leaderboard. `datasets_ranked` counts the leaderboards only.

The score of each case is not in the API: it is in the results repositories on Hugging Face,
[fideus-labs/fidopt-results](https://huggingface.co/datasets/fideus-labs/fidopt-results).

## Errors

An error is a problem details object (RFC 9457), `Content-Type: application/problem+json`:

```json
{"type": "https://docs.fidopt.io/api#errors", "title": "Not found", "status": 404,
 "detail": "No resource of the fidopt API is at /api/v1/datasets/Nope.json.", "instance": "/api/v1/datasets/Nope.json",
 "code": "not_found", "hint": "The API's resources are listed at /api/v1/index.json and described by /openapi.json."}
```

| Status | `code` | When |
|---|---|---|
| 404 | `not_found` | No resource at this address: list the resources to find its name. |
| 405 | `method_not_allowed` | A request that is no GET, HEAD or OPTIONS: the API is read-only. |

## Versions

`info.version` in the description is the API's; the paths say `v1`. A field may be added within `v1`; a change that
would break a reader comes under a new path.
