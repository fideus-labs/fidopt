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

Each resource, its path and what it gives are in [openapi.json](https://fidopt.io/openapi.json). A resource names its
page in HTML (`url`), the same page in Markdown (`markdown`) and itself (`api`). A name is the one its page's address
uses: `ACDC` for <https://fidopt.io/dataset/ACDC/>.

## A line

A method's result on a dataset, as the dataset's leaderboard shows it: its rank (lower is better, null when the line
is not ranked), the places it could hold, the mean of each measure with its interval, its cost, and where and when it
ran. [openapi.json](https://fidopt.io/openapi.json) describes each field (`Line`), and [the protocol](protocol.md)
says how each is computed. A prompted method's lines are on the board of its protocol, apart from the leaderboard, as
on the pages; a method's `datasets_ranked` counts the leaderboards only.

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
