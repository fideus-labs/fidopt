# Contributing

fidopt takes five kinds of contribution, each with its own place and its own guide in the
[documentation](https://docs.fidopt.io).

| You bring | It is | Guide |
|---|---|---|
| A method | a pull request on the apps repository of its task on Hugging Face | [Add a method](docs/add-method.md) |
| A method's results on the test cases | a pull request on the scores' repository, once the method is published: `fidopt publish --pr` | [Add a method](docs/add-method.md) |
| A dataset | a pull request on the corpus repository of its licence on Hugging Face | [Add a dataset](docs/add-dataset.md) |
| A correction of a reference | a pull request on the corpus, opened from the dataset's page on [fidopt.io](https://fidopt.io) | [Review results and references](docs/review.md) |
| A change to fidopt's code or documentation | a pull request on this repository | below |

Spotted a problem? Open an issue: every number can be traced back, so every number can be questioned.

## From a pull request to the leaderboards

A method or a dataset is brought as a pull request on Hugging Face: a method on the apps repository of its task, a
dataset on the corpus repository of its licence. The site's "Contribute" and "Submit" pages lead there. Everything
is decided on Hugging Face, by who maintains the repository: the site holds no maintainer's list and no decision of
its own.

1. **Brought.** The pull request is open. Nothing runs yet.
2. **Unofficial.** A maintainer has read what was brought and checked that it runs: for a
   method, its `app.json` with `"unofficial": true` in its `fidopt` block, `fidopt check METHOD`, then `fidopt run` on the datasets it
   applies to and `fidopt publish`; for a dataset, its descriptor with `"unofficial": true` and `fidopt build`. Its
   results are on the site, tagged unofficial: a method's lines follow the ranked ones and are ranked nowhere, a
   dataset is ranked on the research board only. A method is somebody else's code: it is read before it is run, and
   run as every method is, without network and without the annotations.
3. **Accepted.** `"unofficial"` leaves the file: the method is ranked, the dataset joins the official board when its
   licence admits it. A pull request closed unmerged is **rejected**, and says why.

## A change to the code

A change to fidopt's code or documentation is a pull request on this repository. Before the first:

```bash
pixi run test   # the tests
pixi run docs   # the documentation, built as docs.fidopt.io serves it
```
