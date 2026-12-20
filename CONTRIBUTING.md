# Contributing

fidopt takes five kinds of contribution, each with its own place and its own guide in the
[documentation](https://docs.fidopt.io).

| You bring | It is | Guide |
|---|---|---|
| A method | a pull request on the apps repository of its task on Hugging Face | [Add a method](docs/add-method.md) |
| A method's results on the test cases | a pull request on the scores' repository, once the method is published: `fidopt publish --pr` | [Add a method](docs/add-method.md) |
| A dataset | a pull request on the corpus repository of its licence on Hugging Face | [Add a dataset](docs/add-dataset.md) |
| A correction of a reference | a pull request on the corpus, opened from the dataset's page on [fidopt.io](https://fidopt.io) | [Correct a reference](docs/review.md) |
| A change to fidopt's code or documentation | a pull request on this repository | below |

Spotted a problem? Open an issue: every number can be traced back, so every number can be questioned.

## From a pull request to the leaderboards

A method or a dataset is brought as a pull request on Hugging Face: a method on the apps repository of its task, a
dataset on the corpus repository of its licence. The site's "Contribute" and "Submit" pages lead there. Everything
is decided on Hugging Face, by who maintains the repository: the site holds no maintainer's list and no decision of
its own.

1. **Brought.** The pull request is open. Nothing runs yet.
2. **Checked.** A maintainer has read what was brought and checked that it runs. A method is somebody else's code:
   it is read before it is run (`konfai-apps check`, `fidopt check METHOD`), and run as every method is, without
   network and without the annotations. A dataset is built (`fidopt build`) with `"unofficial": true` in its
   descriptor: it is on the site, tagged unofficial, and ranked on the research board only.
3. **Accepted.** The pull request is merged. A method is run on the datasets it applies to, by the maintainers or
   by whoever brought it, whose rows `fidopt publish --pr` proposes and a maintainer runs a few cases of again
   before accepting them; it is ranked as every other. `"unofficial"` leaves a dataset's descriptor, and it joins the official board when its licence admits it.
   A pull request closed unmerged is **rejected**, and says why.

## A change to the code

A change to fidopt's code or documentation is a pull request on this repository. Before the first:

```bash
pixi run test   # the tests
pixi run docs   # the documentation, built as docs.fidopt.io serves it
```
