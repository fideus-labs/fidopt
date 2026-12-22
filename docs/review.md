# Correct a reference

A low score has two possible causes: the method's result is wrong, or the reference it is checked against is. A
reference found wrong is corrected by a pull request on the corpus.

A correction is a pull request on the corpus repository of the dataset's licence on Hugging Face, `fideus-labs/fidopt`
or, for a dataset under non-commercial terms, `fideus-labs/fidopt-restrictive`, opened by the reader under their own
Hugging Face account. It is a file the reader made in their own tool, sent from the ground truth at the bottom of the
dataset's page, the case chosen there.

## Send one

The page signs the reader in with Hugging Face in the browser (OAuth with PKCE, the app whose client id
`FIDOPT_HF_CLIENT_ID` gives the site's build; its token stays in the tab and goes to huggingface.co alone) and opens
one commit as a pull request, never on `main`. A build without a client id says what to upload, under which name, and
where, for the reader to open the pull request on Hugging Face.

The commit adds `corrections/<dataset>/<case>/<id>/`:

- `correction.json`: the dataset, the case, the structure, the kind (`file`), the reader's note and Hugging Face
  name, the files beside it;
- the correction: the file as sent.

The dataset's page and the case's list the correction pull requests of both corpus repositories: open, accepted
(merged) or not accepted (closed).

## Review and accept one

`fidopt corrections` lists the open ones; it needs no Hugging Face login. A pull request is a reader's data: every
file of it is read at the one commit its branch points at, and checked against the case and its reference.

Accepting a correction is merging its pull request on Hugging Face and versioning the new reference in the corpus:
`fidopt truth DATASET --what "..." --correction URL` adds a version to the dataset's ground truth, a UUIDv7
([Protocol](protocol.md), "The ground truth's versions"). The scores that follow are the corpus's to rescore, each row
recording the version it was scored against; the leaderboard moves to the new version once rows are scored against
it. Nothing changes before.
