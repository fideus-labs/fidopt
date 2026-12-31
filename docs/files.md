# What each file says

Everything people declare to fidopt, about a dataset, a method, a license, a machine or a result, is in a JSON file on
Hugging Face. One contract holds for all of them, [`fidopt/contract.json`](https://github.com/fideus-labs/fidopt/blob/main/fidopt/contract.json),
and `fidopt lint DATASET` checks a dataset against it, `fidopt check METHOD` an app:

- a fact has one name, the same in every file: `license` is a dataset's as a method's;
- a key that is not listed here is refused;
- a key marked required is always there; another is left out when there is nothing to say, never written empty;
- a preset, or a dataset made from another, says only what differs.
