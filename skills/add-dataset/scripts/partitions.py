"""The public test/development case lists of the datasets a track ranks: the partition manifest each corpus repository
holds (partitions.json), written with its card by hf_card.py, never by hand.

Uses the corpus's own descriptor resolver so derived tasks inherit the same partitions.
The output names benchmark cases, not a complete crosswalk of original patient identifiers.
"""
from fidopt import corpus


def manifest(names: list[str]) -> dict:
    datasets = {}
    for name in names:
        info = corpus.descriptor(name)
        test, development = sorted(info["cases"]), sorted(info.get("development", []))
        if len(test) != len(set(test)) or len(development) != len(set(development)) or set(test) & set(development):
            raise ValueError(f"{name}: duplicate cases or overlapping test/development partitions")
        datasets[name] = {
            "task": corpus.task(info),
            "origin": info.get("origin", []),
            "test": test,
            "development": development,
        }
        if "from" in info:
            datasets[name]["from"] = info["from"]
    return {
        "format_version": 1,
        "training_exclusion": "For evaluation on this benchmark, exclude test and development cases from training, including the same patients, their other examinations, and copies in other collections or tasks.",
        "identifier_scope": "Benchmark case names, resolved from dataset descriptors. These lists are not a complete mapping to original patient IDs; consult each source and prepare.py before excluding subjects from another collection.",
        "versioning": "Use this manifest from the same revision of this repository as the descriptors and checksums.",
        "datasets": datasets,
    }

