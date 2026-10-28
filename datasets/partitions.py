"""Write the public test/development case lists: python datasets/partitions.py.

Uses the corpus's own descriptor resolver so derived tasks inherit the same partitions.
Only datasets listed in a track are included; unfinished candidates are not a release.
The output names benchmark cases, not a complete crosswalk of original patient identifiers.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fidopt import corpus


def manifest() -> dict:
    datasets = {}
    names = sorted({name for track in corpus.tracks().values() for name in track["datasets"]})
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
        "versioning": "Use this manifest from the same Git revision as the benchmark descriptors and checksums.",
        "datasets": datasets,
    }


if __name__ == "__main__":
    path = Path(__file__).with_name("partitions.json")
    result = manifest()
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(result['datasets'])} datasets written to {path}")
