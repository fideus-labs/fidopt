"""Anatomical structures by name: how a dataset's labels meet a method's.

A segmentation method writes its own label ids with its own names (its ``terminology``); a dataset names its labels
in its descriptor (``truth.labels``, id to name). Names are matched after normalisation (case, punctuation, a side
written first or last), through the aliases of ``datasets/structures.json`` (one name for ``oesophagus`` and
``esophagus``), and its merges (``kidneys`` is ``kidney_left`` and ``kidney_right``). The canonical names are
TotalSegmentator's where it has the structure, in its spelling: ``kidney_right``, ``lung_upper_lobe_left``.
"""
import json
import re

import numpy as np

from . import corpus

SIDES = {"left": "left", "right": "right", "l": "left", "r": "right", "lt": "left", "rt": "right", "lh": "left", "rh": "right"}
PREFIXES = {"ctx"}  # FreeSurfer's cortical parcels, ctx-lh-superiorfrontal


def _table() -> dict:
    return json.loads((corpus.REPOSITORY / "datasets" / "structures.json").read_text())


def normalise(name: str) -> str:
    """``Right Kidney``, ``right_kidney``, ``Kidney (R)`` and ``kidney_right`` are one name: lower case, words joined
    by underscores, a side moved to the end."""
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w and w not in PREFIXES]
    sides = [SIDES[w] for w in words if w in SIDES]
    words = [w for w in words if w not in SIDES]
    return "_".join(words + sides[:1])


def canonical(name: str, table: dict | None = None) -> str:
    """The name under which a structure is scored: the normalised name, through the aliases."""
    aliases = (table or _table())["aliases"]
    normalised = normalise(name)
    return next((normalise(target) for target, names in aliases.items() if normalised in map(normalise, names)), normalised)


def match(labels: dict, terminology: dict) -> dict[int, list[int]]:
    """For each label of the dataset (``labels``, id to name), the ids of the method (``terminology``, id to name)
    that make up that structure: one, several through a merge, or none when the method does not produce it."""
    table = _table()
    produced: dict[str, list[int]] = {}
    for method_id, name in terminology.items():
        produced.setdefault(canonical(name, table), []).append(int(method_id))
    matches = {}
    for dataset_id, name in labels.items():
        parts = [canonical(name, table)]  # the structure itself, or what it is made of, a merge's merges too
        for part in parts:  # the list grows as it is read: a merge's parts may be merges
            parts += [p for p in (canonical(p, table) for p in table["merges"].get(part, [])) if p not in parts]
        matches[int(dataset_id)] = sorted(i for part in parts for i in produced.get(part, []))
    return matches


def remap(prediction: np.ndarray, matches: dict[int, list[int]]) -> np.ndarray:
    """The method's label map written in the dataset's ids: what ``match`` found, everything else background. Where
    the dataset names a structure and one of its parts (sacrum and vertebrae_S1), the part keeps its own voxels, as in
    the dataset's map, whatever the order its labels are listed in."""
    lookup = np.zeros(int(max(prediction.max(), max((i for ids in matches.values() for i in ids), default=0))) + 1, dtype=np.int32)
    for dataset_id, method_ids in sorted(matches.items(), key=lambda item: -len(item[1])):  # the wholes, then their parts
        lookup[method_ids] = dataset_id
    return lookup[prediction]
