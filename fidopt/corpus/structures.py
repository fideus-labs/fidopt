"""Anatomical structures by name: how a dataset's labels meet a method's.

A segmentation method writes its own label ids with its own names (its ``terminology``); a dataset names its labels
in its descriptor (``truth.labels``, id to name). Names are matched after normalization (case, punctuation, a side
written first or last), through the aliases of ``structures.json``, at the root of the corpus repository (one name for ``oesophagus`` and
``esophagus``), and its merges (``kidneys`` is ``kidney_left`` and ``kidney_right``). The canonical names are
TotalSegmentator's where it has the structure, in its spelling: ``kidney_right``, ``lung_upper_lobe_left``.
"""
import functools
import json
import re

import numpy as np

from . import common

SIDES = {"left": "left", "right": "right", "l": "left", "r": "right", "lt": "left", "rt": "right", "lh": "left", "rh": "right"}
PREFIXES = {"ctx"}  # FreeSurfer's cortical parcels, ctx-lh-superiorfrontal


def vocabulary() -> dict:
    """The names' ``aliases`` and ``merges``, and the ``reader``: the app that segments them in a CT."""
    return json.loads(common("structures.json").read_text())


@functools.cache  # every synonym of structures.json, for each name looked up
def normalize(name: str) -> str:
    """``Right Kidney``, ``right_kidney``, ``Kidney (R)`` and ``kidney_right`` are one name: lower case, words joined
    by underscores, a side moved to the end."""
    words = [w for w in re.split(r"[^a-z0-9]+", name.lower()) if w and w not in PREFIXES]
    sides = [SIDES[w] for w in words if w in SIDES]
    words = [w for w in words if w not in SIDES]
    return "_".join(words + sides[:1])


def canonical(name: str, table: dict) -> str:
    """The name under which a structure is scored: the normalized name, through the aliases."""
    normalized = normalize(name)
    return next((normalize(target) for target, names in table["aliases"].items() if normalized in map(normalize, names)), normalized)


def synonyms(name: str, table: dict) -> set[str]:
    """Every name of the structure, normalized: its own, the canonical one and that one's aliases."""
    target = canonical(name, table)
    return {normalize(name), target, *(normalize(alias) for k, names in table["aliases"].items() if normalize(k) == target for alias in names)}


def match(labels: dict, terminology: dict) -> dict[int, list[int]]:
    """For each label of the dataset (``labels``, id to name), the ids of the method (``terminology``, id to name)
    that make up that structure: one, several through a merge, or none when the method does not produce it. Where the
    dataset names a structure and one of its parts (sacrum and vertebrae_S1), the whole comes first."""
    table = vocabulary()
    produced: dict[str, list[int]] = {}
    for method_id, name in terminology.items():
        produced.setdefault(canonical(name, table), []).append(int(method_id))
    made_of = {}
    for dataset_id, name in labels.items():
        parts = [canonical(name, table)]  # the structure itself, or what it is made of, a merge's merges too
        for part in parts:  # the list grows as it is read: a merge's parts may be merges
            parts += [p for p in (canonical(p, table) for p in table["merges"].get(part, [])) if p not in parts]
        made_of[int(dataset_id)] = parts

    def wholes(dataset_id: int) -> int:
        """How many of the dataset's other structures this one is a part of."""
        return sum(made_of[dataset_id][0] in parts[1:] for parts in made_of.values())

    # a whole before its parts, the order remap writes in
    return {i: sorted(m for part in made_of[i] for m in produced.get(part, [])) for i in sorted(made_of, key=wholes)}


def remap(prediction: np.ndarray, matches: dict[int, list[int]]) -> np.ndarray:
    """The method's label map written in the dataset's ids: what ``match`` found, everything else background. The
    matches are written in their order, a later one over an earlier one: as ``match`` lists a whole before its parts,
    a part the dataset names keeps its own voxels, as in the dataset's map, whatever the order of the dataset's labels."""
    lookup = np.zeros(int(max(prediction.max(), max((i for ids in matches.values() for i in ids), default=0))) + 1, dtype=np.int32)
    for dataset_id, method_ids in matches.items():
        lookup[method_ids] = dataset_id
    return lookup[prediction]
