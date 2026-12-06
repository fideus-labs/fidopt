"""The tasks, one registry: what a method returns on a case, how it is produced and how it is scored.

A dataset's descriptor names its task (``registration`` unless it says otherwise); everything else about the task
is here. ``run`` keeps a method's output under the task's file name, hands the dataset to the task's evaluation and
writes the rows; the tables and the site read the rows whatever the task.
"""
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import SimpleITK as sitk

from . import evaluation, run
from .corpus import Case, task


@dataclass(frozen=True)
class Task:
    output: str  #: the file a method's result is kept under, on the case's grid
    produce: Callable[[str, Case, Path, str, float], tuple[dict, sitk.Image | None]]  #: the result on a case, its cost
    evaluate: Callable[[str, dict[Case, Path], str], tuple[dict[str, dict], str]]  #: the rows of a dataset's results


TASKS = {
    "registration": Task("DVF.nii.gz", run.register, evaluation.evaluate_registration),
    "segmentation": Task("SEG.nii.gz", run.segment, evaluation.evaluate_segmentation),
    "synthesis": Task("SYN.nii.gz", run.synthesize, evaluation.evaluate_synthesis),
}


def of(info: dict) -> Task:
    """The task a descriptor names."""
    return TASKS[task(info)]
