# Examples outside the benchmark

These sources cannot provide independent test and development partitions. They are retained for inspecting
images and running their preparation recipes, not for ranking or comparing methods in the benchmark.

| Example | Why it is outside the benchmark |
|---|---|
| [DLMBmapLSFM](DLMBmapLSFM/dataset.json) | Only one released landmark-annotated subject is usable for this task. |
| [ProstateSerialSections](ProstateSerialSections/dataset.json) | All sections belong to one prostate specimen. |
| [PigLungCT](PigLungCT/dataset.json) | All respiratory phases belong to one animal. |
| [SpineSingleSubject](SpineSingleSubject/dataset.json) | All examinations belong to one person. |

Each folder retains its source links, licence, preparation recipe, transforms and checksums. Historical case
lists and measurements are preserved for provenance; their old test/development labels are not valid independent
partitions. Run a recipe directly with its documented arguments. These examples are deliberately outside the
flat dataset discovery used by `fidopt` and outside the benchmark tracks and reserved-case manifest.
