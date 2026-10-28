#!/bin/bash
# A KonfAI segmentation app as a method (konfai_segmentation@<App>), run by methods/konfai_app/image_app.sh.
#   run.sh IMAGE OUTDIR MODALITY [MASK]
# Writes OUTDIR/SEG.nii.gz, the app's label map on the image's grid, and OUTDIR/terminology.json, the app's own label
# ids and names (app.json's "terminology"), which the benchmark matches with the dataset's by name.
exec "$(dirname "$(readlink -f "$0")")/../konfai_app/image_app.sh" segmentation "$@"
