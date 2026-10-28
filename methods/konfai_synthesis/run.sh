#!/bin/bash
# A KonfAI synthesis app as a method (konfai_synthesis@<App>), run by methods/konfai_app/image_app.sh.
#   run.sh IMAGE OUTDIR SOURCE_MODALITY TARGET_MODALITY [MASK]
# Writes OUTDIR/SYN.nii.gz, the app's synthetic image on the image's grid, in the target modality's units.
exec "$(dirname "$(readlink -f "$0")")/../konfai_app/image_app.sh" synthesis "$@"
