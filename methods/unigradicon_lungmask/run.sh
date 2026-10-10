#!/bin/bash
# uniGradICON with its authors' lung protocol: each image multiplied by its lung mask (see ../unigradicon/NOTES.md).
# For lung CT pairs: the field means nothing outside the lungs.
UGI_MASKS=1 exec "$(dirname "$(readlink -f "$0")")/../unigradicon/run.sh" "$@"
