#!/bin/bash
# multiGradICON with its authors' lung protocol: each image multiplied by its lung mask (see ../unigradicon/NOTES.md).
UGI_MASKS=1 UGI_MODEL=multigradicon exec "$(dirname "$(readlink -f "$0")")/../unigradicon/run.sh" "$@"
