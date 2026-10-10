#!/bin/bash
# multiGradICON: the uniGradICON adapter with the CLI's --model multigradicon (see ../unigradicon/run.sh and NOTES.md).
UGI_MODEL=multigradicon exec "$(dirname "$(readlink -f "$0")")/../unigradicon/run.sh" "$@"
