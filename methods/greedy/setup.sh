#!/bin/bash
# Recreate the greedy baseline from scratch (python3 with venv, internet): the authors' wheel at the pinned version,
# which carries the greedy binary, in venv/; then the convention check.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet -r "$HERE/requirements.txt"
echo "installed: check the field convention with 'imbench check greedy'"
