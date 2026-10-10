#!/bin/bash
# Recreate the ANTs SyN baseline from scratch (Linux x86_64 with glibc >= 2.39, python3.14 with venv, curl, unzip,
# internet): the official ANTs release binaries (2.7 GB unpacked) in ants-2.6.5/, the venv of the self-check in venv/,
# then the convention self-check (CPU, about 2 min on 8 threads).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
URL=https://github.com/ANTsX/ANTs/releases/download/v2.6.5/ants-2.6.5-ubuntu-24.04-X64-gcc.zip
SHA256=9f6a2c8881d6c94ea17171c0502e55cb898ad9afd50e4e23fde9a8c0997aa04b
if [ ! -x "$HERE/ants-2.6.5/bin/antsRegistration" ]; then
    curl -sSL -o "$HERE/ants.zip" "$URL"
    echo "$SHA256  $HERE/ants.zip" | sha256sum --check --quiet
    unzip -q -o "$HERE/ants.zip" -d "$HERE"
    rm "$HERE/ants.zip"
fi
python3 -m venv --clear "$HERE/venv"
"$HERE/venv/bin/pip" install --quiet -r "$HERE/requirements.txt"
echo "installed: check the field convention with 'imbench check ants'"
