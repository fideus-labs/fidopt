#!/bin/bash
# Prepare a machine for the baseline campaign: Ubuntu 26.04 as root with an NVIDIA driver >= 580 (the ubuntu:26.04
# image run with --gpus all is enough). System packages, imbench's venv, the corpus from the private copy on Hugging
# Face (HF_TOKEN must be able to read it; it is never written to disk), its checksums, then every baseline from its own
# setup.sh. Safe to run again: what is done is skipped and the download resumes. About 50 GB of corpus, 40 GB of methods.
set -u
R=$(cd "$(dirname "$0")/.." && pwd); W=${IMBENCH_HOME:-$(dirname "$R")/imbench-work}; L=$W/setup.log
mkdir -p "$W/data" "$W/tmp" "$W/setup"
export DEBIAN_FRONTEND=noninteractive TMPDIR=$W/tmp
log() { echo "$(date +%T) $*" | tee -a "$L"; }
apt-get update -qq && apt-get install -y -qq python3 python3-venv python3.14-dev gcc g++ make cmake git zstd unzip curl \
  ca-certificates tar procps rsync util-linux zlib1g-dev libibverbs1 ibverbs-providers librdmacm1t64 libnl-3-200 \
  libnl-route-3-200 > /dev/null || { log "apt failed"; exit 1; }
cd "$R" || exit 1
[ -x .venv/bin/imbench ] || { python3 -m venv .venv && .venv/bin/pip install -q -e . huggingface_hub; } || exit 1
log "corpus download"
until .venv/bin/hf download fideus-labs/RegistrationBenchmarks --repo-type dataset --local-dir "$W/data" \
    --exclude "development/*" >> "$L" 2>&1; do  # the test pairs only: baselines are not tuned
  log "download interrupted, again in a minute"; sleep 60
done
present=$(cd "$W/data" && for d in */; do [ -e "$R/datasets/${d%/}/checksums.json" ] && echo "${d%/}"; done)  # what the copy holds
IMBENCH_DATA=$W/data .venv/bin/imbench verify $present >> "$L" 2>&1 && log "corpus verified" || { log "CORPUS DIFFERS, see $L"; exit 1; }
for m in $(.venv/bin/python campaign/campaign.py methods); do
  [ -e "methods/$m/setup.sh" ] && [ ! -e "$W/setup/$m.done" ] || continue
  log "setup $m"
  if bash "methods/$m/setup.sh" > "$W/setup/$m.log" 2>&1; then touch "$W/setup/$m.done"; else log "FAILED $m, see $W/setup/$m.log"; fi
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader >> "$L"; nproc >> "$L"; free -g | sed -n 2p >> "$L"
log "SETUP DONE"
