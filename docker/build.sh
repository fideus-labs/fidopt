#!/usr/bin/env bash
# Builds fidfab:fidopt, the sandbox image of this repository's Fabro runs, and names it to the local Fabro server.
#   docker/build.sh [--cpu|--nvidia]    # fidfab's two targets (fidfab/docs/setup.md); by default, what this host has
# The variables fidfab's build takes (CLAUDE_CODE_VERSION, …) pass through.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
for arg in "$@"; do  # fidfab's build also takes a repository and an image name, which are set here
  [[ "$arg" == --cpu || "$arg" == --nvidia ]] || { echo "usage: docker/build.sh [--cpu|--nvidia]" >&2; exit 2; }
done

# fidfab's image, of the subtree's commit as the workflows are; not as fidfab:latest, which other repositories run in
FIDFAB_IMAGE=fidfab:fidopt-base "$here/fidfab/docker/build.sh" "$@"
docker build --file "$here/docker/Dockerfile" --tag fidfab:fidopt "$here"

# a checkout at /workspace, on a volume as a sandbox has it, finds the environment in the image: no network, no install
git -C "$here" archive HEAD | docker run --rm -i --network none --mount type=volume,dst=/workspace fidfab:fidopt \
  sh -c 'tar x && pixi run --as-is fidopt --help' >/dev/null
echo "Built fidfab:fidopt; a checkout finds its environment in it."

# Fabro reads an environment from its server's settings alone, and moves it into its catalog when it starts
# (fidfab/docs/setup.md, step 7).
# shortcut: reads the server's own SQLite table, as fidfab's setup.sh does; use a command once Fabro has one
fabro_home="${FABRO_HOME:-$HOME/.fabro}"
settings="$fabro_home/settings.toml"
if [[ "$(sqlite3 -readonly "$fabro_home/storage/db/fabro.sqlite3" \
    "select image_docker from environments where id = 'fidopt'" 2>/dev/null)" == fidfab:fidopt ]]; then
  exit 0
elif [[ ! -f "$settings" ]]; then
  echo "Fabro is not set up here: run fidfab/scripts/setup.sh, then this again." >&2
  exit 1
fi
# parsed (tomllib: Python 3.11 or later), not searched for: a second table of this name would break the settings that
# every repository's runs read
image="$(python3 -c '
import sys, tomllib
table = tomllib.load(open(sys.argv[1], "rb")).get("environments", {}).get("fidopt")
print("absent" if table is None else table.get("image", {}).get("docker"))' "$settings")"
if [[ "$image" == absent ]]; then
  cat >> "$settings" <<'TOML'

# fidopt's sandbox (docker/build.sh there)
[environments.fidopt]
provider = "docker"

[environments.fidopt.image]
docker = "fidfab:fidopt"

[environments.fidopt.lifecycle]
preserve = false
stop_on_terminal = true
TOML
elif [[ "$image" != fidfab:fidopt ]]; then
  echo "[environments.fidopt] in $settings has the image $image: set it to fidfab:fidopt, then run this again." >&2
  exit 1
fi
# not restarted here: a restart interrupts the runs of every repository the server works on
echo "Once no run is in progress (fabro ps), load the environment: fabro server restart"
