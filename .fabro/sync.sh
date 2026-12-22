#!/usr/bin/env bash
# Writes .fabro/workflows/ from the fidfab subtree: fidfab's workflows and their components, in this repository's
# environment and image (docker/build.sh). Nothing there is edited by hand: the tests workflow runs this and fails on a
# difference. Run it after a `git subtree pull` of fidfab.
#
# A run's plans go to .fidfab/, which git ignores and a forked run still gets: design notes do not enter this repository
# (AGENTS.md). fidfab's `large` is left out for the same reason: the roadmap it commits is all it makes.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

rm -rf .fabro/workflows
for workflow in small medium verify; do
  dir=.fabro/workflows/$workflow
  mkdir -p "$dir"
  cp "fidfab/$dir/workflow.fabro" "$dir/"
  fidfab/scripts/sync-components.sh "$dir" >/dev/null
  sed -e 's/--environment fidfab/--environment fidopt/' \
    -e 's/^id = "fidfab"$/id = "fidopt"/' \
    -e 's/\[environments\.fidfab/[environments.fidopt/' \
    -e 's/^docker = "fidfab:latest"$/docker = "fidfab:fidopt"/' \
    -e 's|^plans_dir = "docs/plans"$|plans_dir = ".fidfab/plans"|' \
    "fidfab/$dir/workflow.toml" > "$dir/workflow.toml"
  # a line fidfab has reworded would pass through the sed unchanged
  for line in 'id = "fidopt"' '[environments.fidopt.image]' 'docker = "fidfab:fidopt"' 'plans_dir = ".fidfab/plans"'; do
    grep -qxF -- "$line" "$dir/workflow.toml" || { echo "sync.sh: $dir/workflow.toml lacks $line: update the sed above" >&2; exit 1; }
  done
done
