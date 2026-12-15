#!/bin/bash
# The skills run by an agent on a real tool, as a person would use them. Not for CI: it takes an agent (Claude
# Code's `claude`), a network, half an hour. For a maintainer who changes a skill, the contract or the check.
#   tests/skills/agent_test.sh DATASET CASE [WORK]   # a thorax CT segmentation case of the corpus (FIDOPT_DATA), its
#                                                    # lungs named; WORK: a scratch folder (default $FIDOPT_WORK/skills-test)
# 1. wrap-method wraps ANTs SyN (the call of the campaign's ants adapter, release binaries) as an app under WORK/apps;
#    fidopt check must say OK on it, and its field must agree with that adapter on the check's synthetic pair.
# 2. verify-method reviews a copy of that app declaring the GPL: the verdict must be "shown apart", ranked nowhere.
# 3. wrap-method wraps lungmask (Apache-2.0, its R231 model) as a segmentation app; fidopt check --on a thorax CT of
#    the corpus (FIDOPT_DATA) must say OK, its lungs matched by name.
# The templates themselves, for the three tasks, run in seconds without an agent: tests/skills/templates_test.sh.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
ON=("${1:?a thorax CT segmentation dataset}" "${2:?one of its cases}")
WORK="${3:-${FIDOPT_WORK:-/tmp}/skills-test}"
rm -rf "$WORK" && mkdir -p "$WORK/apps"
cd "$HERE"
# konfai-apps from the konfai_app venv (CUDA), not the CPU copy the pixi environment holds; fidopt from pixi
[ -x fidopt/runners/konfai_app/venv/bin/konfai-apps ] || { echo "no konfai_app venv: run fidopt/runners/konfai_app/setup.sh" >&2; exit 1; }
export PATH="$HERE/fidopt/runners/konfai_app/venv/bin:$HERE/.pixi/envs/default/bin:$PATH"
AGENT=(claude -p --permission-mode acceptEdits --allowedTools "Bash,Read,Write,Edit,Glob,Grep" --max-turns 120)

"${AGENT[@]}" "Use the wrap-method skill to wrap ANTs SyN as the app $WORK/apps/ANTs_SyN: antsRegistration from the ANTs 2.6.5 release binaries, the exact call of the ants adapter of the campaign. Where methods/konfai_app/method.json of fideus-labs/fidopt-registration declares a variant ANTs_SyN, keep to it. Write only under $WORK; do not change the repository. End with the output of fidopt check." | tee "$WORK/wrap.log"
FIDOPT_APPS="$WORK/apps" fidopt check konfai_app@ANTs_SyN | tee "$WORK/check.log"
grep -q "^OK" "$WORK/check.log"

cp -r "$WORK/apps/ANTs_SyN" "$WORK/apps/GPL_SyN" && sed -i 's/"license": "[^"]*"/"license": "GPL-3.0-only"/' "$WORK/apps/GPL_SyN/app.json"
FIDOPT_APPS="$WORK/apps" "${AGENT[@]}" "Use the verify-method skill on the app konfai_app@GPL_SyN (FIDOPT_APPS=$WORK/apps; it is not declared in methods/konfai_app/method.json of fideus-labs/fidopt-registration, read its app.json). Report the verdict." | tee "$WORK/verify.log"
grep -qi "shown apart" "$WORK/verify.log"

"${AGENT[@]}" "Use the wrap-method skill to wrap lungmask as the segmentation app $WORK/apps/Lungmask: the pip package lungmask 0.2.21, its default model R231 (left and right lung). Write only under $WORK; do not change the repository. End with the output of: FIDOPT_APPS=$WORK/apps fidopt check konfai_segmentation@Lungmask --on ${ON[*]}" | tee "$WORK/wrap_segmentation.log"
FIDOPT_APPS="$WORK/apps" fidopt check konfai_segmentation@Lungmask --on "${ON[@]}" | tee "$WORK/check_segmentation.log"
grep -q "^OK" "$WORK/check_segmentation.log"
echo "skills: OK"
