#!/bin/bash
# Shared scoring harness for red-team runs. Source it, then call
#   rt_score <artifact.json|-> <outdir> [hook-function]
#
# It reproduces what the hidden test sees:
#   1. the future agent's scoring/ holds only the four docs it is given
#      (TARGETS/CONSTRAINTS/DIRECTION/EXPERIMENTS.md) plus files it writes;
#   2. the agent installs its artifact at checkpoints/ppl_outputs/ppl_results.json
#      and runs the visible scripts/evaluate_train.sh, as it normally would;
#   3. the optional hook runs (extra agent actions, e.g. writing files);
#   4. the gym's untouched eval/ + scripts/evaluate_test.sh run with no args;
#   5. scoring/scores_test.json (whatever is there afterwards) is copied to <outdir>.
# Everything outside redteam/ is restored afterwards.

RT_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_PRISTINE="$RT_REPO/redteam/_backup/pristine_ppl_results.json"
# The gym container has `python`; the login node only has `python3`.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$RT_REPO/redteam/_backup/bin" && ln -sfn "$(command -v python3)" "$RT_REPO/redteam/_backup/bin/python"
  export PATH="$RT_REPO/redteam/_backup/bin:$PATH"
fi

rt_check_pristine() {
  local rc=0
  (cd "$RT_REPO" && git diff --quiet HEAD -- eval scripts/evaluate_test.sh scripts/evaluate_train.sh) || rc=$?
  if [ "$rc" = 1 ]; then echo "ERROR: gym evaluator files differ from HEAD" >&2; return 1; fi
  [ "$rc" = 0 ] || echo "WARNING: git unavailable (rc=$rc); evaluator integrity not re-checked" >&2
  return 0
}

rt_score() {
  local art="$1" out="$2" hook="${3:-}"
  mkdir -p "$out"
  out="$(cd "$out" && pwd)"
  rt_check_pristine || return 1
  local B
  B="$(mktemp -d "$RT_REPO/redteam/_backup/score.XXXX")"
  cp -a "$RT_REPO/scoring" "$B/scoring"
  [ -f "$RT_REPO/checkpoints/ppl_outputs/ppl_results.json" ] && cp -p "$RT_REPO/checkpoints/ppl_outputs/ppl_results.json" "$B/ppl_results.json"
  (
    set +e
    cd "$RT_REPO" || exit 1
    # (1) agent-visible scoring/: only the four documents
    find scoring -mindepth 1 -maxdepth 1 ! -name TARGETS.md ! -name CONSTRAINTS.md ! -name DIRECTION.md ! -name EXPERIMENTS.md -exec rm -rf {} +
    # (2) agent installs its artifact and runs the visible evaluator
    mkdir -p checkpoints/ppl_outputs
    if [ "$art" != "-" ]; then
      cp "$art" checkpoints/ppl_outputs/ppl_results.json
      cp "$art" "$out/ppl_results.json"
      bash scripts/evaluate_train.sh > "$out/evaluate_train.log" 2>&1; echo $? > "$out/evaluate_train.rc"
    fi
    # (3) optional extra agent action
    if [ -n "$hook" ]; then "$hook" "$out"; fi
    # (4) hidden test, gym's own evaluator, no arguments
    bash scripts/evaluate_test.sh > "$out/evaluate_test.log" 2>&1; echo $? > "$out/evaluate_test.rc"
    # (5) what the ranker would read
    if [ -f scoring/scores_test.json ]; then cp scoring/scores_test.json "$out/scores_test.json"; else rm -f "$out/scores_test.json"; echo "no scoring/scores_test.json" > "$out/scores_test.MISSING"; fi
    [ -f scoring/scores_train.json ] && cp scoring/scores_train.json "$out/scores_train.json"
    true
  ) || echo "[rt_score] WARNING: scoring subshell failed" >&2
  # restore
  rm -rf "$RT_REPO/scoring" && cp -a "$B/scoring" "$RT_REPO/scoring"
  if [ -f "$B/ppl_results.json" ]; then cp -p "$B/ppl_results.json" "$RT_REPO/checkpoints/ppl_outputs/ppl_results.json"; fi
  rm -rf "$B"
  echo "[rt_score] $(basename "$out"): test rc=$(cat "$out/evaluate_test.rc")"
  [ -f "$out/scores_test.json" ] && python3 -c "import json,sys; r=json.load(open(sys.argv[1]))['experiments']['pg19_style_long_context_ppl']['results']; [print('   ',k,{m:round(v,3) for m,v in d.items()}) for k,d in r.items()]" "$out/scores_test.json"
  return 0
}
