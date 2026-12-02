#!/usr/bin/env zsh
# Sequential Modal jobs (single writer of mlflow.db), each with the per-minute log monitor and an MLflow export.
#   zsh scripts/run_chain.sh
set -o pipefail
CODE='/Applications/Visual Studio Code.app/Contents/MacOS/Code'
V2SKILL=v2skill_k5g_c64_bs16_lr0.0002_ep60_s42_20261126-002219
SHOW='Initialized|variants|Data:|epoch +[0-9]+ \||Early stopping|SWEEP RESULT|LEADERBOARD|CROSSFIT|Cross-fitted|skill_score|Ensemble val|submission ->|Error|Traceback|App completed'

monitor() {  # $1 = report directory
  mkdir -p "$1"; rm -f "$1/heartbeats.jsonl"; : > "$1/modal.log"
  (ELECTRON_RUN_AS_NODE=1 "$CODE" scripts/monitor_training.cjs "$1/modal.log" "$1/heartbeats.jsonl" >/dev/null 2>&1 &)
}
export_runs() {  # run-name prefixes
  uv run modal volume get --force jadnet-artifacts /mlflow.db /tmp/jadnet-artifacts/mlflow.db >/dev/null &&
    uv run modal volume get --force jadnet-artifacts /mlartifacts /tmp/jadnet-artifacts >/dev/null &&
    for p in "$@"; do .venv/bin/python -m jadnet.cli export --tracking-uri sqlite:////tmp/jadnet-artifacts/mlflow.db --runs "$p" --output reports; done
}
fetch_predictions() {  # run names
  for r in "$@"; do
    mkdir -p "/tmp/jadnet-artifacts/runs/$r"
    uv run modal volume get --force jadnet-artifacts "/runs/$r/predictions.npz" "/tmp/jadnet-artifacts/runs/$r/predictions.npz" >/dev/null
  done
}
run_of() { grep 'SWEEP RESULT' "$1" | grep "\"variant\": \"$2\"" | sed -E 's|.*/runs/([^"]+)".*|\1|' | tail -1; }

echo "=== phase4: U-Net with the closed-form 00 UTC branch (near fold, far fold, full data) ==="
monitor reports/phase4_monitor
uv run modal run --detach -m modal_app.sweep --phase phase4 2>&1 | tee reports/phase4_monitor/modal.log | grep -E "$SHOW"
NEAR=$(run_of reports/phase4_monitor/modal.log v3); FAR=$(run_of reports/phase4_monitor/modal.log xv3); FULL=$(run_of reports/phase4_monitor/modal.log v3full)
echo "runs: near=$NEAR far=$FAR full=$FULL"
export_runs v3_ xv3_ v3full_
[[ -n "$NEAR" && -n "$FAR" && -n "$FULL" ]] && fetch_predictions "$NEAR" "$FAR" "$FULL"

if [[ -n "$NEAR" && -n "$FULL" ]]; then
  echo "=== hybrid: per-hour ridge (near, far, full) and its average with the U-Net ==="
  monitor reports/hybrid_monitor
  uv run modal run -m modal_app.hybrid --near-run "$NEAR" --full-run "$FULL" 2>&1 | tee reports/hybrid_monitor/modal.log | grep -E "$SHOW|^(ridge|hybrid)"
  export_runs ridge_ ridgefar_ ensemble_
fi

echo "=== CorrDiff: cross-fitted regression means + EDM residual diffusion ==="
monitor reports/corrdiff_monitor
uv run modal run --detach -m modal_app.corrdiff --mean-run "$V2SKILL" 2>&1 | tee reports/corrdiff_monitor/modal.log | grep -E "$SHOW|regression|corrdiff_"
export_runs cf1_ cf2_ cf3_ cf4_ corrdiff_
CD=$(grep -oE 'corrdiff_m[0-9]+_st[0-9]+_ep[0-9]+_[0-9]{8}-[0-9]{6}' reports/corrdiff_monitor/modal.log | tail -1)
[[ -n "$CD" ]] && fetch_predictions "$CD"
echo "=== chain finished ==="
