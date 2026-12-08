#!/usr/bin/env bash
# Train the U-Net members one after the other (unattended run), skipping the ones already DONE.
#
#   cd training && bash scripts/train_all_unets.sh [standard|ic|all] [extra train_unet args, e.g. --work DIR]
#
# Order = configs/ensemble.yaml (16 standard, then 12 initial-condition). Each member resumes from its last saved
# epoch if the runtime was interrupted, and src.train_unet skips members whose run folder has a DONE marker, so the
# script can be started again after a Colab disconnect. A failing member does not stop the others; the summary at the
# end lists the failures and the exit code is 1 if any member failed.
set -uo pipefail

cd "$(dirname "$0")/.."
FAMILY="${1:-all}"
shift || true
case "${FAMILY}" in
  standard|ic|all) ;;
  *) echo "usage: bash scripts/train_all_unets.sh [standard|ic|all] [extra args]" >&2; exit 2 ;;
esac

MEMBERS=$(python -c "
from src.ensemble.blend import load_recipe
print(' '.join(m.name for m in load_recipe().unets if '${FAMILY}' in ('all', m.family)))
")
# Only --work is forwarded to the final status table (the other arguments are train_unet options).
WORK_ARGS=()
PREV=""
for ARG in "$@"; do
  [ "${PREV}" = "--work" ] && WORK_ARGS=(--work "${ARG}")
  case "${ARG}" in --work=*) WORK_ARGS=("${ARG}") ;; esac
  PREV="${ARG}"
done
FAILED=()
START=$(date +%s)
for MEMBER in ${MEMBERS}; do
  echo "=================== ${MEMBER} ($(date -u '+%Y-%m-%d %H:%M:%S') UTC) ==================="
  if ! python -u -m src.train_unet --member "${MEMBER}" "$@"; then
    echo "!!! ${MEMBER} failed"
    FAILED+=("${MEMBER}")
  fi
done
echo "Finished in $(( ($(date +%s) - START) / 60 )) min."
python -u -m src.blend --status "${WORK_ARGS[@]}" | grep -E "^(component|unet_)" || true
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "Failed members: ${FAILED[*]}"
  exit 1
fi
