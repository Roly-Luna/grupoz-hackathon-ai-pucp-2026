#!/usr/bin/env bash
# Sparse clone (or update) of the repository with only the training/ folder, for Google Colab.
#
#   bash colab_clone.sh REPO_URL [BRANCH] [REPO_DIR]
#   REPO_URL  e.g. https://github.com/<user>/<repo>.git (private repo: https://<token>@github.com/<user>/<repo>.git)
#   BRANCH    default: main
#   REPO_DIR  default: /content/repo
#
# Idempotent: the first call clones, later calls pull the latest commit of the branch. Only training/ is checked out
# (blobs of the other folders are never downloaded). Prints the commit, so the notebook log records the code version.
set -euo pipefail

REPO_URL="${1:?usage: colab_clone.sh REPO_URL [BRANCH] [REPO_DIR]}"
BRANCH="${2:-main}"
REPO_DIR="${3:-/content/repo}"

if [ ! -d "${REPO_DIR}/.git" ]; then
  echo "Cloning ${BRANCH} into ${REPO_DIR} (sparse: training/ only)"
  git clone --depth 1 --filter=blob:none --sparse --branch "${BRANCH}" "${REPO_URL}" "${REPO_DIR}"
else
  echo "Updating ${REPO_DIR} (branch ${BRANCH})"
  git -C "${REPO_DIR}" fetch --depth 1 origin "${BRANCH}"
  git -C "${REPO_DIR}" checkout -q "${BRANCH}"
  git -C "${REPO_DIR}" reset -q --hard "origin/${BRANCH}"
fi
git -C "${REPO_DIR}" sparse-checkout set training

# The branch must hold the whole training/ folder (code, configs and scripts).
for REQUIRED in src/__init__.py src/ensemble/blend.py src/train_unet.py configs/ensemble.yaml configs/members/fm30d3.yaml \
                scripts/train_all_unets.sh; do
  if [ ! -f "${REPO_DIR}/training/${REQUIRED}" ]; then
    echo "ERROR: training/${REQUIRED} not found in branch ${BRANCH} of ${REPO_URL}." >&2
    echo "Set REPO_BRANCH (model.ipynb) / BRANCH (processing.ipynb) to the branch that contains training/." >&2
    exit 1
  fi
done
echo "Code version: $(git -C "${REPO_DIR}" log -1 --format='%h %cd %s' --date=short)"
echo "Training folder: ${REPO_DIR}/training"
