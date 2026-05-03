#!/bin/bash
#
# Quick sanity-check run for IRIS on Metaworld drawer-open-v3.
# Small step budget, all three components (tokenizer / world_model / actor_critic)
# start training at epoch 0 so a single pass exercises the full training graph.
#
# Usage:
#   bash training/sanity_train_drawer.sh
#
# Override any variable, e.g.:
#   EPOCHS=5 bash training/sanity_train_drawer.sh

set -e

# --- Run identity ---
WANDB_ENTITY="${WANDB_ENTITY:-haoyu-a2i}"
WANDB_PROJECT="${WANDB_PROJECT:-Metaworld_IRIS_Sanity}"
RUN_NAME="${RUN_NAME:-mw_sanity_drawer_$(date +%m%d_%H%M)}"
WANDB_MODE="${WANDB_MODE:-offline}"

# --- Task / env ---
ENV_ID="${ENV_ID:-drawer-open-v3}"
DEVICE="${DEVICE:-cuda:0}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-100}"

# --- Outer loop (small) ---
EPOCHS="${EPOCHS:-10}"
COLLECT_STEPS_PER_EPOCH="${COLLECT_STEPS_PER_EPOCH:-50}"
STOP_COLLECT_AFTER_EPOCHS="${STOP_COLLECT_AFTER_EPOCHS:-10}"

# --- Training cadence (few grad steps per epoch, all components from epoch 0) ---
TOKENIZER_STEPS_PER_EPOCH="${TOKENIZER_STEPS_PER_EPOCH:-5}"
WM_STEPS_PER_EPOCH="${WM_STEPS_PER_EPOCH:-5}"
AC_STEPS_PER_EPOCH="${AC_STEPS_PER_EPOCH:-5}"
TOKENIZER_START="${TOKENIZER_START:-0}"
WM_START="${WM_START:-0}"
AC_START="${AC_START:-0}"

# --- Evaluation off by default for sanity ---
EVAL_EVERY="${EVAL_EVERY:-100}"

# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IRIS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

COLLECT_EPOCHS=$((EPOCHS < STOP_COLLECT_AFTER_EPOCHS ? EPOCHS : STOP_COLLECT_AFTER_EPOCHS))
echo "=================================================="
echo ">>> IRIS Sanity Run"
echo ">>> Task:   metaworld/${ENV_ID}"
echo ">>> Run:    ${RUN_NAME}"
echo ">>> Device: ${DEVICE}"
echo ">>> Epochs: ${EPOCHS} | Collect steps/epoch: ${COLLECT_STEPS_PER_EPOCH} | Stop collect after: ${STOP_COLLECT_AFTER_EPOCHS}"
echo ">>> Max episode steps: ${MAX_EPISODE_STEPS}"
echo ">>> Total env steps (approx): $((COLLECT_EPOCHS * COLLECT_STEPS_PER_EPOCH))"
echo ">>> Train steps/epoch: tok=${TOKENIZER_STEPS_PER_EPOCH} wm=${WM_STEPS_PER_EPOCH} ac=${AC_STEPS_PER_EPOCH}"
echo ">>> Start-after-epochs: tok=${TOKENIZER_START} wm=${WM_START} ac=${AC_START}"
echo ">>> Eval every: ${EVAL_EVERY}"
echo ">>> Wandb mode: ${WANDB_MODE}"
echo ">>> CWD:    ${IRIS_ROOT}"
echo "=================================================="

cd "${IRIS_ROOT}"

python src/main.py \
    --config-name=trainer_metaworld \
    common.epochs="${EPOCHS}" \
    common.device="${DEVICE}" \
    env.train.id="${ENV_ID}" \
    env.train.max_episode_steps="${MAX_EPISODE_STEPS}" \
    collection.train.stop_after_epochs="${STOP_COLLECT_AFTER_EPOCHS}" \
    collection.train.config.num_steps="${COLLECT_STEPS_PER_EPOCH}" \
    training.tokenizer.steps_per_epoch="${TOKENIZER_STEPS_PER_EPOCH}" \
    training.world_model.steps_per_epoch="${WM_STEPS_PER_EPOCH}" \
    training.actor_critic.steps_per_epoch="${AC_STEPS_PER_EPOCH}" \
    training.tokenizer.start_after_epochs="${TOKENIZER_START}" \
    training.world_model.start_after_epochs="${WM_START}" \
    training.actor_critic.start_after_epochs="${AC_START}" \
    evaluation.every="${EVAL_EVERY}" \
    wandb.mode="${WANDB_MODE}" \
    wandb.entity="${WANDB_ENTITY}" \
    wandb.project="${WANDB_PROJECT}" \
    wandb.name="${RUN_NAME}"
