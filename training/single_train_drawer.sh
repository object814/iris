#!/bin/bash
#
# Single-task IRIS training on Metaworld drawer-open-v3.
# Mirrors dreamerv3/training/single_train_drawer.sh at the usage level:
#   - one task, continuous actions
#   - 128x128 RGB frames, 3 cameras stacked along channels (topview/front/gripperPOV)
#
# Hydra writes run artifacts under third_party/iris/outputs/YYYY-MM-DD/hh-mm-ss/.
#
# Tunables: edit the variables below, or override on the command line, e.g.:
#   EPOCHS=50 bash training/single_train_drawer.sh
# Every other hyperparameter lives in config/trainer_metaworld.yaml.

set -e

# --- Run identity ---
WANDB_ENTITY="${WANDB_ENTITY:-haoyu-a2i}"
WANDB_PROJECT="${WANDB_PROJECT:-Metaworld_IRIS_Single}"
RUN_NAME="${RUN_NAME:-mw_single_drawer_$(date +%m%d_%H%M)}"

# --- Task / env ---
ENV_ID="${ENV_ID:-drawer-open-v3}"
DEVICE="${DEVICE:-cuda:0}"
MAX_EPISODE_STEPS="${MAX_EPISODE_STEPS:-250}"   # env step limit per episode

# --- Outer loop ---
EPOCHS="${EPOCHS:-1000}"                                      # total epochs
COLLECT_STEPS_PER_EPOCH="${COLLECT_STEPS_PER_EPOCH:-250}"    # env steps collected per epoch
STOP_COLLECT_AFTER_EPOCHS="${STOP_COLLECT_AFTER_EPOCHS:-800}" # epoch at which data collection stops (800*250=200k env steps to match STORM/Dreamer)

# ----------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IRIS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "=================================================="
echo ">>> IRIS Single Task Training"
echo ">>> Task:   metaworld/${ENV_ID}"
echo ">>> Run:    ${RUN_NAME}"
echo ">>> Device: ${DEVICE}"
echo ">>> Epochs: ${EPOCHS}  |  Collect steps/epoch: ${COLLECT_STEPS_PER_EPOCH}  |  Stop collect after: ${STOP_COLLECT_AFTER_EPOCHS}"
echo ">>> Max episode steps: ${MAX_EPISODE_STEPS}"
COLLECT_EPOCHS=$((EPOCHS < STOP_COLLECT_AFTER_EPOCHS ? EPOCHS : STOP_COLLECT_AFTER_EPOCHS))
echo ">>> Total env steps (approx): $((COLLECT_EPOCHS * COLLECT_STEPS_PER_EPOCH))"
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
    wandb.entity="${WANDB_ENTITY}" \
    wandb.project="${WANDB_PROJECT}" \
    wandb.name="${RUN_NAME}"
