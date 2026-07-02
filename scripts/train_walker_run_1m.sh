#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${TASK:=walker_run}"
: "${SEED:=1}"
: "${NUM_TRAIN_FRAMES:=1000000}"
: "${NUM_SEED_FRAMES:=4000}"
: "${DEVICE:=cuda}"
: "${LOGDIR:=./exp_local/${TASK}-rc-seed${SEED}}"

MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}" \
python train.py \
  task@_global_="${TASK}" \
  seed="${SEED}" \
  num_train_frames="${NUM_TRAIN_FRAMES}" \
  num_seed_frames="${NUM_SEED_FRAMES}" \
  device="${DEVICE}" \
  save_video=false \
  save_train_video=false \
  agent.aux_update_after_steps="${NUM_SEED_FRAMES}" \
  hydra.run.dir="${LOGDIR}"
