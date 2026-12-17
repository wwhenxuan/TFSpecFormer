#!/usr/bin/env bash
# Pretrain TFSpecFormer. Edit the variables below, then run:
#   bash scripts/pre_training.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# How many GPUs to use on this machine.
NUM_GPUS=4
# Which cards, for example "0,1". Leave empty to use the first NUM_GPUS cards.
GPU_IDS="0,1,2,3"

# tiny, small, base, or large.
SIZE="small"
# Total rows per step. Each GPU samples BATCH_SIZE/NUM_GPUS rows itself,
# and a group stays on the GPU that sampled it.
# tiny on 4x V100-32GB, sequence 2304: 896 rows per card, about 26 GiB.
BATCH_SIZE=2048

# Optimizer updates. One step is one global batch, not one pass over the data.
NUM_TRAINING_STEPS=500000
# Run evaluation and save a checkpoint every this many steps.
NUM_TEST_STEPS=1000
# OneCycleLR warmup length. The schedule peaks at LEARNING_RATE, then anneals.
NUM_WARMUP_STEPS=2048
LEARNING_RATE=1.5e-4
WEIGHT_DECAY=0.0
BETA1=0.9
BETA2=0.999
EPSILON=1e-8
# cos or linear.
ANNEAL_STRATEGY="cos"

# Previous checkpoint to load. Leave empty to train from scratch.
# Weights only: a step directory, or its pretrained/ subdirectory.
# Full state: a step directory, for example checkpoints/tfspecformer_tiny_20261215_192150/step-500.
RESUME="checkpoints/tfspecformer_small_20261217_033604/step-31000"

# 1: load only the pretrained weights and start a new optimizer.
# 0: restore the optimizer, scheduler, and step as well.
# This switch applies only when RESUME is set.
MODEL_PARAMS_ONLY=1

# Each run creates checkpoints/tfspecformer_<size>_<YYYYMMDD>_<HHMMSS>/.
# Every eval writes step-<step>/ with pretrained weights and forecast.png.
CHECKPOINT_PATH="./checkpoints"

# swanlab writes metrics to the cloud. none turns logging off.
REPORT_TO="swanlab"
# API key for this run. Leave empty to use an existing `swanlab login`.
SWANLAB_API_KEY="RZ79QoiAek7fZPjyxszdX"
SWANLAB_PROJECT="TFSpecFormer"

# Leave empty to use the current SwanLab user.
SWANLAB_WORKSPACE=""
# online syncs to the cloud. local and offline stay on disk. disabled records nothing.
SWANLAB_MODE="online"
# Leave empty to use SwanLab's default ./swanlog directory.
SWANLAB_LOG_DIR=""
# Leave empty to name the experiment after this run's checkpoint folder.
SWANLAB_NAME=""
# Comma-separated tags, for example "pretrain,base".
SWANLAB_TAGS=""

if [[ "$NUM_GPUS" -lt 1 ]]; then
  echo "NUM_GPUS must be at least 1." >&2
  exit 1
fi
if [[ "$BATCH_SIZE" -lt "$NUM_GPUS" || $((BATCH_SIZE % NUM_GPUS)) -ne 0 ]]; then
  echo "BATCH_SIZE must be a positive multiple of NUM_GPUS (${NUM_GPUS})." >&2
  exit 1
fi
if [[ "$NUM_TRAINING_STEPS" -lt 1 || "$NUM_TEST_STEPS" -lt 1 || "$NUM_WARMUP_STEPS" -lt 0 ]]; then
  echo "NUM_TRAINING_STEPS and NUM_TEST_STEPS must be >= 1, and NUM_WARMUP_STEPS must be >= 0." >&2
  exit 1
fi
if [[ "$ANNEAL_STRATEGY" != "cos" && "$ANNEAL_STRATEGY" != "linear" ]]; then
  echo "ANNEAL_STRATEGY must be cos or linear." >&2
  exit 1
fi
if [[ "$MODEL_PARAMS_ONLY" != "0" && "$MODEL_PARAMS_ONLY" != "1" ]]; then
  echo "MODEL_PARAMS_ONLY must be 0 or 1." >&2
  exit 1
fi
if [[ -n "$GPU_IDS" ]]; then
  IFS=',' read -r -a gpu_ids <<< "$GPU_IDS"
  if [[ "${#gpu_ids[@]}" -ne "$NUM_GPUS" ]]; then
    echo "GPU_IDS has ${#gpu_ids[@]} entries, but NUM_GPUS is ${NUM_GPUS}." >&2
    exit 1
  fi
fi
if [[ -n "$RESUME" && ! -d "$RESUME" ]]; then
  echo "RESUME is not a directory: ${RESUME}" >&2
  exit 1
fi

launch=(
  accelerate launch
  --num_processes "$NUM_GPUS"
  --mixed_precision fp16
)
if [[ "$NUM_GPUS" -gt 1 ]]; then
  launch+=(--multi_gpu)
fi
if [[ -n "$GPU_IDS" ]]; then
  launch+=(--gpu_ids "$GPU_IDS")
fi

args=(
  src/pre_training.py
  --size "$SIZE"
  --batch-size "$BATCH_SIZE"
  --num-training-steps "$NUM_TRAINING_STEPS"
  --num-test-steps "$NUM_TEST_STEPS"
  --num-warmup-steps "$NUM_WARMUP_STEPS"
  --learning-rate "$LEARNING_RATE"
  --weight-decay "$WEIGHT_DECAY"
  --beta1 "$BETA1"
  --beta2 "$BETA2"
  --epsilon "$EPSILON"
  --anneal-strategy "$ANNEAL_STRATEGY"
  --checkpoint-path "$CHECKPOINT_PATH"
  --report-to "$REPORT_TO"
  --swanlab-project "$SWANLAB_PROJECT"
  --swanlab-mode "$SWANLAB_MODE"
)
if [[ -n "$SWANLAB_WORKSPACE" ]]; then
  args+=(--swanlab-workspace "$SWANLAB_WORKSPACE")
fi
if [[ -n "$SWANLAB_LOG_DIR" ]]; then
  args+=(--swanlab-log-dir "$SWANLAB_LOG_DIR")
fi
if [[ -n "$SWANLAB_NAME" ]]; then
  args+=(--swanlab-name "$SWANLAB_NAME")
fi
if [[ -n "$SWANLAB_TAGS" ]]; then
  args+=(--swanlab-tags "$SWANLAB_TAGS")
fi
if [[ -n "$RESUME" ]]; then
  args+=(--resume "$RESUME")
  if [[ "$MODEL_PARAMS_ONLY" == "1" ]]; then
    args+=(--model-params-only)
  fi
fi

if [[ -n "$SWANLAB_API_KEY" ]]; then
  export SWANLAB_API_KEY
fi

if [[ -z "$RESUME" ]]; then
  echo "Training ${SIZE} from scratch on ${NUM_GPUS} GPU(s)."
elif [[ "$MODEL_PARAMS_ONLY" == "1" ]]; then
  echo "Training ${SIZE} on ${NUM_GPUS} GPU(s), loading weights only from ${RESUME}."
else
  echo "Training ${SIZE} on ${NUM_GPUS} GPU(s), restoring the full state from ${RESUME}."
fi
echo "Schedule: ${NUM_TRAINING_STEPS} steps, eval every ${NUM_TEST_STEPS}, warmup ${NUM_WARMUP_STEPS}, lr ${LEARNING_RATE}"
echo "Logging: ${REPORT_TO} project=${SWANLAB_PROJECT} mode=${SWANLAB_MODE}"

"${launch[@]}" "${args[@]}"
