#!/bin/bash
# One array task = one model on one H100 (Trillium). Do not submit this file directly:
# slurm/dispatch.sh sets the job name, time, array range and these variables:
#   DR_STEP    icf | rating | allocation
#   DR_PI      rung 1-6 (rating, allocation)
#   DR_LAMBDA  label | distribution | score (rating)
#   DR_MODELS  space-separated model keys; task i runs the i-th
#   DR_REPO, DR_STUDY, DR_MODELS_DIR
# Runs resume: resubmitting the same dispatch skips every finished record.
#SBATCH --account=def-abouee
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1

set -uo pipefail
read -r -a MODELS <<< "$DR_MODELS"
MODEL="${MODELS[$SLURM_ARRAY_TASK_ID]}"
echo ">>> $(date '+%F %T') $SLURM_JOB_NAME task $SLURM_ARRAY_TASK_ID: $MODEL on $(hostname)"

module load python/3.11.5
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
# $HOME is read-only on compute nodes: every cache goes to scratch.
CACHE_ROOT="${SCRATCH:-/scratch/$USER}/.cache/dr"
export XDG_CACHE_HOME="$CACHE_ROOT" HF_HOME="$CACHE_ROOT/huggingface" VLLM_CACHE_ROOT="$CACHE_ROOT/vllm"
export TRITON_CACHE_DIR="$CACHE_ROOT/triton" TORCHINDUCTOR_CACHE_DIR="$CACHE_ROOT/torchinductor"
mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

cd "$DR_REPO" || exit 1
COMMON=(--model "$MODEL" --models-dir "$DR_MODELS_DIR" --outputs-dir "$DR_STUDY/outputs")
case "$DR_STEP" in
  icf)
    # Small batches: each batch is saved as it finishes (a time-out loses at most one batch).
    python -m dr.run_model "${COMMON[@]}" --steps icf --batch-size 20 \
      --data-dir "$DR_STUDY/icf_data" ;;
  rating)
    python -m dr.run_model "${COMMON[@]}" --steps rating --rungs "$DR_PI" --outputs "$DR_LAMBDA" \
      --batch-size 128 --data-dir "$DR_STUDY/chunks" ;;
  allocation)
    python -m dr.run_model "${COMMON[@]}" --steps allocation --rungs "$DR_PI" \
      --batch-size 32 --data-dir "$DR_STUDY/chunks" ;;
  *) echo "unknown DR_STEP=$DR_STEP"; exit 2 ;;
esac
status=$?
echo ">>> $(date '+%F %T') finished $MODEL (exit $status)"
exit $status
