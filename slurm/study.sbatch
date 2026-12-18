#!/bin/bash
# One array task = one model on one H100 (Trillium). Do not submit this file directly:
# slurm/dispatch.sh sets the job name, time, array range and these variables:
#   DR_STEP    icf | rating | allocation
#   DR_PI      rung 1-6 (rating, allocation)
#   DR_LAMBDA  label | distribution | score (rating)
#   DR_MODELS  space-separated model keys; task i runs the i-th
#   DR_REPO, DR_STUDY, DR_MODELS_DIR
#   DR_LABELS  labels workbook; needed when the pool does not exist yet (see ensure_pool)
#   DR_MIN_ICF minimum share of labelled clients with ICF, per model, to build the pool [0.9]
#   DR_POOL_ARGS extra dr.pool arguments, e.g. "--n-chunks 100 --chunk-size 20"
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

# Rating and allocation need the pool and chunks (dr.pool), which can only be built after ICF.
# When dispatched with a dependency on the ICF job, the first task to start builds them while
# the others wait. The lock is a directory (mkdir is atomic on shared filesystems); a lock left
# by a killed task is removed after 20 minutes. The pool is complete once dr.pool has written
# the exclusions (its last file).
ensure_pool() {
  local done="$DR_STUDY/outputs/excluded_clients.json" lock="$DR_STUDY/pool.lock.d" rc
  while ! { [ -f "$done" ] && [ -f "$DR_STUDY/chunks/chunks.xlsx" ]; }; do
    if mkdir "$lock" 2>/dev/null; then
      if [ -f "$done" ] && [ -f "$DR_STUDY/chunks/chunks.xlsx" ]; then rmdir "$lock"; break; fi
      [ -n "${DR_LABELS:-}" ] || { echo "no pool yet and DR_LABELS is not set"; rmdir "$lock"; return 3; }
      echo ">>> $(date '+%F %T') building the pool (dr.pool)"
      # shellcheck disable=SC2086
      python -m dr.pool --labels-file "$DR_LABELS" --outputs-dir "$DR_STUDY/outputs" \
        --data-dir "$DR_STUDY/chunks" --min-icf-share "${DR_MIN_ICF:-0.9}" --force ${DR_POOL_ARGS:-}
      rc=$?
      rmdir "$lock"
      [ $rc -eq 0 ] || { echo ">>> dr.pool failed (exit $rc)"; return 3; }
    else
      find "$lock" -maxdepth 0 -mmin +20 -exec rmdir {} \; 2>/dev/null
      sleep 15
    fi
  done
}
if [ "$DR_STEP" != icf ]; then
  ensure_pool || exit 3
fi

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
