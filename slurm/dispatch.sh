#!/bin/bash
# Submit one SLURM array (one task per model, 1 H100 each) for the study.
#
#   slurm/dispatch.sh icf               ICF profiles of every client, all models
#   slurm/dispatch.sh <pi> <lambda>     one operating point, all models; e.g.
#                                       slurm/dispatch.sh 4 1     (pi4, label)
#                                       slurm/dispatch.sh 5 4     (pi5, allocation)
#                                       lambda: 1 label, 2 distribution, 3 score, 4 allocation
#                                       (allocation exists at pi5 and pi6 only)
#   slurm/dispatch.sh all               all 20 operating points (20 arrays)
#
# Run from anywhere on Trillium. Settings (environment variables, defaults in brackets):
#   DR_STUDY       study folder [$SCRATCH/dr_study360]: icf_data/, chunks/, outputs/, logs/
#   DR_MODELS_DIR  model checkpoints [$SCRATCH/Models180]
#   DR_MODELS      models to run [all ten]; e.g. DR_MODELS="qwen35-27b" slurm/dispatch.sh 4 1
#   DR_TIME        time limit per task [see time_for below]
#   DR_DRY=1       print the sbatch commands without submitting
#   DR_TEST=1      ask SLURM whether it would accept the job (sbatch --test-only), submit nothing
#   DR_AFTER       job ID to wait for (e.g. the ICF job): the arrays start after it ends
#                  (afterany); the first task then builds the pool. Needs DR_LABELS.
#   DR_LABELS      labels workbook, for building the pool inside the jobs
#   DR_MIN_ICF, DR_POOL_ARGS  passed to dr.pool (see slurm/study.sbatch)
# Resubmitting the same dispatch resumes: finished records are skipped.

set -euo pipefail
DR_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DR_STUDY="${DR_STUDY:-${SCRATCH:-/scratch/$USER}/dr_study360}"
DR_MODELS_DIR="${DR_MODELS_DIR:-${SCRATCH:-/scratch/$USER}/Models180}"
DR_MODELS="${DR_MODELS:-qwen35-0.8b qwen35-2b qwen35-4b qwen35-27b gemma3-4b medgemma-4b medgemma-1.5-4b medgemma-27b llama31-8b mistral-small-24b}"
export DR_REPO DR_STUDY DR_MODELS_DIR DR_MODELS
[ -z "${DR_LABELS:-}" ] || export DR_LABELS="$(cd "$(dirname "$DR_LABELS")" && pwd)/$(basename "$DR_LABELS")"
DEPEND=()
[ -z "${DR_AFTER:-}" ] || DEPEND=(--dependency="afterany:$DR_AFTER")
read -r -a MODEL_LIST <<< "$DR_MODELS"
LAST=$(( ${#MODEL_LIST[@]} - 1 ))
mkdir -p "$DR_STUDY/logs"

time_for() {  # generous limits; a task that runs out is resumed by resubmitting
  case "$1" in
    icf) echo 06:00:00 ;;
    allocation) echo 08:00:00 ;;
    *) if [ "$2" -ge 5 ]; then echo 16:00:00; elif [ "$2" -eq 4 ]; then echo 08:00:00; else echo 03:00:00; fi ;;
  esac
}

submit() {  # step pi lambda name
  export DR_STEP="$1" DR_PI="$2" DR_LAMBDA="$3"
  local t="${DR_TIME:-$(time_for "$1" "${2:-0}")}"
  local cmd=(sbatch --parsable --job-name="$4" --time="$t" --array="0-$LAST" "${DEPEND[@]}"
             --output="$DR_STUDY/logs/%x_%A_%a.out" --export=ALL "$DR_REPO/slurm/study.sbatch")
  if [ "${DR_DRY:-0}" = 1 ]; then
    echo "DRY: DR_STEP=$1 DR_PI=$2 DR_LAMBDA=$3 ${cmd[*]}"
  elif [ "${DR_TEST:-0}" = 1 ]; then
    sbatch --test-only "${cmd[@]:1}"
  else
    local id; id=$("${cmd[@]}")
    echo "submitted $4: job $id, ${#MODEL_LIST[@]} tasks, time $t${DR_AFTER:+, after job $DR_AFTER}"
    echo "$(date '+%F %T') $4 $id $DR_MODELS" >> "$DR_STUDY/logs/dispatched.txt"
  fi
}

op() {  # pi lambda(1-4 or name)
  local pi="$1" lam="$2" name
  case "$lam" in 1|label) lam=label ;; 2|distribution) lam=distribution ;; 3|score) lam=score ;;
                 4|allocation) lam=allocation ;; *) echo "unknown lambda: $2"; exit 2 ;; esac
  case "$pi" in [1-6]) ;; *) echo "pi must be 1-6, got $pi"; exit 2 ;; esac
  if [ "$lam" = allocation ]; then
    [ "$pi" -ge 5 ] || { echo "allocation (lambda 4) exists at pi5 and pi6 only"; exit 2; }
    submit allocation "$pi" "" "p${pi}-l4"
  else
    local n; case "$lam" in label) n=1 ;; distribution) n=2 ;; score) n=3 ;; esac
    submit rating "$pi" "$lam" "p${pi}-l${n}"
  fi
}

need_pool() {  # chunks exist, or the jobs will build them (DR_AFTER + DR_LABELS)
  [ -f "$DR_STUDY/chunks/chunks.xlsx" ] && return 0
  if [ -n "${DR_AFTER:-}" ] && [ -n "${DR_LABELS:-}" ]; then
    [ -f "$DR_LABELS" ] || { echo "DR_LABELS not found: $DR_LABELS"; exit 1; }
    return 0
  fi
  echo "missing $DR_STUDY/chunks/chunks.xlsx: run dr.pool first, or set DR_AFTER=<ICF job> and DR_LABELS"
  exit 1
}

case "${1:-}" in
  icf)
    [ -f "$DR_STUDY/icf_data/chunks.xlsx" ] || { echo "missing $DR_STUDY/icf_data/chunks.xlsx (run dr.chunks first)"; exit 1; }
    submit icf "" "" icf ;;
  all)
    need_pool
    for pi in 1 2 3 4 5 6; do for lam in 1 2 3; do op "$pi" "$lam"; done; done
    op 5 4; op 6 4 ;;
  [1-6])
    need_pool
    op "$1" "${2:?give lambda (1-4)}" ;;
  *) sed -n '2,25p' "$0"; exit 2 ;;
esac
