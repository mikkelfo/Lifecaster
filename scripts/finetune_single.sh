#!/bin/bash
#SBATCH --job-name=finetune
#SBATCH --cpus-per-task=200
#SBATCH --mem=0
#SBATCH --gpus=8
#SBATCH --nodes=1
#SBATCH --time=24:00:00
#SBATCH --account=XXX
#SBATCH --output=slurm-logs/finetune-%j.out
#SBATCH --error=slurm-logs/finetune-%j.out

# Usage: sbatch finetune.sh OUTCOME1 ... OUTCOME8 [-- hydra overrides shared by all runs]
# sbatch finetune.sh OUT1 OUT2 OUT3 OUT4 OUT5 OUT6 OUT7 OUT8 -- paths.pretrained_model=pretrain/<run>/best.ckpt
# One outcome per GPU, all running at once.

source source-env.sh

OUTCOMES=()
while [[ $# -gt 0 && "$1" != "--" ]]; do OUTCOMES+=("$1"); shift; done
[[ "$1" == "--" ]] && shift

if (( ${#OUTCOMES[@]} == 0 || ${#OUTCOMES[@]} > 8 )); then
    echo "Give 1-8 outcomes, got ${#OUTCOMES[@]}" >&2
    exit 1
fi

pids=()
for i in "${!OUTCOMES[@]}"; do
    outcome=${OUTCOMES[$i]}
    CUDA_VISIBLE_DEVICES=$i python -u scripts/finetune.py \
        data.outcome_name="$outcome" "$@" \
        > "slurm-logs/finetune-${SLURM_JOB_ID}-${outcome}.out" 2>&1 &
    pids+=($!)
done

status=0
for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
        echo "FAILED: ${OUTCOMES[$i]}" >&2
        status=1
    fi
done
exit $status
