#!/bin/bash
#SBATCH --job-name=partition-sweep
#SBATCH --partition=gpuq
#SBATCH --qos=gpu
#SBATCH --gres=gpu:A100.80gb:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=0-23:00:00
#SBATCH --output=slurm/logs/sweep-%j.out
#SBATCH --error=slurm/logs/sweep-%j.err

# Starts a vLLM server on the compute node, waits for it, runs the sweep
# against localhost, then shuts the server down.
#
# The runner is resumable, so if this job hits the one day gpuq limit or is
# preempted on contrib-gpuq, resubmit the identical command and it picks up
# where it stopped.
#
# Submit:   sbatch slurm/run_sweep.sbatch
# Overflow: sbatch --partition=contrib-gpuq slurm/run_sweep.sbatch

set -euo pipefail
mkdir -p slurm/logs results

REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"

module load gnu10 || true
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate partition-pilot

# Keep every byte of scratch on the node, never on /home or /projects.
export TMPDIR="${TMPDIR:-/tmp}/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export HF_HUB_OFFLINE=1          # weights were pre-downloaded on the login node
export TOKENIZERS_PARALLELISM=false
export VLLM_API_KEY=EMPTY

MODEL="Qwen/Qwen2.5-7B-Instruct"
MAX_LEN=32768                    # raise only if loader reported longer instances
PORT=8000

echo "starting vLLM on $(hostname):$PORT"
python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$MODEL" \
  --port "$PORT" \
  --max-model-len "$MAX_LEN" \
  --gpu-memory-utilization 0.90 \
  --disable-log-requests \
  > "slurm/logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
    echo "vLLM up after ${i}0s"; break
  fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then
    echo "vLLM died during startup, see slurm/logs/vllm-$SLURM_JOB_ID.log"; exit 1
  fi
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "vLLM never came up"; exit 1; }

CFG=configs/backend_hopper.yaml
REV="${DATASET_REVISION:-unpinned}"

# LongMemEval: one conflict pair per instance, so frac is a linear mixture.
# Run only the endpoints and interpolate. Sweeping 0.25/0.5/0.75 here buys
# nothing but GPU hours.
for SYS in longctx mem0; do
  python -m src.runner \
    --instances data/longmemeval_instances.jsonl \
    --config "$CFG" --system "$SYS" \
    --fracs 0,1.0 --serial-modes preserved,stripped \
    --frac-mode per_instance \
    --dataset-revision "$REV" \
    --out "results/lme_${SYS}.jsonl"
done

# MemoryAgentBench: many pairs share one memory state, so the fraction sweep
# is genuinely non-linear here. This is where intermediate fractions earn
# their cost. Only 8 rows, so it is cheap.
for SYS in longctx mem0; do
  python -m src.runner \
    --instances data/memoryagentbench_instances.jsonl \
    --config "$CFG" --system "$SYS" \
    --fracs 0,0.5,1.0 --serial-modes preserved,stripped \
    --frac-mode within_instance \
    --dataset-revision "$REV" \
    --out "results/mab_${SYS}.jsonl"
done

python -m src.score --results results/*.jsonl --out results/summary.json
python -m src.chart --summary results/summary.json --out results/gaps.png
echo "done"
