#!/bin/bash
# Interactive debugging. Hopper allows only MIG slices for salloc and Open
# OnDemand, so full A100s are batch only. A 3g.40gb slice holds a 7B model in
# bf16 with room for a 32k context, which is enough to debug the harness.
#
#   bash slurm/debug_interactive.sh
#
# Then inside the session, start vLLM by hand and run with --limit 20.

salloc \
  --partition=gpuq \
  --qos=gpu \
  --gres=gpu:3g.40gb:1 \
  --cpus-per-task=8 \
  --mem=48G \
  --time=0-04:00:00
