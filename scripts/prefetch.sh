#!/bin/bash
# Run on the Hopper LOGIN node, where internet access is available.
# Compute node internet is not guaranteed, so everything the sweep needs must
# be on disk before the job starts.
#
#   bash scripts/prefetch.sh

set -euo pipefail

# Weights and caches go in $HOME or /projects, never /scratch, which is purged
# 90 days after creation.
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
mkdir -p "$HF_HOME"

MODEL="Qwen/Qwen2.5-7B-Instruct"
EMBEDDER="sentence-transformers/all-MiniLM-L6-v2"

python - <<PY
import os
from huggingface_hub import snapshot_download
for repo in ["$MODEL", "$EMBEDDER"]:
    print("downloading", repo)
    snapshot_download(repo_id=repo, cache_dir=os.environ["HF_HOME"])
print("done")
PY

# Datasets, pinned. Replace the shas with whatever inspect_data reports.
python - <<'PY'
import json, os
from datasets import load_dataset
from huggingface_hub import HfApi

api = HfApi()
pins = {}
for repo, split in [("ai-hyz/MemoryAgentBench", "Conflict_Resolution"),
                    ("xiaowu0162/LongMemEval", "train")]:
    sha = api.dataset_info(repo).sha
    pins[repo] = sha
    print(repo, "->", sha)
    load_dataset(repo, split=split, revision=sha)

os.makedirs("results", exist_ok=True)
with open("results/dataset_pins.json", "w") as f:
    json.dump(pins, f, indent=2)
print("wrote results/dataset_pins.json")
PY

echo "prefetch complete. Set HF_HUB_OFFLINE=1 in the sbatch script."
