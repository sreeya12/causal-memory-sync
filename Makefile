.PHONY: test inspect load pilot sweep judge score chart clean

test:
	python -m pytest tests/ -q

inspect:
	python -m src.inspect_data --out results/inspection.json

load:
	python -m src.loader --dataset longmemeval --max-distractors 6
	python -m src.loader --dataset memoryagentbench

# 20 instances, both endpoints, both serial conditions. Read every output.
pilot:
	python -m src.runner --instances data/longmemeval_instances.jsonl \
	  --config configs/backend_hopper.yaml --system longctx \
	  --fracs 0,1.0 --serial-modes preserved,stripped --limit 20 \
	  --out results/pilot_longctx.jsonl

sweep:
	sbatch slurm/run_sweep.sbatch

# GPT-4o judge on LongMemEval rows, LongMemEval's own protocol. Needs OPENAI_API_KEY.
judge:
	python -m src.judge --results results/*_*.jsonl --out results/judgements.jsonl

score:
	python -m src.score --results results/*_*.jsonl --judgements results/judgements.jsonl \
	  --out results/summary.json

chart:
	python -m src.chart --summary results/summary.json --out results/gaps.png

clean:
	rm -rf results/*.jsonl results/summary.json results/*.png __pycache__ .pytest_cache
