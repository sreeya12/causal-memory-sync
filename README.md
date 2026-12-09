# Partition injection pilot

CS 798 independent study. Tests whether existing memory systems' conflict
resolution depends on a global write order that multi-device deployments do
not provide.

## Status (October 2026)

The pilot ran first as a test of the idea. On LongMemEval knowledge-update with
Qwen2.5-7B, removing write order dropped accuracy by 10.1 points (p = 0.17,
short of the preregistered rule) and raised the stale-answer rate from 7% to
39%. That stale-rate signal is the reason to move on to building the system.

The build phase starts on Loro (`loro` on PyPI), the CRDT library behind Lody's
cross-device sync. Plain Loro is the "trust the CRDT" baseline. The proposed
system adds a causal gate (fire only on concurrent writes) and a reconciliation
cascade on top of it.

```bash
python -m src.replica.scenarios        # phone/laptop conflict demo on Loro
python -m pytest tests/test_replica.py -q
```

The conflict filter is in `src/replica/reconcile.py`: causal gate, sentence
pairing, ranking of sentence pairs by value differences, then a local LLM for
concurrent pairs. Ordered pairs get a note stating their order, with no LLM. If
the LLM picks no side but the values differ, a note gives the device clock order. Decisions are written into Loro, and nothing is
deleted.

```bash
python -m src.replica.reconcile --instances data/longmemeval_instances.jsonl  # stage counts, no LLM
python -m src.runner --instances data/longmemeval_instances.jsonl --config configs/backend_ollama.yaml \
    --system causal_filter --skew-hours 168 --fracs 0,1.0 --serial-modes stripped \
    --out results/causal_filter_168h.jsonl
```

Second dataset: FactConsolidation (MemoryAgentBench single-hop rows), one small
instance per conflict pair, same shape as LongMemEval. Dates are synthetic, 7
days apart by default, so report wall-clock skew next to that gap.

```bash
python -m src.loader --dataset factconsolidation      # writes data/factconsolidation_instances.jsonl
```

The original pilot notes follow.

---

## What changed from the original plan, and why

Four things in the original plan do not survive contact with the datasets.

### 1. MemoryAgentBench Conflict_Resolution has 8 rows, not 282

282 is the question count. Those questions sit inside eight long contexts. The
statistical unit is the row, not the question, because all questions in a row
share one memory state and one set of distractors. A per-question confidence
interval on eight clusters is far too narrow, and a reviewer who notices will
discard the result.

Consequence: MemoryAgentBench cannot carry the headline number. It stays in as
a second system-independent check, scored with a bootstrap that resamples rows.
`src/score.py` does this by default.

### 2. LongMemEval should be primary, not secondary

`knowledge-update` gives 78 genuinely independent instances, and the fields the
injector needs are already there:

- `answer_session_ids` names the evidence sessions
- `haystack_dates` orders them, so old and new are separable without a
  matching step
- `has_answer` marks evidence turns

This is the cleanest source of linked old/new pairs in either dataset. The
"conflict pairs may not be linked" risk lands almost entirely on
MemoryAgentBench, where `metadata.previous_events` is the candidate link and
has to be confirmed by hand.

### 3. The fraction sweep is redundant on LongMemEval

LongMemEval has one conflict pair per instance. If each instance is made
concurrent independently with probability f, then

    Accuracy(f) = f * Accuracy(1.0) + (1 - f) * Accuracy(0.0)

exactly. Running f = 0.25, 0.5, 0.75 measures a line you already have the
endpoints of. Run f = 0 and f = 1 and interpolate.

The sweep is only non-linear where many pairs share one memory state, which is
MemoryAgentBench. That dataset is eight rows, so the sweep there is cheap.
`test_per_instance_fraction_is_a_linear_mixture` in the test suite checks the
premise.

Consequence: the run count drops from 3,000 to roughly 700 without losing
anything the chart shows.

### 4. The control cannot reproduce published numbers with a local model

LongMemEval's published numbers use a GPT-4o judge and a specific generator.
An open-weights 7B model on Hopper will not land on them, and that is not a
harness bug. Separate the two:

- run generation on Hopper with pinned open weights
- score with the same judge the paper used, over the API, one call per result

Scoring calls are cheap relative to generation. Roughly 700 runs is a few
dollars of judge calls. That lets you say "the harness reproduces" and "the
local model is weaker" as separate statements, which is what a reviewer will
ask for.

`src/judge.py` reproduces LongMemEval's judge (gpt-4o-2024-08-06, their
knowledge-update prompt verbatim, temperature 0). Run it before scoring the
control; `src/score.py` warns about any LongMemEval row without a label.

### Cost note on the haystack

Full `longmemeval_s` is about 115k tokens per instance. Mem0 ingests that in
chunks with several LLM calls each, so the full haystack across all conditions
runs to tens of thousands of generations. The loader caps distractor sessions
at 6 by default (`--max-distractors`). The question under test is whether the
system picks the right fact without an order, not whether it retrieves at
scale. Run the capped version for the main result and one uncapped subset as a
scale check, and report both.

---

## Setup

On the Hopper login node:

```bash
module load gnu10
conda create -n partition-pilot python=3.11 -y
conda activate partition-pilot
pip install -r requirements.txt
bash scripts/prefetch.sh          # weights and pinned datasets, login node only
```

`scripts/prefetch.sh` writes `results/dataset_pins.json`. Those shas go into
every run through `--dataset-revision`.

## Order of work

```bash
# Phase 1, laptop or login node, no GPU
python -m src.inspect_data --out results/inspection.json
python -m src.loader --dataset longmemeval --max-distractors 6
python -m src.loader --dataset memoryagentbench
python -m pytest tests/ -q

# Phase 2, MIG slice, interactive, 20 instances
bash slurm/debug_interactive.sh
# start vLLM by hand, then:
python -m src.runner --instances data/longmemeval_instances.jsonl \
  --config configs/backend_hopper.yaml --system longctx \
  --fracs 0,1.0 --serial-modes preserved,stripped \
  --limit 20 --out results/pilot_longctx.jsonl

# Phase 3, full sweep, batch
sbatch slurm/run_sweep.sbatch
python -m src.score --results results/*.jsonl --out results/summary.json
python -m src.chart --summary results/summary.json --out results/gaps.png
```

## Layout

```
src/inspect_data.py    run first; prints real instance counts and a linkage verdict
src/schema.py          normalized Instance, Event, ConflictPair
src/loader.py          dataset -> Instance
src/injector.py        Instance -> two replica logs with version vectors
src/runner.py          resumable sweep runner
src/score.py           accuracy, abstention, cluster bootstrap, McNemar
src/chart.py           the one figure, plus its table view
src/systems/           Mem0 and long-context adapters
src/pilot_run.py       pilot v1 runner (Ollama / vLLM, OpenAI-compatible)
src/replica/           Loro replica per device, causal gate, conflict scenarios
slurm/                 sbatch sweep, interactive debug
scripts/prefetch.sh    login-node downloads
tests/                 injector properties and an offline end-to-end run
```

## What the injector does

Each replica keeps a counter. A write on replica R increments R's counter and
carries R's current view as its version vector.

| Stage | Effect |
|---|---|
| Common prefix | both replicas hold every distractor event, counters merged |
| Partition | one replica writes the old fact, the other writes the new one |
| Concurrent | the two version vectors are incomparable, neither dominates |
| Non-concurrent | the new write's vector dominates the old one's |

Three leaks the injector closes, each covered by a test:

- **Replica identity.** Which replica holds the old fact is randomized per
  pair. Otherwise "device B is always newer" is a free ordering signal.
- **Presentation order.** Which log is shown first is randomized per instance.
- **Serials in text.** `find_serial_leaks` scans stripped output for surviving
  date strings.

`find_order_cues` handles the fourth leak, which is not a bug but the ceiling:
words like "currently" and "no longer" let a model recover order from wording
alone. The hand pilot counts how many instances have them.

## Conditions

| Condition | Meaning |
|---|---|
| frac 0, serials preserved | control, must reproduce published numbers |
| frac 1, serials preserved | cost of splitting across two logs (layout effect) |
| frac 1, serials stripped | cost of losing the global order (headline) |
| serials skewed | optional: each device has a clock with seeded skew |

Reporting both the first gap and the second is what stops a reviewer
attributing the drop to reformatting.

## The conceptual objection, and the answer

Under true concurrency the gold label presupposes an order that neither device
could know. A reviewer will say you built an unanswerable task and showed it is
unanswerable.

The answer is that this is the point, and it is why abstention is reported
separately. A system that cannot know the order should abstain. Measured
behavior falls into three cases:

- confidently wrong: the system asserts a stale fact, which is the failure a
  sync layer prevents
- abstains: correct behavior, and it quantifies how often a multi-device agent
  would have to refuse
- right anyway: the model recovered order from wording, which bounds how much
  a sync layer can add

Say this in the write-up before anyone asks.

## Decision rule

Agree the threshold with Prof. Yao before running anything. Placeholder: a drop
of more than 15 points from control when order is removed, with the paired
McNemar p below 0.05 and the cluster bootstrap interval excluding zero.

| Outcome | Reading | Next |
|---|---|---|
| Stripped drops, preserved holds | systems depend on an order multi-device setups lack | sync layer justified, proceed |
| Both drop together | splitting itself hurts, independent of order | different problem, rethink |
| Both flat | models recover order from wording | sync problem smaller than claimed, narrow or pivot |

## Reproducibility

- dataset revisions pinned in `results/dataset_pins.json`, recorded per result
- injector deterministic and seeded, verified byte-identical in the tests
- every result row carries model, base URL, config hash and dataset revision
- weights and results in `$HOME` or `/projects`, never `/scratch`, which is
  purged 90 days after creation
