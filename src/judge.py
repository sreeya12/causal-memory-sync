"""LLM judge for LongMemEval results, run before score.py.

LongMemEval's published numbers are judged by GPT-4o, not string matching.
The control condition only means something if it is scored the same way, so
this reproduces the benchmark's own protocol from
src/evaluation/evaluate_qa.py in the LongMemEval repo:

    model        gpt-4o-2024-08-06
    prompt       the knowledge-update answer-check template, verbatim
    decoding     temperature 0, max_tokens 10, n 1
    label        'yes' in the lowercased reply

MemoryAgentBench's Conflict_Resolution is scored by string match in its own
paper, so its rows are left to score.py unless --datasets says otherwise.

Writes one JSON line per judged result, immediately, keyed on the result key
plus a hash of the hypothesis, so it resumes like the runner and a re-run
answer is re-judged rather than inheriting a stale label.

    export OPENAI_API_KEY=...
    python -m src.judge --results results/*.jsonl --out results/judgements.jsonl
    python -m src.score --results results/*.jsonl --judgements results/judgements.jsonl

About 700 LongMemEval results cost well under a dollar at gpt-4o prices;
the script prints token usage and an estimate as it goes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

JUDGE_MODEL = "gpt-4o-2024-08-06"
PROMPT_VERSION = "longmemeval-evaluate_qa-knowledge-update"

# Verbatim from LongMemEval src/evaluation/evaluate_qa.py, task == 'knowledge-update'.
KU_TEMPLATE = (
    "I will give you a question, a correct answer, and a response from a model. Please answer "
    "yes if the response contains the correct answer. Otherwise, answer no. If the response "
    "contains some previous information along with an updated answer, the response should be "
    "considered as correct as long as the updated answer is the required answer.\n\n"
    "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
    "Is the model response correct? Answer yes or no only."
)

# USD per million tokens, for the running estimate only.
PRICE_IN, PRICE_OUT = 2.50, 10.00


def judge_prompt(question: str, answer: str, response: str) -> str:
    return KU_TEMPLATE.format(question, answer, response)


def parse_label(reply: str) -> bool:
    return "yes" in (reply or "").lower()


def hyp_hash(hypothesis: str | None) -> str:
    return hashlib.sha256((hypothesis or "").encode("utf-8")).hexdigest()[:12]


def judgement_id(rec: dict, model: str) -> str:
    return f"{rec['key']}|{model}|{hyp_hash(rec.get('hypothesis'))}"


def needs_judge(rec: dict, datasets: set[str]) -> bool:
    return rec.get("dataset") in datasets and not rec.get("error") and rec.get("hypothesis")


def call_judge(client, model: str, prompt: str, max_retries: int = 6):
    import openai

    delay = 2.0
    for attempt in range(max_retries + 1):
        try:
            return client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                n=1,
                temperature=0,
                max_tokens=10,
            )
        except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                openai.InternalServerError) as e:
            if attempt == max_retries:
                raise
            print(f"[judge] {type(e).__name__}, retrying in {delay:.0f}s", file=sys.stderr, flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 60)


def load_done(path: str) -> set[str]:
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done.add(json.loads(line)["judgement_id"])
                    except Exception:
                        continue
    return done


def judge_records(records: list[dict], client, model: str, out_path: str,
                  datasets: set[str], max_retries: int = 6) -> dict:
    """Judge every record that needs it and is not already in out_path."""
    done = load_done(out_path)
    todo = [r for r in records if needs_judge(r, datasets) and judgement_id(r, model) not in done]
    print(f"[judge] {len(done)} judgements present, {len(todo)} to go", flush=True)

    stats = {"judged": 0, "yes": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as out:
        for i, r in enumerate(todo, 1):
            prompt = judge_prompt(r.get("question", ""), r.get("gold_answer", ""), r["hypothesis"])
            try:
                resp = call_judge(client, model, prompt, max_retries)
            except Exception as e:
                # Not written, so the next run retries it.
                stats["failed"] += 1
                print(f"[judge] failed {r['key']}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            reply = (resp.choices[0].message.content or "").strip()
            label = parse_label(reply)
            usage = getattr(resp, "usage", None)
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            out.write(json.dumps({
                "judgement_id": judgement_id(r, model),
                "key": r["key"],
                "hyp_hash": hyp_hash(r.get("hypothesis")),
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "label": label,
                "reply": reply,
                "prompt_tokens": pt,
                "completion_tokens": ct,
            }, ensure_ascii=False) + "\n")
            out.flush()
            stats["judged"] += 1
            stats["yes"] += label
            stats["prompt_tokens"] += pt
            stats["completion_tokens"] += ct
            if i % 50 == 0 or i == len(todo):
                cost = (stats["prompt_tokens"] * PRICE_IN + stats["completion_tokens"] * PRICE_OUT) / 1e6
                print(f"[judge] {i}/{len(todo)}  yes={stats['yes']}  ~${cost:.2f}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="results/judgements.jsonl")
    ap.add_argument("--model", default=JUDGE_MODEL,
                    help="keep the default to stay comparable with published numbers")
    ap.add_argument("--base-url", default=None, help="defaults to the OpenAI API")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--datasets", default="longmemeval",
                    help="comma separated datasets to judge; others stay on string match")
    ap.add_argument("--max-retries", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true",
                    help="count the calls and print one prompt without calling the API")
    args = ap.parse_args()

    records = []
    for path in args.results:
        with open(path, encoding="utf-8") as f:
            records.extend(json.loads(line) for line in f if line.strip())
    datasets = {d.strip() for d in args.datasets.split(",") if d.strip()}

    if args.dry_run:
        done = load_done(args.out)
        todo = [r for r in records if needs_judge(r, datasets)
                and judgement_id(r, args.model) not in done]
        print(f"[judge] dry run: {len(todo)} calls to {args.model}")
        if todo:
            r = todo[0]
            print(judge_prompt(r.get("question", ""), r.get("gold_answer", ""), r["hypothesis"]))
        return

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        sys.exit(f"[judge] {args.api_key_env} is not set")
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=args.base_url)
    stats = judge_records(records, client, args.model, args.out, datasets, args.max_retries)
    cost = (stats["prompt_tokens"] * PRICE_IN + stats["completion_tokens"] * PRICE_OUT) / 1e6
    print(f"[judge] done: {stats}  ~${cost:.2f} this run. wrote {args.out}")
    if stats["failed"]:
        print(f"[judge] {stats['failed']} failed; re-run the same command to retry them.")


if __name__ == "__main__":
    main()
