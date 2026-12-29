"""Send pilot prompts to vLLM and write one JSONL row per (question_id, condition).

Resumable: keys with a successful row are skipped. Failed requests are written
as rows with `error` set and retried on the next run. The script exits nonzero
if any request failed, because with the token cap in place a failure is a bug.

Usage:
  python -m src.pilot_run --limit 5     # first 5 instances, 15 rows
  python -m src.pilot_run --limit 0     # everything
  python pilot_run.py --base-url http://localhost:11434/v1 --model qwen-pilot   # Ollama
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="data/pilot_prompts.jsonl")
    ap.add_argument("--out", default="results/pilot_outputs.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="number of instances, 0 = all")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default=MODEL, help="served model name (e.g. qwen-pilot for Ollama)")
    args = ap.parse_args()

    from openai import OpenAI

    prompts = load_jsonl(args.prompts)
    qids = list(dict.fromkeys(r["question_id"] for r in prompts))
    if args.limit > 0:
        keep = set(qids[: args.limit])
        prompts = [r for r in prompts if r["question_id"] in keep]

    done = {(r["question_id"], r["condition"]) for r in load_jsonl(args.out) if not r.get("error")}
    todo = [r for r in prompts if (r["question_id"], r["condition"]) not in done]
    print(f"[run] {len(prompts)} rows selected, {len(prompts) - len(todo)} done, {len(todo)} to run")

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    n_err = 0
    with open(args.out, "a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            rec = {k: r[k] for k in ("question_id", "condition", "question", "gold", "target",
                                     "prompt_tokens")}
            rec.update(answer=None, completion_tokens=None, server_prompt_tokens=None, error=None,
                       model=args.model, ts=time.time())
            try:
                resp = client.chat.completions.create(
                    model=args.model,
                    messages=[{"role": "user", "content": r["prompt"]}],
                    temperature=0,
                    max_tokens=64,
                    seed=0,
                )
                rec["answer"] = (resp.choices[0].message.content or "").strip()
                rec["completion_tokens"] = resp.usage.completion_tokens
                rec["server_prompt_tokens"] = resp.usage.prompt_tokens
                # Some servers (Ollama) silently cut prompts that exceed their context window.
                if resp.usage.prompt_tokens < 0.95 * r["prompt_tokens"]:
                    raise RuntimeError(f"prompt truncated: server saw {resp.usage.prompt_tokens} "
                                       f"of {r['prompt_tokens']} tokens")
            except Exception as e:  # recorded, never silently dropped
                rec["error"] = f"{type(e).__name__}: {e}"[:500]
                n_err += 1
            f.write(json.dumps(rec) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"[run] {i}/{len(todo)}  errors={n_err}", flush=True)

    if n_err:
        print(f"[run] {n_err} requests failed. Read the error field before going further.")
        sys.exit(1)


if __name__ == "__main__":
    main()
