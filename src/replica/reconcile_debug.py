"""Show what the reconciler was given and what it answered. No reader, no grading.

A results row stores only counts, so this reruns the filter on concurrent
updates and saves every sentence pair sent to the LLM, with its verdict. Labels
are read after the filter has run, only to mark which row is the real conflict.

  python -m src.replica.reconcile_debug --instances data/longmemeval_instances.jsonl \
      --config configs/backend_ollama.yaml --out results/reconcile_debug.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys

import yaml

from ..injector import inject
from .baselines import device_clock
from .reconcile import FilterConfig, LLMReconciler, SentenceEmbedder, run_filter
from .replay import load_instances, replay


class Recording:
    def __init__(self, inner):
        self.inner, self.gaps = inner, {}

    def decide(self, a, b, gap):
        self.gaps[(a, b)] = gap
        return self.inner.decide(a, b, gap)


def dump(instances, embedder, reconciler, cfg, out, nli=None, seed=20260921, skew=168.0,
         clock_seed=0, frac=1.0):
    rec = Recording(reconciler)
    n = 0
    with open(out, "w", encoding="utf-8") as f:
        for inst in instances:
            inj = inject(inst, concurrent_frac=frac, seed=seed, serial_mode="stripped",
                         frac_mode="per_instance")
            clock, _ = device_clock(inst, skew, clock_seed)
            res = replay(inj, clock=clock)
            run_filter(res, embedder, nli, rec, cfg)
            ids = {res.entry_by_event[w.event_id].entry_id: w.role_in_conflict
                   for w in res.writes if w.pair_id}
            p = inst.pairs[0]
            for d in res.replicas["A"].decisions():
                if d["stage"] != "llm":
                    continue
                real = d["a"] in ids and d["b"] in ids
                f.write(json.dumps({
                    "instance": inst.instance_id, "question": p.question, "gold": p.gold_answer,
                    "target": p.target, "real": real, "a_role": ids.get(d["a"]),
                    "b_role": ids.get(d["b"]), "sent_a": d["sent_a"], "sent_b": d["sent_b"],
                    "shown_a": d["shown_a"], "shown_b": d["shown_b"], "status": d["status"],
                    "verdict": d["verdict"], "hours_b_after_a": rec.gaps.get((d["shown_a"], d["shown_b"])),
                }, ensure_ascii=False) + "\n")
                n += 1
            f.flush()
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--skew-hours", type=float, default=168.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results/reconcile_debug.jsonl")
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        c = yaml.safe_load(f)
    s = c["systems"]["causal_filter"]
    from ..systems.base import make_client

    client = make_client({k: c[k] for k in ("base_url", "api_key_env", "timeout", "max_retries") if k in c})
    cfg = FilterConfig(pair_threshold=float(s["pair_threshold"]), top_k=int(s["top_k"]))
    n = dump(load_instances(args.instances)[: args.limit], SentenceEmbedder(s["embedder_model"]),
             LLMReconciler(client, c["model"]), cfg, args.out, skew=args.skew_hours)
    print(f"{n} reconciler calls written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
