"""Does a larger model fix the reconciler on true concurrency? (plan step 9)

Reruns only the reconciler decision of the frozen filter (src/replica/reconcile.py,
default FilterConfig) on every concurrent conflict, with the same injector seed,
serial mode and 168 h device clock skew as results/fc_causal_filter_168h.jsonl and
results/causal_filter_v3_168h.jsonl. No reader call, so a bigger model is cheap
to test: about one short call per conflict.

The question it answers: is the 7B model's failure (old real-world fact on
FactConsolidation, first note on LongMemEval) a model-size problem or a
missing-information problem? If a larger model still picks a side on pairs
whose text carries no order evidence, and still shows the same biases, the
failure is the information, not the model.

    python -m src.replica.reconciler_scale --model qwen2.5:14b-instruct
    python -m src.replica.reconciler_scale --summary   # tables for every model run so far

Resumable: rows already in the output file are skipped.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = {"factconsolidation": ROOT / "data/factconsolidation_instances.jsonl",
        "longmemeval": ROOT / "data/longmemeval_instances.jsonl"}
OLD_7B = {"factconsolidation": ROOT / "results/fc_causal_filter_168h.jsonl",
          "longmemeval": ROOT / "results/causal_filter_v3_168h.jsonl"}
SEED, SKEW = 20260921, 168.0
SURVIVOR = {"new_current": "new", "new_clock": "new", "old_current": "old", "old_clock": "old",
            "both_true": "both", "unresolved": "both", "missed": "both"}


def out_path(model: str) -> Path:
    return ROOT / f"results/reconciler_scale_{model.replace(':', '_').replace('/', '_')}.jsonl"


def run(model: str, cfg_path: str, limit: int | None) -> None:
    import yaml

    from ..injector import inject
    from ..systems.base import make_client
    from .baselines import device_clock
    from .reconcile import FilterConfig, LLMReconciler, SentenceEmbedder, run_filter, trace_conflicts
    from .replay import load_instances, replay

    c = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    client = make_client({k: c[k] for k in ("base_url", "api_key_env", "timeout", "max_retries") if k in c})
    rec = LLMReconciler(client, model)
    s = c["systems"]["causal_filter"]
    emb = SentenceEmbedder(s.get("embedder_model", "sentence-transformers/all-MiniLM-L6-v2"), cache=True)
    cfg = FilterConfig(pair_threshold=float(s["pair_threshold"]), top_k=int(s["top_k"]))

    # Preflight: one real call, so a wrong model name or a stopped Ollama fails
    # loudly here instead of being recorded as UNCLEAR on every conflict.
    try:
        r = client.chat.completions.create(model=model, max_tokens=4, temperature=0.0,
                                           messages=[{"role": "user", "content": "Reply with: ok"}])
        print(f"preflight ok: {model} replied {r.choices[0].message.content!r}", flush=True)
    except Exception as e:
        raise SystemExit(f"preflight failed for model {model!r}: {type(e).__name__}: {e}\n"
                         "Check `ollama list` for the exact model name and that Ollama is running.")

    out = out_path(model)
    done = set()
    if out.exists():
        rows = [json.loads(l) for l in open(out, encoding="utf-8") if l.strip()]
        good = [r for r in rows if not r.get("llm_errors")]
        if len(good) < len(rows):      # drop rows whose model call failed, so they rerun
            with open(out, "w", encoding="utf-8") as f:
                f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in good)
            print(f"dropped {len(rows) - len(good)} rows with failed model calls", flush=True)
        done = {r["pair_id"] for r in good}
        print(f"{len(done)} results already present, resuming", flush=True)
    with open(out, "a", encoding="utf-8") as f:
        for ds, path in DATA.items():
            for inst in load_instances(str(path))[:limit]:
                p = inst.pairs[0]
                if p.pair_id in done:
                    continue
                inj = inject(inst, concurrent_frac=1.0, seed=SEED, serial_mode="stripped",
                             frac_mode="per_instance" if len(inst.pairs) == 1 else "within_instance")
                clock, _ = device_clock(inst, SKEW, 0)
                res = replay(inj, clock=clock)
                rep = run_filter(res, emb, None, rec, cfg)
                decisions = res.replicas["A"].decisions()
                truth = trace_conflicts(res, rep, decisions).get(p.pair_id, {})
                roles = {res.entry_by_event[w.event_id].entry_id: w.role_in_conflict
                         for w in res.writes if w.pair_id}
                real = [d for d in decisions if d["a"] in roles and d["b"] in roles]
                f.write(json.dumps({
                    "dataset": ds, "instance_id": inst.instance_id, "pair_id": p.pair_id,
                    "target": p.target, "same_day": p.same_day, "model": model,
                    "relation": truth.get("relation"), "outcome": truth.get("outcome"),
                    "verdict": truth.get("verdict"),
                    "new_shown_as": ("A" if roles[real[0]["a"]] == "new" else "B") if real else None,
                    "shown_a": truth.get("shown_a"), "shown_b": truth.get("shown_b"),
                    "n_llm": rep.n_llm, "llm_errors": rep.n_llm_errors,
                }, ensure_ascii=False) + "\n")
                f.flush()
                print(f"{ds} {inst.instance_id} {truth.get('outcome')} {truth.get('verdict')}", flush=True)
                if rep.n_llm_errors:
                    raise SystemExit(f"model call failed on {inst.instance_id}; stopping. "
                                     "Rerun after fixing; failed rows are dropped on resume.")


def load_old_7b(ds: str) -> list[dict]:
    rows = []
    for l in open(OLD_7B[ds], encoding="utf-8"):
        r = json.loads(l)
        if r["pair_label"] != "concurrent":
            continue
        cf = r["memory_meta"]["conflict"]
        rows.append({"dataset": ds, "pair_id": r["pair_id"], "target": r["target"],
                     "outcome": cf["outcome"], "verdict": cf.get("verdict"), "new_shown_as": None})
    return rows


def table(rows: list[dict]) -> dict:
    n = len(rows)
    surv = [SURVIVOR.get(r["outcome"], "both") for r in rows]
    right = sum(s == r["target"] for s, r in zip(surv, rows))
    wrong = sum(s in ("new", "old") and s != r["target"] for s, r in zip(surv, rows))
    out = {"n": n, "right": right, "wrong": wrong, "left_both": n - right - wrong,
           "right_pct": round(100 * right / n, 1) if n else None,
           "wrong_pct": round(100 * wrong / n, 1) if n else None,
           "outcomes": dict(Counter(r["outcome"] for r in rows)),
           "verdicts": dict(Counter(r["verdict"] for r in rows))}
    pos = [r for r in rows if r.get("new_shown_as") and r["verdict"] in ("A", "B")]
    if pos:
        out["picks_note_A"] = f"{sum(r['verdict'] == 'A' for r in pos)}/{len(pos)}"
        out["picks_new_when_new_is_A"] = (
            f"{sum(r['verdict'] == 'A' for r in pos if r['new_shown_as'] == 'A')}/"
            f"{sum(r['new_shown_as'] == 'A' for r in pos)}")
        out["picks_new_when_new_is_B"] = (
            f"{sum(r['verdict'] == 'B' for r in pos if r['new_shown_as'] == 'B')}/"
            f"{sum(r['new_shown_as'] == 'B' for r in pos)}")
    return out


def summary() -> None:
    res = {}
    for ds in DATA:
        res[f"{ds}|qwen-pilot (7B, original run)"] = table(load_old_7b(ds))
    for p in sorted(ROOT.glob("results/reconciler_scale_*.jsonl")):
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        for ds in DATA:
            rs = [r for r in rows if r["dataset"] == ds]
            if rs:
                res[f"{ds}|{rs[0]['model']}"] = table(rs)
    out = ROOT / "results/reconciler_scale_summary.json"
    out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k:55s} n={v['n']:3d} right={v['right_pct']:5.1f}% wrong={v['wrong_pct']:5.1f}% "
              f"both/missed={v['left_both']:3d}  {v.get('picks_note_A', '')}")
        print("   outcomes", v["outcomes"])
    print(f"written to {out}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="Ollama model name, e.g. qwen2.5:14b-instruct")
    ap.add_argument("--config", default=str(ROOT / "configs/backend_ollama.yaml"))
    ap.add_argument("--limit", type=int, default=None, help="first N instances per dataset (smoke test)")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args(argv)
    if a.summary:
        summary()
    else:
        if not a.model:
            ap.error("--model is required unless --summary")
        run(a.model, a.config, a.limit)
        summary()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
