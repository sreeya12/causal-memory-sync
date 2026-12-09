"""Simulated-user clarification arm (plan step 4). No model calls.

On every truly concurrent conflict the gate flags, the system asks the user.
An oracle user answers with the current value (the pair's target). With
probability `nonresponse` the user does not answer; the system then falls back
either to abstaining (keep both, flagged, reader told it is unresolved) or to
the causal rule's clock pick. With probability `user_error` an answering user
picks the wrong side (sensitivity check on the oracle assumption).

One ask per concurrent entry pair that survived pairing, which is exactly where
the v1 filter made an LLM call (memory_meta.filter.n_llm). Ordered pairs are
settled by causal order and never asked. A concurrent conflict that pairing
missed (outcome "missed") gets no ask and falls back to the causal rule's pick.
False alarms need unrelated concurrent writes, which this benchmark setting does
not have (partition_len=0); see src/replica/precision.py for that.

Everything is scored at the memory level (which value survives), the same unit
as results/survival_v2_*.json, so the arm is comparable to the existing
policies without a reader run.

    python -m src.replica.ask_user            # writes results/ask_user_arm.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results"

DATASETS = {
    # dataset: (survival file, LLM reconciler run at 168 h skew)
    "factconsolidation": ("survival_v2_factconsolidation.json", "fc_causal_filter_168h.jsonl"),
    "longmemeval": ("survival_v2_longmemeval.json", "causal_filter_v3_168h.jsonl"),
}
SKEW = 168.0
OUTCOME_TO_SURVIVOR = {
    "new_current": "new", "new_clock": "new", "old_current": "old",
    "both_true": "both", "unresolved": "both", "missed": "both",
}


def classify(survivor: str, target: str) -> str:
    if survivor == "abstain":
        return "abstain"
    if survivor == target:
        return "right"
    if survivor == "both":
        return "both_left"      # both values left for the reader, no flag
    return "wrong"


def load(dataset: str):
    surv_f, llm_f = DATASETS[dataset]
    rows = json.load(open(RES / surv_f))["rows"]
    conc = [r for r in rows if r["label"] == "concurrent"]
    base = {}
    for r in conc:
        key = r["policy"] if r["skew_hours"] is None else f"{r['policy']}@{int(r['skew_hours'])}h"
        base.setdefault(key, {})[r["pair_id"]] = r
    llm = {}
    for line in open(RES / llm_f):
        r = json.loads(line)
        if r["pair_label"] != "concurrent":
            continue
        m = r["memory_meta"]
        llm[r["pair_id"]] = {
            "target": r["target"],
            "outcome": m["conflict"]["outcome"],
            "asked": m["conflict"]["outcome"] != "missed",
            "n_llm": m["filter"]["n_llm"],
        }
    return base, llm


def tally(results: list[str]) -> dict:
    c = Counter(results)
    n = len(results)
    out = {k: c.get(k, 0) for k in ("right", "abstain", "wrong", "both_left")}
    out["n"] = n
    out["right_pct"] = round(100 * out["right"] / n, 1)
    out["right_or_abstain_pct"] = round(100 * (out["right"] + out["abstain"]) / n, 1)
    out["wrong_pct"] = round(100 * out["wrong"] / n, 1)
    return out


def ask_arm(pairs, llm, rule, nonresponse, user_error, fallback, seed):
    rng = random.Random(seed)
    res, asks, answered = [], 0, 0
    for pid in pairs:
        t = llm[pid]["target"]
        if not llm[pid]["asked"]:                    # pairing missed: no ask
            res.append(classify(rule[pid]["survivor"], t))
            continue
        asks += 1
        if rng.random() < nonresponse:
            surv = "abstain" if fallback == "abstain" else rule[pid]["survivor"]
        else:
            answered += 1
            if rng.random() < user_error:
                surv = {"new": "old", "old": "new", "both": "new"}[t]
            else:
                surv = t
        res.append(classify(surv, t))
    return res, asks, answered


def run(dataset: str, n_seeds: int) -> dict:
    base, llm = load(dataset)
    rule = base[f"causal_rule@{int(SKEW)}h"]
    pairs = sorted(set(llm) & set(rule))
    assert len(pairs) == len(llm) == len(rule), (len(pairs), len(llm), len(rule))
    for pid in pairs:
        assert llm[pid]["target"] == rule[pid]["target"], pid

    table = []
    for pol in ["loro_lww", "wall_lww@0h", "wall_lww@168h", "wall_lww@720h", "causal_rule@168h", "keep_both"]:
        res = [classify(base[pol][p]["survivor"], base[pol][p]["target"]) for p in pairs]
        table.append({"policy": pol, "asks": 0, "model_calls": 0} | tally(res))
    res = [classify(OUTCOME_TO_SURVIVOR[llm[p]["outcome"]], llm[p]["target"]) for p in pairs]
    table.append({"policy": "llm_reconciler@168h", "asks": 0,
                  "model_calls": sum(llm[p]["n_llm"] for p in pairs)} | tally(res))

    for fallback in ("abstain", "clock"):
        for e in (0.0, 0.05):
            for nr in (0.0, 0.1, 0.2, 0.3):
                if fallback == "clock" and nr == 0.0:
                    continue
                runs = [ask_arm(pairs, llm, rule, nr, e, fallback, s) for s in range(n_seeds)]
                tallies = [tally(r[0]) for r in runs]
                row = {"policy": f"ask_user[nr={nr:.0%},err={e:.0%},fallback={fallback}]",
                       "nonresponse": nr, "user_error": e, "fallback": fallback,
                       "asks": runs[0][1], "model_calls": 0, "n": len(pairs)}
                for k in ("right_pct", "right_or_abstain_pct", "wrong_pct"):
                    v = sorted(t[k] for t in tallies)
                    row[k] = round(statistics.mean(v), 1)
                    row[k + "_95"] = [v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]]
                row["answered_mean"] = round(statistics.mean(r[2] for r in runs), 1)
                table.append(row)

    n_ask_pairs = sum(1 for p in pairs if llm[p]["asked"])
    asks = n_ask_pairs
    return {
        "dataset": dataset, "n_concurrent_pairs": len(pairs), "skew_hours": SKEW,
        "targets": dict(Counter(llm[p]["target"] for p in pairs)),
        "pairs_with_an_ask": n_ask_pairs, "pairs_missed_by_pairing": len(pairs) - n_ask_pairs,
        "asks_total": asks, "asks_per_concurrent_conflict": round(asks / len(pairs), 2),
        "llm_outcomes": dict(Counter(llm[p]["outcome"] for p in pairs)),
        "table": table,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--out", default=str(RES / "ask_user_arm.json"))
    a = ap.parse_args(argv)
    out = {"note": "memory-level survival on concurrent pairs; oracle user; seeds=%d" % a.seeds,
           "datasets": [run(d, a.seeds) for d in DATASETS]}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for d in out["datasets"]:
        print(f"\n== {d['dataset']}  n={d['n_concurrent_pairs']}  asks={d['asks_total']} "
              f"({d['asks_per_concurrent_conflict']}/conflict), missed={d['pairs_missed_by_pairing']}")
        print(f"{'policy':52s} {'right':>6s} {'r+abst':>7s} {'wrong':>6s} {'asks':>5s} {'calls':>5s}")
        for r in d["table"]:
            print(f"{r['policy']:52s} {r['right_pct']:6.1f} {r['right_or_abstain_pct']:7.1f} "
                  f"{r['wrong_pct']:6.1f} {r['asks']:5d} {r['model_calls']:5d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
