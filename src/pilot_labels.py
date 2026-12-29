"""Blind labeling export and the preregistered analysis.

  python -m src.pilot_labels export    # writes labels_blind.csv and labels_key.csv
  (fill the label column in labels_blind.csv: current, stale, both, other)
  python -m src.pilot_labels analyze   # joins with the key, runs the tests

The blind sheet has no condition column, and rows are shuffled. For instances
whose target is "old" or "both", "current" means the answer matches gold.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter

from scipy.stats import binomtest

from .pilot_conditions import CONDITIONS
from .pilot_run import load_jsonl

LABELS = {"current", "stale", "both", "other"}
PRIMARY = ("unsplit", "split_nodates")
SECONDARY = [("unsplit", "split_dates"), ("split_dates", "split_nodates")]
PASS_DROP_POINTS = 15.0
PASS_ALPHA = 0.05


def latest_successful(rows: list[dict]) -> dict[tuple, dict]:
    out = {}
    for r in rows:
        if not r.get("error"):
            out[(r["question_id"], r["condition"])] = r
    return out


def export(args) -> None:
    rows = load_jsonl(args.outputs)
    errors = {(r["question_id"], r["condition"]) for r in rows if r.get("error")}
    ok = latest_successful(rows)
    unresolved = errors - set(ok)
    if unresolved:
        raise SystemExit(f"{len(unresolved)} keys have only failed rows. Rerun pilot_run first.")

    qids = sorted({q for q, _ in ok})
    missing = [(q, c) for q in qids for c in CONDITIONS if (q, c) not in ok]
    if missing:
        raise SystemExit(f"{len(missing)} (question, condition) rows missing, e.g. {missing[:3]}")

    items = [ok[(q, c)] for q in qids for c in CONDITIONS]
    random.Random(args.seed).shuffle(items)

    with open(args.blind, "w", newline="", encoding="utf-8") as fb, \
         open(args.key, "w", newline="", encoding="utf-8") as fk:
        wb, wk = csv.writer(fb), csv.writer(fk)
        wb.writerow(["row_id", "question", "gold", "target", "answer", "label"])
        wk.writerow(["row_id", "question_id", "condition"])
        for i, r in enumerate(items):
            wb.writerow([i, r["question"], r["gold"], r["target"], r["answer"], ""])
            wk.writerow([i, r["question_id"], r["condition"]])
    print(f"[labels] {len(items)} rows ({len(qids)} instances) -> {args.blind}; key -> {args.key}")


def mcnemar(correct: dict, a: str, b: str, qids: list[str]) -> dict:
    """b_ = correct in a, wrong in b; c_ = wrong in a, correct in b. Exact two-sided."""
    b_ = sum(correct[(q, a)] and not correct[(q, b)] for q in qids)
    c_ = sum(not correct[(q, a)] and correct[(q, b)] for q in qids)
    p = float(binomtest(b_, b_ + c_, 0.5).pvalue) if b_ + c_ > 0 else 1.0
    acc_a = 100 * sum(correct[(q, a)] for q in qids) / len(qids)
    acc_b = 100 * sum(correct[(q, b)] for q in qids) / len(qids)
    return {"from": a, "to": b, "n_pairs": len(qids), "acc_from": acc_a, "acc_to": acc_b,
            "drop_points": acc_a - acc_b, "b": b_, "c": c_, "p": p}


def analyze(args) -> None:
    with open(args.key, encoding="utf-8") as f:
        key = {r["row_id"]: r for r in csv.DictReader(f)}
    with open(args.blind, encoding="utf-8") as f:
        blind = list(csv.DictReader(f))

    bad = [r["row_id"] for r in blind if r["label"].strip().lower() not in LABELS]
    if bad:
        raise SystemExit(f"{len(bad)} rows unlabeled or with an invalid label, e.g. {bad[:5]}")

    label = {(key[r["row_id"]]["question_id"], key[r["row_id"]]["condition"]):
             r["label"].strip().lower() for r in blind}
    qids = sorted({q for q, _ in label})
    assert all((q, c) in label for q in qids for c in CONDITIONS), "incomplete triples"

    correct = {k: v == "current" for k, v in label.items()}
    per_cond = {}
    for c in CONDITIONS:
        counts = Counter(label[(q, c)] for q in qids)
        n = len(qids)
        per_cond[c] = {"n": n, "counts": dict(counts),
                       "accuracy": 100 * counts["current"] / n,
                       "stale_rate": 100 * (counts["stale"] + counts["both"]) / n}

    primary = mcnemar(correct, *PRIMARY, qids)
    secondary = [mcnemar(correct, a, b, qids) for a, b in SECONDARY]
    passed = bool(primary["drop_points"] >= PASS_DROP_POINTS and primary["p"] < PASS_ALPHA)

    for c, s in per_cond.items():
        print(f"{c:14s} acc {s['accuracy']:5.1f}  stale {s['stale_rate']:5.1f}  {s['counts']}")
    for name, t in [("PRIMARY", primary)] + [("secondary", t) for t in secondary]:
        print(f"{name:9s} {t['from']} -> {t['to']}: drop {t['drop_points']:+.1f} pts, "
              f"b={t['b']} c={t['c']} p={t['p']:.4f}")
    print(f"Pass rule (drop >= {PASS_DROP_POINTS} and p < {PASS_ALPHA}): "
          f"{'PASS' if passed else 'FAIL'}")

    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump({"per_condition": per_cond, "primary": primary, "secondary": secondary,
                   "passed": passed}, f, indent=2)
    print(f"[labels] summary -> {args.summary}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "analyze"])
    ap.add_argument("--outputs", default="results/pilot_outputs.jsonl")
    ap.add_argument("--blind", default="results/labels_blind.csv")
    ap.add_argument("--key", default="results/labels_key.csv")
    ap.add_argument("--summary", default="results/pilot_v2_summary.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    export(args) if args.cmd == "export" else analyze(args)


if __name__ == "__main__":
    main()
