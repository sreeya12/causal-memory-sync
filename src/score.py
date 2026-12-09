"""Scoring and statistics.

Three deliberate choices here.

1. The paired design. Every condition is run on the same instances, so the
   comparison between conditions is paired. Use McNemar, not a two-sample
   proportion test, or the p value is wrong in the conservative direction.

2. Clustered resampling. MemoryAgentBench packs many questions into eight
   contexts. A per-question confidence interval on that dataset is far too
   narrow. The bootstrap here resamples instances, not questions.

3. Abstention is reported separately. Under true concurrency the gold label
   assumes an order neither device could know, so a system that abstains is
   behaving correctly and scoring zero. Accuracy alone hides that.

4. The judge. LongMemEval's published numbers are GPT-4o judged. Pass the
   output of src/judge.py with --judgements and those labels replace string
   matching for every row they cover; each cell reports how many rows were
   judged, and rows the judge should have covered but did not are warned about.

5. Two filters on the gaps. Same-day pairs are dropped from both gaps, since
   their order is ambiguous even in the control. The headline is reported
   twice: on all pairs, and on pairs whose new fact carries no recency wording.
   Only the cue-free number can be credited to the version vectors rather than
   to the model reading "I now have" off the page.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import string
from collections import defaultdict

from .systems.base import ABSTAIN_TOKEN

_ARTICLES = {"a", "an", "the"}


def normalize(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\b(?:%s)\b" % "|".join(_ARTICLES), " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return " ".join(s.split())


def is_abstention(hyp: str) -> bool:
    # Underscores are punctuation to normalize(), so fold them first or the
    # literal abstention token stops matching itself.
    n = normalize((hyp or "").replace("_", " "))
    if ABSTAIN_TOKEN.lower().replace("_", " ") in n:
        return True
    return any(
        p in n
        for p in (
            "cannot determine", "cant determine", "unable to determine",
            "not enough information", "insufficient information",
            "cannot tell", "unclear which", "i dont know",
        )
    )


def substring_match(hyp: str, gold: str) -> bool:
    h, g = normalize(hyp), normalize(gold)
    if not g:
        return False
    return g in h or h in g


def score_record(rec: dict, judge_label: bool | None = None) -> dict:
    """judge_label, when given, replaces the string match for correctness."""
    hyp = rec.get("hypothesis") or ""
    abstained = is_abstention(hyp)
    if judge_label is None:
        correct = (not abstained) and substring_match(hyp, rec.get("gold_answer", ""))
        scored_by = "string"
    else:
        correct = (not abstained) and judge_label
        scored_by = "judge"
    return rec | {"abstained": abstained, "correct": bool(correct), "scored_by": scored_by}


def load_judgements(paths: list[str]) -> tuple[dict, set[str]]:
    """(key, hyp_hash) -> label, plus the set of judge models seen."""
    labels, models = {}, set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    j = json.loads(line)
                    labels[(j["key"], j["hyp_hash"])] = bool(j["label"])
                    models.add(j["model"])
    return labels, models


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def cluster_bootstrap(records: list[dict], key: str = "correct", n: int = 2000, seed: int = 7):
    """Resample instances with replacement. Returns (mean, lo, hi) at 95 percent."""
    by_inst = defaultdict(list)
    for r in records:
        by_inst[r["instance_id"]].append(bool(r[key]))
    insts = list(by_inst)
    if not insts:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    point = sum(sum(v) for v in by_inst.values()) / sum(len(v) for v in by_inst.values())
    means = []
    for _ in range(n):
        pick = [by_inst[rng.choice(insts)] for _ in insts]
        num = sum(sum(v) for v in pick)
        den = sum(len(v) for v in pick)
        means.append(num / den if den else 0.0)
    means.sort()
    return point, means[int(0.025 * n)], means[int(0.975 * n)]


def mcnemar(a: list[dict], b: list[dict]) -> dict:
    """Paired comparison keyed on (instance_id, question_id)."""
    ma = {(r["instance_id"], r["question_id"]): r["correct"] for r in a}
    mb = {(r["instance_id"], r["question_id"]): r["correct"] for r in b}
    shared = set(ma) & set(mb)
    b01 = sum(1 for k in shared if ma[k] and not mb[k])
    b10 = sum(1 for k in shared if not ma[k] and mb[k])
    n = b01 + b10
    if n == 0:
        return {"n_pairs": len(shared), "b01": 0, "b10": 0, "p": 1.0}
    # exact binomial two sided
    from math import comb

    k = min(b01, b10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n))
    return {"n_pairs": len(shared), "b01": b01, "b10": b10, "p": p}


# --------------------------------------------------------------------------

def cell_key(r: dict) -> tuple:
    return (r["dataset"], r["system"], r["concurrent_frac"], r["serial_mode"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--out", default="results/summary.json")
    ap.add_argument("--judgements", nargs="*", default=[],
                    help="output of src.judge; replaces string match where present")
    ap.add_argument("--judged-datasets", default="longmemeval",
                    help="datasets that should be judged; missing labels are warned about")
    args = ap.parse_args()

    from .judge import hyp_hash, needs_judge

    labels, models = load_judgements(args.judgements)
    if len(models) > 1:
        raise SystemExit(f"judgements come from more than one model: {sorted(models)}")
    judged_ds = {d.strip() for d in args.judged_datasets.split(",") if d.strip()}

    records = []
    missing = 0
    for path in args.results:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    label = labels.get((rec.get("key"), hyp_hash(rec.get("hypothesis"))))
                    if label is None and needs_judge(rec, judged_ds):
                        missing += 1
                    records.append(score_record(rec, label))

    if missing:
        print(f"WARNING: {missing} {'/'.join(sorted(judged_ds))} results have no judge label and "
              "fall back to string match. They are not comparable to published numbers. "
              "Run python -m src.judge on the results first.\n")
    if models:
        print(f"judge: {next(iter(models))}\n")

    cells = defaultdict(list)
    for r in records:
        cells[cell_key(r)].append(r)

    summary = []
    print(f"{'dataset':<18}{'system':<10}{'frac':>6}{'serials':>11}"
          f"{'n':>6}{'acc':>8}{'95% CI':>18}{'abst':>8}{'acc|ans':>9}{'err':>6}{'judged':>8}")
    print("-" * 100)

    for k in sorted(cells):
        rs = cells[k]
        acc, lo, hi = cluster_bootstrap(rs, "correct")
        abst, _, _ = cluster_bootstrap(rs, "abstained")
        answered = [r for r in rs if not r["abstained"]]
        acc_ans = sum(r["correct"] for r in answered) / len(answered) if answered else 0.0
        errs = sum(1 for r in rs if r.get("error"))
        n_inst = len(set(r["instance_id"] for r in rs))
        n_judged = sum(r["scored_by"] == "judge" for r in rs)
        row = {
            "dataset": k[0], "system": k[1], "concurrent_frac": k[2], "serial_mode": k[3],
            "n_questions": len(rs), "n_instances": n_inst,
            "accuracy": acc, "ci_low": lo, "ci_high": hi,
            "abstention_rate": abst, "accuracy_on_answered": acc_ans, "errors": errs,
            "n_judged": n_judged,
        }
        summary.append(row)
        print(f"{k[0]:<18}{k[1]:<10}{k[2]:>6}{k[3]:>11}{len(rs):>6}"
              f"{acc:>8.3f}{f'[{lo:.3f},{hi:.3f}]':>18}{abst:>8.3f}{acc_ans:>9.3f}{errs:>6}"
              f"{n_judged:>8}")

    # the gaps that matter
    has_flags = all("new_has_order_cue" in r and "same_day" in r for r in records)
    if not has_flags:
        print("\nWARNING: some results predate the cue and same-day flags. Same-day pairs "
              "cannot be excluded and the cue-free headline is skipped. Re-run the loader "
              "and runner.")

    def not_same_day(r):
        return not r.get("same_day", False)

    def cue_free(r):
        return not_same_day(r) and not r.get("new_has_order_cue", False)

    comparisons = [
        ("layout: control vs split, serials preserved", "all", not_same_day,
         (0.0, "preserved"), (1.0, "preserved")),
        ("HEADLINE: serials preserved vs stripped, frac=1.0", "all", not_same_day,
         (1.0, "preserved"), (1.0, "stripped")),
    ]
    if has_flags:
        comparisons.append(
            ("HEADLINE: serials preserved vs stripped, frac=1.0", "cue_free", cue_free,
             (1.0, "preserved"), (1.0, "stripped")))

    print("\nGaps (paired, McNemar exact; same-day pairs excluded)")
    print("-" * 100)
    gaps = []
    for ds in sorted(set(r["dataset"] for r in records)):
        for sysname in sorted(set(r["system"] for r in records)):
            def cell(frac, mode):
                return [r for r in records
                        if r["dataset"] == ds and r["system"] == sysname
                        and r["concurrent_frac"] == frac and r["serial_mode"] == mode]

            for label, subset, keep, from_cell, to_cell in comparisons:
                a = [r for r in cell(*from_cell) if keep(r)]
                b = [r for r in cell(*to_cell) if keep(r)]
                if not a or not b:
                    continue
                acc_a = sum(r["correct"] for r in a) / len(a)
                acc_b = sum(r["correct"] for r in b) / len(b)
                st = mcnemar(a, b)
                n_same_day = sum(1 for r in cell(*to_cell) if not not_same_day(r))
                gaps.append({"dataset": ds, "system": sysname, "gap": label, "subset": subset,
                             "acc_from": acc_a, "acc_to": acc_b,
                             "delta_points": 100 * (acc_b - acc_a),
                             "excluded_same_day": n_same_day, **st})
                print(f"{ds:<18}{sysname:<10}{label:<48}{subset:>9}"
                      f"{100 * acc_a:>7.1f} -> {100 * acc_b:<6.1f} "
                      f"delta={100 * (acc_b - acc_a):>6.1f}pt  p={st['p']:.4f}  n={st['n_pairs']}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"cells": summary, "gaps": gaps,
                   "judge_model": next(iter(models)) if models else None,
                   "results_missing_judge": missing}, f, indent=2)
    print(f"\nwrote {args.out}")
    print("\nReference: at frac=1.0 with serials stripped, blind choice between two facts "
          "scores about 50 percent. Accuracy near 50 means no signal. Well above it means "
          "the model recovers order from wording. If the all-pairs headline holds up but "
          "the cue_free one falls toward 50, the wording was doing the work.")


if __name__ == "__main__":
    main()
