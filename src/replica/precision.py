"""Precision filter before asking the user (plan step 6). No LLM.

The gate sends every concurrent entry pair that survives pairing to the user.
With partition_len=0 the injected conflict is the only concurrent pair, so the
benchmark cannot produce a false alarm. partition_len=k writes k unrelated
sessions per device inside the partition, which is what a real offline window
looks like, and those create concurrent pairs that are not conflicts.

Two steps:
  dump     rerun gate + pairing with reconciler=None and save every would-be
           ask (pending decision) with the sentences the user would be shown
  analyze  apply the precision rule (same key, value differs after
           normalization) and report flag precision, recall and asks per
           instance, per 1,000 writes, before and after

    python -m src.replica.precision dump --embedder <path or name>
    python -m src.replica.precision analyze

The rule reads only the shown sentences. Benchmark labels are used only to
mark which ask is the real conflict, after the filter has run.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from ..injector import inject
from .baselines import device_clock
from .reconcile import FilterConfig, SentenceEmbedder, run_filter, values
from .replay import load_instances, replay

ROOT = Path(__file__).resolve().parents[2]
DATA = {"factconsolidation": ROOT / "data/factconsolidation_instances.jsonl",
        "longmemeval": ROOT / "data/longmemeval_instances.jsonl"}
DUMP = ROOT / "results/precision_asks.jsonl"
OUT = ROOT / "results/precision_filter.json"
PLENS = (0, 2, 4, 6)


def dump(embedder_name: str, skew: float = 168.0, seed: int = 20260921,
         plens=PLENS, out: Path = DUMP) -> None:
    emb = SentenceEmbedder(embedder_name, cache=True)
    cfg = FilterConfig()        # the deployed settings: pair_threshold 0.6, value ranking on
    with open(out, "w", encoding="utf-8") as f:
        for ds, path in DATA.items():
            for inst in load_instances(str(path)):
                fm = "per_instance" if len(inst.pairs) == 1 else "within_instance"
                for plen in plens:
                    inj = inject(inst, concurrent_frac=1.0, seed=seed, serial_mode="stripped",
                                 frac_mode=fm, partition_len=plen)
                    clock, _ = device_clock(inst, skew, 0)
                    res = replay(inj, clock=clock)
                    rep = run_filter(res, emb, None, None, cfg, write_back=True)
                    ids = {res.entry_by_event[w.event_id].entry_id: w.role_in_conflict
                           for w in res.writes if w.pair_id}
                    asks = [d for d in res.replicas["A"].decisions() if d["stage"] == "llm"]
                    f.write(json.dumps({
                        "dataset": ds, "instance": inst.instance_id, "plen": plen,
                        "n_entries": rep.n_entries, "n_concurrent": rep.n_concurrent,
                        "target": inst.pairs[0].target,
                        "asks": [{"real": d["a"] in ids and d["b"] in ids,
                                  "sent_a": d["sent_a"], "sent_b": d["sent_b"],
                                  "shown_a": d["shown_a"], "shown_b": d["shown_b"]} for d in asks],
                    }, ensure_ascii=False) + "\n")
                print(f"[precision] {ds} {inst.instance_id}", flush=True)


# --------------------------------------------------------------------------
# the rule
# --------------------------------------------------------------------------

_NUM = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
_NUM |= {"twice": "2", "once": "1", "half": "0.5", "a couple": "2"}
_STOP = frozenset(
    "the a an i my me to of and in on for it is was that this with have has had so but be at as "
    "you your can do what how im ive i'm i've just about would like some by way also already now been "
    "really we our from not are if or any get got far am were will its it's there their they them "
    "he she his her who which when where while than then too very much more most any all one's "
    "thing things lot lately recently actually currently still".split())


def norm_tokens(s: str) -> list[str]:
    s = s.lower().replace("a couple", "a_couple")
    toks = re.findall(r"[a-z0-9_']+(?:[.:,][0-9]+)*", s)
    out = []
    for t in toks:
        t = t.replace("a_couple", "a couple").strip("'")
        t = _NUM.get(t, t).replace(",", "")
        if t and t not in _STOP:
            out.append(t)
    return out


def norm_values(s: str) -> set[str]:
    return {_NUM.get(v, v).replace(",", "") for v in values(s)}


def same_key_value_differs(s: str, t: str, key_t: float) -> bool:
    """Same key: topic words overlap (Jaccard >= key_t, at least 2 shared).
    Value differs: the normalized words differ (number words become digits,
    filler words dropped), so a restatement of the same fact is not an ask."""
    x, y = set(norm_tokens(s)), set(norm_tokens(t))
    shared = x & y
    if len(shared) < 2 or len(shared) / len(x | y) < key_t:
        return False
    # Numbers are already normalized into the tokens ("two" == "2"). Comparing
    # numbers alone fails when the key itself carries one (AP1000, Windows
    # Server 2008): same number on both sides, different value.
    return x != y


# Small talk the user would never need to resolve. Added after reading the
# LongMemEval false alarms at partition_len=6 (post hoc), so it is checked on a
# second partition seed: python -m src.replica.precision dump --seed 7 --plens 6
_CHATTER = frozenset(
    "thanks thank tips tip great good idea plan helpful help sounds sound sure ok okay "
    "awesome perfect nice cool love glad appreciate definitely yes yeah wow interesting "
    "think'll i'll let's try start go well".split())


def content_tokens(s: str) -> set[str]:
    return {t for t in norm_tokens(s) if t not in _CHATTER}


def keep_ask(ask: dict, key_t: float, mode: str) -> bool:
    if mode == "none":
        return True
    if mode == "numeric_only":          # the existing value_diff signal
        a, b = values(ask["sent_a"]), values(ask["sent_b"])
        return bool(a and b and a != b)
    xs, ys = ask["shown_a"].split(" | "), ask["shown_b"].split(" | ")
    if mode == "key_value_chatter":
        return any(len(content_tokens(s)) >= 3 and len(content_tokens(t)) >= 3
                   and same_key_value_differs(s, t, key_t) for s in xs for t in ys)
    return any(same_key_value_differs(s, t, key_t) for s in xs for t in ys)


def score(rows: list[dict], key_t: float, mode: str) -> dict:
    asks = kept = real_kept = real_total = writes = 0
    for r in rows:
        writes += r["n_entries"]
        for a in r["asks"]:
            asks += 1
            real_total += a["real"]
            if keep_ask(a, key_t, mode):
                kept += 1
                real_kept += a["real"]
    n = len(rows)
    return {"mode": mode, "key_t": key_t, "instances": n, "asks_before": asks, "asks_after": kept,
            "real_asks": real_total, "real_kept": real_kept,
            "precision_before": round(real_total / asks, 3) if asks else None,
            "precision_after": round(real_kept / kept, 3) if kept else None,
            "recall": round(real_kept / real_total, 3) if real_total else None,
            "asks_per_instance_after": round(kept / n, 2),
            "asks_per_1000_writes_before": round(1000 * asks / writes, 1),
            "asks_per_1000_writes_after": round(1000 * kept / writes, 1)}


def analyze(path: Path = DUMP, out: Path = OUT) -> None:
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    by = defaultdict(list)
    for r in rows:
        by[(r["dataset"], r["plen"])].append(r)
    table = []
    for (ds, plen), rs in sorted(by.items()):
        for mode, ts in (("none", [0.0]), ("numeric_only", [0.0]),
                         ("key_value", [0.15, 0.2, 0.3]), ("key_value_chatter", [0.1, 0.15, 0.2])):
            for t in ts:
                table.append({"dataset": ds, "plen": plen} | score(rs, t, mode))
    out.write_text(json.dumps({"table": table}, indent=1))
    print(f"{'dataset':18s}{'plen':>5s}{'mode':>14s}{'key_t':>6s}{'asks':>6s}{'kept':>6s}"
          f"{'prec0':>7s}{'prec1':>7s}{'recall':>7s}{'/1kw0':>7s}{'/1kw1':>7s}")
    for r in table:
        print(f"{r['dataset']:18s}{r['plen']:5d}{r['mode']:>14s}{r['key_t']:6.2f}{r['asks_before']:6d}"
              f"{r['asks_after']:6d}{r['precision_before'] or 0:7.2f}{r['precision_after'] or 0:7.2f}"
              f"{r['recall'] or 0:7.2f}{r['asks_per_1000_writes_before']:7.1f}"
              f"{r['asks_per_1000_writes_after']:7.1f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dump", "analyze"])
    ap.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--seed", type=int, default=20260921)
    ap.add_argument("--plens", default=",".join(map(str, PLENS)))
    a = ap.parse_args(argv)
    suffix = "" if a.seed == 20260921 else f"_seed{a.seed}"
    dump_p = ROOT / f"results/precision_asks{suffix}.jsonl"
    out_p = ROOT / f"results/precision_filter{suffix}.json"
    if a.cmd == "dump":
        dump(a.embedder, seed=a.seed, plens=tuple(int(x) for x in a.plens.split(",")), out=dump_p)
    else:
        analyze(dump_p, out_p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
