"""Resolution policies for the baselines, and an LLM-free survival table.

A policy decides which memory entries a device keeps after sync. The reader
LLM that answers questions is identical for every policy (see
src/systems/resolved_sys.py), so any accuracy difference comes from the
policy alone.

  wall_lww    per key, keep the entry with the latest device timestamp.
              What a cloud store that trusts device clocks does.
  loro_lww    per key, keep Loro's winner: higher Lamport time, then higher
              peer id. What a plain-Loro app does.
  keep_both   keep every entry. A CRDT multi-value register with no
              reconciliation: both facts survive and the reader must choose.
  causal_rule the proposed system, version 2 (designed after the November
              results, so post hoc). Per key: hide every entry that causally
              happened before another entry for the same key; then hide a
              concurrent survivor whose source session is the source of an
              entry already hidden (a stale reassertion); if more than one
              entry is left, the latest device clock wins and the key is
              flagged uncertain. No model calls.

Keys are oracle keys: both facts of a conflict pair share the pair_id as
their slot. A real system would have to extract "user.city" from text and
would sometimes miss, so the LWW numbers are an upper bound.

Device clocks: an entry's wall time is its session's real date (when the
user said it) plus a per-device offset drawn uniformly from
[-skew_hours, +skew_hours], seeded by (seed, instance, device).

Survival table (no LLM):
  python -m src.replica.baselines --instances data/longmemeval_instances.jsonl \
      --fracs 0,1.0 --skews 0,24,168,720
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from ..injector import REPLICAS, InjectedInstance, Write, inject
from ..schema import Instance
from .loro_replica import MemoryEntry, wall_clock_lww
from .replay import Clock, ReplayResult, load_instances, replay

POLICIES = ("wall_lww", "loro_lww", "keep_both", "causal_rule")
CLOCK_POLICIES = ("wall_lww", "causal_rule")   # read device clocks, so they vary by skew
_DATE_FORMATS = ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d", "%Y-%m-%d %H:%M", "%Y-%m-%d")


def parse_date(s: str | None) -> datetime | None:
    # Same formats as src.pairing.parse_date; kept here so this module does
    # not import the pairing module's dataset helpers.
    if not s:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


def device_clock(instance: Instance, skew_hours: float, seed: int = 0) -> tuple[Clock, int]:
    """Wall clock per device. Returns (clock, n_events_without_a_date)."""
    dates = {e.event_id: parse_date(e.serial) for e in instance.events}
    known = [d for d in dates.values() if d is not None]
    origin = min(known) if known else datetime(2000, 1, 1)
    rng = random.Random(f"clock|{seed}|{instance.instance_id}")
    offset = {r: rng.uniform(-skew_hours, skew_hours) for r in REPLICAS}
    missing = sum(1 for d in dates.values() if d is None)

    def clock(w: Write, replica: str, step: int) -> float:
        d = dates.get(w.event_id)
        t = (d - origin).total_seconds() / 3600 if d is not None else float(step)
        return t + offset[replica]

    return clock, missing


@dataclass
class Resolved:
    policy: str
    kept: list[MemoryEntry]
    survivors: dict[str, str]          # pair_id -> "new" | "old" | "both" | "none"
    n_dropped: int = 0
    sync_bytes: int = 0
    extra: dict = field(default_factory=dict)


def causal_keep(hub, cands: list[MemoryEntry], source_check: bool = True) -> tuple[MemoryEntry, bool]:
    """The causal rule for one key: (kept entry, flagged uncertain)."""
    superseded = [e for e in cands if any(hub.relation(e, o) == "before" for o in cands)]
    live = [e for e in cands if e not in superseded]
    if source_check:
        src = {e.event_id for e in superseded}
        live = [e for e in live if e.event_id not in src] or live
    if len(live) == 1:
        return live[0], False
    return max(live, key=lambda e: (e.wall_ts, e.device)), True


def resolve(res: ReplayResult, policy: str) -> Resolved:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")
    hub = res.replicas["A"]
    entries = hub.entries()

    uncertain: list[str] = []
    if policy == "keep_both":
        kept = entries
    elif policy == "causal_rule":
        by_slot: dict[str, list[MemoryEntry]] = defaultdict(list)
        for e in entries:
            if e.slot is not None:
                by_slot[e.slot].append(e)
        win_ids = set()
        for slot, cands in by_slot.items():
            w, flag = causal_keep(hub, cands)
            win_ids.add(w.entry_id)
            if flag:
                uncertain.append(slot)
        kept = [e for e in entries if e.slot is None or e.entry_id in win_ids]
    else:
        winners = hub.slot_view() if policy == "loro_lww" else wall_clock_lww(entries)
        win_ids = {e.entry_id for e in winners.values()}
        kept = [e for e in entries if e.slot is None or e.entry_id in win_ids]

    role = {w.event_id: (w.pair_id, w.role_in_conflict) for w in res.writes if w.pair_id}
    found: dict[str, set[str]] = defaultdict(set)
    for e in kept:
        if e.event_id in role:
            pid, r = role[e.event_id]
            found[pid].add(r)
    pairs = {pid for pid, _ in role.values()}
    survivors = {}
    for pid in pairs:
        got = found.get(pid, set())
        survivors[pid] = "both" if got == {"old", "new"} else (next(iter(got)) if got else "none")
    return Resolved(policy, kept, survivors, len(entries) - len(kept), res.sync_bytes,
                    {"uncertain": sorted(uncertain)} if policy == "causal_rule" else {})


def correct(survivor: str, target: str) -> bool | None:
    """Right fact kept for the question? None when the reader must decide."""
    if survivor == "both":
        return None if target in ("new", "old") else True
    if target == "both":
        return False
    return survivor == target


# --------------------------------------------------------------------------
# CLI: survival table
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--fracs", default="0,1.0")
    ap.add_argument("--skews", default="0,24,168,720", help="device clock skew bounds, hours")
    ap.add_argument("--seed", type=int, default=20260921, help="injector seed; runner default")
    ap.add_argument("--clock-seed", type=int, default=0)
    ap.add_argument("--serial-mode", default="stripped",
                    help="must match the runner's --serial-modes: the injector seeds placement by it")
    ap.add_argument("--out", default="results/survival.json")
    args = ap.parse_args(argv)

    instances = load_instances(args.instances)
    fracs = [float(x) for x in args.fracs.split(",")]
    skews = [float(x) for x in args.skews.split(",")]

    rows = []
    undated = 0
    for inst in instances:
        fm = "per_instance" if len(inst.pairs) == 1 else "within_instance"
        targets = {p.pair_id: (p.target, p.same_day) for p in inst.pairs}
        for frac in fracs:
            inj: InjectedInstance = inject(inst, concurrent_frac=frac, seed=args.seed,
                                           serial_mode=args.serial_mode, frac_mode=fm)
            for skew in skews:
                clock, missing = device_clock(inst, skew, args.clock_seed)
                undated = max(undated, missing)
                res = replay(inj, clock=clock)
                for pol in POLICIES:
                    if pol not in CLOCK_POLICIES and skew != skews[0]:
                        continue  # only clock policies vary by skew
                    r = resolve(res, pol)
                    for pid, surv in r.survivors.items():
                        tgt, same_day = targets[pid]
                        rows.append({
                            "instance_id": inst.instance_id, "pair_id": pid, "policy": pol,
                            "frac": frac, "skew_hours": skew if pol in CLOCK_POLICIES else None,
                            "label": inj.pair_labels[pid], "target": tgt, "same_day": same_day,
                            "survivor": surv, "correct": correct(surv, tgt),
                        })

    table = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r["same_day"]:
            continue
        k = (r["policy"], r["frac"], r["skew_hours"])
        t = table[k]
        t["n"] += 1
        t[f"kept_{r['survivor']}"] += 1
        t["right"] += r["correct"] is True
        t["wrong"] += r["correct"] is False
        t["reader_decides"] += r["correct"] is None

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"rows": rows, "table": [
            {"policy": k[0], "frac": k[1], "skew_hours": k[2], **v} for k, v in table.items()
        ]}, f, indent=2)

    print("Same-day pairs excluded. 'right' = kept exactly the fact the question asks about.")
    print(f"{'policy':10} {'frac':>4} {'skew_h':>6} {'n':>4} {'new':>4} {'old':>4} {'both':>4} "
          f"{'right':>5} {'wrong':>5} {'reader':>6}")
    for (pol, frac, skew), t in sorted(table.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0)):
        print(f"{pol:10} {frac:>4} {'-' if skew is None else int(skew):>6} {t['n']:>4} "
              f"{t['kept_new']:>4} {t['kept_old']:>4} {t['kept_both']:>4} "
              f"{t['right']:>5} {t['wrong']:>5} {t['reader_decides']:>6}")
    if undated:
        print(f"note: up to {undated} events per instance had no parsable date; they use replay order")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
