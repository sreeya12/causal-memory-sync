"""Stale reassertion: an offline device re-saves an old fact after it was updated.

The case
--------
Two devices share memory. The old fact ("goaltender plays ice hockey") is
written and synced to both. Then device S goes offline. While it is offline:

  1. the user tells the other device, F, the new fact. F had seen the old
     fact, so the new write is causally after it.
  2. S keeps working: it writes k unrelated entries, then re-extracts the old
     fact from an old chat and saves it again, delay_h hours after step 1.

Then the devices sync. The reassertion is concurrent with the new fact
(neither device saw the other's write) and carries the later wall time, so:

  wall_lww     keeps the reassertion unless clock skew happens to reverse it
  loro_lww     keeps the reassertion when S made more writes (higher Lamport)
  causal_lww   hides the old fact (the new write happened after it), but the
               reassertion is concurrent with the new fact, so clocks decide
               and it usually wins

What is different about a reassertion is where it came from. The new write
superseded the old fact, and the reassertion repeats that same superseded
source. Two checks use that:

  causal_prov  causal_lww, then hide a surviving entry whose source session
               (event_id) is the source of an entry already superseded
  causal_text  the same, but matching on normalized text instead of source

The genuine revert control ("--variant revert") has the identical causal
structure, but the user really did go back to the old value on S, so the
right answer is the old fact. Its entry has the same text and a new source.
causal_text cannot tell the two apart; causal_prov can, as long as entries
record their source.

causal_lww, causal_prov and causal_text were designed after the
LongMemEval and FactConsolidation results were in. They are post hoc and
must be reported that way.

Keys are oracle keys (pair_id), as in src/replica/baselines.py. Only pairs
whose question targets the new fact, and that are not same-day, are used.

Survival table (no model):
  python -m src.replica.reassert --instances data/factconsolidation_instances.jsonl \
      --out results/reassert_survival_fc.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from ..schema import Instance
from .baselines import causal_keep, parse_date
from .loro_replica import MemoryEntry, MemoryReplica, wall_clock_lww
from .replay import load_instances

PEERS = {"A": 1, "B": 2}
POLICIES = ("loro_lww", "wall_lww", "keep_both", "causal_lww", "causal_prov", "causal_text")
VARIANTS = ("reassert", "revert")
REVERT_SUFFIX = "~revert"


@dataclass
class History:
    instance_id: str
    pair_id: str
    variant: str
    stale_device: str
    reps: dict[str, MemoryReplica]
    old: MemoryEntry
    new: MemoryEntry
    again: MemoryEntry            # the reassertion (or the genuine revert)
    partition: list[MemoryEntry] = field(default_factory=list)


def _hours(d: datetime | None, origin: datetime, fallback: float) -> float:
    return (d - origin).total_seconds() / 3600 if d is not None else fallback


def build(inst: Instance, *, partition_len: int = 0, skew_hours: float = 0.0,
          delay_h: float = 24.0, variant: str = "reassert", seed: int = 0) -> History:
    """Write one instance's history into two Loro replicas.

    Prefix: every event except the new fact and the k partition distractors,
    in date order, each on a random device, fully synced after each write.
    Partition: F writes the new fact; S writes k distractors and then the
    old fact again, delay_h hours after the new fact. Final sync.
    """
    if variant not in VARIANTS:
        raise ValueError(variant)
    if len(inst.pairs) != 1:
        raise ValueError("one conflict pair per instance expected")
    pair = inst.pairs[0]
    rng = random.Random(f"reassert|{seed}|{inst.instance_id}")
    S = rng.choice(("A", "B"))
    F = "B" if S == "A" else "A"
    crng = random.Random(f"clock|{seed}|{inst.instance_id}")
    offset = {r: crng.uniform(-skew_hours, skew_hours) for r in ("A", "B")}

    dates = {e.event_id: parse_date(e.serial) for e in inst.events}
    known = [d for d in dates.values() if d is not None]
    origin = min(known) if known else datetime(2000, 1, 1)
    order = sorted(range(len(inst.events)),
                   key=lambda i: (dates[inst.events[i].event_id] or datetime.max, i))
    events = [inst.events[i] for i in order]

    distractors = [e for e in events if e.event_id not in (pair.old_event_id, pair.new_event_id)]
    moved = set(e.event_id for e in rng.sample(distractors, min(partition_len, len(distractors))))

    reps = {r: MemoryReplica(r, PEERS[r]) for r in ("A", "B")}

    def sync() -> None:
        reps["A"].pull_from(reps["B"])
        reps["B"].pull_from(reps["A"])

    def wall(dev: str, t: float) -> float:
        return t + offset[dev]

    old_entry = None
    for step, e in enumerate(events):
        if e.event_id == pair.new_event_id or e.event_id in moved:
            continue
        dev = rng.choice(("A", "B"))
        t = _hours(dates[e.event_id], origin, float(step))
        ent = reps[dev].write_event(e, wall_ts=wall(dev, t), slot=pair.pair_id
                                    if e.event_id == pair.old_event_id else None)
        if e.event_id == pair.old_event_id:
            old_entry = ent
        sync()
    assert old_entry is not None

    new_ev = inst.event(pair.new_event_id)
    t_new = _hours(dates[new_ev.event_id], origin, float(len(events)))
    new_entry = reps[F].write_event(new_ev, wall_ts=wall(F, t_new), slot=pair.pair_id)

    part = []
    for i, e in enumerate(e for e in events if e.event_id in moved):
        part.append(reps[S].write_event(e, wall_ts=wall(S, t_new + 0.1 * (i + 1))))

    old_ev = inst.event(pair.old_event_id)
    source = old_ev.event_id if variant == "reassert" else old_ev.event_id + REVERT_SUFFIX
    again = reps[S].write(old_ev.render(show_serial=False), wall_ts=wall(S, t_new + delay_h),
                          slot=pair.pair_id, event_id=source)
    sync()
    if reps["A"].state() != reps["B"].state():
        raise RuntimeError("replicas did not converge")
    return History(inst.instance_id, pair.pair_id, variant, S, reps, old_entry, new_entry, again, part)


# --------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", s)).strip().lower()


def resolve(h: History, policy: str) -> tuple[list[MemoryEntry], bool]:
    """Entries kept for the pair's key after sync, and whether the answer is flagged uncertain."""
    hub = h.reps["A"]
    slot = h.pair_id
    cands = [e for e in hub.entries() if e.slot == slot]
    if policy == "keep_both":
        return cands, False
    if policy == "loro_lww":
        return [hub.slot_view()[slot]], False
    if policy == "wall_lww":
        return [wall_clock_lww(cands)[slot]], False

    if policy in ("causal_lww", "causal_prov"):
        # the same function the runner's causal_rule system uses
        kept, flagged = causal_keep(hub, cands, source_check=policy == "causal_prov")
        return [kept], flagged
    superseded = [e for e in cands if any(hub.relation(e, o) == "before" for o in cands)]
    live = [e for e in cands if e not in superseded]
    if policy == "causal_text":
        txt = {_norm(e.text) for e in superseded}
        live = [e for e in live if _norm(e.text) not in txt] or live
    elif policy != "causal_lww":
        raise ValueError(policy)
    if len(live) == 1:
        return live, False
    return [wall_clock_lww(live)[slot]], True


def survivor(h: History, kept: list[MemoryEntry]) -> str:
    role = {h.old.entry_id: "old", h.again.entry_id: "old", h.new.entry_id: "new"}
    got = {role[e.entry_id] for e in kept if e.entry_id in role}
    return "both" if got == {"old", "new"} else (next(iter(got)) if got else "none")


# --------------------------------------------------------------------------
# CLI: survival table
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--partition-lens", default="0,2,4,6")
    ap.add_argument("--skews", default="0,24,168,720")
    ap.add_argument("--delays", default="1,24,168", help="hours between the new fact and the reassertion")
    ap.add_argument("--variants", default="reassert,revert")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/reassert_survival.json")
    args = ap.parse_args(argv)

    instances = [i for i in load_instances(args.instances)
                 if len(i.pairs) == 1 and i.pairs[0].target == "new" and not i.pairs[0].same_day]
    plens = [int(x) for x in args.partition_lens.split(",")]
    skews = [float(x) for x in args.skews.split(",")]
    delays = [float(x) for x in args.delays.split(",")]
    variants = [v.strip() for v in args.variants.split(",")]

    rows = []
    for inst in instances:
        for var in variants:
            for plen in plens:
                for skew in skews:
                    for delay in delays:
                        h = build(inst, partition_len=plen, skew_hours=skew, delay_h=delay,
                                  variant=var, seed=args.seed)
                        hub = h.reps["A"]
                        rel = (hub.relation(h.old, h.new), hub.relation(h.old, h.again),
                               hub.relation(h.again, h.new))
                        if rel != ("before", "before", "concurrent"):
                            raise RuntimeError(f"{inst.instance_id}: unexpected causal structure {rel}")
                        target = "new" if var == "reassert" else "old"
                        for pol in POLICIES:
                            kept, flagged = resolve(h, pol)
                            s = survivor(h, kept)
                            rows.append({
                                "instance_id": inst.instance_id, "variant": var, "policy": pol,
                                "partition_len": plen, "skew_hours": skew, "delay_h": delay,
                                "stale_device": h.stale_device, "survivor": s, "target": target,
                                "correct": None if s == "both" else s == target,
                                "flagged": flagged,
                            })

    table = defaultdict(lambda: defaultdict(int))
    for r in rows:
        t = table[(r["variant"], r["policy"], r["partition_len"], r["skew_hours"], r["delay_h"])]
        t["n"] += 1
        t["right"] += r["correct"] is True
        t["wrong"] += r["correct"] is False
        t["reader"] += r["correct"] is None
        t["flagged"] += r["flagged"]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"n_instances": len(instances), "rows": rows, "table": [
            {"variant": k[0], "policy": k[1], "partition_len": k[2], "skew_hours": k[3],
             "delay_h": k[4], **v} for k, v in table.items()]}, f, indent=1)
    print(f"{len(instances)} instances, {len(rows)} rows, written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
