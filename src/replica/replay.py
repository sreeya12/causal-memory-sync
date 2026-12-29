"""Replay an injector output into two Loro replicas.

The injector (src/injector.py) decides the causal structure: every write
carries a version vector saying how many writes from each replica it had
seen. This module rebuilds that history in Loro, one MemoryReplica per
device, and then checks the result two ways:

  relations   for every pair of distinct writes, Loro's causal relation
              (cmp_frontiers) equals the injector's vv_relation
  labels      for every conflict pair, the causal gate fires exactly when
              the injector labelled the pair "concurrent"

Schedule
--------
Unique writes are processed in order of vv sum, which is a valid causal
order because a dominating vv always has a strictly larger sum. Before
replica R makes write w, R must have seen exactly w.vv[S] writes from the
other replica S. If R has seen fewer, it pulls from S. Loro pulls are
all-or-nothing, so if S has already written past w.vv[S], an exact replay
would need a partial (range) export; the replay raises ReplayError rather
than silently producing a different history. The current injector syncs
fully between steps, so this never happens, and the check guards future
injector changes.

Usage (needs instances from src.loader):
  python -m src.replica.replay --instances data/longmemeval_instances.jsonl \
      --fracs 0,1.0 --out results/replay_report.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Callable

from ..injector import REPLICAS, InjectedInstance, Write, inject, vv_relation
from ..schema import ConflictPair, Event, Instance, Turn
from .loro_replica import MemoryEntry, MemoryReplica

PEERS = {"A": 1, "B": 2}

# injector vv_relation(u, v) -> MemoryReplica.relation(u, v)
_REL = {"a_dominates_b": "after", "b_dominates_a": "before", "concurrent": "concurrent"}


class ReplayError(RuntimeError):
    pass


@dataclass
class ReplayResult:
    instance_id: str
    replicas: dict[str, MemoryReplica]
    entry_by_event: dict[str, MemoryEntry]
    writes: list[Write]                           # unique writes, replay order
    writer: dict[str, str]                        # event_id -> replica
    flagged: set[frozenset[str]] = field(default_factory=set)   # event_id pairs
    sync_bytes: int = 0


def _unique_writes(inj: InjectedInstance) -> list[Write]:
    """Prefix writes appear in both logs with the same vv; keep one copy."""
    seen: dict[str, Write] = {}
    order: dict[str, int] = {}
    for i, w in enumerate(itertools.chain(inj.log_a, inj.log_b)):
        if w.event_id in seen:
            if seen[w.event_id].vv != w.vv:
                raise ReplayError(f"{w.event_id} appears twice with different version vectors")
            continue
        seen[w.event_id] = w
        order[w.event_id] = i
    return sorted(seen.values(), key=lambda w: (sum(w.vv.values()), order[w.event_id]))


def _writer_of(w: Write, written: dict[str, int]) -> str:
    """The replica whose own counter this write advances by exactly one."""
    cands = [
        r for r in REPLICAS
        if w.vv.get(r, 0) == written[r] + 1
        and all(w.vv.get(s, 0) <= written[s] for s in REPLICAS if s != r)
    ]
    if len(cands) != 1:
        raise ReplayError(f"cannot identify the writer of {w.event_id}: vv={w.vv}, written={written}")
    return cands[0]


Clock = Callable[[Write, str, int], float]


def replay(inj: InjectedInstance, clock: Clock | None = None) -> ReplayResult:
    """Rebuild the injector's history in Loro.

    clock(write, replica, step) gives the writing device's wall time for an
    entry. The default is the replay step, i.e. true order with no skew.
    Loro itself ignores wall time; only the wall-clock baseline reads it.
    """
    reps = {r: MemoryReplica(r, PEERS[r]) for r in REPLICAS}
    written = {r: 0 for r in REPLICAS}                    # writes made by r
    seen = {r: {s: 0 for s in REPLICAS} for r in REPLICAS}  # r's view of s's writes
    pair_of = {}
    for w in itertools.chain(inj.log_a, inj.log_b):
        if w.pair_id is not None:
            pair_of[w.event_id] = w.pair_id

    res = ReplayResult(inj.instance_id, reps, {}, _unique_writes(inj), {})

    def pull(dst: str, src: str) -> None:
        rep = reps[dst].pull_from(reps[src])
        res.sync_bytes += rep.bytes_received
        res.flagged |= {frozenset((a.event_id, b.event_id)) for a, b in rep.concurrent_pairs}
        for s in REPLICAS:
            seen[dst][s] = max(seen[dst][s], seen[src][s])

    # Pass 1: who wrote what. Depends only on version vectors, not on Loro.
    counts = {r: 0 for r in REPLICAS}
    writers: list[str] = []
    for w in res.writes:
        r = _writer_of(w, counts)
        counts[r] += 1
        writers.append(r)

    def next_write_of(s: str, after: int) -> Write | None:
        for j in range(after + 1, len(res.writes)):
            if writers[j] == s:
                return res.writes[j]
        return None

    # Pass 2: replay. Pulls are eager: before r writes, any replica whose next
    # write has seen r's writes so far pulls them first. A lazy pull would
    # arrive after r's later writes and import too much.
    for step, w in enumerate(res.writes):
        r = writers[step]
        # Before r writes again, every replica whose next write has seen all
        # of r's writes so far must pull them now.
        for s in REPLICAS:
            if s == r:
                continue
            nxt = next_write_of(s, step)
            if nxt is not None and nxt.vv.get(r, 0) >= written[r] and seen[s][r] < written[r]:
                pull(s, r)
        for s in REPLICAS:
            if s == r:
                continue
            need = w.vv.get(s, 0)
            if seen[r][s] < need:
                pull(r, s)
            if seen[r][s] != need:
                raise ReplayError(
                    f"{w.event_id} on {r} needs exactly {need} writes from {s}, "
                    f"but {r} holds {seen[r][s]}; an exact replay needs a range export"
                )
        entry = reps[r].write(
            w.text,
            wall_ts=float(step) if clock is None else float(clock(w, r, step)),
            slot=pair_of.get(w.event_id),   # conflict pairs share a key, for the LWW baselines
            event_id=w.event_id,
        )
        written[r] += 1
        seen[r][r] = written[r]
        res.writer[w.event_id] = r
        res.entry_by_event[w.event_id] = entry

    pull("A", "B")
    pull("B", "A")
    if reps["A"].state() != reps["B"].state():
        raise ReplayError("replicas did not converge after the final sync")
    return res


# --------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------


@dataclass
class Check:
    instance_id: str
    frac: float
    serial_mode: str
    partition_len: int
    n_writes: int
    n_pairs: int
    n_labelled_concurrent: int
    n_flagged: int
    n_flagged_conflict: int
    relation_mismatches: list[str]
    label_mismatches: list[str]
    sync_bytes: int

    @property
    def ok(self) -> bool:
        return not self.relation_mismatches and not self.label_mismatches


def check(inj: InjectedInstance, res: ReplayResult) -> Check:
    hub = res.replicas["A"]
    rel_bad: list[str] = []
    for u, v in itertools.combinations(res.writes, 2):
        want = vv_relation(u.vv, v.vv)
        if want == "equal":
            rel_bad.append(f"{u.event_id},{v.event_id}: injector gives equal vvs")
            continue
        got = hub.relation(res.entry_by_event[u.event_id], res.entry_by_event[v.event_id])
        if got != _REL[want]:
            rel_bad.append(f"{u.event_id},{v.event_id}: injector {want}, loro {got}")

    label_bad: list[str] = []
    conflict_keys = set()
    for pid, place in inj.pair_placement.items():
        old = next(w.event_id for w in res.writes if w.pair_id == pid and w.role_in_conflict == "old")
        new = next(w.event_id for w in res.writes if w.pair_id == pid and w.role_in_conflict == "new")
        key = frozenset((old, new))
        conflict_keys.add(key)
        gate = key in res.flagged
        want = inj.pair_labels[pid] == "concurrent"
        if gate != want:
            label_bad.append(f"{pid}: label {inj.pair_labels[pid]}, gate {'fired' if gate else 'silent'}")

    return Check(
        instance_id=inj.instance_id,
        frac=inj.params["concurrent_frac"],
        serial_mode=inj.params["serial_mode"],
        partition_len=inj.params.get("partition_len", 0),
        n_writes=len(res.writes),
        n_pairs=len(inj.pair_labels),
        n_labelled_concurrent=sum(1 for v in inj.pair_labels.values() if v == "concurrent"),
        n_flagged=len(res.flagged),
        n_flagged_conflict=len(res.flagged & conflict_keys),
        relation_mismatches=rel_bad,
        label_mismatches=label_bad,
        sync_bytes=res.sync_bytes,
    )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _instance_from_dict(d: dict) -> Instance:
    # Same shape as src.runner.instance_from_dict; duplicated so this module
    # does not pull in the runner's yaml/openai imports.
    return Instance(
        instance_id=d["instance_id"],
        dataset=d["dataset"],
        events=[
            Event(
                event_id=e["event_id"],
                turns=[Turn(**t) for t in e["turns"]],
                serial=e.get("serial"),
                role_in_conflict=e.get("role_in_conflict", "distractor"),
            )
            for e in d["events"]
        ],
        pairs=[ConflictPair(**p) for p in d["pairs"]],
        meta=d.get("meta", {}),
    )


def load_instances(path: str) -> list[Instance]:
    with open(path, encoding="utf-8") as f:
        return [_instance_from_dict(json.loads(line)) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--fracs", default="0,1.0")
    ap.add_argument("--serial-modes", default="preserved")
    ap.add_argument("--partition-lens", default="0",
                    help="distractors written per pair during the partition, e.g. 0,2,4,6")
    ap.add_argument("--frac-mode", default=None,
                    help="per_instance or within_instance; default picks by pair count")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="results/replay_report.json")
    args = ap.parse_args(argv)

    instances = load_instances(args.instances)
    if args.limit:
        instances = instances[: args.limit]
    fracs = [float(x) for x in args.fracs.split(",")]
    modes = [m.strip() for m in args.serial_modes.split(",")]
    plens = [int(x) for x in args.partition_lens.split(",")]

    checks: list[Check] = []
    errors: list[str] = []
    for plen in plens:
        for frac in fracs:
            for mode in modes:
                for inst in instances:
                    fm = args.frac_mode or ("per_instance" if len(inst.pairs) == 1 else "within_instance")
                    try:
                        inj = inject(inst, concurrent_frac=frac, seed=args.seed,
                                     serial_mode=mode, frac_mode=fm, partition_len=plen)
                        checks.append(check(inj, replay(inj)))
                    except ReplayError as e:
                        errors.append(f"{inst.instance_id} plen={plen} frac={frac} {mode}: {e}")

    bad = [c for c in checks if not c.ok]
    n_flag = sum(c.n_flagged for c in checks)
    n_flag_conf = sum(c.n_flagged_conflict for c in checks)
    summary = {
        "instances": len(instances),
        "runs": len(checks),
        "replay_errors": len(errors),
        "runs_with_mismatch": len(bad),
        "relation_mismatches": sum(len(c.relation_mismatches) for c in checks),
        "label_mismatches": sum(len(c.label_mismatches) for c in checks),
        "gate_pairs_flagged": n_flag,
        "gate_pairs_that_are_conflicts": n_flag_conf,
        "gate_load_ratio": (n_flag / n_flag_conf) if n_flag_conf else None,
        "mean_sync_bytes": (sum(c.sync_bytes for c in checks) / len(checks)) if checks else 0,
    }
    groups = []
    for plen in plens:
        for frac in fracs:
            cs = [c for c in checks if c.partition_len == plen and c.frac == frac]
            if not cs:
                continue
            groups.append({
                "partition_len": plen,
                "frac": frac,
                "runs": len(cs),
                "conflicts_concurrent": sum(c.n_labelled_concurrent for c in cs),
                "gate_pairs_flagged": sum(c.n_flagged for c in cs),
                "flagged_per_instance": sum(c.n_flagged for c in cs) / len(cs),
                "flagged_that_are_conflicts": sum(c.n_flagged_conflict for c in cs),
                "mismatches": sum(len(c.relation_mismatches) + len(c.label_mismatches) for c in cs),
            })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "by_setting": groups, "errors": errors,
                   "runs": [c.__dict__ | {"ok": c.ok} for c in checks]}, f, indent=2)

    for k, v in summary.items():
        print(f"{k:32s} {v}")
    print()
    print(f"{'plen':>4} {'frac':>5} {'runs':>5} {'conflicts':>9} {'flagged':>8} {'per inst':>8} {'mismatch':>8}")
    for g in groups:
        print(f"{g['partition_len']:>4} {g['frac']:>5} {g['runs']:>5} {g['conflicts_concurrent']:>9} "
              f"{g['gate_pairs_flagged']:>8} {g['flagged_per_instance']:>8.2f} {g['mismatches']:>8}")
    for e in errors[:10]:
        print("ERROR", e)
    for c in bad[:10]:
        print("MISMATCH", c.instance_id, c.frac, (c.relation_mismatches + c.label_mismatches)[:3])
    print(f"report written to {args.out}")
    return 1 if (errors or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
