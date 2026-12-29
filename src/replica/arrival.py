"""The order in which a cloud store receives writes from two devices.

A cloud memory store (Mem0 run as a single shared store) sees one stream of
writes. Each device uploads while it is online; an offline device queues its
writes and uploads them when it reconnects. So the arrival order is a causal
order of all writes in which, whenever two writes are concurrent, the online
device's write arrives first.

Model: per instance, one device is offline (seeded coin). The arrival order is
a topological sort of the happened-before relation that always prefers the
online device's next write. For a concurrent conflict pair this puts the
offline device's fact last, so the stale fact arrives last about half the
time, the case where a store that reconciles on every write keeps the stale
value. Causally ordered pairs always arrive old-then-new.
"""

from __future__ import annotations

import random

from ..injector import REPLICAS, InjectedInstance, Write, vv_dominates
from .replay import _unique_writes, _writer_of


def offline_device(inj: InjectedInstance, seed: int) -> str:
    return random.Random(f"offline|{seed}|{inj.instance_id}").choice(REPLICAS)


def arrival_order(inj: InjectedInstance, seed: int = 0) -> tuple[list[tuple[Write, str]], str]:
    """Returns ([(write, writer_device), ...] in arrival order, offline_device)."""
    writes = _unique_writes(inj)
    counts = {r: 0 for r in REPLICAS}
    writer: dict[str, str] = {}
    for w in writes:
        r = _writer_of(w, counts)
        counts[r] += 1
        writer[w.event_id] = r

    offline = offline_device(inj, seed)
    remaining = list(writes)
    out: list[tuple[Write, str]] = []
    while remaining:
        ready = [w for w in remaining
                 if not any(vv_dominates(w.vv, u.vv) for u in remaining if u is not w)]
        # online device first, then original order
        ready.sort(key=lambda w: (writer[w.event_id] == offline, remaining.index(w)))
        nxt = ready[0]
        out.append((nxt, writer[nxt.event_id]))
        remaining.remove(nxt)
    return out, offline


def pair_arrival(order: list[tuple[Write, str]]) -> dict[str, str]:
    """pair_id -> 'new_last' or 'old_last'."""
    pos: dict[str, dict[str, int]] = {}
    for i, (w, _) in enumerate(order):
        if w.pair_id is not None:
            pos.setdefault(w.pair_id, {})[w.role_in_conflict] = i
    return {pid: ("new_last" if p["new"] > p["old"] else "old_last") for pid, p in pos.items()}
