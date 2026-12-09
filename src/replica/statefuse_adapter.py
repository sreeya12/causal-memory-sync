"""StateFuse as a baseline, on the same histories as the Loro baselines.

StateFuse (arXiv:2607.05844, github.com/nZiben/statefuse, pinned to commit
21b62ca of 2026-11-03) stores memory as an op log merged by set union. A key
whose functional predicate has more than one active value becomes a
ConflictSet. It never overwrites a competing claim silently.

How the histories map onto it
-----------------------------
  write      one claim per memory entry. Conflict pairs share a key (oracle
             keys, pair_id, as for the other baselines); every other entry
             gets its own key. Source and evidence point at the session.
  update     a device that already holds an active claim for the key, with a
             different value, retracts it and records the new claim as its
             superseder. This is StateFuse's documented correction pattern,
             and it only happens when the device saw the old claim, so an
             ordered update retracts and a concurrent one cannot.
  same value a device that re-saves a value it already holds active adds a
             claim without retracting anything (re-confirmation). This is an
             assumption; a re-extraction that superseded the original would
             rank as a superseder too.
  clocks     claim timestamps are the writing device's skewed clock, the
             same clock the wall-clock baseline reads.
  sync       Memory.sync_from in both directions.

Two read-outs
-------------
  statefuse_surface    the view with no resolver. A conflicted key abstains,
                       so the reader sees every active candidate under a
                       conflict notice and must choose.
  statefuse_heuristic  the view with StateFuse's HeuristicResolver, which
                       ranks superseders first, then quality metadata (none
                       set here), confidence and timestamp. Its provisional
                       pick is what the reader sees.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from unittest import mock

import statefuse.memory as _sm
from statefuse import Memory, ViewConstraints
from statefuse.resolver import HeuristicResolver

READOUTS = ("statefuse_surface", "statefuse_heuristic")
NAMESPACE = "mem"
PREDICATE = "value"
_EPOCH = datetime(2024, 1, 1, tzinfo=timezone.utc)
_clock = {"h": 0.0}


def _now_iso() -> str:
    t = _EPOCH + timedelta(hours=_clock["h"])
    return t.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"


@dataclass(frozen=True)
class SFEntry:
    entry_id: str
    device: str
    text: str
    wall_ts: float
    claim_id: str
    slot: str | None = None
    event_id: str | None = None


@dataclass
class _Report:
    concurrent_pairs: list
    bytes_received: int


class StateFuseReplica:
    """Drop-in for MemoryReplica in replay() and reassert.build()."""

    def __init__(self, device: str, peer_id: int | None = None):
        self.device = device
        self.mem = Memory(replica_id=device)
        self._n = 0
        self._entries: dict[str, SFEntry] = {}

    def _key_active(self, subject: str) -> list:
        st = self.mem.materialize()
        return [c for k, cs in st.active_claims_by_key.items() if k.subject == subject for c in cs]

    def write(self, text: str, *, wall_ts: float, slot: str | None = None,
              scope: str | None = None, event_id: str | None = None) -> SFEntry:
        _clock["h"] = float(wall_ts)
        with mock.patch.object(_sm, "utc_now_iso", _now_iso):
            entry_id = f"{self.device}#{self._n}"
            subject = slot if slot is not None else f"entry:{entry_id}"
            prior = self._key_active(subject) if slot is not None else []
            src = self.mem.add_source(source_type="user_message", message_id=event_id or entry_id)
            ev = self.mem.add_evidence(pointer=f"session://{event_id or entry_id}", content=text,
                                       source_id=src)
            cid = self.mem.add_claim(namespace=NAMESPACE, subject=subject, predicate=PREDICATE,
                                     value=text, confidence=1.0, evidence_ids=[ev],
                                     provenance={"event_id": event_id, "entry_id": entry_id})
            for c in prior:
                if c.value != text:
                    self.mem.retract_claim(target_claim_id=c.claim_id, evidence_ids=[ev],
                                           reason="updated", supersedes_claim_id=cid)
        e = SFEntry(entry_id, self.device, text, float(wall_ts), cid, slot, event_id)
        self._entries[entry_id] = e
        self._n += 1
        return e

    def write_event(self, event, *, wall_ts: float, slot: str | None = None) -> SFEntry:
        return self.write(event.render(show_serial=False), wall_ts=wall_ts, slot=slot,
                          event_id=event.event_id)

    def pull_from(self, other: "StateFuseReplica") -> _Report:
        rep = self.mem.sync_from(other.mem)
        log = other.mem.load_oplog()
        n = sum(len(json.dumps(log.get(i).to_dict(), sort_keys=True)) for i in rep.applied_op_ids)
        for k, v in other._entries.items():
            self._entries.setdefault(k, v)
        return _Report([], n)

    def state(self) -> frozenset:
        return frozenset(self.mem.load_oplog().op_ids())

    def entries(self) -> list[SFEntry]:
        return sorted(self._entries.values(), key=lambda e: e.entry_id)


@contextmanager
def statefuse_replicas(*modules):
    """Swap MemoryReplica for StateFuseReplica inside the given modules."""
    patches = [mock.patch.object(m, "MemoryReplica", StateFuseReplica) for m in modules]
    for p in patches:
        p.start()
    try:
        yield
    finally:
        for p in patches:
            p.stop()


def view_for(hub: StateFuseReplica, readout: str):
    if readout not in READOUTS:
        raise ValueError(readout)
    resolver = HeuristicResolver() if readout == "statefuse_heuristic" else None
    return hub.mem.materialize(), hub.mem.build_view(ViewConstraints(), resolver=resolver)


def kept_for_key(hub: StateFuseReplica, slot: str, readout: str) -> tuple[list[SFEntry], bool]:
    """Entries the reader sees for one key, and whether StateFuse surfaced a conflict."""
    st, v = view_for(hub, readout)
    key = next((k for k in st.active_claims_by_key if k.subject == slot), None)
    if key is None:
        return [], False
    by_claim = {e.claim_id: e for e in hub.entries()}
    conflict = key in v.surfaced_conflicts
    pick = v.selected_claims.get(key) or (v.provisional_claims.get(key)
                                          if readout == "statefuse_heuristic" else None)
    claims = [pick] if pick is not None else st.active_claims_by_key[key]
    return [by_claim[c.claim_id] for c in claims], conflict
