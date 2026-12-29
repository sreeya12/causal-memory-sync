"""Per-device agent memory replica built on Loro.

One MemoryReplica is one device (phone, laptop, ...). Each holds a LoroDoc
with two root maps:

  entries   entry_id -> entry dict. Keyed by a unique id, so nothing is ever
            overwritten. This is the layout the proposed system uses.

  slots     slot -> entry_id. Keyed by what the fact is about ("user.city").
            Loro resolves concurrent writes to a key by last-write-wins on
            Lamport time, then peer id. This is the layout a naive app would
            use, and it is the "trust the CRDT" baseline. The winner is
            Loro's own decision, not a simulation of it.

The causal gate
---------------
Two entries are concurrent when neither device had seen the other's write.
Loro already tracks this: every op has an ID (peer, counter), and
LoroDoc.cmp_frontiers compares two points in history, returning None when
they are concurrent. Each entry stores the ID of its own op, so the gate
asks Loro directly instead of keeping a second set of version vectors.

The gate fires at merge time. sync_with() returns the entry pairs that the
import made newly visible AND that are concurrent. Pairs that are causally
ordered never reach the reconciler, because the later write was made by a
device that already knew the earlier one.

Invariant: one write is one commit with the entry insert as its first op. The
entry's op ID is predicted before the write and checked after it. Loro may
merge consecutive local commits into one change; op IDs stay exact, so the
gate works at op granularity and never relies on change boundaries.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Iterable

from loro import ExportMode, Frontiers, ID, LoroDoc

from ..schema import Event

ENTRIES = "entries"
SLOTS = "slots"
DECISIONS = "decisions"


def peer_id_for(device: str) -> int:
    """Deterministic peer id from a device name.

    Loro breaks Lamport ties by peer id, so peer ids change which value wins.
    Scenarios that care pass peer_id explicitly.
    """
    return zlib.crc32(device.encode("utf-8")) or 1


@dataclass(frozen=True)
class MemoryEntry:
    entry_id: str
    device: str
    text: str
    wall_ts: float                 # the writing device's clock, which may be skewed
    op_peer: int
    op_counter: int
    slot: str | None = None
    scope: str | None = None
    event_id: str | None = None

    @property
    def op_id(self) -> ID:
        return ID(self.op_peer, self.op_counter)

    def to_value(self) -> dict:
        v = {
            "entry_id": self.entry_id,
            "device": self.device,
            "text": self.text,
            "wall_ts": float(self.wall_ts),
            "op_peer": self.op_peer,
            "op_counter": self.op_counter,
        }
        for k in ("slot", "scope", "event_id"):
            if getattr(self, k) is not None:
                v[k] = getattr(self, k)
        return v

    @classmethod
    def from_value(cls, v: dict) -> "MemoryEntry":
        return cls(
            entry_id=v["entry_id"],
            device=v["device"],
            text=v["text"],
            wall_ts=float(v["wall_ts"]),
            op_peer=int(v["op_peer"]),
            op_counter=int(v["op_counter"]),
            slot=v.get("slot"),
            scope=v.get("scope"),
            event_id=v.get("event_id"),
        )


@dataclass
class SyncReport:
    """What one import changed on the receiving replica."""

    receiver: str
    new_entries: list[MemoryEntry] = field(default_factory=list)
    concurrent_pairs: list[tuple[MemoryEntry, MemoryEntry]] = field(default_factory=list)
    bytes_received: int = 0


class MemoryReplica:
    def __init__(self, device: str, peer_id: int | None = None):
        self.device = device
        self.doc = LoroDoc()
        self.doc.peer_id = peer_id if peer_id is not None else peer_id_for(device)
        self._n_writes = 0

    @property
    def peer_id(self) -> int:
        return self.doc.peer_id

    # ------------------------------------------------------------------ writes

    def _next_op_id(self) -> ID:
        last = self.doc.oplog_vv.get_last(self.peer_id)
        return ID(self.peer_id, 0 if last is None else last + 1)

    def write(
        self,
        text: str,
        *,
        wall_ts: float,
        slot: str | None = None,
        scope: str | None = None,
        event_id: str | None = None,
    ) -> MemoryEntry:
        """Record one memory entry as one Loro commit."""
        op = self._next_op_id()
        entry = MemoryEntry(
            entry_id=f"{self.device}#{self._n_writes}",
            device=self.device,
            text=text,
            wall_ts=wall_ts,
            op_peer=op.peer,
            op_counter=op.counter,
            slot=slot,
            scope=scope,
            event_id=event_id,
        )
        if self.doc.get_pending_txn_len() != 0:
            raise RuntimeError("uncommitted ops on the doc; the op ID prediction would be wrong")

        self.doc.get_map(ENTRIES).insert(entry.entry_id, entry.to_value())
        if slot is not None:
            # The slot holds the entry id, never the fact text. Loro skips a
            # map.insert whose value equals the current one, so writing the
            # text would make a re-assertion of the same fact invisible.
            self.doc.get_map(SLOTS).insert(slot, entry.entry_id)
        self.doc.commit()

        # Loro merges consecutive local commits into one change, so the op
        # need not start a change. It must exist and belong to this peer.
        change = self.doc.get_change(op)
        if change is None or not (
            change.id.peer == op.peer
            and change.id.counter <= op.counter < change.id.counter + change.len
        ):
            raise RuntimeError(f"entry op id {op} was not recorded where predicted")
        self._n_writes += 1
        return entry

    def write_event(self, event: Event, *, wall_ts: float, slot: str | None = None) -> MemoryEntry:
        """Store one benchmark session. The serial is kept out of the text."""
        return self.write(
            event.render(show_serial=False), wall_ts=wall_ts, slot=slot, event_id=event.event_id
        )

    # ------------------------------------------------------------------- reads

    def entries(self) -> list[MemoryEntry]:
        raw = self.doc.get_deep_value().get(ENTRIES, {})
        return sorted((MemoryEntry.from_value(v) for v in raw.values()), key=lambda e: e.entry_id)

    def entry(self, entry_id: str) -> MemoryEntry:
        raw = self.doc.get_deep_value().get(ENTRIES, {})
        return MemoryEntry.from_value(raw[entry_id])

    def slot_view(self) -> dict[str, MemoryEntry]:
        """What a plain-Loro app reads: one winning entry per slot."""
        raw = self.doc.get_deep_value()
        entries, slots = raw.get(ENTRIES, {}), raw.get(SLOTS, {})
        return {s: MemoryEntry.from_value(entries[eid]) for s, eid in slots.items()}

    def lamport(self, entry: MemoryEntry) -> int:
        """Lamport time of the entry's own op (ops in a change count up from its start)."""
        change = self.doc.get_change(entry.op_id)
        return change.lamport + (entry.op_counter - change.id.counter)

    def state(self) -> dict:
        return self.doc.get_deep_value()

    # --------------------------------------------------------------- decisions

    def record_decision(self, a: str, b: str, decision: dict) -> None:
        """Store a reconciliation decision as an ordinary CRDT write.

        The key does not depend on argument order, so two replicas deciding
        the same pair land on one key and Loro settles it the same way on both.
        """
        self.doc.get_map(DECISIONS).insert("|".join(sorted((a, b))), decision)
        self.doc.commit()

    def decisions(self) -> list[dict]:
        raw = self.doc.get_deep_value().get(DECISIONS, {})
        return [raw[k] for k in sorted(raw)]

    # --------------------------------------------------------------- causality

    def relation(self, a: MemoryEntry, b: MemoryEntry) -> str:
        """'same', 'before' (a happened before b), 'after', or 'concurrent'."""
        if (a.op_peer, a.op_counter) == (b.op_peer, b.op_counter):
            return "same"
        order = self.doc.cmp_frontiers(Frontiers.from_id(a.op_id), Frontiers.from_id(b.op_id))
        if order is None:
            return "concurrent"
        name = str(order).rsplit(".", 1)[-1].lower()
        if name == "less":
            return "before"
        if name == "greater":
            return "after"
        raise RuntimeError(f"unexpected ordering {order!r} for distinct ops")

    def concurrent(self, a: MemoryEntry, b: MemoryEntry) -> bool:
        return self.relation(a, b) == "concurrent"

    def all_concurrent_pairs(self) -> list[tuple[MemoryEntry, MemoryEntry]]:
        """Every concurrent pair this replica can see. Quadratic; for checks only."""
        es = self.entries()
        return [(a, b) for i, a in enumerate(es) for b in es[i + 1:] if self.concurrent(a, b)]

    # -------------------------------------------------------------------- sync

    def pull_from(self, other: "MemoryReplica") -> SyncReport:
        """Import what `other` has and we lack, then run the causal gate."""
        before = {e.entry_id for e in self.entries()}
        blob = other.doc.export(ExportMode.Updates(self.doc.oplog_vv))
        self.doc.import_(blob)

        after = self.entries()
        new = [e for e in after if e.entry_id not in before]
        old = [e for e in after if e.entry_id in before]
        pairs: list[tuple[MemoryEntry, MemoryEntry]] = []
        for i, n in enumerate(new):
            for o in old:
                if self.concurrent(n, o):
                    pairs.append((o, n))
            for n2 in new[i + 1:]:
                if self.concurrent(n, n2):
                    pairs.append((n, n2))
        return SyncReport(self.device, new, pairs, len(blob))

    def sync_with(self, other: "MemoryReplica") -> tuple[SyncReport, SyncReport]:
        """Bidirectional sync. Both replicas hold the same state afterwards."""
        return self.pull_from(other), other.pull_from(self)


def wall_clock_lww(entries: Iterable[MemoryEntry]) -> dict[str, MemoryEntry]:
    """Baseline: per slot, keep the entry with the latest device timestamp.

    This is what a cloud store that trusts device clocks does. Ties go to the
    device name, so the result is deterministic.
    """
    best: dict[str, MemoryEntry] = {}
    for e in entries:
        if e.slot is None:
            continue
        cur = best.get(e.slot)
        if cur is None or (e.wall_ts, e.device) > (cur.wall_ts, cur.device):
            best[e.slot] = e
    return best


def sync_all(replicas: list[MemoryReplica]) -> list[SyncReport]:
    """Bring every replica to the same state: everyone pulls from the first, then back."""
    reports: list[SyncReport] = []
    hub = replicas[0]
    for r in replicas[1:]:
        reports.append(hub.pull_from(r))
    for r in replicas[1:]:
        reports.append(r.pull_from(hub))
    return reports
