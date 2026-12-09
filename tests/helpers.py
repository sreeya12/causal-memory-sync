"""Shared test fixtures."""

from __future__ import annotations

from src.schema import ConflictPair, Event, Instance, Turn


def make_instance(n_pairs: int = 1, n_distractors: int = 3, iid: str = "t0") -> Instance:
    events = [
        Event(f"d{i}", [Turn("user", f"unrelated chatter number {i}")], serial=f"2024-01-{i + 1:02d}")
        for i in range(n_distractors)
    ]
    pairs = []
    for p in range(n_pairs):
        events.append(Event(f"old{p}", [Turn("user", f"my car is a Honda model {p}")], serial="2024-02-01"))
        events.append(Event(f"new{p}", [Turn("user", f"my car is a Toyota model {p}")], serial="2024-06-01"))
        pairs.append(ConflictPair(f"p{p}", f"old{p}", f"new{p}", f"What car, model {p}?",
                                  f"Toyota model {p}", f"q{p}"))
    return Instance(iid, "synthetic", events, pairs)
