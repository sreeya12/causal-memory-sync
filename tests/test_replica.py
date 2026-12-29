from __future__ import annotations

import itertools

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.replica import MemoryReplica, sync_all, wall_clock_lww
from src.replica import scenarios as sc
from src.schema import Event, Turn


def pair(peers=(200, 100)):
    return MemoryReplica("phone", peers[0]), MemoryReplica("laptop", peers[1])


# -- writes ------------------------------------------------------------------

def test_entry_op_id_is_predicted_exactly():
    r = MemoryReplica("phone", 7)
    ids = [r.write(f"fact {i}", wall_ts=i, slot="s").op_counter for i in range(4)]
    # each write is two ops (entry + slot), so entry counters step by 2
    assert ids == [0, 2, 4, 6]
    assert all(e.op_peer == 7 for e in r.entries())


def test_entries_are_never_overwritten():
    r = MemoryReplica("phone", 7)
    r.write("Boston", wall_ts=1, slot="city")
    r.write("Seattle", wall_ts=2, slot="city")
    assert [e.text for e in r.entries()] == ["Boston", "Seattle"]
    assert r.slot_view()["city"].text == "Seattle"


def test_reasserting_the_same_text_is_still_recorded():
    # Loro skips map.insert of an equal value; slots store entry ids to avoid that.
    r = MemoryReplica("phone", 7)
    a = r.write("Boston", wall_ts=1, slot="city")
    b = r.write("Boston", wall_ts=2, slot="city")
    assert r.slot_view()["city"].entry_id == b.entry_id != a.entry_id


def test_write_event_strips_the_serial():
    r = MemoryReplica("phone", 7)
    ev = Event("s1", [Turn("user", "I moved to Seattle")], serial="2024-06-01")
    e = r.write_event(ev, wall_ts=1)
    assert "2024-06-01" not in e.text
    assert e.event_id == "s1"


# -- causality ---------------------------------------------------------------

def test_ordered_writes_are_not_concurrent():
    p, l = pair()
    a = p.write("Boston", wall_ts=1, slot="city")
    p.sync_with(l)
    b = l.write("Seattle", wall_ts=2, slot="city")
    p.sync_with(l)
    assert p.relation(a, b) == "before"
    assert p.relation(b, a) == "after"
    assert l.relation(a, b) == "before"


def test_partitioned_writes_are_concurrent_on_both_sides():
    p, l = pair()
    a = p.write("Boston", wall_ts=1, slot="city")
    b = l.write("Seattle", wall_ts=2, slot="city")
    p.sync_with(l)
    assert p.concurrent(a, b) and p.concurrent(b, a)
    assert l.concurrent(a, b)


def test_same_device_writes_are_always_ordered():
    r = MemoryReplica("phone", 7)
    a = r.write("x", wall_ts=1)
    b = r.write("y", wall_ts=2)
    assert r.relation(a, b) == "before"
    assert r.relation(a, a) == "same"


# -- sync and the gate -------------------------------------------------------

def test_sync_converges():
    p, l = pair()
    p.write("Boston", wall_ts=1, slot="city")
    l.write("Seattle", wall_ts=2, slot="city")
    l.write("note", wall_ts=3, slot="note")
    p.sync_with(l)
    assert p.state() == l.state()
    assert p.slot_view()["city"].entry_id == l.slot_view()["city"].entry_id


def test_gate_reports_each_conflict_once_per_receiver():
    p, l = pair()
    p.write("Boston", wall_ts=1, slot="city")
    l.write("Seattle", wall_ts=2, slot="city")
    r1, r2 = p.sync_with(l)
    assert len(r1.concurrent_pairs) == 1
    assert len(r2.concurrent_pairs) == 1
    # nothing new on a second sync, so nothing re-fires
    r3, r4 = p.sync_with(l)
    assert r3.new_entries == r4.new_entries == []
    assert r3.concurrent_pairs == r4.concurrent_pairs == []
    assert r3.bytes_received < 200


def test_gate_fires_when_both_sides_arrive_in_one_batch():
    # tablet and laptop write concurrently; laptop merges; phone then receives
    # both entries in a single import and must still see the conflict
    t, l, p = MemoryReplica("tablet", 1), MemoryReplica("laptop", 2), MemoryReplica("phone", 3)
    t.write("x", wall_ts=0)
    l.write("y", wall_ts=0)
    assert len(l.pull_from(t).concurrent_pairs) == 1
    assert len(p.pull_from(l).concurrent_pairs) == 1


def test_gate_stays_silent_on_ordered_history():
    p, l = pair()
    for i in range(3):
        p.write(f"p{i}", wall_ts=i, slot="k")
        r1, r2 = p.sync_with(l)
        assert not r1.concurrent_pairs and not r2.concurrent_pairs
        l.write(f"l{i}", wall_ts=i + 0.5, slot="k")
        r1, r2 = p.sync_with(l)
        assert not r1.concurrent_pairs and not r2.concurrent_pairs


def test_loro_lww_follows_lamport_not_wall_clock():
    p, l = pair()
    p.write("Boston", wall_ts=0, slot="city")
    p.sync_with(l)
    for i in range(5):
        l.write(f"note {i}", wall_ts=1 + i, slot=f"n{i}")
    l.write("Boston again", wall_ts=10, slot="city")
    p.write("Seattle", wall_ts=20, slot="city")   # latest in real time
    p.sync_with(l)
    assert p.slot_view()["city"].text == "Boston again"
    assert wall_clock_lww(p.entries())["city"].text == "Seattle"


def test_lamport_tie_is_broken_by_peer_id():
    # Same history, peer ids swapped: the winner flips. Proves clock_skew's
    # "Loro is right" result is the tie-break, not knowledge.
    winners = []
    for peers in [(200, 100), (100, 200)]:
        p, l = pair(peers)
        p.write("Boston", wall_ts=0, slot="city")
        p.sync_with(l)
        l.write("Boston again", wall_ts=1, slot="city")
        p.write("Seattle", wall_ts=2, slot="city")
        p.sync_with(l)
        assert p.lamport(p.slot_view()["city"]) == 2
        winners.append(p.slot_view()["city"].text)
    assert winners == ["Seattle", "Boston again"]


# -- scenarios ---------------------------------------------------------------

@pytest.mark.parametrize("fn", sc.SCENARIOS, ids=lambda f: f.__name__)
def test_scenario_converges_and_gate_is_right(fn):
    r = fn()
    assert r.converged
    assert r.ok("gate")


def test_scenario_outcomes_match_the_story():
    rs = {r.name: r for r in sc.run_all()}
    assert rs["ordered_update"].ok("loro") and rs["ordered_update"].ok("wall")
    assert not rs["stale_reassertion"].ok("loro") and rs["stale_reassertion"].ok("wall")
    assert rs["clock_skew"].ok("loro") and not rs["clock_skew"].ok("wall")
    assert rs["cross_key"].n_flagged_same_slot == 0 and rs["cross_key"].n_flagged == 1
    assert len(rs["scope_conflict"].kept) == 2
    assert rs["stale_reassertion"].n_flagged_same_slot == 1


# -- property test: the gate against an independent causal oracle ------------

DEVICES = ("phone", "laptop", "tablet")
op_st = st.one_of(
    st.tuples(st.just("w"), st.sampled_from(DEVICES)),
    st.tuples(st.just("s"), st.sampled_from(DEVICES), st.sampled_from(DEVICES)),
)


@settings(max_examples=60, deadline=None)
@given(st.lists(op_st, min_size=1, max_size=25))
def test_gate_matches_causal_oracle(program):
    """Random writes and one-way pulls across three devices.

    Oracle: each device knows a set of entry ids. A write's causal past is
    the writer's known set at that moment. A pull unions the sets. Two
    entries are concurrent iff neither is in the other's past. No Loro
    involved.
    """
    reps = {d: MemoryReplica(d, 10 + i) for i, d in enumerate(DEVICES)}
    known = {d: set() for d in DEVICES}
    past: dict[str, frozenset] = {}
    flagged: set[frozenset] = set()

    for op in program:
        if op[0] == "w":
            d = op[1]
            e = reps[d].write(f"{d} fact", wall_ts=0)
            past[e.entry_id] = frozenset(known[d])
            known[d].add(e.entry_id)
        else:
            _, dst, src = op
            if dst == src:
                continue
            before = set(known[dst])
            rep = reps[dst].pull_from(reps[src])
            known[dst] |= known[src]
            got = {frozenset((a.entry_id, b.entry_id)) for a, b in rep.concurrent_pairs}
            # per-receiver spec: exactly the concurrent pairs this pull made
            # visible here for the first time
            expect = {
                frozenset((a, b))
                for a, b in itertools.combinations(sorted(known[dst]), 2)
                if not (a in before and b in before)
                and a not in past[b] and b not in past[a]
            }
            assert got == expect, (dst, src)
            assert len(got) == len(rep.concurrent_pairs), "duplicate pair in one report"
            flagged |= got

    for rep in sync_all(list(reps.values())):
        flagged |= {frozenset((a.entry_id, b.entry_id)) for a, b in rep.concurrent_pairs}

    def oracle_concurrent(a: str, b: str) -> bool:
        return a not in past[b] and b not in past[a]

    truth = {frozenset((a, b)) for a, b in itertools.combinations(past, 2) if oracle_concurrent(a, b)}

    hub = reps["phone"]
    states = [r.state() for r in reps.values()]
    assert all(s == states[0] for s in states), "replicas did not converge"
    by_id = {e.entry_id: e for e in hub.entries()}
    assert set(by_id) == set(past)
    for a, b in itertools.combinations(past, 2):
        assert hub.concurrent(by_id[a], by_id[b]) == oracle_concurrent(a, b), (a, b)
    # gate precision and recall are both exact
    assert flagged == truth
