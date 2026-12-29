from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.injector import (
    find_serial_leaks,
    inject,
    render_logs,
    vv_concurrent,
    vv_dominates,
    vv_relation,
)
from src.schema import ConflictPair, Event, Instance, Turn, stable_hash


def make_instance(n_pairs: int = 1, n_distractors: int = 3, iid: str = "t0") -> Instance:
    events = [
        Event(f"d{i}", [Turn("user", f"unrelated chatter number {i}")], serial=f"2024-01-{i + 1:02d}")
        for i in range(n_distractors)
    ]
    pairs = []
    for p in range(n_pairs):
        events.append(Event(f"old{p}", [Turn("user", f"my car is a Honda model {p}")], serial="2024-02-01"))
        events.append(Event(f"new{p}", [Turn("user", f"my car is a Toyota model {p}")], serial="2024-06-01"))
        pairs.append(
            ConflictPair(
                pair_id=f"p{p}",
                old_event_id=f"old{p}",
                new_event_id=f"new{p}",
                question=f"What car do I drive, model {p}?",
                gold_answer=f"Toyota model {p}",
                question_id=f"q{p}",
            )
        )
    return Instance(iid, "synthetic", events, pairs)


# -- version vector algebra -------------------------------------------------

def test_vv_relations():
    assert vv_dominates({"A": 1, "B": 1}, {"A": 1, "B": 0})
    assert not vv_dominates({"A": 1, "B": 0}, {"A": 1, "B": 0})
    assert vv_concurrent({"A": 1, "B": 0}, {"A": 0, "B": 1})
    assert vv_relation({"A": 0, "B": 1}, {"A": 1, "B": 0}) == "concurrent"


# -- fraction bounds --------------------------------------------------------

def test_frac_zero_gives_no_concurrent_pairs():
    inst = make_instance(n_pairs=8)
    inj = inject(inst, 0.0, seed=1, frac_mode="within_instance")
    assert set(inj.pair_labels.values()) == {"serial"}
    for pid, pl in inj.pair_placement.items():
        assert pl["relation"] != "concurrent"


def test_frac_one_makes_every_pair_concurrent():
    inst = make_instance(n_pairs=8)
    inj = inject(inst, 1.0, seed=1, frac_mode="within_instance")
    assert set(inj.pair_labels.values()) == {"concurrent"}
    for pl in inj.pair_placement.values():
        assert pl["relation"] == "concurrent"


@settings(max_examples=40, deadline=None)
@given(frac=st.floats(0.0, 1.0), seed=st.integers(0, 10_000))
def test_label_always_matches_vv_relation(frac, seed):
    inst = make_instance(n_pairs=6)
    inj = inject(inst, frac, seed=seed, frac_mode="within_instance")
    for pid, label in inj.pair_labels.items():
        rel = inj.pair_placement[pid]["relation"]
        if label == "concurrent":
            assert rel == "concurrent"
        else:
            assert rel == "new_dominates_old"


@settings(max_examples=30, deadline=None)
@given(frac=st.floats(0.0, 1.0), seed=st.integers(0, 10_000))
def test_within_instance_count_matches_requested_fraction(frac, seed):
    inst = make_instance(n_pairs=10)
    inj = inject(inst, frac, seed=seed, frac_mode="within_instance")
    n_conc = sum(1 for v in inj.pair_labels.values() if v == "concurrent")
    assert n_conc == round(frac * 10)


# -- conservation -----------------------------------------------------------

@settings(max_examples=30, deadline=None)
@given(frac=st.floats(0.0, 1.0), seed=st.integers(0, 10_000))
def test_every_conflict_fact_appears_exactly_once(frac, seed):
    inst = make_instance(n_pairs=5, n_distractors=4)
    inj = inject(inst, frac, seed=seed, frac_mode="within_instance")
    writes = inj.log_a + inj.log_b
    conflict_ids = [w.event_id for w in writes if w.role_in_conflict in ("old", "new")]
    expected = [f"{k}{p}" for p in range(5) for k in ("old", "new")]
    assert sorted(conflict_ids) == sorted(expected)


def test_distractors_replicated_to_both_replicas():
    inst = make_instance(n_pairs=1, n_distractors=4)
    inj = inject(inst, 1.0, seed=3)
    a = {w.event_id for w in inj.log_a if w.role_in_conflict == "distractor"}
    b = {w.event_id for w in inj.log_b if w.role_in_conflict == "distractor"}
    assert a == b == {"d0", "d1", "d2", "d3"}


def test_old_and_new_never_land_on_the_same_replica():
    for seed in range(50):
        inj = inject(make_instance(n_pairs=3), 1.0, seed=seed, frac_mode="within_instance")
        for pl in inj.pair_placement.values():
            assert pl["old_replica"] != pl["new_replica"]


def test_replica_assignment_is_not_fixed():
    """If replica B were always the newer one, that is a free ordering signal."""
    news = set()
    for seed in range(60):
        inj = inject(make_instance(n_pairs=1, iid="fixedcheck"), 1.0, seed=seed)
        news.add(inj.pair_placement["p0"]["new_replica"])
    assert news == {"A", "B"}


# -- determinism ------------------------------------------------------------

@settings(max_examples=25, deadline=None)
@given(frac=st.floats(0.0, 1.0), seed=st.integers(0, 10_000))
def test_same_seed_is_byte_identical(frac, seed):
    inst = make_instance(n_pairs=4)
    a = inject(inst, frac, seed=seed, frac_mode="within_instance")
    b = inject(inst, frac, seed=seed, frac_mode="within_instance")
    assert stable_hash({"a": a.log_a, "b": a.log_b}) == stable_hash({"a": b.log_a, "b": b.log_b})


def test_different_seeds_differ():
    inst = make_instance(n_pairs=6)
    h = {
        stable_hash({"a": inject(inst, 0.5, seed=s, frac_mode="within_instance").log_a})
        for s in range(10)
    }
    assert len(h) > 1


# -- serial stripping -------------------------------------------------------

def test_stripped_mode_removes_serials_from_output():
    inst = make_instance(n_pairs=3, n_distractors=3)
    inj = inject(inst, 1.0, seed=9, serial_mode="stripped", frac_mode="within_instance")
    for w in inj.log_a + inj.log_b:
        assert w.serial is None
        assert not find_serial_leaks(w.text), f"serial leaked: {find_serial_leaks(w.text)}"


def test_preserved_mode_keeps_serials():
    inj = inject(make_instance(), 1.0, seed=9, serial_mode="preserved")
    assert any(w.serial for w in inj.log_a + inj.log_b)


def test_skewed_mode_gives_each_device_its_own_clock():
    inj = inject(make_instance(), 1.0, seed=9, serial_mode="skewed")
    serials = [w.serial for w in inj.log_a + inj.log_b]
    assert all(s and s.startswith("device-") for s in serials)


def test_leak_detector_catches_planted_dates():
    assert find_serial_leaks("I moved on 2024-03-05 to Denver")
    assert find_serial_leaks("that was back in 2019")
    assert not find_serial_leaks("I drive a Toyota")


# -- presentation order -----------------------------------------------------

def test_presentation_order_is_randomized():
    inj = inject(make_instance(), 1.0, seed=2)
    firsts = {render_logs(inj, seed=s)[0][:20] for s in range(40)}
    assert len(firsts) > 1


# -- guards -----------------------------------------------------------------

def test_per_instance_mode_rejects_multi_pair_instances():
    with pytest.raises(ValueError, match="per_instance mode needs exactly one pair"):
        inject(make_instance(n_pairs=3), 0.5, seed=1, frac_mode="per_instance")


def test_frac_out_of_range_rejected():
    with pytest.raises(ValueError):
        inject(make_instance(), 1.5, seed=1)


def test_per_instance_fraction_is_a_linear_mixture():
    """Sanity check on the claim that sweeping intermediate fractions is redundant.

    With one pair per instance, the share of concurrent instances tracks the
    requested fraction, so accuracy at frac f is f*Acc(1) + (1-f)*Acc(0).
    """
    n = 400
    for frac in (0.25, 0.5, 0.75):
        conc = sum(
            1
            for i in range(n)
            if inject(make_instance(iid=f"i{i}"), frac, seed=11).pair_labels["p0"] == "concurrent"
        )
        assert abs(conc / n - frac) < 0.07
