from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.injector import inject
from src.replica.replay import check, replay
from src.schema import stable_hash
from tests.helpers import make_instance

# Hashes produced by the injector BEFORE partition_len existed. If one of
# these moves, partition_len=0 is no longer the original injector and every
# pilot result built on it is in question.
GOLDEN = [
    ((1, 5), dict(concurrent_frac=1.0, seed=7), "f88d1cc0c5b3985a"),
    ((1, 5), dict(concurrent_frac=0.0, seed=7, serial_mode="skewed"), "b71f8cde0908deac"),
    ((3, 6), dict(concurrent_frac=0.5, seed=11, frac_mode="within_instance"), "2673e83550d5d4f5"),
]


@pytest.mark.parametrize("shape,kw,want", GOLDEN)
def test_partition_len_zero_is_the_original_injector(shape, kw, want):
    inj = inject(make_instance(*shape, iid="golden"), **kw)
    assert stable_hash(inj) == want
    assert "partition_len" not in inj.params


def test_partition_distractors_live_on_one_device_only():
    inj = inject(make_instance(1, 6), concurrent_frac=1.0, seed=2, partition_len=4)
    placed = inj.params["partition_events"]["p0"]
    assert len(placed) == 4
    a = {w.event_id for w in inj.log_a}
    b = {w.event_id for w in inj.log_b}
    for eid, rep in placed:
        assert (eid in a) != (eid in b)
        assert eid in (a if rep == "A" else b)
    # the two untouched distractors stay in the shared prefix
    assert len(a & b) == 2


def test_partition_len_is_capped_by_available_distractors():
    inj = inject(make_instance(1, 2), concurrent_frac=1.0, seed=2, partition_len=10)
    assert len(inj.params["partition_events"]["p0"]) == 2


@pytest.mark.parametrize("frac,label", [(0.0, "serial"), (1.0, "concurrent")])
def test_labels_survive_partition(frac, label):
    for seed in range(30):
        inj = inject(make_instance(1, 6), concurrent_frac=frac, seed=seed, partition_len=4)
        assert inj.pair_labels["p0"] == label


def test_serial_pair_with_partition_gives_gate_work_but_no_conflict():
    # devices write distractors apart, then sync, then the new fact: the gate
    # should flag distractor pairs (they really are concurrent) but never the
    # conflict pair, which is ordered
    fired_somewhere = False
    for seed in range(30):
        inj = inject(make_instance(1, 6), concurrent_frac=0.0, seed=seed, partition_len=4)
        c = check(inj, replay(inj))
        assert c.ok
        assert c.n_flagged_conflict == 0
        fired_somewhere |= c.n_flagged > 0
    assert fired_somewhere


def test_gate_load_grows_with_partition_length():
    loads = []
    for plen in (0, 2, 4, 6):
        total = 0
        for seed in range(40):
            inj = inject(make_instance(1, 6), concurrent_frac=1.0, seed=seed, partition_len=plen)
            c = check(inj, replay(inj))
            assert c.ok and c.n_flagged_conflict == 1
            total += c.n_flagged
        loads.append(total / 40)
    assert loads[0] == 1.0
    assert loads == sorted(loads) and loads[-1] > 2.0


@settings(max_examples=150, deadline=None)
@given(
    n_pairs=st.integers(1, 4),
    n_distractors=st.integers(0, 10),
    plen=st.integers(1, 5),
    frac=st.sampled_from([0.0, 0.5, 1.0]),
    seed=st.integers(0, 10_000),
    mode=st.sampled_from(["preserved", "stripped", "skewed"]),
)
def test_loro_agrees_with_injector_under_partition(n_pairs, n_distractors, plen, frac, seed, mode):
    fm = "per_instance" if n_pairs == 1 else "within_instance"
    inj = inject(make_instance(n_pairs, n_distractors), concurrent_frac=frac, seed=seed,
                 serial_mode=mode, frac_mode=fm, partition_len=plen)
    c = check(inj, replay(inj))
    assert c.ok, c.relation_mismatches[:3] + c.label_mismatches[:3]
    assert c.n_flagged_conflict == c.n_labelled_concurrent
    # every event the injector placed lands exactly once in Loro
    res = replay(inj)
    loro_events = [e.event_id for e in res.replicas["A"].entries()]
    assert sorted(loro_events) == sorted({w.event_id for w in inj.log_a + inj.log_b})
