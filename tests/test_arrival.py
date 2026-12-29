"""Cloud arrival order and the Mem0 arrival mode. No network, no LLM."""

from __future__ import annotations

import itertools
import sys
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.injector import inject, vv_dominates
from src.replica.arrival import arrival_order, offline_device, pair_arrival
from tests.helpers import make_instance


def _check_causal(order):
    pos = {w.event_id: i for i, (w, _) in enumerate(order)}
    for (u, _), (v, _) in itertools.combinations(order, 2):
        if vv_dominates(v.vv, u.vv):
            assert pos[u.event_id] < pos[v.event_id]
        if vv_dominates(u.vv, v.vv):
            assert pos[v.event_id] < pos[u.event_id]


def test_ordered_pairs_always_arrive_old_then_new():
    for seed in range(30):
        inj = inject(make_instance(1, 4), concurrent_frac=0.0, seed=seed)
        order, _ = arrival_order(inj, seed)
        assert pair_arrival(order)["p0"] == "new_last"


def test_concurrent_pair_arrives_with_the_offline_device_last():
    seen = set()
    for seed in range(40):
        inj = inject(make_instance(1, 4), concurrent_frac=1.0, seed=seed)
        order, offline = arrival_order(inj, seed)
        place = inj.pair_placement["p0"]
        last = "old_last" if place["old_replica"] == offline else "new_last"
        assert pair_arrival(order)["p0"] == last
        seen.add(last)
    assert seen == {"old_last", "new_last"}


def test_arrival_is_deterministic_and_each_write_arrives_once():
    inj = inject(make_instance(2, 5), concurrent_frac=1.0, seed=4, frac_mode="within_instance")
    a, _ = arrival_order(inj, 9)
    b, _ = arrival_order(inj, 9)
    assert [w.event_id for w, _ in a] == [w.event_id for w, _ in b]
    ids = [w.event_id for w, _ in a]
    assert len(ids) == len(set(ids)) == len({w.event_id for w in inj.log_a + inj.log_b})
    assert offline_device(inj, 9) in ("A", "B")


@settings(max_examples=120, deadline=None)
@given(
    n_pairs=st.integers(1, 3),
    n_distractors=st.integers(0, 6),
    plen=st.integers(0, 4),
    frac=st.sampled_from([0.0, 0.5, 1.0]),
    seed=st.integers(0, 5000),
)
def test_arrival_order_respects_causality(n_pairs, n_distractors, plen, frac, seed):
    fm = "per_instance" if n_pairs == 1 else "within_instance"
    inj = inject(make_instance(n_pairs, n_distractors), concurrent_frac=frac, seed=seed,
                 frac_mode=fm, partition_len=plen)
    order, _ = arrival_order(inj, seed)
    _check_causal(order)
    for pid, label in inj.pair_labels.items():
        if label == "serial":
            assert pair_arrival(order)[pid] == "new_last"


# -- Mem0 adapter with a fake Memory -----------------------------------------

class FakeMemory:
    def __init__(self):
        self.adds = []

    @classmethod
    def from_config(cls, config):
        return cls()

    def add(self, text, user_id, metadata):
        self.adds.append((user_id, metadata["event_id"], metadata["device"]))

    def search(self, q, user_id, limit):
        return {"results": [{"memory": "User drives a Toyota", "metadata": {"device": "B", "vv_a": 1, "vv_b": 2}}]}

    def reset(self):
        pass


@pytest.fixture
def fake_mem0(monkeypatch):
    mod = ModuleType("mem0")
    mod.Memory = FakeMemory
    monkeypatch.setitem(sys.modules, "mem0", mod)


class FakeClient:
    def __init__(self):
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.prompts.append(kw["messages"][-1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Toyota"))],
                               usage=None)


def make_sys(monkeypatch, tmp_path, mode):
    from src.systems import mem0_sys
    fc = FakeClient()
    monkeypatch.setattr(mem0_sys, "make_client", lambda cfg: fc)
    cfg = {"model": "m", "base_url": "http://localhost:1/v1", "state_root": str(tmp_path),
           "ingest_mode": mode, "embedder": {"provider": "huggingface"}}
    return mem0_sys.Mem0System(cfg), fc


def test_arrival_mode_feeds_one_store_in_arrival_order(fake_mem0, monkeypatch, tmp_path):
    s, fc = make_sys(monkeypatch, tmp_path, "arrival")
    assert s.label == "mem0_arrival"
    inj = inject(make_instance(1, 3), concurrent_frac=1.0, seed=5)
    s.reset("run1")
    s.ingest(inj)
    adds = s._memory.adds
    assert {u for u, _, _ in adds} == {"run1__cloud"}
    expect, _ = arrival_order(inj, 0)
    assert [e for _, e, _ in adds] == [w.event_id for w, _ in expect]
    a = s.answer(inj, inj.questions[0])
    assert a.meta["arrival"] in ("old_last", "new_last")
    assert "vv=" not in fc.prompts[0]


def test_per_device_mode_is_unchanged(fake_mem0, monkeypatch, tmp_path):
    s, fc = make_sys(monkeypatch, tmp_path, "per_device")
    assert not hasattr(s, "label")
    inj = inject(make_instance(1, 3), concurrent_frac=1.0, seed=5)
    s.reset("run2")
    s.ingest(inj)
    assert {u for u, _, _ in s._memory.adds} == {"run2__devA", "run2__devB"}
    s.answer(inj, inj.questions[0])
    assert "vv=" in fc.prompts[0]
