"""StateFuse baseline: adapter behaviour on the three cases, and the reader system. No network."""

from __future__ import annotations

import pytest

pytest.importorskip("statefuse")

from src.injector import inject
from src.replica import reassert as RA
from src.replica import replay as RP
from src.replica.baselines import device_clock
from src.replica.statefuse_adapter import kept_for_key, statefuse_replicas
from src.replica.statefuse_survival import survivor
from src.systems.statefuse_sys import CONFLICT_NOTICE, StateFuseSurfaceSystem
from tests.helpers import make_instance


def std(frac, seed, readout, skew=0.0):
    inst = make_instance(1, 4)
    inj = inject(inst, concurrent_frac=frac, seed=seed)
    roles = {w.event_id: w.role_in_conflict for w in inj.log_a + inj.log_b}
    clock, _ = device_clock(inst, skew, 0)
    with statefuse_replicas(RP):
        res = RP.replay(inj, clock=clock)
    kept, conflict = kept_for_key(res.replicas["A"], "p0", readout)
    return survivor(kept, roles), conflict


@pytest.mark.parametrize("seed", range(6))
def test_ordered_update_retracts_old(seed):
    assert std(0.0, seed, "statefuse_surface") == ("new", False)


@pytest.mark.parametrize("seed", range(6))
def test_concurrent_update_surfaces_conflict(seed):
    assert std(1.0, seed, "statefuse_surface") == ("both", True)
    s, c = std(1.0, seed, "statefuse_heuristic")
    assert c and s in ("new", "old")


@pytest.mark.parametrize("seed", range(4))
def test_heuristic_ranks_superseder_over_later_reassertion(seed):
    inst = make_instance(1, 4)
    roles = {"old0": "old", "new0": "new"}
    with statefuse_replicas(RA):
        h = RA.build(inst, partition_len=2, delay_h=24, seed=seed)
        r = RA.build(inst, partition_len=2, delay_h=24, variant="revert", seed=seed)
    assert survivor(kept_for_key(h.reps["A"], "p0", "statefuse_heuristic")[0], roles) == "new"
    assert survivor(kept_for_key(r.reps["A"], "p0", "statefuse_heuristic")[0], roles) == "new"
    assert survivor(kept_for_key(h.reps["A"], "p0", "statefuse_surface")[0], roles) == "both"


class _Msg:
    content = "Toyota model 0"


class _Choice:
    message = _Msg()


class _Resp:
    choices = [_Choice()]
    usage = None


class FakeClient:
    class chat:
        class completions:
            @staticmethod
            def create(**kw):
                FakeClient.last = kw
                return _Resp()


@pytest.mark.parametrize("frac,notice", [(0.0, False), (1.0, True)])
def test_surface_system_renders_conflict_notice(frac, notice):
    inst = make_instance(1, 4)
    inj = inject(inst, concurrent_frac=frac, seed=3)
    s = StateFuseSurfaceSystem({"model": "m"}, client=FakeClient())
    s.bind_instance(inst)
    s.reset("k")
    s.ingest(inj)
    ans = s.answer(inj, {"pair_id": "p0", "question": "What car, model 0?"})
    prompt = FakeClient.last["messages"][1]["content"]
    assert (CONFLICT_NOTICE in prompt) is notice
    assert ans.meta["conflict_surfaced"] is notice
    assert ans.n_llm_calls == 1
