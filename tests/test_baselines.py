"""Sync-policy baselines: which fact survives, and the runner wiring. No network."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest
import yaml

from src import runner
from src.injector import inject
from src.replica.baselines import correct, device_clock, main as survival_main, resolve
from src.replica.replay import replay
from src.schema import to_jsonl_line
from src.systems import resolved_sys
from src.systems.resolved_sys import ResolvedMemorySystem
from tests.helpers import make_instance


def run(policy, frac, seed=3, skew=0.0, clock_seed=0, inst=None):
    inst = inst or make_instance(1, 4)
    inj = inject(inst, concurrent_frac=frac, seed=seed)
    clock, _ = device_clock(inst, skew, clock_seed)
    return inj, resolve(replay(inj, clock=clock), policy)


# -- policies -----------------------------------------------------------------

@pytest.mark.parametrize("policy", ["loro_lww", "wall_lww"])
def test_lww_keeps_new_fact_when_pair_is_ordered(policy):
    for seed in range(20):
        _, r = run(policy, 0.0, seed)
        assert r.survivors["p0"] == "new"
        assert r.n_dropped == 1


def test_loro_lww_on_concurrent_pairs_is_decided_by_peer_id():
    # equal Lamport times, so the higher peer id (replica B) always wins and
    # which fact survives depends only on where the injector put the old fact
    kept = set()
    for seed in range(40):
        inj, r = run("loro_lww", 1.0, seed)
        old_on_b = inj.pair_placement["p0"]["old_replica"] == "B"
        assert r.survivors["p0"] == ("old" if old_on_b else "new")
        kept.add(r.survivors["p0"])
    assert kept == {"old", "new"}


def test_wall_lww_follows_session_dates_without_skew():
    for seed in range(20):
        _, r = run("wall_lww", 1.0, seed)
        assert r.survivors["p0"] == "new"


def test_wall_lww_flips_once_skew_exceeds_the_date_gap():
    # old and new sessions are about 4 months apart in the fixture
    flipped = 0
    for cs in range(60):
        _, r = run("wall_lww", 1.0, seed=1, skew=24 * 365, clock_seed=cs)
        flipped += r.survivors["p0"] == "old"
        _, small = run("wall_lww", 1.0, seed=1, skew=24, clock_seed=cs)
        assert small.survivors["p0"] == "new"
    assert 0 < flipped < 60


def test_keep_both_drops_nothing():
    _, r = run("keep_both", 1.0)
    assert r.survivors["p0"] == "both" and r.n_dropped == 0


def test_correct_truth_table():
    assert correct("new", "new") is True
    assert correct("old", "new") is False
    assert correct("new", "old") is False      # LWW deleted the history the question asks about
    assert correct("both", "new") is None      # the reader decides
    assert correct("both", "both") is True
    assert correct("new", "both") is False


# -- system ------------------------------------------------------------------

class FakeClient:
    def __init__(self):
        self.prompts = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.prompts.append(kw["messages"][-1]["content"])
        msg = SimpleNamespace(content="Toyota model 0")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))


CFG = {"model": "m", "base_url": "http://localhost:1/v1", "max_tokens": 16}


def test_system_shows_only_the_kept_memory():
    inst = make_instance(1, 3)
    inj = inject(inst, concurrent_frac=0.0, seed=2)
    fc = FakeClient()
    s = ResolvedMemorySystem(CFG, "loro_lww", client=fc)
    s.reset("k"), s.bind_instance(inst), s.ingest(inj)
    a = s.answer(inj, inj.questions[0])
    assert a.text == "Toyota model 0" and a.error is None
    assert "Toyota" in fc.prompts[0] and "Honda" not in fc.prompts[0]
    assert a.meta["survivor"] == "new" and a.meta["n_dropped"] == 1


def test_system_presentation_order_is_seeded():
    inst = make_instance(1, 5)
    inj = inject(inst, concurrent_frac=1.0, seed=2)
    renders = []
    for _ in range(2):
        s = ResolvedMemorySystem(CFG, "keep_both", client=FakeClient())
        s.bind_instance(inst), s.ingest(inj)
        renders.append(s.render(inj))
    assert renders[0] == renders[1]


def test_system_refuses_without_the_matching_instance():
    inst = make_instance(1, 3)
    inj = inject(inst, concurrent_frac=1.0, seed=2)
    s = ResolvedMemorySystem(CFG, "wall_lww", client=FakeClient())
    with pytest.raises(RuntimeError):
        s.ingest(inj)


def test_wall_lww_label_carries_skew():
    assert ResolvedMemorySystem(CFG, "wall_lww", client=FakeClient()).label == "wall_lww"
    assert ResolvedMemorySystem(CFG | {"skew_hours": 168}, "wall_lww", client=FakeClient()).label == "wall_lww@168h"


# -- runner end to end -------------------------------------------------------

def test_runner_scores_a_baseline_end_to_end(tmp_path, monkeypatch):
    inst_path = tmp_path / "inst.jsonl"
    with open(inst_path, "w", encoding="utf-8") as f:
        for i in range(4):
            f.write(to_jsonl_line(make_instance(1, 3, iid=f"i{i}")) + "\n")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "base_url": "http://localhost:1/v1", "model": "m",
        "systems": {"wall_lww": {"max_tokens": 16, "skew_hours": 0}},
    }), encoding="utf-8")
    out = tmp_path / "res.jsonl"
    monkeypatch.setattr(resolved_sys, "make_client", lambda cfg: FakeClient())

    argv = ["runner", "--instances", str(inst_path), "--config", str(cfg_path),
            "--system", "wall_lww", "--fracs", "0,1.0", "--serial-modes", "stripped",
            "--skew-hours", "168", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    runner.main()
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 8
    assert all(r["system"] == "wall_lww@168h" and r["memory_meta"]["policy"] == "wall_lww" for r in rows)
    assert all(r["key"].split("|")[1] == "wall_lww@168h" for r in rows)

    runner.main()  # resume: nothing new
    assert len(out.read_text(encoding="utf-8").splitlines()) == 8


def test_survival_cli(tmp_path):
    p = tmp_path / "inst.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for i in range(6):
            f.write(to_jsonl_line(make_instance(1, 3, iid=f"s{i}")) + "\n")
    out = tmp_path / "surv.json"
    assert survival_main(["--instances", str(p), "--skews", "0,8760", "--out", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    loro_conc = [t for t in data["table"] if t["policy"] == "loro_lww" and t["frac"] == 1.0][0]
    assert loro_conc["n"] == 6 and loro_conc["kept_new"] + loro_conc["kept_old"] == 6


# -- causal_rule (version 2 of the proposed system) ---------------------------

@pytest.mark.parametrize("seed", range(8))
def test_causal_rule_ordered_keeps_new_without_flag(seed):
    _, r = run("causal_rule", 0.0, seed=seed, skew=720.0)
    assert r.survivors["p0"] == "new"
    assert r.extra["uncertain"] == []


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("skew", [0.0, 168.0])
def test_causal_rule_concurrent_falls_back_to_wall_clock(seed, skew):
    _, rc = run("causal_rule", 1.0, seed=seed, skew=skew)
    _, rw = run("wall_lww", 1.0, seed=seed, skew=skew)
    assert rc.survivors == rw.survivors
    assert rc.extra["uncertain"] == ["p0"]


def test_causal_rule_label_carries_skew():
    s = ResolvedMemorySystem(CFG | {"skew_hours": 168}, "causal_rule", client=FakeClient())
    assert s.label == "causal_rule@168h"
