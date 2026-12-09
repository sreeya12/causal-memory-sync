"""Stale reassertion histories and the policies scored on them. No network, no model."""

from __future__ import annotations

import json

import pytest

from src.replica.reassert import POLICIES, build, main, resolve, survivor
from tests.helpers import make_instance


@pytest.mark.parametrize("plen", [0, 1, 3])
@pytest.mark.parametrize("variant", ["reassert", "revert"])
@pytest.mark.parametrize("seed", range(6))
def test_causal_structure(plen, variant, seed):
    h = build(make_instance(1, 4), partition_len=plen, variant=variant, seed=seed)
    hub = h.reps["A"]
    assert hub.relation(h.old, h.new) == "before"
    assert hub.relation(h.old, h.again) == "before"
    assert hub.relation(h.again, h.new) == "concurrent"
    assert h.reps["A"].state() == h.reps["B"].state()
    assert h.again.device == h.stale_device != h.new.device
    assert len(h.partition) == plen
    assert all(p.device == h.stale_device for p in h.partition)
    # every device ends up holding every entry exactly once
    assert len(hub.entries()) == 4 + 2 + 1


def test_reassertion_repeats_old_text_and_source():
    h = build(make_instance(1, 4), variant="reassert", seed=1)
    assert h.again.text == h.old.text
    assert h.again.event_id == h.old.event_id
    r = build(make_instance(1, 4), variant="revert", seed=1)
    assert r.again.text == r.old.text
    assert r.again.event_id != r.old.event_id


def outcome(policy, **kw):
    h = build(make_instance(1, 4), **kw)
    kept, flagged = resolve(h, policy)
    return survivor(h, kept), flagged


@pytest.mark.parametrize("seed", range(6))
def test_wall_clock_keeps_reassertion_without_skew(seed):
    assert outcome("wall_lww", seed=seed)[0] == "old"


@pytest.mark.parametrize("seed", range(6))
def test_loro_keeps_reassertion_once_stale_device_wrote_more(seed):
    # one extra offline write gives the stale device the higher Lamport time
    assert outcome("loro_lww", partition_len=1, seed=seed)[0] == "old"


@pytest.mark.parametrize("seed", range(6))
def test_causal_rule_alone_falls_back_to_clock(seed):
    s, flagged = outcome("causal_lww", seed=seed)
    assert s == "old" and flagged


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("policy", ["causal_prov", "causal_text"])
def test_checks_hide_reassertion(seed, policy):
    s, flagged = outcome(policy, partition_len=2, skew_hours=720, seed=seed)
    assert s == "new" and not flagged


@pytest.mark.parametrize("seed", range(6))
def test_revert_control(seed):
    assert outcome("causal_prov", variant="revert", seed=seed)[0] == "old"
    assert outcome("causal_text", variant="revert", seed=seed)[0] == "new"


def test_keep_both_shows_both():
    assert outcome("keep_both")[0] == "both"


def test_cli(tmp_path):
    from src.schema import to_jsonl_line
    p = tmp_path / "inst.jsonl"
    p.write_text("\n".join(to_jsonl_line(make_instance(1, 4, iid=f"t{i}")) for i in range(3)) + "\n",
                 encoding="utf-8")
    out = tmp_path / "s.json"
    assert main(["--instances", str(p), "--partition-lens", "0,1", "--skews", "0",
                 "--delays", "24", "--out", str(out)]) == 0
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["n_instances"] == 3
    assert len(d["rows"]) == 3 * 2 * 2 * len(POLICIES)
