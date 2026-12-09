from __future__ import annotations

import json

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.injector import inject
from src.replica.replay import ReplayError, check, main, replay
from src.schema import to_jsonl_line
from tests.helpers import make_instance


@pytest.mark.parametrize("frac", [0.0, 1.0])
def test_single_pair_agrees_with_injector(frac):
    inj = inject(make_instance(), concurrent_frac=frac, seed=3)
    res = replay(inj)
    c = check(inj, res)
    assert c.ok, c.relation_mismatches + c.label_mismatches
    assert c.n_flagged_conflict == (1 if frac == 1.0 else 0)


def test_every_write_lands_once_and_on_its_writer():
    inj = inject(make_instance(n_pairs=1, n_distractors=5), concurrent_frac=1.0, seed=1)
    res = replay(inj)
    events = {e.event_id for e in res.replicas["A"].entries()}
    assert events == {w.event_id for w in res.writes}
    for w in res.writes:
        if w.pair_id is not None:
            assert res.writer[w.event_id] == w.replica


def test_serial_text_never_reaches_loro_when_stripped():
    inj = inject(make_instance(), concurrent_frac=1.0, seed=1, serial_mode="stripped")
    res = replay(inj)
    assert all("2024" not in e.text for e in res.replicas["A"].entries())


def test_conflict_pairs_share_a_slot_for_the_lww_baselines():
    inj = inject(make_instance(), concurrent_frac=1.0, seed=1)
    res = replay(inj)
    view = res.replicas["A"].slot_view()
    assert set(view) == {"p0"}


def test_replay_refuses_a_history_it_cannot_reproduce_exactly():
    inj = inject(make_instance(n_distractors=0), concurrent_frac=1.0, seed=1)
    # make the new write claim it saw the old write, while the old write's
    # replica keeps writing: no all-or-nothing pull reproduces that
    new = next(w for w in inj.log_a + inj.log_b if w.role_in_conflict == "new")
    old = next(w for w in inj.log_a + inj.log_b if w.role_in_conflict == "old")
    new.vv = dict(new.vv)
    new.vv[old.replica] = 0
    new.vv[new.replica] = 2
    with pytest.raises(ReplayError):
        replay(inj)


@settings(max_examples=60, deadline=None)
@given(
    n_pairs=st.integers(1, 4),
    n_distractors=st.integers(0, 6),
    frac=st.sampled_from([0.0, 0.25, 0.5, 0.75, 1.0]),
    seed=st.integers(0, 10_000),
    mode=st.sampled_from(["preserved", "stripped", "skewed"]),
)
def test_loro_history_matches_injector_everywhere(n_pairs, n_distractors, frac, seed, mode):
    inst = make_instance(n_pairs, n_distractors)
    fm = "per_instance" if n_pairs == 1 else "within_instance"
    inj = inject(inst, concurrent_frac=frac, seed=seed, serial_mode=mode, frac_mode=fm)
    c = check(inj, replay(inj))
    assert c.ok, c.relation_mismatches[:3] + c.label_mismatches[:3]
    assert c.n_flagged_conflict == c.n_labelled_concurrent


def test_cli_on_a_jsonl_file(tmp_path):
    path = tmp_path / "inst.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for i in range(5):
            f.write(to_jsonl_line(make_instance(iid=f"i{i}")) + "\n")
        f.write(to_jsonl_line(make_instance(n_pairs=3, iid="multi")) + "\n")
    out = tmp_path / "report.json"
    assert main(["--instances", str(path), "--fracs", "0,1.0", "--out", str(out)]) == 0
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert rep["summary"]["runs"] == 12
    assert rep["summary"]["label_mismatches"] == 0
