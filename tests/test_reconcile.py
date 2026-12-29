"""The conflict filter, with fake models. No network and no real model weights."""

from __future__ import annotations

import json
import re
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from hypothesis import given, settings, strategies as st

from src import runner
from src.injector import inject
from src.replica.baselines import device_clock
from src.replica.loro_replica import MemoryReplica
from src.replica.reconcile import (
    BOTH_TRUE,
    CLOCK_ORDER,
    ORDERED,
    PENDING,
    SUPERSEDED,
    UNRESOLVED,
    FilterConfig,
    LLMReconciler,
    funnel_table,
    parse_verdict,
    reconcile_prompt,
    run_filter,
    sync_notes,
    trace_conflicts,
    user_sentences,
    value_overlap,
    values,
)
from src.replica.replay import replay
from src.schema import to_jsonl_line
from src.systems import filter_sys
from src.systems.filter_sys import FilteredMemorySystem
from tests.helpers import make_instance


class WordEmbedder:
    """Bag of words, so sentences sharing words are similar."""

    def encode(self, sentences):
        vocab = sorted({w for s in sentences for w in re.findall(r"\w+", s.lower())})
        idx = {w: i for i, w in enumerate(vocab)}
        out = np.zeros((len(sentences), len(vocab)))
        for i, s in enumerate(sentences):
            for w in re.findall(r"\w+", s.lower()):
                out[i, idx[w]] = 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class CarNLI:
    """Honda against Toyota is a contradiction; nothing else is."""

    def __init__(self):
        self.calls = 0

    def contradiction(self, pairs):
        self.calls += len(pairs)
        return np.array([0.9 if {"honda", "toyota"} <= set((a + " " + b).lower().split()) else 0.1
                         for a, b in pairs])


class FixedReconciler:
    def __init__(self, verdict="A"):
        self.verdict, self.calls = verdict, []

    def decide(self, a, b, gap):
        self.calls.append((a, b, gap))
        return self.verdict, {"prompt_tokens": 5, "completion_tokens": 1}


def replayed(frac, seed=2, distractors=3, skew=0.0):
    inst = make_instance(1, distractors)
    inj = inject(inst, concurrent_frac=frac, seed=seed)
    clock, _ = device_clock(inst, skew)
    return inst, inj, replay(inj, clock=clock)


CFG = FilterConfig(pair_threshold=0.3, use_nli=True)
DEFAULT = FilterConfig(pair_threshold=0.3, rank_nli=False)


# -- sentences ----------------------------------------------------------------

def test_user_sentences_skip_the_assistant_and_short_fragments():
    text = ("[session x]\nuser: I moved to Seattle last week. Ok.\nIs that far from here?\n"
            "assistant: Yes it is a long way from Boston.\nuser: I moved to Seattle last week.")
    assert user_sentences(text) == ["I moved to Seattle last week.", "Is that far from here?"]


# -- routing ------------------------------------------------------------------

def test_ordered_update_is_settled_by_causal_order_without_the_llm():
    for seed in range(20):
        _, _, res = replayed(0.0, seed)
        llm = FixedReconciler()
        rep = run_filter(res, WordEmbedder(), CarNLI(), llm, CFG)
        decs = res.replicas["A"].decisions()
        assert llm.calls == [] and rep.n_ordered_free == 1
        assert trace_conflicts(res, rep, decs)["p0"]["outcome"] == "new_current"


def test_concurrent_conflict_reaches_the_llm_once_and_its_verdict_is_applied():
    for verdict in ("A", "B"):
        _, _, res = replayed(1.0)
        llm = FixedReconciler(verdict)
        rep = run_filter(res, WordEmbedder(), CarNLI(), llm, CFG)
        assert len(llm.calls) == 1 and rep.n_llm == 1
        d = res.replicas["A"].decisions()[0]
        assert d["stage"] == "llm" and d["status"] == SUPERSEDED
        assert d["current"] == d["a" if verdict == "A" else "b"]


@pytest.mark.parametrize("verdict,status", [("BOTH", BOTH_TRUE), ("UNCLEAR", UNRESOLVED)])
def test_verdicts_that_pick_no_winner(verdict, status):
    _, _, res = replayed(1.0)
    run_filter(res, WordEmbedder(), CarNLI(), FixedReconciler(verdict), CFG)
    assert res.replicas["A"].decisions()[0]["status"] == status


def test_without_a_reconciler_concurrent_hits_stay_pending():
    _, _, res = replayed(1.0)
    rep = run_filter(res, WordEmbedder(), CarNLI(), None, CFG, write_back=True)
    assert res.replicas["A"].decisions()[0]["status"] == PENDING and rep.n_llm == 0


def test_unrelated_sentences_never_reach_nli_or_llm():
    _, _, res = replayed(1.0)
    nli, llm = CarNLI(), FixedReconciler()
    rep = run_filter(res, WordEmbedder(), nli, llm, FilterConfig(pair_threshold=0.99))
    assert rep.n_paired == 0 and nli.calls == 0 and llm.calls == []


def test_nli_below_threshold_stops_the_pair():
    class Calm:
        def contradiction(self, pairs):
            return np.zeros(len(pairs))
    _, _, res = replayed(1.0)
    llm = FixedReconciler()
    rep = run_filter(res, WordEmbedder(), Calm(), llm, CFG)
    assert rep.n_nli == 0 and llm.calls == []


def test_gate_off_sends_ordered_conflicts_to_the_llm():
    _, _, res = replayed(0.0)
    llm = FixedReconciler()
    rep = run_filter(res, WordEmbedder(), CarNLI(), llm,
                     FilterConfig(pair_threshold=0.3, gate=False, use_nli=True))
    assert len(llm.calls) == 1 and rep.n_ordered_free == 0


def test_nli_off_lets_pairing_decide():
    _, _, res = replayed(1.0)
    llm = FixedReconciler()
    rep = run_filter(res, WordEmbedder(), None, llm, FilterConfig(pair_threshold=0.3, use_nli=False))
    assert rep.n_nli_calls == 0 and len(llm.calls) >= 1


def test_clock_hint_is_optional():
    _, _, res = replayed(1.0)
    llm = FixedReconciler()
    run_filter(res, WordEmbedder(), CarNLI(), llm, FilterConfig(pair_threshold=0.3, use_clock_hint=False))
    assert llm.calls[0][2] is None
    _, _, res = replayed(1.0)
    llm = FixedReconciler()
    run_filter(res, WordEmbedder(), CarNLI(), llm, CFG)
    assert llm.calls[0][2] is not None


def test_default_filter_never_calls_nli_and_notes_order_only():
    for seed in range(20):
        _, _, res = replayed(0.0, seed)
        nli, llm = CarNLI(), FixedReconciler()
        rep = run_filter(res, WordEmbedder(), nli, llm, DEFAULT)
        decs = res.replicas["A"].decisions()
        assert nli.calls == 0 and llm.calls == [] and rep.n_ordered_free >= 1
        assert {d["status"] for d in decs} == {ORDERED}
        assert trace_conflicts(res, rep, decs)["p0"]["outcome"] == "new_later"


def test_default_filter_sends_the_concurrent_conflict_to_the_llm():
    _, _, res = replayed(1.0)
    llm = FixedReconciler("B")
    run_filter(res, WordEmbedder(), None, llm, DEFAULT)
    assert any("Honda" in a + b and "Toyota" in a + b for a, b, _ in llm.calls)


def test_order_note_does_not_claim_a_replacement():
    d = {"a": "A#0", "b": "B#0", "sent_a": "early", "sent_b": "late",
         "status": ORDERED, "later": "B#0", "earlier": "A#0"}
    note = sync_notes([d])
    assert "replaced" not in note.lower() and note.index('"late"') < note.index('"early"')


def test_norank_system_loads_no_nli_model(monkeypatch):
    def fail(m):
        raise AssertionError("NLI model should not load")
    monkeypatch.setattr(filter_sys, "CrossEncoderNLI", fail)
    FilteredMemorySystem(SYS, "filter_norank", client=FakeClient(), embedder=WordEmbedder())


class Fixed:
    """Two sessions from given sentences, concurrent, no injector."""

    def __init__(self, a, b):
        from src.replica.replay import ReplayResult
        x, y = MemoryReplica("A", 1), MemoryReplica("B", 2)
        x.write(a, wall_ts=0), y.write(b, wall_ts=1)
        x.sync_with(y)
        self.res = ReplayResult("i", {"A": x, "B": y}, {}, [], {})


def test_identical_chatter_is_never_sent_to_the_llm():
    s = "user: I need help setting up automatic backups for my files."
    f = Fixed(s, s)
    llm = FixedReconciler()
    rep = run_filter(f.res, WordEmbedder(), None, llm, DEFAULT)
    assert llm.calls == [] and rep.n_paired == 0


def test_near_copies_with_different_values_are_kept():
    f = Fixed("user: I have tried three Korean restaurants so far.",
              "user: I have tried four Korean restaurants so far.")
    llm = FixedReconciler()
    run_filter(f.res, WordEmbedder(), None, llm, FilterConfig(pair_threshold=0.3, rank_nli=False, dup_cos=0.5))
    assert len(llm.calls) == 1


def test_nli_ranking_beats_similarity_without_cutting():
    a = "user: I love hiking with my dog in the hills. My car is a Honda now."
    b = "user: I love hiking with my dog in the hills nearby. My car is a Toyota now."

    class Prefers(CarNLI):
        pass
    f = Fixed(a, b)
    llm = FixedReconciler()
    cfg = FilterConfig(pair_threshold=0.3, dup_cos=2.0, rank_nli=True, rank_values=False, shown_k=1)
    run_filter(f.res, WordEmbedder(), Prefers(), llm, cfg)
    assert "Honda" in llm.calls[0][0] and "Toyota" in llm.calls[0][1]

    class Calm:
        def contradiction(self, pairs):
            return np.zeros(len(pairs))
    f = Fixed(a, b)
    llm = FixedReconciler()
    run_filter(f.res, WordEmbedder(), Calm(), llm, cfg)
    assert len(llm.calls) == 1       # ranking never drops a pair


YOGA = ("user: My yoga classes are twice a week at the studio. I love hiking with my dog in the hills.",
        "user: My yoga classes are three times a week at the studio. I love hiking with my dog in the hills.")
VCFG = FilterConfig(pair_threshold=0.3)


def test_value_difference_outranks_identical_chatter():
    f = Fixed(*YOGA)
    llm = FixedReconciler()
    run_filter(f.res, WordEmbedder(), None, llm, VCFG)
    assert "twice" in llm.calls[0][0] and "three" in llm.calls[0][1]


def test_value_overlap_needs_a_shared_topic():
    assert value_overlap("I tried three Korean restaurants here", "I tried four Korean restaurants here") > 0
    assert value_overlap("I tried three Korean restaurants", "My bike cost 400 dollars") == 0
    assert value_overlap("Three Korean restaurants nearby", "Three Korean restaurants around") == 0


def test_several_pairs_share_one_call():
    f = Fixed("user: I run five miles on Monday mornings. I swim two laps on Friday evenings.",
              "user: I run six miles on Monday mornings. I swim four laps on Friday evenings.")
    llm = FixedReconciler()
    rep = run_filter(f.res, WordEmbedder(), None, llm, VCFG)
    assert rep.n_llm == 1 and " | " in llm.calls[0][0]


@pytest.mark.parametrize("verdict", ["BOTH", "UNCLEAR"])
def test_no_verdict_on_differing_values_falls_back_to_the_clock(verdict):
    f = Fixed(*YOGA)
    run_filter(f.res, WordEmbedder(), None, FixedReconciler(verdict), VCFG)
    d = f.res.replicas["A"].decisions()[0]
    assert d["status"] == CLOCK_ORDER and d["later"] == "B#0" and d["verdict"] == verdict
    note = sync_notes([d])
    assert "can be wrong" in note and note.index("three") < note.index("twice")


def test_no_fallback_without_clocks_or_when_turned_off():
    for cfg in (FilterConfig(pair_threshold=0.3, use_clock_hint=False),
                FilterConfig(pair_threshold=0.3, clock_fallback=False)):
        f = Fixed(*YOGA)
        run_filter(f.res, WordEmbedder(), None, FixedReconciler("BOTH"), cfg)
        assert f.res.replicas["A"].decisions()[0]["status"] == BOTH_TRUE


def test_a_picked_side_beats_the_clock():
    f = Fixed(*YOGA)
    run_filter(f.res, WordEmbedder(), None, FixedReconciler("A"), VCFG)
    assert f.res.replicas["A"].decisions()[0]["current"] == "A#0"


def test_values_finds_counts_days_and_times():
    assert values("I go twice a week on Friday at 7:30, 25 times.") == {"twice", "friday", "7:30", "25"}


# -- write-back ---------------------------------------------------------------

def test_decision_syncs_so_the_second_device_needs_no_llm():
    _, _, res = replayed(1.0)
    rep = run_filter(res, WordEmbedder(), CarNLI(), FixedReconciler(), CFG)
    a, b = res.replicas["A"], res.replicas["B"]
    assert a.state() == b.state() and len(b.decisions()) == 1 and rep.decision_bytes > 0


def test_decision_key_does_not_depend_on_argument_order():
    r = MemoryReplica("A", 1)
    r.record_decision("x", "y", {"v": 1})
    r.record_decision("y", "x", {"v": 2})
    assert r.decisions() == [{"v": 2}]


def test_concurrent_decisions_on_one_pair_converge():
    a, b = MemoryReplica("A", 1), MemoryReplica("B", 2)
    a.record_decision("x", "y", {"by": "A"})
    b.record_decision("x", "y", {"by": "B"})
    a.sync_with(b)
    assert a.state() == b.state() and len(a.decisions()) == 1


def test_decisions_do_not_disturb_writes_or_the_gate():
    a, b = MemoryReplica("A", 1), MemoryReplica("B", 2)
    x = a.write("one", wall_ts=0)
    a.record_decision("p", "q", {"v": 1})
    y = b.write("two", wall_ts=0)
    z = a.write("three", wall_ts=1)
    a.sync_with(b)
    assert a.relation(x, z) == "before" and a.concurrent(x, y) and a.concurrent(z, y)


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 10_000), st.sampled_from([0.0, 1.0]), st.integers(0, 5),
       st.sampled_from(["A", "B", "BOTH", "UNCLEAR"]))
def test_filter_always_converges_and_keeps_every_entry(seed, frac, n, verdict):
    _, _, res = replayed(frac, seed, n)
    before = len(res.replicas["A"].entries())
    run_filter(res, WordEmbedder(), CarNLI(), FixedReconciler(verdict), CFG)
    a, b = res.replicas["A"], res.replicas["B"]
    assert a.state() == b.state() and len(a.entries()) == before


def test_filter_is_deterministic():
    runs = []
    for _ in range(2):
        _, _, res = replayed(1.0)
        run_filter(res, WordEmbedder(), CarNLI(), FixedReconciler(), CFG)
        runs.append(res.replicas["A"].decisions())
    assert runs[0] == runs[1]


def test_filter_sees_no_labels():
    """Same text and order, different labels: same decisions."""
    _, inj, res = replayed(1.0)
    run_filter(res, WordEmbedder(), CarNLI(), FixedReconciler(), CFG)
    first = res.replicas["A"].decisions()
    _, inj2, res2 = replayed(1.0)
    for w in res2.writes:
        w.pair_id = None
    run_filter(res2, WordEmbedder(), CarNLI(), FixedReconciler(), CFG)
    assert res2.replicas["A"].decisions() == first


# -- reconciler ---------------------------------------------------------------

@pytest.mark.parametrize("reply,want", [
    ("A", "A"), (" b.", "B"), ("Both", "BOTH"), ("UNCLEAR", "UNCLEAR"),
    ("", "UNCLEAR"), ("I think that", "UNCLEAR"), (None, "UNCLEAR"),
])
def test_parse_verdict(reply, want):
    assert parse_verdict(reply) == want


def test_prompt_states_clock_order_and_warns():
    p = reconcile_prompt("x", "y", -48.0)
    assert "note A 2.0 days after note B" in p and "wrong by several days" in p
    assert "clock" not in reconcile_prompt("x", "y", None).lower()


def test_failed_llm_call_leaves_the_conflict_open():
    def boom(**kw):
        raise RuntimeError("down")
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=boom)))
    _, _, res = replayed(1.0)
    rep = run_filter(res, WordEmbedder(), CarNLI(), LLMReconciler(client, "m"), CFG)
    assert rep.n_llm_errors == 1 and res.replicas["A"].decisions()[0]["status"] == UNRESOLVED


# -- notes --------------------------------------------------------------------

def test_notes_name_the_current_fact_and_keep_the_old_one():
    d = {"a": "A#0", "b": "B#0", "sent_a": "old fact", "sent_b": "new fact",
         "status": SUPERSEDED, "current": "B#0", "superseded": "A#0"}
    assert sync_notes([d]) == '- Current: "new fact" This replaced: "old fact"'
    assert sync_notes([d | {"status": PENDING}]) == ""


# -- funnel -------------------------------------------------------------------

def test_funnel_counts():
    base = {"instance": "i", "frac": 1.0, "plen": 0, "same_day": False}
    rows = [base | {"relation": "concurrent", "cos": 0.9, "scored": [(0.9, 0.8)], "real": True},
            base | {"relation": "concurrent", "cos": 0.2, "scored": [], "real": False},
            base | {"relation": "before", "cos": 0.9, "scored": [(0.9, 0.8)], "real": False},
            # similar sentence and contradictory sentence are different pairs: must not pass
            base | {"relation": "concurrent", "cos": 0.9, "scored": [(0.9, 0.1), (0.45, 0.9)], "real": False}]
    t = funnel_table(rows, [0.5], [0.5])[0]
    assert t["concurrent_per_inst"] == 3 and t["paired_concurrent_per_inst"] == 2
    assert t["llm_per_inst"] == 1 and t["ordered_free_per_inst"] == 1 and t["recall_final"] == 1


# -- system and runner --------------------------------------------------------

class FakeClient:
    def __init__(self, reply="A"):
        self.prompts, self.reply = [], reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.prompts.append(kw["messages"][-1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=2))


SYS = {"model": "m", "base_url": "http://localhost:1/v1", "max_tokens": 16, "pair_threshold": 0.3}


def test_system_keeps_both_facts_adds_a_note_and_counts_its_calls():
    inst = make_instance(1, 3)
    inj = inject(inst, concurrent_frac=1.0, seed=2)
    fc = FakeClient("B")
    s = FilteredMemorySystem(SYS, client=fc, embedder=WordEmbedder(), nli=CarNLI())
    s.reset("k"), s.bind_instance(inst), s.ingest(inj)
    a = s.answer(inj, inj.questions[0])
    assert a.n_llm_calls == 2 and a.prompt_tokens == 10 + 10
    reader = fc.prompts[-1]
    assert "Honda" in reader and "Toyota" in reader and "### Sync notes" in reader
    assert a.meta["conflict"]["stage"] == "decided"


def test_ablation_labels_and_settings():
    kw = dict(client=FakeClient(), embedder=WordEmbedder(), nli=CarNLI())
    assert FilteredMemorySystem(SYS, "filter_nogate", **kw).filter_cfg.gate is False
    assert FilteredMemorySystem(SYS, "filter_nli", **kw).filter_cfg.use_nli is True
    assert FilteredMemorySystem(SYS, **kw).filter_cfg.use_nli is False
    assert FilteredMemorySystem(SYS, "filter_norank", **kw).filter_cfg.rank_values is False
    assert FilteredMemorySystem(SYS, "filter_noclock", **kw).filter_cfg.use_clock_hint is False
    assert FilteredMemorySystem(SYS | {"skew_hours": 168}, **kw).label == "causal_filter@168h"


def test_runner_scores_the_filter_end_to_end(tmp_path, monkeypatch):
    inst_path = tmp_path / "inst.jsonl"
    with open(inst_path, "w", encoding="utf-8") as f:
        for i in range(3):
            f.write(to_jsonl_line(make_instance(1, 3, iid=f"i{i}")) + "\n")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "base_url": "http://localhost:1/v1", "model": "m",
        "systems": {"causal_filter": {"max_tokens": 16, "pair_threshold": 0.3}},
    }), encoding="utf-8")
    out = tmp_path / "res.jsonl"
    monkeypatch.setattr(filter_sys, "make_client", lambda cfg: FakeClient())
    monkeypatch.setattr(filter_sys, "SentenceEmbedder", lambda m: WordEmbedder())
    monkeypatch.setattr(filter_sys, "CrossEncoderNLI", lambda m: CarNLI())
    monkeypatch.setattr(sys, "argv", ["runner", "--instances", str(inst_path), "--config", str(cfg_path),
                                      "--system", "causal_filter", "--fracs", "0,1.0",
                                      "--serial-modes", "stripped", "--out", str(out)])
    runner.main()
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6 and all(r["error"] is None for r in rows)
    assert {r["n_llm_calls"] for r in rows if r["concurrent_frac"] == 0.0} == {1}
    assert {r["n_llm_calls"] for r in rows if r["concurrent_frac"] == 1.0} == {2}


def test_reconcile_debug_saves_the_real_conflict(tmp_path):
    from src.replica.reconcile_debug import dump

    out = tmp_path / "d.jsonl"
    n = dump([make_instance(1, 3)], WordEmbedder(), FixedReconciler("BOTH"), DEFAULT, str(out), skew=0.0)
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert n == len(rows) >= 1
    real = [r for r in rows if r["real"]]
    assert len(real) == 1 and real[0]["verdict"] == "BOTH" and real[0]["hours_b_after_a"] is not None
    assert {real[0]["a_role"], real[0]["b_role"]} == {"old", "new"}
