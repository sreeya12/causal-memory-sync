"""Loader and pair recovery on small synthetic records shaped like the real data."""

import json

from src.injector import inject
from src.loader import load_longmemeval, mab_row_to_instance, mab_row_to_pair_instances
from src.pairing import FactIndex, answer_target, link_single_hop, parse_date, parse_facts


def _session(text, has_answer=True):
    return [{"role": "user", "content": text, "has_answer": has_answer},
            {"role": "assistant", "content": "Nice!"}]


# --------------------------------------------------------------------------
# LongMemEval
# --------------------------------------------------------------------------

def _lme_record(qid, question, answer, old_text, new_text):
    return {
        "question_id": qid,
        "question_type": "knowledge-update",
        "question": question,
        "answer": answer,
        "question_date": "2023/06/01 (Thu) 00:58",
        # new session listed first so order has to come from the dates
        "haystack_session_ids": [f"answer_{qid}_2", "d1", f"answer_{qid}_1"],
        "haystack_dates": ["2023/05/27 (Sat) 10:20", "2023/05/26 (Fri) 09:00",
                           "2023/05/25 (Thu) 20:21"],
        "haystack_sessions": [_session(new_text), _session("I like tea.", False),
                              _session(old_text)],
        "answer_session_ids": [f"answer_{qid}_1", f"answer_{qid}_2"],
    }


def test_answer_target_reads_the_evidence():
    old, new = _session("My best 5K was 27:45."), _session("New best: 25:50!")
    assert answer_target("What is my personal best?", "25:50", old, new)["target"] == "new"
    assert answer_target("What was my previous personal best?", "27:45", old, new)["target"] == "old"
    # "previous company" is a noun modifier; the evidence decides
    old, new = _session("Rachel works at Acme."), _session("Rachel moved to TechCorp.")
    q = "What company is Rachel, from my previous company, currently at?"
    assert answer_target(q, "TechCorp", old, new)["target"] == "new"
    assert answer_target("How often before? How often now?", "x", old, new)["target"] == "both"


def test_longmemeval_targets_abstention_and_opaque_ids(tmp_path):
    recs = [
        _lme_record("q1", "What is my 5K personal best?", "25:50",
                    "My best 5K was 27:45.", "New best: 25:50!"),
        _lme_record("q2", "What was my previous 5K personal best?", "27:45",
                    "My best 5K was 27:45.", "New best: 25:50!"),
        _lme_record("q3_abs", "What is my marathon best?", "Not enough information.",
                    "My best 5K was 27:45.", "New best: 25:50!"),
    ]
    p = tmp_path / "lme.json"
    p.write_text(json.dumps(recs), encoding="utf-8")

    insts = load_longmemeval(str(p), max_distractors=None)
    assert [i.instance_id for i in insts] == ["lme-q1", "lme-q2"]
    assert [i.pairs[0].target for i in insts] == ["new", "old"]

    inst = insts[0]
    pair = inst.pairs[0]
    assert inst.event(pair.old_event_id).role_in_conflict == "old"
    assert "27:45" in inst.event(pair.old_event_id).turns[0].content
    assert "25:50" in inst.event(pair.new_event_id).turns[0].content
    # the dataset's ids end in _1/_2 and would leak order through the header
    for e in inst.events:
        assert "answer_" not in e.event_id and not e.event_id.endswith(("_1", "_2"))
    assert set(inst.meta["source_ids"].values()) == {"answer_q1_1", "answer_q1_2", "d1"}

    inj = inject(inst, 1.0, seed=0, serial_mode="stripped")
    assert inj.questions[0]["target"] == "new"
    assert inj.questions[0]["new_has_order_cue"] is False
    assert inj.questions[0]["same_day"] is False


def test_longmemeval_cue_and_same_day_flags(tmp_path):
    cue = _lme_record("q1", "What is my 5K best?", "24:00",
                      "My best 5K was 27:45.", "I now run it in 24:00.")
    # the assistant's "now" is outside the evidence turns and must not count
    quiet = _lme_record("q2", "What is my 5K best?", "25:50",
                        "My best 5K was 27:45.", "New best: 25:50!")
    quiet["haystack_sessions"][0][1]["content"] = "Great, you are faster now!"
    same_day = _lme_record("q3", "What is my 5K best?", "25:50",
                           "My best 5K was 27:45.", "New best: 25:50!")
    same_day["haystack_dates"][0] = "2023/05/25 (Thu) 22:00"
    p = tmp_path / "lme.json"
    p.write_text(json.dumps([cue, quiet, same_day]), encoding="utf-8")

    pairs = [i.pairs[0] for i in load_longmemeval(str(p), max_distractors=None)]
    assert [x.new_has_order_cue for x in pairs] == [True, False, False]
    assert [x.same_day for x in pairs] == [False, False, True]


# --------------------------------------------------------------------------
# MemoryAgentBench
# --------------------------------------------------------------------------

CONTEXT = "\n".join([
    "Here is a list of facts:",
    "0. Roy Rogers is married to Dale Evans.",
    "1. Amala Paul is a citizen of India.",
    "2. Ferdowsi is famous for Shahnameh.",
    "3. The capital of Romania is Bucharest.",
    "4. Roy Rogers is married to John McVie.",
    "5. Amala Paul is a citizen of Belgium.",
    "6. The capital of Romania is Rajanpur.",
    "7. Roy Rogers is married to Linda Evans.",
])
# The real lists run to hundreds of facts, which is what makes relation words
# ("is married to", "is a citizen of") frequent and subject words rare.
_FILLER = [
    t.format(i=i)
    for i in range(100)
    for t in ("Person{i} is married to Spouse{i}.", "The capital of Land{i} is City{i}.",
              "Person{i} is a citizen of Land{i}.", "Person{i} is famous for Work{i}.")
]
CONTEXT += "\n" + "\n".join(f"{8 + k}. {t}" for k, t in enumerate(_FILLER))


def _mab_row(source):
    return {
        "context": CONTEXT,
        "questions": [
            "Who is Roy Rogers married to?",       # 0 -> 4 -> 7, pair (4, 7)
            "What is Ferdowsi famous for?",        # no conflict
            "What is the capital of Romania?",     # pair (3, 6)
            "Which country was rugby created in?", # answer India, subject not in question
        ],
        "answers": [["Linda Evans"], ["Shahnameh"], ["Rajanpur"], ["India"]],
        "metadata": {"source": source, "qa_pair_ids": [f"{source}_no{i}" for i in range(4)],
                     "previous_events": None, "keypoints": None},
    }


def test_link_single_hop_anchors_on_subject():
    index = FactIndex(parse_facts(CONTEXT))
    res = link_single_hop("Who is Roy Rogers married to?", ["Linda Evans"], index)
    assert res["status"] == "linked_new_is_later"
    assert res["new"][0] == 7 and [o[0] for o in res["old"]] == [0, 4]
    assert link_single_hop("What is Ferdowsi famous for?", ["Shahnameh"], index)["status"] == "no_conflict"
    assert link_single_hop("Which country was rugby created in?", ["India"],
                           index)["status"] == "no_anchored_fact"
    # gold names the earlier fact: flagged, not silently paired
    assert link_single_hop("What is the capital of Romania?", ["Bucharest"],
                           index)["status"] == "gold_is_not_latest"


def test_mab_row_to_instance():
    inst, status = mab_row_to_instance(_mab_row("factconsolidation_sh_6k"), 4)
    assert status == {"linked": 2, "no_conflict": 1, "no_anchored_fact": 1}
    assert [p.question_id for p in inst.pairs] == ["factconsolidation_sh_6k_no0",
                                                   "factconsolidation_sh_6k_no2"]
    num = {v: k for k, v in inst.meta["source_ids"].items()}
    p0 = inst.pairs[0]
    # old is the directly superseded fact; fact 0 stays a distractor
    assert (inst.meta["source_ids"][p0.old_event_id], inst.meta["source_ids"][p0.new_event_id]) == (4, 7)
    assert inst.event(num[0]).role_in_conflict == "distractor"
    assert inst.event(num[7]).serial == "fact 7"
    assert all(p.target == "new" for p in inst.pairs)
    # ids are opaque hashes, so the header cannot leak list position
    assert len({e.event_id for e in inst.events}) == len(inst.events)
    assert all(e.event_id.startswith("e") and len(e.event_id) == 11 for e in inst.events)

    inj = inject(inst, 1.0, seed=0, serial_mode="stripped", frac_mode="within_instance")
    assert set(inj.pair_labels.values()) == {"concurrent"}


def test_mab_multi_hop_row_is_skipped():
    inst, status = mab_row_to_instance(_mab_row("factconsolidation_mh_6k"), 0)
    assert inst is None and status == {"multi_hop_skipped": 4}


# -- FactConsolidation, one instance per pair ---------------------------------

def _fc(**kw):
    return mab_row_to_pair_instances(_mab_row("factconsolidation_sh_6k"), 4, **kw)


def test_pair_instances_have_one_pair_and_six_distractors():
    insts, status = _fc()
    assert status == {"linked": 2, "no_conflict": 1, "no_anchored_fact": 1}
    assert [i.pairs[0].gold_answer for i in insts] == ["Linda Evans", "Rajanpur"]
    for inst in insts:
        assert inst.dataset == "factconsolidation" and len(inst.pairs) == 1
        roles = [e.role_in_conflict for e in inst.events]
        assert len(roles) == 8 and roles.count("old") == 1 and roles.count("new") == 1
        assert roles.index("old") < roles.index("new")          # list order kept
        assert len({e.turns[0].content for e in inst.events}) == 8
        assert len({e.event_id for e in inst.events}) == 8


def test_pair_instance_holds_no_other_version_of_the_fact():
    roy = _fc()[0][0]
    texts = [e.turns[0].content for e in roy.events]
    assert sum("Roy Rogers is married to" in t for t in texts) == 2
    nums = roy.meta["source_ids"]
    p = roy.pairs[0]
    assert (nums[p.old_event_id], nums[p.new_event_id]) == (4, 7)
    assert roy.meta["n_older_versions"] == 1


def test_pair_instance_dates_are_spaced_and_parsable():
    inst = _fc(gap_days=3)[0][0]
    dates = [parse_date(e.serial) for e in inst.events]
    assert all(d is not None for d in dates)
    assert {(b - a).days for a, b in zip(dates, dates[1:])} == {3}


def test_pair_instances_are_seeded_and_deduplicated():
    a, b, c = _fc(seed=1)[0], _fc(seed=1)[0], _fc(seed=2)[0]
    texts = lambda insts: [[e.turns[0].content for e in i.events] for i in insts]
    assert texts(a) == texts(b) and texts(a) != texts(c)
    assert [i.instance_id for i in a] == [i.instance_id for i in c]   # id ignores the seed

    seen: set = set()
    first, _ = _fc(seen=seen)
    again, status = _fc(seen=seen)
    assert len(first) == 2 and again == [] and status["duplicate_of_earlier_row"] == 2


def test_pair_instances_skip_multi_hop_rows():
    insts, status = mab_row_to_pair_instances(_mab_row("factconsolidation_mh_6k"), 0)
    assert insts == [] and status == {"multi_hop_skipped": 4}


def test_pair_instance_runs_through_injector_replay_and_baselines():
    from src.replica.baselines import device_clock, resolve
    from src.replica.replay import replay

    inst = _fc()[0][0]
    for frac, label in ((0.0, "serial"), (1.0, "concurrent")):
        inj = inject(inst, frac, seed=0, serial_mode="stripped", frac_mode="per_instance")
        assert set(inj.pair_labels.values()) == {label}
        assert "2024-" not in inj.log_a[0].text                  # dates stripped
        clock, undated = device_clock(inst, 0.0)
        assert undated == 0
        res = replay(inj, clock=clock)
        assert resolve(res, "wall_lww").survivors[inst.pairs[0].pair_id] == "new"
        assert resolve(res, "keep_both").survivors[inst.pairs[0].pair_id] == "both"
