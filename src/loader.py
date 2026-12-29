"""Dataset loaders. Every dataset comes out as a list of schema.Instance.

Pair recovery lives in src/pairing.py, shared with src/inspect_data.py, so the
inspection report and the loader agree on what counts as a pair.

Event ids are opaque hashes. Event.render() prints the id in the session
header even when serials are stripped, and the datasets' own ids leak order:
every LongMemEval knowledge-update pair has the old session ending in "_1" and
the new one in "_2", and a MemoryAgentBench fact's position is its number. The
original ids are kept in Instance.meta["source_ids"].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from datetime import datetime, timedelta

from .injector import find_order_cues
from .pairing import (FactIndex, answer_target, evidence_text, link_single_hop, parse_date,
                      parse_facts)
from .schema import ConflictPair, Event, Instance, Turn, to_jsonl_line

MAB_REPO = "ai-hyz/MemoryAgentBench"
MAB_SPLIT = "Conflict_Resolution"
# Bare JSON files with no extension; load_dataset(repo, split="train") cannot
# parse them, so the file is downloaded directly.
LME_REPO = "xiaowu0162/longmemeval"


def _opaque_id(*parts: str) -> str:
    return "e" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:10]


def _turns(raw_session) -> list[Turn]:
    out = []
    for t in raw_session:
        if isinstance(t, dict):
            out.append(Turn(role=str(t.get("role", "user")), content=str(t.get("content", ""))))
        else:
            out.append(Turn(role="user", content=str(t)))
    return out


# --------------------------------------------------------------------------
# LongMemEval knowledge-update  (primary dataset: 72 usable instances)
# --------------------------------------------------------------------------

def load_longmemeval(
    path: str | None = None,
    revision: str | None = None,
    max_distractors: int | None = 6,
    variant: str = "s",
) -> list[Instance]:
    """Load knowledge-update instances, one pair each.

    Abstention instances (question_id ending in _abs) are skipped: they ask
    about something neither evidence session mentions, so there is no conflict
    to split.

    Each pair carries a `target` (see pairing.answer_target). Most ask for the
    new fact; some ask for the old one or both, and the scorer has to know.
    It also carries `new_has_order_cue`, from find_order_cues over the new
    session's evidence turns (the has_answer turns, so an assistant's "now"
    elsewhere in the session does not count), and `same_day`.

    max_distractors caps how many non-evidence sessions ride along. The full
    longmemeval_s haystack is about 115k tokens per instance, which makes Mem0
    ingestion cost dominate the whole pilot. Capping distractors keeps the
    question under test (does the system pick the right fact without an order)
    while cutting ingestion cost by roughly an order of magnitude. Set to None
    to keep the full haystack for a scale check on a subset.
    """
    if not path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(LME_REPO, f"longmemeval_{variant}", repo_type="dataset",
                               revision=revision)
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    instances: list[Instance] = []
    skipped: list[tuple[str, str]] = []

    for d in raw:
        if str(d.get("question_type", "")) != "knowledge-update":
            continue

        qid = str(d.get("question_id"))
        if "_abs" in qid:
            skipped.append((qid, "abstention question, no conflict"))
            continue
        sids = list(d.get("haystack_session_ids") or [])
        dates = list(d.get("haystack_dates") or [])
        sessions = list(d.get("haystack_sessions") or [])
        evidence = list(d.get("answer_session_ids") or [])

        if len(sessions) != len(sids):
            skipped.append((qid, "session id/session length mismatch"))
            continue
        if len(evidence) != 2:
            skipped.append((qid, f"expected 2 evidence sessions, got {len(evidence)}"))
            continue

        idx = {sid: i for i, sid in enumerate(sids)}
        if not all(e in idx for e in evidence):
            skipped.append((qid, "evidence session id not present in haystack"))
            continue

        # The later-dated evidence session carries the new fact.
        ev = sorted(evidence, key=lambda s: (parse_date(dates[idx[s]]) or datetime.min))
        old_sid, new_sid = ev[0], ev[1]
        if parse_date(dates[idx[old_sid]]) == parse_date(dates[idx[new_sid]]):
            skipped.append((qid, "evidence sessions share a date, order undecidable"))
            continue

        question = str(d.get("question", ""))
        tgt = answer_target(question, d.get("answer"), sessions[idx[old_sid]],
                            sessions[idx[new_sid]])
        new_cues = find_order_cues(evidence_text(sessions[idx[new_sid]]))
        same_day = parse_date(dates[idx[old_sid]]).date() == parse_date(dates[idx[new_sid]]).date()

        keep = [old_sid, new_sid]
        others = [s for s in sids if s not in keep]
        if max_distractors is not None:
            others = others[:max_distractors]
        keep_set = set(keep) | set(others)

        events = []
        source_ids = {}
        for sid in sids:
            if sid not in keep_set:
                continue
            i = idx[sid]
            eid = _opaque_id("lme", qid, str(sid))
            source_ids[eid] = str(sid)
            role = "old" if sid == old_sid else ("new" if sid == new_sid else "distractor")
            events.append(
                Event(
                    event_id=eid,
                    turns=_turns(sessions[i]),
                    serial=str(dates[i]) if i < len(dates) else None,
                    role_in_conflict=role,
                )
            )

        instances.append(
            Instance(
                instance_id=f"lme-{qid}",
                dataset="longmemeval",
                events=events,
                pairs=[
                    ConflictPair(
                        pair_id=f"lme-{qid}-p0",
                        old_event_id=_opaque_id("lme", qid, str(old_sid)),
                        new_event_id=_opaque_id("lme", qid, str(new_sid)),
                        question=question,
                        gold_answer=str(d.get("answer", "")),
                        question_id=qid,
                        target=tgt["target"],
                        new_has_order_cue=bool(new_cues),
                        same_day=same_day,
                    )
                ],
                meta={
                    "question_type": d.get("question_type"),
                    "question_date": d.get("question_date"),
                    "n_haystack_sessions_original": len(sessions),
                    "max_distractors": max_distractors,
                    "target_evidence": tgt,
                    "new_order_cues": new_cues,
                    "source_ids": source_ids,
                },
            )
        )

    if skipped:
        print(f"[loader] skipped {len(skipped)} LongMemEval instances:")
        for qid, why in skipped[:10]:
            print(f"    {qid}: {why}")
    targets = Counter(i.pairs[0].target for i in instances)
    print(f"[loader] LongMemEval knowledge-update instances loaded: {len(instances)}  "
          f"targets: {dict(targets)}  "
          f"new fact has order cue: {sum(i.pairs[0].new_has_order_cue for i in instances)}  "
          f"same-day pairs: {sum(i.pairs[0].same_day for i in instances)}")
    return instances


# --------------------------------------------------------------------------
# MemoryAgentBench Conflict_Resolution  (single-hop rows, pairs from context)
# --------------------------------------------------------------------------

def mab_row_to_instance(row: dict, row_i: int) -> tuple[Instance | None, Counter]:
    """Turn one single-hop Conflict_Resolution row into a many-pair instance.

    The metadata carries no old/new link (previous_events and keypoints are
    empty in every row), so pairs are recovered from the numbered fact list by
    pairing.link_single_hop. Only questions whose gold fact is the latest of
    its subject-relation prefix become pairs. The old fact is the one it
    directly supersedes; any earlier versions stay in as distractors.

    Every fact becomes a single-turn event whose serial is its list position,
    the only ordering signal the dataset has.

    Returns (instance, or None for a multi-hop row; per-question status counts).
    """
    md = row.get("metadata") or {}
    source = str(md.get("source") or f"row{row_i}")
    questions = list(row.get("questions") or [])
    status: Counter = Counter()
    if "_sh_" not in source:
        status["multi_hop_skipped"] = len(questions)
        return None, status

    answers = list(row.get("answers") or [])
    qa_ids = list(md.get("qa_pair_ids") or [])
    facts = parse_facts(row.get("context") or "")
    index = FactIndex(facts)

    eid = {n: _opaque_id("mab", source, str(n)) for n, _ in facts}
    roles: dict[int, str] = {}
    pairs: list[ConflictPair] = []

    for q_i, q in enumerate(questions):
        gold = answers[q_i] if q_i < len(answers) else []
        gold = [str(g) for g in (gold if isinstance(gold, list) else [gold])]
        res = link_single_hop(str(q), gold, index)
        if res["status"] != "linked_new_is_later":
            status[res["status"]] += 1
            continue
        new_n = res["new"][0]
        old_n = res["old"][-1][0]  # the fact the new one directly supersedes
        if new_n in roles or old_n in roles:
            # One event cannot sit in two pairs: the injector writes each
            # pair's events once, on the replicas that pair chose.
            status["fact_already_paired"] += 1
            continue
        roles[old_n], roles[new_n] = "old", "new"
        status["linked"] += 1
        new_cues = find_order_cues(res["new"][1])
        pairs.append(
            ConflictPair(
                pair_id=f"mab-{source}-p{q_i}",
                old_event_id=eid[old_n],
                new_event_id=eid[new_n],
                question=str(q),
                gold_answer=gold[0] if gold else "",
                question_id=str(qa_ids[q_i]) if q_i < len(qa_ids) else f"{source}-q{q_i}",
                target="new",
                new_has_order_cue=bool(new_cues),
            )
        )

    events = [
        Event(
            event_id=eid[n],
            turns=[Turn("user", text)],
            serial=f"fact {n}",
            role_in_conflict=roles.get(n, "distractor"),
        )
        for n, text in facts
    ]

    inst = Instance(
        instance_id=f"mab-{source}",
        dataset="memoryagentbench",
        events=events,
        pairs=pairs,
        meta={
            "source": source,
            "n_questions": len(questions),
            "n_facts": len(facts),
            "link_status": dict(status),
            "source_ids": {eid[n]: n for n, _ in facts},
        },
    )
    return inst, status


def load_memoryagentbench(path: str | None = None, revision: str | None = None) -> list[Instance]:
    """Load the four single-hop Conflict_Resolution rows as many-pair instances.

    Multi-hop rows are skipped: their questions are chains with no single
    old/new pair, and they share their contexts with the single-hop rows, so
    they add no independent memory state. The four instances are also the
    four clusters for the bootstrap.
    """
    from datasets import load_dataset

    if path:
        ds = load_dataset("parquet", data_files=path, split="train")
    else:
        ds = load_dataset(MAB_REPO, split=MAB_SPLIT, revision=revision)

    instances: list[Instance] = []
    total: Counter = Counter()
    for row_i, row in enumerate(ds):
        inst, status = mab_row_to_instance(row, row_i)
        total.update(status)
        if inst is None:
            continue
        print(f"[loader] {inst.meta['source']}: {inst.n_pairs} pairs from "
              f"{inst.meta['n_questions']} questions, {inst.meta['n_facts']} facts, "
              f"{sum(p.new_has_order_cue for p in inst.pairs)} with an order cue  {dict(status)}")
        instances.append(inst)

    print(
        f"[loader] MemoryAgentBench instances: {len(instances)}, "
        f"pairs: {sum(i.n_pairs for i in instances)}  {dict(total)}. "
        "The statistical unit is the instance (one context), not the question."
    )
    return instances


# --------------------------------------------------------------------------
# FactConsolidation, one instance per conflict pair
# --------------------------------------------------------------------------

FC_BASE_DATE = datetime(2024, 1, 1)


def mab_row_to_pair_instances(
    row: dict,
    row_i: int,
    n_distractors: int = 6,
    seed: int = 0,
    gap_days: int = 7,
    seen: set | None = None,
) -> tuple[list[Instance], Counter]:
    """Turn one single-hop row into one small instance per conflict pair.

    Same shape as a LongMemEval instance: the old fact, the new fact and a few
    unrelated facts from the same context. This is the second dataset for the
    sync experiments, for two reasons. The row-level instances above give four
    clusters, which is too few for any test. And they put hundreds of facts in
    one memory, which measures retrieval as much as sync.

    Pairs are recovered exactly as in mab_row_to_instance. Distractors are a
    seeded sample of facts that do not share the pair's subject and relation,
    so the instance holds one conflict about that subject.

    The dataset has no dates, only list positions. Each fact gets a synthetic
    date: gap_days apart, in list order. This is a free parameter and it sets
    how well a wall-clock baseline does at a given clock skew, so report the
    skew next to the gap. Seven days puts pairs 7 to 49 days apart with six
    distractors, close to LongMemEval's roughly 50 days.

    `seen` holds (old text, new text, question) keys from earlier rows. The
    four contexts are near-subsets of each other, so the same pair can turn
    up in several rows; it is kept once.
    """
    md = row.get("metadata") or {}
    source = str(md.get("source") or f"row{row_i}")
    questions = list(row.get("questions") or [])
    status: Counter = Counter()
    if "_sh_" not in source:
        status["multi_hop_skipped"] = len(questions)
        return [], status

    answers = list(row.get("answers") or [])
    qa_ids = list(md.get("qa_pair_ids") or [])
    facts = parse_facts(row.get("context") or "")
    index = FactIndex(facts)
    out: list[Instance] = []

    for q_i, q in enumerate(questions):
        gold = answers[q_i] if q_i < len(answers) else []
        gold = [str(g) for g in (gold if isinstance(gold, list) else [gold])]
        res = link_single_hop(str(q), gold, index)
        if res["status"] != "linked_new_is_later":
            status[res["status"]] += 1
            continue
        new_n, new_t = res["new"]
        old_n, old_t = res["old"][-1]          # the fact the new one directly supersedes
        key = (old_t, new_t, str(q))
        if seen is not None:
            if key in seen:
                status["duplicate_of_earlier_row"] += 1
                continue
            seen.add(key)
        status["linked"] += 1

        family_n = {new_n} | {m for m, _ in res["old"]}
        family_t = {new_t} | {u for _, u in res["old"]}
        pool: dict[str, int] = {}              # text -> number, so no fact appears twice
        for n, t in facts:
            if n not in family_n and t not in family_t:
                pool.setdefault(t, n)
        rng = random.Random(f"fc|{seed}|{old_t}|{new_t}|{q}")
        chosen = rng.sample(sorted(pool.values()), min(n_distractors, len(pool)))
        text_of = dict(facts)
        members = sorted(chosen + [old_n, new_n])

        iid = "fc-" + hashlib.sha256("|".join(key).encode("utf-8")).hexdigest()[:10]
        eid = {n: _opaque_id("fc", iid, str(n)) for n in members}
        role = {old_n: "old", new_n: "new"}
        events = [
            Event(
                event_id=eid[n],
                turns=[Turn("user", text_of[n])],
                serial=(FC_BASE_DATE + timedelta(days=gap_days * rank)).strftime("%Y-%m-%d"),
                role_in_conflict=role.get(n, "distractor"),
            )
            for rank, n in enumerate(members)
        ]
        out.append(
            Instance(
                instance_id=iid,
                dataset="factconsolidation",
                events=events,
                pairs=[
                    ConflictPair(
                        pair_id=f"{iid}-p0",
                        old_event_id=eid[old_n],
                        new_event_id=eid[new_n],
                        question=str(q),
                        gold_answer=gold[0] if gold else "",
                        question_id=str(qa_ids[q_i]) if q_i < len(qa_ids) else f"{source}-q{q_i}",
                        target="new",
                        new_has_order_cue=bool(find_order_cues(new_t)),
                    )
                ],
                meta={
                    "source": source,
                    "gold_aliases": gold,
                    "gap_days": gap_days,
                    "n_distractors": len(chosen),
                    "n_older_versions": len(res["old"]) - 1,
                    "source_ids": {eid[n]: n for n in members},
                },
            )
        )
    return out, status


def load_factconsolidation(
    path: str | None = None,
    revision: str | None = None,
    n_distractors: int = 6,
    seed: int = 0,
    gap_days: int = 7,
) -> list[Instance]:
    """One instance per distinct single-hop conflict pair, across the four rows."""
    from datasets import load_dataset

    if path:
        ds = load_dataset("parquet", data_files=path, split="train")
    else:
        ds = load_dataset(MAB_REPO, split=MAB_SPLIT, revision=revision)

    instances: list[Instance] = []
    seen: set = set()
    total: Counter = Counter()
    for row_i, row in enumerate(ds):
        insts, status = mab_row_to_pair_instances(row, row_i, n_distractors, seed, gap_days, seen)
        total.update(status)
        if insts:
            print(f"[loader] {insts[0].meta['source']}: {len(insts)} new pairs  {dict(status)}")
        instances.extend(insts)
    print(
        f"[loader] FactConsolidation pair instances: {len(instances)}  {dict(total)}. "
        f"Synthetic dates are {gap_days} days apart; all pairs come from four nested contexts."
    )
    return instances


# --------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["longmemeval", "memoryagentbench", "factconsolidation"],
                    required=True)
    ap.add_argument("--lme-path", default=None, help="local longmemeval_s json file")
    ap.add_argument("--lme-variant", default="s", choices=["oracle", "s", "m"])
    ap.add_argument("--mab-path", default=None, help="local Conflict_Resolution parquet file")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max-distractors", type=int, default=6)
    ap.add_argument("--fc-seed", type=int, default=0, help="distractor sampling seed")
    ap.add_argument("--gap-days", type=int, default=7,
                    help="factconsolidation: days between consecutive facts' synthetic dates")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.dataset == "longmemeval":
        md = None if args.max_distractors < 0 else args.max_distractors
        insts = load_longmemeval(args.lme_path, args.revision, md, args.lme_variant)
    elif args.dataset == "factconsolidation":
        insts = load_factconsolidation(args.mab_path, args.revision, max(args.max_distractors, 0),
                                       args.fc_seed, args.gap_days)
    else:
        insts = load_memoryagentbench(args.mab_path, args.revision)

    lengths = sorted(i.token_estimate() for i in insts)
    if lengths:
        print(
            f"[loader] token estimate  min={lengths[0]}  "
            f"median={lengths[len(lengths) // 2]}  max={lengths[-1]}"
        )
        print("[loader] use the max to size the GPU: under 30k tokens a 3g.40gb MIG "
              "slice is enough, above that use A100.80gb.")

    out = args.out or f"data/{args.dataset}_instances.jsonl"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for i in insts:
            f.write(to_jsonl_line(i) + "\n")
    print(f"[loader] wrote {len(insts)} instances to {out}")


if __name__ == "__main__":
    main()
