"""Run this FIRST, before writing a single line of loader logic.

The whole pilot rests on one assumption: that each dataset links an old fact to
the new fact that supersedes it. If that link is absent, the injector has
nothing to split and the matching step becomes the project.

Run on a machine with internet (Hopper login node, or your laptop):

    python -m src.inspect_data --out results/inspection.json

Offline, point it at files you already have:

    python -m src.inspect_data --lme-path longmemeval_oracle.json \
        --mab-path Conflict_Resolution-00000-of-00001.parquet

For each dataset it prints real instance counts and a linkage verdict that is
computed from the data, not from which fields happen to exist. For LongMemEval
it also counts the knowledge-update questions whose wording hands the model the
recency for free ("currently", "most recent"). That count is the ceiling on
what Condition B can show: a question that says "currently" can be answered by
a model that sees no serials at all, and if many do, a flat Condition B score
means less than it appears to.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from datetime import datetime

from .injector import find_order_cues
from .pairing import FactIndex, answer_target, evidence_text, link_single_hop, parse_date, parse_facts

MAB_REPO = "ai-hyz/MemoryAgentBench"
MAB_SPLIT = "Conflict_Resolution"
# The LongMemEval repo ships bare JSON files with no extension, so
# load_dataset(repo, split="train") cannot parse it. Download the file directly.
LME_REPO = "xiaowu0162/longmemeval"

# Cues the injector's find_order_cues does not cover but that still tell the
# model which side of the pair is being asked about. Reported separately so the
# headline number matches what the pipeline itself counts.
EXTRA_CUE_RE = re.compile(
    r"\b(previous|recent|recently|so far|initially|originally|at first|former|"
    r"new|old|just started|anymore|still)\b",
    re.IGNORECASE,
)

def _p(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _resolve_sha(repo: str, revision: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(repo, revision=revision).sha
    except Exception as e:
        print(f"[warn] could not resolve sha for {repo}: {type(e).__name__}: {e}")
        return revision


# --------------------------------------------------------------------------
# LongMemEval knowledge-update
# --------------------------------------------------------------------------

def inspect_longmemeval(path: str | None, variant: str, revision: str | None) -> dict:
    sha = None
    if path:
        source = path
    else:
        from huggingface_hub import hf_hub_download

        sha = _resolve_sha(LME_REPO, revision)
        source = hf_hub_download(
            LME_REPO, f"longmemeval_{variant}", repo_type="dataset", revision=sha
        )
    _p(f"LongMemEval :: knowledge-update  (source={path or f'{LME_REPO}/longmemeval_{variant}'}, sha={sha})")

    with open(source, encoding="utf-8") as f:
        data = json.load(f)

    ku = [d for d in data if str(d.get("question_type", "")) == "knowledge-update"]
    abstain = [d for d in ku if "_abs" in str(d.get("question_id", ""))]
    usable = [d for d in ku if d not in abstain]

    print(f"total instances: {len(data)}")
    print(f"question_type counts: {dict(Counter(d.get('question_type') for d in data))}")
    print(f"knowledge-update instances: {len(ku)}")
    print(f"  of which abstention (_abs, no conflict to resolve): {len(abstain)}")
    print(f"  usable conflict instances: {len(usable)}")

    # ---- linkage: two evidence sessions, both present, strictly ordered by date
    ev_counts: Counter = Counter()
    problems: list[dict] = []
    linked = 0
    same_day = 0
    targets: Counter = Counter()
    target_rows: list[dict] = []

    for d in usable:
        qid = str(d.get("question_id"))
        asid = list(d.get("answer_session_ids") or [])
        hsid = list(d.get("haystack_session_ids") or [])
        dates = list(d.get("haystack_dates") or [])
        sessions = list(d.get("haystack_sessions") or [])
        ev_counts[len(asid)] += 1

        if len(asid) != 2:
            problems.append({"qid": qid, "why": f"{len(asid)} evidence sessions"})
            continue
        idx = {s: i for i, s in enumerate(hsid)}
        if not all(s in idx for s in asid):
            problems.append({"qid": qid, "why": "evidence session missing from haystack"})
            continue
        dts = [parse_date(dates[idx[s]]) if idx[s] < len(dates) else None for s in asid]
        if None in dts:
            problems.append({"qid": qid, "why": f"unparseable date {[dates[idx[s]] for s in asid]}"})
            continue
        if dts[0] == dts[1]:
            problems.append({"qid": qid, "why": "evidence sessions share a timestamp"})
            continue
        linked += 1
        if dts[0].date() == dts[1].date():
            same_day += 1

        # Which side does the gold answer come from? Measured from the text of
        # the evidence turns, then cross-checked against the question wording.
        old_i, new_i = sorted((idx[s] for s in asid), key=lambda i: parse_date(dates[i]))
        q = str(d.get("question", ""))
        t = answer_target(q, d.get("answer"), sessions[old_i], sessions[new_i])
        targets[t["target"]] += 1
        target_rows.append({"qid": qid, "question": q, "answer": str(d.get("answer")), **t})

    print(f"\nevidence sessions per usable instance: {dict(ev_counts)}")
    print(f"cleanly linked (2 evidence sessions, both in haystack, distinct timestamps): "
          f"{linked}/{len(usable)}")
    print(f"  of which old and new fall on the same calendar day: {same_day}")
    for p in problems:
        print(f"  NOT LINKED {p['qid']}: {p['why']}")

    print(f"\nwhat the gold answer asks for: {dict(targets)}")
    print("  new  = the superseding fact (what the loader assumes for every pair)")
    print("  old  = the superseded fact; under stripped serials these invert the task")
    print("  both = asks for old and new together")
    flagged = [r for r in target_rows if r["target"] != "new" or r["by_text"] == "tie"]
    if flagged:
        print("  check these by hand (target != new, or answer not located in either session):")
        for r in flagged:
            print(f"    [{r['target']:>4} text={r['by_text']:<3}] {r['question'][:78]}  -> {r['answer'][:40]}")

    # ---- the ceiling: questions whose wording hands over the recency
    cue_rows = []
    per_cue: Counter = Counter()
    extra_only = 0
    session_cue = 0
    for d in usable:
        q = str(d.get("question", ""))
        cues = find_order_cues(q)
        extra = sorted({m.group(0).lower() for m in EXTRA_CUE_RE.finditer(q)})
        per_cue.update(cues)
        if cues:
            cue_rows.append({"qid": d.get("question_id"), "question": q, "cues": cues})
        elif extra:
            extra_only += 1

        hsid = list(d.get("haystack_session_ids") or [])
        asid = list(d.get("answer_session_ids") or [])
        dates = list(d.get("haystack_dates") or [])
        sessions = list(d.get("haystack_sessions") or [])
        if len(asid) == 2 and all(s in hsid for s in asid):
            idx = {s: i for i, s in enumerate(hsid)}
            new_i = max((idx[s] for s in asid), key=lambda i: parse_date(dates[i]) or datetime.min)
            if find_order_cues(evidence_text(sessions[new_i])):
                session_cue += 1

    n = max(len(usable), 1)
    n_cue = len(cue_rows)
    print(f"\nQUESTION LEAKAGE (the ceiling): {n_cue}/{len(usable)} usable knowledge-update "
          f"questions ({100 * n_cue / n:.0f}%) contain an ordering cue from "
          "injector.find_order_cues.")
    print(f"  per cue: {dict(per_cue.most_common())}")
    print(f"  a further {extra_only} carry only a weaker cue the injector does not count "
          "(previous, recent, so far, initially, ...)")
    for r in cue_rows:
        print(f"    {r['cues']}  {r['question'][:80]}")
    print(f"SESSION LEAKAGE: {session_cue}/{len(usable)} new-evidence turns contain an ordering "
          "cue themselves (\"I now have\", \"I just switched\"). A question cue tells the model "
          "to pick the newer fact; a session cue tells it which fact is newer. Both survive "
          "serial stripping.")
    if n_cue / n >= 0.3:
        print(f"  -> {100 * n_cue / n:.0f}% is high. Report Condition B split by cue / no-cue, "
              "or rewrite the cue words out of the questions, before reading the headline gap.")

    verdict = (
        f"LINKED. answer_session_ids plus haystack_dates give a clean old/new pair for "
        f"{linked}/{len(usable)} usable instances ({len(abstain)} abstention instances excluded). "
        f"But the gold answer targets the NEW fact in only {targets['new']}; "
        f"{targets['old']} ask for the old fact and {targets['both']} for both, so the loader "
        "must carry a per-pair target instead of assuming new."
        if linked >= 0.8 * n
        else "NOT RELIABLY LINKED. Evidence sessions are not consistently paired. "
             "Inspect by hand before building the loader."
    )
    print(f"\nLINKAGE VERDICT: {verdict}")

    return {
        "repo": path or LME_REPO,
        "file": None if path else f"longmemeval_{variant}",
        "revision": sha,
        "total_instances": len(data),
        "question_type_counts": dict(Counter(d.get("question_type") for d in data)),
        "knowledge_update_instances": len(ku),
        "abstention_instances": len(abstain),
        "usable_instances": len(usable),
        "evidence_session_counts": dict(ev_counts),
        "linked_instances": linked,
        "same_day_pairs": same_day,
        "not_linked": problems,
        "answer_target_counts": dict(targets),
        "answer_targets": target_rows,
        "questions_with_order_cues": n_cue,
        "questions_with_order_cues_frac": round(n_cue / n, 3),
        "order_cue_counts": dict(per_cue),
        "questions_with_only_weaker_cues": extra_only,
        "new_evidence_with_order_cues": session_cue,
        "cue_questions": cue_rows,
        "linkage_verdict": verdict,
    }


# --------------------------------------------------------------------------
# MemoryAgentBench Conflict_Resolution
# --------------------------------------------------------------------------

def inspect_memoryagentbench(path: str | None, revision: str | None) -> dict:
    from datasets import load_dataset

    sha = None
    if path:
        ds = load_dataset("parquet", data_files=path, split="train")
    else:
        sha = _resolve_sha(MAB_REPO, revision)
        ds = load_dataset(MAB_REPO, split=MAB_SPLIT, revision=sha)
    _p(f"MemoryAgentBench :: {MAB_SPLIT}  (source={path or MAB_REPO}, sha={sha})")

    print(f"rows: {len(ds)}")
    print(f"columns: {ds.column_names}")

    # ---- which metadata fields actually carry data
    md_fill: Counter = Counter()
    for row in ds:
        for k, v in (row.get("metadata") or {}).items():
            if v:
                md_fill[k] += 1
    md_keys = sorted((ds[0].get("metadata") or {}).keys())
    print("metadata fields populated (rows with non-empty value):")
    for k in md_keys:
        print(f"  {k:<18} {md_fill[k]}/{len(ds)}")

    # ---- distinct contexts and how much they overlap
    ctx_hash = [hashlib.sha1((r.get("context") or "").encode()).hexdigest()[:10] for r in ds]
    distinct = sorted(set(ctx_hash), key=ctx_hash.index)
    facts_by_ctx = {h: parse_facts(ds[ctx_hash.index(h)]["context"]) for h in distinct}

    rows_out = []
    total_q = 0
    status_all: Counter = Counter()
    examples: list[dict] = []
    print("\nper row:")
    for i, row in enumerate(ds):
        md = row.get("metadata") or {}
        src = str(md.get("source") or f"row{i}")
        qs = list(row.get("questions") or [])
        ans = list(row.get("answers") or [])
        facts = facts_by_ctx[ctx_hash[i]]
        total_q += len(qs)
        serial_ok = all(a[0] + 1 == b[0] for a, b in zip(facts, facts[1:]))
        single_hop = "_sh_" in src

        st: Counter = Counter()
        if single_hop:
            index = FactIndex(facts)
            for q, a in zip(qs, ans):
                res = link_single_hop(q, [str(x) for x in (a if isinstance(a, list) else [a])],
                                      index)
                st[res["status"]] += 1
                if sum(e["status"] == res["status"] for e in examples) < 2:
                    examples.append({"source": src, "question": q, "answers": a, **res})
        else:
            st["multi_hop_chain"] = len(qs)
        status_all.update(st)

        print(f"  [{i}] {src:<28} ctx={ctx_hash[i]} chars={len(row.get('context') or ''):>8} "
              f"facts={len(facts):>6} serial_contiguous={serial_ok} questions={len(qs)} "
              f"{dict(st)}")
        rows_out.append({
            "row": i, "source": src, "context_hash": ctx_hash[i], "facts": len(facts),
            "serial_contiguous": serial_ok, "questions": len(qs), "linkage": dict(st),
        })

    print(f"\ntotal questions: {total_q} in {len(ds)} rows over {len(distinct)} distinct contexts")
    overlap = {}
    for a_i, a in enumerate(distinct):
        for b in distinct[a_i + 1:]:
            sa = {t for _, t in facts_by_ctx[a]}
            sb = {t for _, t in facts_by_ctx[b]}
            small, big = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
            frac = len(small & big) / max(len(small), 1)
            overlap[f"{a}~{b}"] = round(frac, 3)
            lo, hi = (a, b) if small is sa else (b, a)
            print(f"  facts of context {lo} also in {hi}: {frac:.0%}")

    print("\nsample recovered pairs (check these by hand):")
    for e in examples:
        print(f"  [{e['status']}] {e['question']}  gold={e['answers']}")
        if "new" in e:
            print(f"      new #{e['new'][0]}: {e['new'][1]}")
        for o in e.get("old", [])[:2]:
            print(f"      old #{o[0]}: {o[1]}")

    sh_total = sum(v for k, v in status_all.items() if k != "multi_hop_chain")
    sh_linked = status_all["linked_new_is_later"]
    print(f"\nsingle-hop linkage outcomes: {dict(status_all)}")

    prev_empty = md_fill["previous_events"] == 0 and md_fill["keypoints"] == 0
    verdict = (
        ("NO EXPLICIT LINK. metadata.previous_events and metadata.keypoints are empty in every "
         "row, so loader.load_memoryagentbench will raise as written. " if prev_empty else "")
        + f"The only ordering signal is the fact's list number. For single-hop rows an old/new "
        f"pair can be recovered from the context text for {sh_linked}/{sh_total} questions "
        f"({status_all['no_conflict']} have no conflicting fact, "
        f"{status_all['no_anchored_fact']} could not be anchored, "
        f"{status_all['gold_is_not_latest']} contradict the later-wins rule). "
        f"Multi-hop questions ({status_all['multi_hop_chain']}) are chains with no single pair "
        "and cannot be split without resolving each hop."
    )
    print(f"\nLINKAGE VERDICT: {verdict}")
    print(
        f"CLUSTERING WARNING: {total_q} questions sit in {len(ds)} rows, but single-hop and "
        f"multi-hop rows share the same {len(distinct)} contexts, and the smaller contexts are "
        "near-subsets of the larger ones. Cluster the bootstrap on context, and expect it to be "
        "wide."
    )

    return {
        "repo": path or MAB_REPO,
        "revision": sha,
        "rows": len(ds),
        "distinct_contexts": len(distinct),
        "total_questions": total_q,
        "columns": ds.column_names,
        "metadata_fields_populated": {k: md_fill[k] for k in md_keys},
        "per_row": rows_out,
        "context_fact_overlap": overlap,
        "linkage_outcomes": dict(status_all),
        "single_hop_linked": sh_linked,
        "single_hop_total": sh_total,
        "sample_pairs": examples,
        "linkage_verdict": verdict,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mab-revision", default=None, help="pin the MemoryAgentBench commit sha")
    ap.add_argument("--lme-revision", default=None, help="pin the LongMemEval commit sha")
    ap.add_argument("--mab-path", default=None, help="local Conflict_Resolution parquet file")
    ap.add_argument("--lme-path", default=None, help="local longmemeval_oracle / _s json file")
    ap.add_argument("--lme-variant", default="oracle", choices=["oracle", "s", "m"],
                    help="which LongMemEval file to download; oracle is 15 MB and carries "
                         "every field this script reads")
    ap.add_argument("--skip-mab", action="store_true")
    ap.add_argument("--skip-lme", action="store_true")
    ap.add_argument("--out", default="results/inspection.json")
    args = ap.parse_args()

    report = {}
    if not args.skip_lme:
        try:
            report["longmemeval"] = inspect_longmemeval(args.lme_path, args.lme_variant,
                                                        args.lme_revision)
        except Exception as e:
            report["longmemeval"] = {"error": f"{type(e).__name__}: {e}"}
            print(f"\nLongMemEval inspection failed: {type(e).__name__}: {e}")
    if not args.skip_mab:
        try:
            report["memoryagentbench"] = inspect_memoryagentbench(args.mab_path, args.mab_revision)
        except Exception as e:
            report["memoryagentbench"] = {"error": f"{type(e).__name__}: {e}"}
            print(f"\nMemoryAgentBench inspection failed: {type(e).__name__}: {e}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
