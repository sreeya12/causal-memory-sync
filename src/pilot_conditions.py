"""Build the three pilot conditions for LongMemEval knowledge-update.

  unsplit        one log, all sessions in date order, dates shown
  split_dates    two device logs, dates shown
  split_nodates  two device logs, dates removed everywhere, including the
                 question date

Every condition uses the same sessions for an instance. Only layout and dates
change. Each distractor sits on exactly one device, so split prompts are the
same length as unsplit. Within a device log, sessions are in date order.

All randomness is seeded by (seed, instance_id) only, never by condition, so
split_dates and split_nodates have identical placement.

Usage:
  python -m src.pilot_conditions --lme-path data/raw/longmemeval_s_cleaned.json
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from datetime import datetime

from .injector import find_serial_leaks
from .pairing import parse_date

CONDITIONS = ("unsplit", "split_dates", "split_nodates")
MODEL = "Qwen/Qwen2.5-7B-Instruct"

HEADER = "You are an assistant with access to the user's chat history."
SPLIT_NOTE = ("The user talks to you on two devices. The devices have not synced, "
              "so neither history includes the other.")
INSTRUCTION = 'Answer in under 10 words. If you cannot tell, say "I don\'t know".'


def _date(e) -> datetime:
    return parse_date(e.serial) or datetime.min


def select_sessions(inst, seed: int, n_distractors: int):
    """Old and new evidence plus a seeded random sample of distractors."""
    pair = inst.pairs[0]
    by_id = {e.event_id: e for e in inst.events}
    old, new = by_id[pair.old_event_id], by_id[pair.new_event_id]
    pool = [e for e in inst.events if e.event_id not in (old.event_id, new.event_id)]
    rng = random.Random(f"{seed}|{inst.instance_id}|distractors")
    return old, new, rng.sample(pool, min(n_distractors, len(pool)))


def place(inst, seed: int, old, new, distractors) -> tuple[dict, int]:
    """Device index (0 or 1) for every session. Old and new go to different devices.

    Devices are printed in index order as Device 1 and Device 2. Because the old
    session's device is random, which printed log holds the newer fact is random.
    """
    rng = random.Random(f"{seed}|{inst.instance_id}|placement")
    old_dev = rng.randrange(2)
    dev = {old.event_id: old_dev, new.event_id: 1 - old_dev}
    for e in distractors:
        dev[e.event_id] = rng.randrange(2)
    return dev, old_dev


def render_session(e, show_date: bool) -> str:
    head = f"Session (date: {e.serial}):" if show_date else "Session:"
    body = "\n".join(f"{t.role}: {t.content}" for t in e.turns)
    return f"{head}\n{body}"


def render_log(sessions, show_date: bool) -> str:
    return "\n\n".join(render_session(e, show_date) for e in sorted(sessions, key=_date))


def build_prompt(condition: str, inst, sessions, dev: dict) -> str:
    pair = inst.pairs[0]
    qdate = inst.meta.get("question_date")
    show = condition != "split_nodates"
    parts = [HEADER, ""]
    if condition == "unsplit":
        parts += ["Chat history:", render_log(sessions, show)]
    else:
        logs = [[e for e in sessions if dev[e.event_id] == k] for k in (0, 1)]
        parts += [SPLIT_NOTE, "",
                  "Device 1 history:", render_log(logs[0], show), "",
                  "Device 2 history:", render_log(logs[1], show)]
    parts.append("")
    if show and qdate:
        parts.append(f"Current date: {qdate}")
    parts += [f"Question: {pair.question}", INSTRUCTION]
    return "\n".join(parts)


def date_strings(inst, sessions) -> set[str]:
    """Every session date and the question date, full and date-only forms."""
    out = set()
    for s in [e.serial for e in sessions] + [inst.meta.get("question_date")]:
        if s:
            out.add(s)
            out.add(s.split(" ")[0])
    return out


def build_instance(inst, seed: int = 0, n_distractors: int = 6) -> list[dict]:
    """Three prompt rows for one instance. Raises if split_nodates leaks a date."""
    old, new, distractors = select_sessions(inst, seed, n_distractors)
    sessions = [old, new] + distractors
    dev, old_dev = place(inst, seed, old, new, distractors)
    pair = inst.pairs[0]

    rows = []
    for c in CONDITIONS:
        split = c != "unsplit"
        rows.append({
            "question_id": pair.question_id,
            "instance_id": inst.instance_id,
            "condition": c,
            "prompt": build_prompt(c, inst, sessions, dev),
            "question": pair.question,
            "gold": pair.gold_answer,
            "target": pair.target,
            "new_has_order_cue": pair.new_has_order_cue,
            "session_ids": sorted(e.event_id for e in sessions),
            "device_of": {k: v + 1 for k, v in sorted(dev.items())} if split else {},
            "old_device": old_dev + 1 if split else None,
        })

    nodates = rows[2]["prompt"]
    leaks = sorted(s for s in date_strings(inst, sessions) if s in nodates)
    if leaks:
        raise AssertionError(f"{inst.instance_id}: split_nodates contains dates {leaks}")
    # Dates written inside conversation text. Not removable, reported as a caveat.
    rows[2]["content_date_mentions"] = len(find_serial_leaks(nodates))
    return rows


def count_tokens(tok, prompt: str) -> int:
    """Token count as vLLM sees it: chat template plus generation prompt."""
    out = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, tokenize=True)
    ids = out["input_ids"] if hasattr(out, "keys") else out
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    n = len(ids)
    if n < 100:
        raise AssertionError(f"token count {n} is implausibly small; tokenizer output changed")
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lme-path", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-distractors", type=int, default=6)
    ap.add_argument("--max-prompt-tokens", type=int, default=30000)
    ap.add_argument("--out", default="data/pilot_prompts.jsonl")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from .loader import load_longmemeval

    tok = AutoTokenizer.from_pretrained(MODEL)
    # Full haystack (max_distractors=None); distractors are sampled here instead.
    insts = load_longmemeval(args.lme_path, None, None)

    drops: Counter = Counter()
    out, longest, mentions = [], [], []
    for inst in insts:
        if inst.pairs[0].same_day:
            drops["same_day"] += 1
            continue
        rows = build_instance(inst, args.seed, args.n_distractors)
        for r in rows:
            r["prompt_tokens"] = count_tokens(tok, r["prompt"])
        mx = max(r["prompt_tokens"] for r in rows)
        if mx > args.max_prompt_tokens:
            drops["over_token_cap"] += 1
            continue
        longest.append(mx)
        mentions.append(rows[2]["content_date_mentions"])
        out.extend(rows)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")

    kept = len(out) // len(CONDITIONS)
    targets = Counter(r["target"] for r in out if r["condition"] == "unsplit")
    cues = sum(r["new_has_order_cue"] for r in out if r["condition"] == "unsplit")
    print(f"[pilot] loaded {len(insts)}  dropped {dict(drops)}  kept {kept}")
    if longest:
        s = sorted(longest)
        print(f"[pilot] longest-condition tokens  min={s[0]}  median={s[len(s)//2]}  max={s[-1]}")
    print(f"[pilot] targets {dict(targets)}  new fact has order cue: {cues}")
    print(f"[pilot] split_nodates prompts with date-like text in conversation: "
          f"{sum(m > 0 for m in mentions)} of {kept}")
    print(f"[pilot] wrote {len(out)} rows to {args.out}")
    if kept < 60:
        print("[pilot] WARNING: fewer than 60 instances kept. Stop and find out why.")


if __name__ == "__main__":
    main()
