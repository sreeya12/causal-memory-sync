"""Old/new pair recovery shared by inspect_data and the loader.

Both datasets need a judgement the raw fields do not make for you:

LongMemEval   which side of the pair the gold answer asks for. Most questions
              ask for the superseding fact, but some ask for the superseded
              one ("my previous personal best") or for both.
MemoryAgentBench  which two facts form a pair at all. Conflict_Resolution
              carries no link in its metadata; the pair has to be recovered
              from the numbered fact list in the context.

Keeping the logic here means the inspection report and the loader cannot
disagree about what counts as a pair.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime

# --------------------------------------------------------------------------
# LongMemEval: which fact does the gold answer target
# --------------------------------------------------------------------------

# Wording that asks for the superseded value instead of the current one.
ASKS_OLD_RE = re.compile(
    r"\b(previous(?:ly)?|initially|originally|at first|first \w+ (?:months?|weeks?|days?)|"
    r"earlier|before (?:i|getting|the)|when i just started|used to)\b",
    re.IGNORECASE,
)
ASKS_NEW_RE = re.compile(r"\b(now|currently|current|most recent(?:ly)?|latest)\b", re.IGNORECASE)

_STOP = set(
    "the a an i my you your of in on at to and or is was were have has had do did "
    "for with it this that yes no not than more less".split()
)


def parse_date(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%Y/%m/%d (%a) %H:%M", "%Y/%m/%d", "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except ValueError:
            continue
    return None


def _answer_tokens(ans) -> set[str]:
    words = re.findall(r"[a-z0-9$:.,'\-]+", str(ans).lower())
    return {w.strip(".,") for w in words} - _STOP - {""}


def _hits(tokens: set[str], text: str) -> int:
    return sum(1 for w in tokens if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", text))


def evidence_text(session) -> str:
    """Turns flagged has_answer, or the whole session if none are flagged."""
    turns = [t for t in session if isinstance(t, dict)]
    flagged = [t for t in turns if t.get("has_answer")]
    return " ".join(str(t.get("content", "")) for t in (flagged or turns)).lower()


def answer_target(question: str, answer, old_session, new_session) -> dict:
    """Classify which fact the gold answer comes from: "new", "old" or "both".

    Measured from the text first: the evidence session whose flagged turns
    contain more of the answer's tokens wins. Question wording decides only
    when the text ties (counts, yes/no answers). "both" is reserved for two
    sub-questions, because "my previous company" is a noun modifier, not a
    request for the old value.
    """
    toks = _answer_tokens(answer)
    h_old = _hits(toks, evidence_text(old_session))
    h_new = _hits(toks, evidence_text(new_session))
    by_text = "new" if h_new > h_old else "old" if h_old > h_new else "tie"
    asks_old = bool(ASKS_OLD_RE.search(question)) and not bool(ASKS_NEW_RE.search(question))
    by_words = "both" if question.count("?") >= 2 else "old" if asks_old else "new"
    target = by_words if by_words == "both" else (by_text if by_text != "tie" else by_words)
    return {"target": target, "by_text": by_text, "by_words": by_words}


# --------------------------------------------------------------------------
# MemoryAgentBench: recover pairs from the numbered fact list
# --------------------------------------------------------------------------

_FACT_RE = re.compile(r"^(\d+)\.\s+(.*)$")
_WORD_RE = re.compile(r"[\w'’\-]+", re.UNICODE)


def parse_facts(context: str) -> list[tuple[int, str]]:
    """The context is "Here is a list of facts:" then one "N. fact." per line."""
    out = []
    for line in context.splitlines():
        m = _FACT_RE.match(line.strip())
        if m:
            out.append((int(m.group(1)), m.group(2).strip()))
    return out


class FactIndex:
    """Word document frequency over one context's facts.

    Words frequent across facts ("is", "associated", "sport", "citizen") are
    relation template; rare ones are the subject. The threshold is 1 percent of
    facts, floored at 3 so tiny contexts do not treat everything as template.
    """

    def __init__(self, facts: list[tuple[int, str]]):
        self.facts = facts
        self.df = Counter(w for _, t in facts for w in {x.lower() for x in _WORD_RE.findall(t)})
        self.threshold = max(3.0, 0.01 * len(facts))

    def subject_words(self, text: str) -> set[str]:
        return {w.lower() for w in _WORD_RE.findall(text) if self.df[w.lower()] < self.threshold}


def link_single_hop(question: str, answers: list[str], index: FactIndex) -> dict:
    """Recover the old/new pair for one single-hop question.

    The new fact is the latest numbered fact that ends in the gold answer and
    whose subject words all appear in the question. The old facts are the
    other facts sharing that exact subject-relation prefix.

    Returns a dict with "status":
      linked_new_is_later  a pair exists and the gold fact is the later one
      gold_is_not_latest   a conflicting fact comes after the gold one
      no_conflict          the gold fact has no conflicting fact
      no_anchored_fact     no fact both ends in the answer and names the subject
    plus "new" as [number, text] and "old" as a list of [number, text], oldest
    first, when found.
    """
    qw = {w.lower() for w in _WORD_RE.findall(question)}
    best = None
    for n, t in index.facts:
        body = t.rstrip(".")
        ans = next((a.strip() for a in answers if a.strip() and body.endswith(a.strip())), None)
        if ans is None:
            continue
        key = body[: -len(ans)]
        subj = index.subject_words(key)
        if subj and subj <= qw and (best is None or n > best[0]):
            best = (n, t, key)
    if best is None:
        return {"status": "no_anchored_fact"}
    n, t, key = best
    others = sorted((m, u) for m, u in index.facts if u.startswith(key) and u != t)
    if not others:
        return {"status": "no_conflict", "new": [n, t]}
    status = "linked_new_is_later" if all(m < n for m, _ in others) else "gold_is_not_latest"
    return {"status": status, "new": [n, t], "old": [list(o) for o in others]}
