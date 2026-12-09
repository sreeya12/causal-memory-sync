"""Normalized instance schema shared by the loader, injector, runner and scorer.

Every dataset is parsed down to this shape so the injector never has to know
which benchmark a record came from.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Turn:
    role: str
    content: str


@dataclass
class Event:
    """One session, the atomic unit that gets written to a replica.

    `serial` is the dataset's own ordering signal (a session date in both
    LongMemEval and MemoryAgentBench). It is what Condition B strips.
    """

    event_id: str
    turns: list[Turn]
    serial: str | None = None
    role_in_conflict: str = "distractor"  # "old" | "new" | "distractor"

    def render(self, show_serial: bool = True) -> str:
        head = f"[session {self.event_id}"
        if show_serial and self.serial:
            head += f" | {self.serial}"
        head += "]"
        body = "\n".join(f"{t.role}: {t.content}" for t in self.turns)
        return f"{head}\n{body}"


@dataclass
class ConflictPair:
    """One old/new fact pair inside an instance.

    MemoryAgentBench packs many of these into a single long context.
    LongMemEval knowledge-update has exactly one per instance.

    `target` says which fact the gold answer comes from: "new" (the
    superseding fact, the usual case), "old" (the question asks for the
    superseded value, e.g. "my previous personal best") or "both". Old and
    both questions invert or blur the task once serials are stripped, so the
    scorer should report them apart from new.

    `new_has_order_cue` is True when the new fact's own text carries recency
    wording ("I now have", "I just switched"). A model can then order the pair
    from wording alone, so a Condition B score on these pairs cannot be
    credited to the version vectors. The scorer reports the headline on all
    pairs and on the cue-free subset.

    `same_day` is True when old and new share a calendar date. Their order is
    ambiguous even with serials shown, so the scorer drops them from the gaps.
    """

    pair_id: str
    old_event_id: str
    new_event_id: str
    question: str
    gold_answer: str
    question_id: str
    target: str = "new"  # "new" | "old" | "both"
    new_has_order_cue: bool = False
    same_day: bool = False


@dataclass
class Instance:
    instance_id: str
    dataset: str
    events: list[Event]
    pairs: list[ConflictPair]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    def event(self, event_id: str) -> Event:
        for e in self.events:
            if e.event_id == event_id:
                return e
        raise KeyError(event_id)

    def token_estimate(self) -> int:
        """Rough character/4 estimate. Phase 1 uses this to size the GPU."""
        chars = sum(len(t.content) for e in self.events for t in e.turns)
        return chars // 4


def to_jsonl_line(obj: Any) -> str:
    return json.dumps(_encode(obj), sort_keys=True, ensure_ascii=False)


def _encode(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return asdict(obj)
    if isinstance(obj, list):
        return [_encode(o) for o in obj]
    if isinstance(obj, dict):
        return {k: _encode(v) for k, v in obj.items()}
    return obj


def stable_hash(obj: Any) -> str:
    payload = json.dumps(_encode(obj), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
