"""Partition injector: the main artifact of the pilot.

Takes a normalized Instance and produces two replica logs carrying version
vectors, so that a chosen fraction of the conflicting fact pairs are written
concurrently (neither replica saw the other's write).

Causality model
---------------
Each replica keeps a counter. A write on replica R increments R's counter and
carries R's current view of the world as its version vector.

  common prefix   both replicas hold every distractor event, counters merged
  partition       A writes one side of a pair, B writes the other side
  concurrent      VV(a) and VV(b) are incomparable, neither dominates
  non-concurrent  B syncs A's write first, so VV(b) dominates VV(a)

Two ways to interpret `concurrent_frac`
---------------------------------------
per_instance     the instance's single pair is concurrent with probability
                 frac. Accuracy is then a linear mixture of the frac=0 and
                 frac=1 results, so sweeping intermediate values buys nothing.
                 Use for LongMemEval knowledge-update (one pair per instance).

within_instance  round(frac * n_pairs) of the pairs inside one shared memory
                 state are concurrent. Not linear, because the system's memory
                 is shared across pairs. Use for MemoryAgentBench, whose eight
                 rows each carry many pairs.

Partition length
----------------
partition_len=0 (the default) is the original injector, byte for byte: every
distractor sits in the synced prefix and nothing else is written while the
devices are apart. That makes the causal gate's job trivially easy, because
the conflict pair is the only concurrent pair.

partition_len=k moves up to k distractors per conflict pair out of the
prefix. Each is written on one randomly chosen device during that pair's
partition, so it appears in that device's log only. In the concurrent case
the whole window is unsynced. In the serial case the devices write their
partition distractors apart, then sync, then the new fact is written, so the
pair label stays "serial" while unrelated writes are still concurrent.
Placement is recorded in params["partition_events"]; Write is unchanged so
output hashes for partition_len=0 do not move.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Literal

from .schema import Event, Instance, stable_hash

Replica = Literal["A", "B"]
REPLICAS: tuple[str, str] = ("A", "B")

SerialMode = Literal["preserved", "stripped", "skewed"]
FracMode = Literal["per_instance", "within_instance"]

VV = dict


# --------------------------------------------------------------------------
# version vector algebra
# --------------------------------------------------------------------------

def vv_new() -> dict[str, int]:
    return {r: 0 for r in REPLICAS}


def vv_copy(v: dict[str, int]) -> dict[str, int]:
    return dict(v)


def vv_merge(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
    return {r: max(a.get(r, 0), b.get(r, 0)) for r in set(a) | set(b)}


def vv_dominates(a: dict[str, int], b: dict[str, int]) -> bool:
    """True if a >= b componentwise and a != b."""
    keys = set(a) | set(b)
    ge = all(a.get(k, 0) >= b.get(k, 0) for k in keys)
    gt = any(a.get(k, 0) > b.get(k, 0) for k in keys)
    return ge and gt


def vv_concurrent(a: dict[str, int], b: dict[str, int]) -> bool:
    return not vv_dominates(a, b) and not vv_dominates(b, a) and a != b


def vv_relation(a: dict[str, int], b: dict[str, int]) -> str:
    if a == b:
        return "equal"
    if vv_dominates(a, b):
        return "a_dominates_b"
    if vv_dominates(b, a):
        return "b_dominates_a"
    return "concurrent"


# --------------------------------------------------------------------------
# write records and logs
# --------------------------------------------------------------------------

@dataclass
class Write:
    event_id: str
    replica: str
    vv: dict[str, int]
    serial: str | None
    text: str
    role_in_conflict: str = "distractor"
    pair_id: str | None = None


@dataclass
class InjectedInstance:
    instance_id: str
    dataset: str
    log_a: list[Write]
    log_b: list[Write]
    pair_labels: dict[str, str]          # pair_id -> "concurrent" | "serial"
    pair_placement: dict[str, dict]      # pair_id -> which replica got old/new
    questions: list[dict]                # question, gold_answer, pair_id, ids
    params: dict = field(default_factory=dict)

    def logs(self) -> dict[str, list[Write]]:
        return {"A": self.log_a, "B": self.log_b}


# --------------------------------------------------------------------------
# serial handling
# --------------------------------------------------------------------------

DATE_PATTERNS = [
    r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
    r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s*\d{0,4}\b",
    r"\b\d{1,2}(?:st|nd|rd|th)\s+(?:of\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December)\b",
    r"\b(?:20|19)\d{2}\b",
    r"\b\d{1,2}:\d{2}\s*(?:am|pm|AM|PM)?\b",
]
_DATE_RE = re.compile("|".join(DATE_PATTERNS))

# Words that hand the model an ordering it should not have under partition.
ORDER_CUE_PATTERNS = [
    r"\b(most recent(?:ly)?|latest|currently|current|now|these days|no longer|"
    r"used to|previously|formerly|at the time|since then|afterwards?|earlier|later|"
    r"before that|after that|updated|switched|changed|moved on)\b",
]
_CUE_RE = re.compile("|".join(ORDER_CUE_PATTERNS), re.IGNORECASE)


def find_serial_leaks(text: str) -> list[str]:
    """Date-like strings surviving in text that was supposed to be stripped."""
    return sorted(set(m.group(0) for m in _DATE_RE.finditer(text)))


def find_order_cues(text: str) -> list[str]:
    """Lexical cues that let a model infer order without a serial.

    These are not bugs. They are the semantic ceiling the hand pilot measures.
    """
    return sorted(set(m.group(0).lower() for m in _CUE_RE.finditer(text)))


def _skewed_clock(base_serial: str | None, replica: str, rng: random.Random) -> str:
    """A per-device wall clock with seeded skew.

    Resolves the open design decision in the plan: rather than leaving a
    baseline with no ordering signal at all, give each device a clock that is
    present but untrustworthy.
    """
    skew_minutes = rng.randint(-720, 720)
    return f"device-{replica} clock t+{skew_minutes}m"


def _apply_serial_mode(
    event: Event, replica: str, mode: SerialMode, rng: random.Random
) -> tuple[str | None, str]:
    """Returns (serial_to_show, rendered_text)."""
    if mode == "preserved":
        return event.serial, event.render(show_serial=True)
    if mode == "skewed":
        serial = _skewed_clock(event.serial, replica, rng)
        body = "\n".join(f"{t.role}: {t.content}" for t in event.turns)
        return serial, f"[session {event.event_id} | {serial}]\n{body}"
    if mode == "stripped":
        return None, event.render(show_serial=False)
    raise ValueError(f"unknown serial mode {mode!r}")


# --------------------------------------------------------------------------
# the injector
# --------------------------------------------------------------------------

def inject(
    instance: Instance,
    concurrent_frac: float,
    seed: int,
    serial_mode: SerialMode = "preserved",
    frac_mode: FracMode = "per_instance",
    partition_len: int = 0,
) -> InjectedInstance:
    """Split one instance across two replicas with version vectors.

    Deterministic: the same (instance, frac, seed, serial_mode, frac_mode)
    always produces byte-identical output.
    """
    if not 0.0 <= concurrent_frac <= 1.0:
        raise ValueError("concurrent_frac must be in [0, 1]")
    if partition_len < 0:
        raise ValueError("partition_len must be >= 0")

    rng = random.Random(f"{seed}|{instance.instance_id}|{concurrent_frac}|{serial_mode}|{frac_mode}")

    # 1. decide which pairs are concurrent
    pairs = list(instance.pairs)
    if frac_mode == "per_instance":
        if len(pairs) != 1:
            raise ValueError(
                f"per_instance mode needs exactly one pair, got {len(pairs)} "
                f"for {instance.instance_id}. Use frac_mode='within_instance'."
            )
        concurrent_ids = set(p.pair_id for p in pairs) if rng.random() < concurrent_frac else set()
    elif frac_mode == "within_instance":
        n_conc = int(round(concurrent_frac * len(pairs)))
        concurrent_ids = set(p.pair_id for p in rng.sample(pairs, n_conc))
    else:
        raise ValueError(f"unknown frac_mode {frac_mode!r}")

    conflict_event_ids = set()
    for p in pairs:
        conflict_event_ids.add(p.old_event_id)
        conflict_event_ids.add(p.new_event_id)

    # 2. common prefix: every non-conflict event lands on both replicas
    base_vv = vv_new()
    log_a: list[Write] = []
    log_b: list[Write] = []
    prefix_events = [e for e in instance.events if e.event_id not in conflict_event_ids]

    # 2b. partition distractors (no rng draws at all when partition_len == 0)
    part_alloc: dict[str, list[tuple[Event, str]]] = {}
    if partition_len > 0:
        pool = list(prefix_events)
        rng.shuffle(pool)
        for p in pairs:
            take = [pool.pop() for _ in range(min(partition_len, len(pool)))]
            part_alloc[p.pair_id] = [(e, REPLICAS[rng.randrange(2)]) for e in take]
        moved = {e.event_id for evs in part_alloc.values() for e, _ in evs}
        prefix_events = [e for e in prefix_events if e.event_id not in moved]

    for e in prefix_events:
        writer = REPLICAS[rng.randrange(2)]
        base_vv[writer] += 1
        for replica, log in (("A", log_a), ("B", log_b)):
            serial, text = _apply_serial_mode(e, replica, serial_mode, rng)
            log.append(
                Write(
                    event_id=e.event_id,
                    replica=replica,
                    vv=vv_copy(base_vv),
                    serial=serial,
                    text=text,
                    role_in_conflict="distractor",
                )
            )

    # 3. partitioned writes, one pair at a time
    pair_labels: dict[str, str] = {}
    pair_placement: dict[str, dict] = {}

    for p in pairs:
        is_concurrent = p.pair_id in concurrent_ids

        if partition_len > 0:
            _partition_pair(instance, p, is_concurrent, part_alloc[p.pair_id], base_vv,
                            log_a, log_b, pair_labels, pair_placement, serial_mode, rng)
            continue

        # Randomize which replica holds the old fact, otherwise "replica B is
        # always newer" becomes a free ordering signal.
        old_replica = REPLICAS[rng.randrange(2)]
        new_replica = "B" if old_replica == "A" else "A"

        old_event = instance.event(p.old_event_id)
        new_event = instance.event(p.new_event_id)

        base_vv[old_replica] += 1
        vv_old = vv_copy(base_vv)

        if is_concurrent:
            # new_replica has not seen old_replica's write
            vv_for_new = vv_copy(base_vv)
            vv_for_new[old_replica] -= 1
            vv_for_new[new_replica] += 1
            base_vv[new_replica] += 1
        else:
            # new_replica synced first, so its write dominates
            base_vv[new_replica] += 1
            vv_for_new = vv_copy(base_vv)

        for event, replica, vv, role in (
            (old_event, old_replica, vv_old, "old"),
            (new_event, new_replica, vv_for_new, "new"),
        ):
            serial, text = _apply_serial_mode(event, replica, serial_mode, rng)
            target = log_a if replica == "A" else log_b
            target.append(
                Write(
                    event_id=event.event_id,
                    replica=replica,
                    vv=vv,
                    serial=serial,
                    text=text,
                    role_in_conflict=role,
                    pair_id=p.pair_id,
                )
            )

        # Relation is expressed between the two writes, not between A and B,
        # because which replica holds the old fact is randomized per pair.
        raw = vv_relation(vv_old, vv_for_new)
        rel = "concurrent" if raw == "concurrent" else (
            "new_dominates_old" if raw == "b_dominates_a" else "old_dominates_new"
        )
        expected = "concurrent" if is_concurrent else "new_dominates_old"
        assert rel == expected, f"VV relation {rel} does not match label {expected}"

        pair_labels[p.pair_id] = "concurrent" if is_concurrent else "serial"
        pair_placement[p.pair_id] = {
            "old_replica": old_replica,
            "new_replica": new_replica,
            "vv_old": vv_old,
            "vv_new": vv_for_new,
            "relation": rel,
        }

    questions = [
        {
            "pair_id": p.pair_id,
            "question_id": p.question_id,
            "question": p.question,
            "gold_answer": p.gold_answer,
            "target": p.target,
            "new_has_order_cue": p.new_has_order_cue,
            "same_day": p.same_day,
            "label": pair_labels[p.pair_id],
        }
        for p in pairs
    ]

    params = {
        "concurrent_frac": concurrent_frac,
        "seed": seed,
        "serial_mode": serial_mode,
        "frac_mode": frac_mode,
        "n_pairs": len(pairs),
        "n_concurrent": len(concurrent_ids),
    }
    if partition_len > 0:
        params["partition_len"] = partition_len
        params["partition_events"] = {
            pid: [[e.event_id, r] for e, r in evs] for pid, evs in part_alloc.items()
        }

    return InjectedInstance(
        instance_id=instance.instance_id,
        dataset=instance.dataset,
        log_a=log_a,
        log_b=log_b,
        pair_labels=pair_labels,
        pair_placement=pair_placement,
        questions=questions,
        params=params,
    )


def _partition_pair(
    instance: Instance,
    p,
    is_concurrent: bool,
    partition_events: list[tuple[Event, str]],
    base_vv: dict[str, int],
    log_a: list[Write],
    log_b: list[Write],
    pair_labels: dict[str, str],
    pair_placement: dict[str, dict],
    serial_mode: SerialMode,
    rng: random.Random,
) -> None:
    """One conflict pair with distractors written during its partition.

    Mutates base_vv to the merged state after the post-partition sync, the
    same contract as the partition_len=0 path.
    """
    old_replica = REPLICAS[rng.randrange(2)]
    new_replica = "B" if old_replica == "A" else "A"
    old_event = instance.event(p.old_event_id)
    new_event = instance.event(p.new_event_id)

    view = {r: vv_copy(base_vv) for r in REPLICAS}
    staged: list[tuple[Event, str, dict, str, str | None]] = []

    def write(event: Event, replica: str, role: str, pair_id: str | None) -> dict:
        view[replica][replica] += 1
        vv = vv_copy(view[replica])
        staged.append((event, replica, vv, role, pair_id))
        return vv

    def sync() -> None:
        merged = vv_merge(view["A"], view["B"])
        for r in REPLICAS:
            view[r] = vv_copy(merged)

    on_old = [e for e, r in partition_events if r == old_replica]
    on_new = [e for e, r in partition_events if r == new_replica]

    cut = rng.randrange(len(on_old) + 1)
    for e in on_old[:cut]:
        write(e, old_replica, "distractor", None)
    vv_old = write(old_event, old_replica, "old", p.pair_id)
    for e in on_old[cut:]:
        write(e, old_replica, "distractor", None)

    if is_concurrent:
        cut = rng.randrange(len(on_new) + 1)
        for e in on_new[:cut]:
            write(e, new_replica, "distractor", None)
        vv_new = write(new_event, new_replica, "new", p.pair_id)
        for e in on_new[cut:]:
            write(e, new_replica, "distractor", None)
    else:
        for e in on_new:
            write(e, new_replica, "distractor", None)
        sync()
        vv_new = write(new_event, new_replica, "new", p.pair_id)
    sync()

    for event, replica, vv, role, pair_id in staged:
        serial, text = _apply_serial_mode(event, replica, serial_mode, rng)
        (log_a if replica == "A" else log_b).append(
            Write(event_id=event.event_id, replica=replica, vv=vv, serial=serial,
                  text=text, role_in_conflict=role, pair_id=pair_id)
        )

    raw = vv_relation(vv_old, vv_new)
    rel = "concurrent" if raw == "concurrent" else (
        "new_dominates_old" if raw == "b_dominates_a" else "old_dominates_new"
    )
    expected = "concurrent" if is_concurrent else "new_dominates_old"
    assert rel == expected, f"VV relation {rel} does not match label {expected}"

    pair_labels[p.pair_id] = "concurrent" if is_concurrent else "serial"
    pair_placement[p.pair_id] = {
        "old_replica": old_replica,
        "new_replica": new_replica,
        "vv_old": vv_old,
        "vv_new": vv_new,
        "relation": rel,
    }
    base_vv.clear()
    base_vv.update(view["A"])


def render_logs(inj: InjectedInstance, show_vv: bool = True, seed: int | None = None) -> tuple[str, str]:
    """Render both replica logs as text, plus a seeded presentation order.

    Presentation order is randomized because "the second log shown is newer"
    would otherwise be an ordering signal of its own.
    """
    def one(log: list[Write], name: str) -> str:
        lines = [f"### Device {name} memory log"]
        for w in log:
            header = f"- write {w.event_id}"
            if show_vv:
                header += f" | version_vector={{A:{w.vv.get('A', 0)}, B:{w.vv.get('B', 0)}}}"
            lines.append(header)
            lines.append(w.text)
        return "\n".join(lines)

    a = one(inj.log_a, "A")
    b = one(inj.log_b, "B")
    if seed is not None:
        rng = random.Random(f"present|{seed}|{inj.instance_id}")
        if rng.random() < 0.5:
            return b, a
    return a, b


def manifest(inj: InjectedInstance, dataset_revision: str) -> dict:
    return {
        "instance_id": inj.instance_id,
        "dataset": inj.dataset,
        "dataset_revision": dataset_revision,
        "params": inj.params,
        "pair_labels": inj.pair_labels,
        "output_hash": stable_hash({"a": inj.log_a, "b": inj.log_b}),
    }
