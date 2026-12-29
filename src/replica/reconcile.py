"""The conflict filter: find memory conflicts after sync, spending as little as possible.

Plain language: after two devices sync, compare what they wrote. Most note
pairs are unrelated, so cheap steps throw those out and the local LLM only
sees the few that are left.

  1. Gate      ask Loro whether each entry pair is ordered or concurrent
  2. Pairing   within each pair, find user sentences that are about the same
               thing (embedding similarity)
  3. Decide    ordered pair: record the order as a note, no LLM needed
               concurrent pair: the local LLM decides, or says it cannot

Similarity alone picks the wrong sentences. Sessions share a lot of near-copied
chatter, so the most similar pair is usually not the fact: in the first full
run the LLM saw the fact in only about 27 of 71 calls. So near-identical
sentences with the same values are dropped, and sentence pairs that share a
topic but differ in a value (a number, count or weekday) rank first. The LLM
sees the top pairs in one call. NLI did not help: as a cut (use_nli, an
ablation) it kept 41 of 69 conflicts, and as a ranker (rank_nli) it did not
raise how often the fact was shown.

If the LLM will not pick a side but the values differ, the note says which
side the device clocks put later and that they can be wrong. The reader still
gets a signal, and it costs nothing extra.

This rule came from reading failures on the same 69 questions it is scored on.
A second dataset has to confirm it.

The ordered note states only the order, which Loro knows for certain. Pairing
sometimes matches two sentences that do not conflict, so a note saying one
replaced the other would be false about 1.3 times per instance. "Written later
by a device that had seen the earlier note" stays true either way, and the
reader judges what it means. With use_nli on, ordered hits are marked
superseded instead, as they passed a contradiction check.

Decisions are written into the Loro document as ordinary CRDT writes, so a
second device imports the answer instead of paying for the LLM again and
possibly disagreeing. This is the Bayou determinism fix: one designated
reconciler, one recorded decision. Here that is the lowest-peer replica.

Nothing is deleted. A superseded entry stays in memory with a note, because
last-write-wins got all 11 "previous value" questions wrong by deleting it.

Rules that keep the evaluation honest:
  - The filter reads only replica state: entry text, Loro order, device
    clocks. It never sees the question, gold answer, slots or conflict labels.
  - Those labels are read only by trace_conflicts(), after the filter has run,
    to measure recall. They do not influence a decision.

Stage counts without any LLM (needs the embedding and NLI models):
  python -m src.replica.reconcile --instances data/longmemeval_instances.jsonl \
      --fracs 0,1.0 --partition-lens 0,2,4,6 --out results/filter_funnel.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Protocol, Sequence

import numpy as np

from ..injector import InjectedInstance, inject
from .baselines import device_clock
from .loro_replica import MemoryEntry
from .replay import ReplayResult, load_instances, replay

NO_LLM_VERDICT = "PENDING"
VERDICTS = ("A", "B", "BOTH", "UNCLEAR")

SUPERSEDED, ORDERED, BOTH_TRUE, UNRESOLVED, PENDING = (
    "superseded", "ordered", "both_true", "unresolved", "pending_llm")
CLOCK_ORDER = "clock_order"


@dataclass(frozen=True)
class FilterConfig:
    gate: bool = True                # False: every related pair goes to the LLM
    use_nli: bool = False            # True: a contradiction classifier must also agree (ablation)
    use_clock_hint: bool = True      # show the LLM the device clocks, as unreliable evidence
    rank_values: bool = True         # same topic, different value ranks first
    rank_nli: bool = False           # NLI picks the sentence pairs instead (ablation)
    clock_fallback: bool = True      # no verdict but values differ: note the clock order
    shown_k: int = 3                 # sentence pairs shown to the LLM in one call
    pair_threshold: float = 0.6      # best sentence similarity for a session pair to go on
    pool_threshold: float = 0.45     # weakest sentence pair worth ranking
    dup_cos: float = 0.95            # at or above this, same values means same statement
    nli_threshold: float = 0.5       # contradiction probability
    top_k: int = 30                  # sentence pairs ranked per entry pair
    min_chars: int = 15              # shorter sentences carry no fact


# --------------------------------------------------------------------------
# sentences
# --------------------------------------------------------------------------

_ROLE = re.compile(r"^(user|assistant): ", re.M)
_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


_VALUE = re.compile(
    r"\d[\d,.:]*|\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twice|"
    r"half|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)


def values(s: str) -> set[str]:
    """Numbers, counts and weekdays: what usually changes when a fact is updated."""
    return {v.lower().rstrip(".,:") for v in _VALUE.findall(s)}


_STOP = frozenset(
    "the a an i my me to of and in on for it is was that this with have has had so but be at as "
    "you your can do what how im ive just about would like some by way also already now been "
    "really we our from not are if or any get got far".split())


def topic_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in _STOP and not w.isdigit()}


def value_overlap(s: str, t: str) -> float:
    """Above 0 when two sentences share a topic and give different values."""
    a, b = values(s), values(t)
    if not a or not b or a == b:
        return 0.0
    x, y = topic_words(s), topic_words(t)
    shared = len(x & y)
    return shared / len(x | y) if shared >= 2 else 0.0


def user_sentences(text: str, min_chars: int = 15, max_chars: int = 400) -> list[str]:
    """User sentences of one stored session, parsed from the entry text only.

    Questions are kept on purpose: on LongMemEval, 6 of the 50 facts we could
    locate sit in a sentence that ends with a question mark.
    """
    marks = list(_ROLE.finditer(text))
    out: list[str] = []
    seen: set[str] = set()
    for i, m in enumerate(marks):
        if m.group(1) != "user":
            continue
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        for s in _SPLIT.split(text[m.end():end]):
            s = s.strip()[:max_chars]
            if len(s) >= min_chars and s not in seen:
                seen.add(s)
                out.append(s)
    return out


# --------------------------------------------------------------------------
# model backends. Tests use fakes; the real ones load lazily.
# --------------------------------------------------------------------------


class Embedder(Protocol):
    def encode(self, sentences: Sequence[str]) -> np.ndarray: ...       # unit vectors, one row each


class NLI(Protocol):
    def contradiction(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray: ...   # probability per pair


class Reconciler(Protocol):
    def decide(self, a: str, b: str, hours_b_after_a: float | None) -> tuple[str, dict]: ...


class SentenceEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2", cache: bool = False):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model)
        self.cache: dict[str, np.ndarray] | None = {} if cache else None

    def encode(self, sentences: Sequence[str]) -> np.ndarray:
        if self.cache is None:
            return np.asarray(self.model.encode(list(sentences), normalize_embeddings=True))
        todo = [s for s in dict.fromkeys(sentences) if s not in self.cache]
        if todo:
            vecs = self.model.encode(todo, normalize_embeddings=True)
            self.cache.update(zip(todo, np.asarray(vecs)))
        return np.stack([self.cache[s] for s in sentences])


class CrossEncoderNLI:
    def __init__(self, model: str = "cross-encoder/nli-deberta-v3-small", cache: bool = False):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model)
        hf = getattr(self.model, "model", self.model)
        labels = getattr(hf.config, "id2label", None) or {}
        # model card order is contradiction, entailment, neutral
        self.idx = next((int(i) for i, name in labels.items() if name.lower() == "contradiction"), 0)
        self.cache: dict[tuple[str, str], float] | None = {} if cache else None

    def _predict(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        raw = np.asarray(self.model.predict(list(pairs)), dtype=float)
        if (raw < 0).any() or (np.abs(raw.sum(axis=1) - 1) > 1e-3).any():   # logits
            raw = np.exp(raw - raw.max(axis=1, keepdims=True))
            raw = raw / raw.sum(axis=1, keepdims=True)
        return raw[:, self.idx]

    def contradiction(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        if self.cache is None:
            return self._predict(pairs)
        todo = [p for p in dict.fromkeys(pairs) if p not in self.cache]
        if todo:
            self.cache.update(zip(todo, (float(x) for x in self._predict(todo))))
        return np.array([self.cache[p] for p in pairs])


RECONCILE_SYSTEM = (
    "You compare two notes from one user's memory. Two devices wrote them while "
    "offline, so neither device knew about the other note.\n"
    "Reply with exactly one word:\n"
    "A if note A is the user's current fact and replaces note B\n"
    "B if note B is the user's current fact and replaces note A\n"
    "BOTH only if they do not disagree: different subjects, or simply both true\n"
    "UNCLEAR if they disagree and nothing shows which one is current\n"
    "A note may list several sentences separated by |.\n"
    "Two different values for the same thing, such as a count, day, time, place or "
    "status, are a disagreement even if each was true when written. Pick the current "
    "one from wording such as now, just or already, and from the device clocks."
)


def reconcile_prompt(a: str, b: str, hours_b_after_a: float | None) -> str:
    text = f"Note A: {a}\nNote B: {b}\n"
    if hours_b_after_a is not None:
        days = abs(hours_b_after_a) / 24
        first, second = ("A", "B") if hours_b_after_a >= 0 else ("B", "A")
        text += (f"Device clocks put note {second} {days:.1f} days after note {first}. "
                 "Device clocks can be wrong by several days.\n")
    return text + "Reply:"


def parse_verdict(reply: str) -> str:
    words = re.findall(r"[A-Za-z]+", reply or "")
    word = words[0].upper() if words else ""
    return word if word in VERDICTS else "UNCLEAR"


class LLMReconciler:
    """Local LLM behind the same OpenAI-compatible client as the reader."""

    def __init__(self, client, model: str, max_tokens: int = 8):
        self.client, self.model, self.max_tokens = client, model, max_tokens

    def decide(self, a: str, b: str, hours_b_after_a: float | None) -> tuple[str, dict]:
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": RECONCILE_SYSTEM},
                          {"role": "user", "content": reconcile_prompt(a, b, hours_b_after_a)}],
                temperature=0.0,
                max_tokens=self.max_tokens,
            )
        except Exception as e:      # a failed call leaves the conflict open, it does not stop the run
            return "UNCLEAR", {"error": f"{type(e).__name__}: {e}"}
        usage = getattr(r, "usage", None)
        reply = r.choices[0].message.content or ""
        return parse_verdict(reply), {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "bad_reply": parse_verdict(reply) == "UNCLEAR" and "UNCLEAR" not in reply.upper(),
        }


# --------------------------------------------------------------------------
# the filter
# --------------------------------------------------------------------------


@dataclass
class PairTrace:
    """How far one entry pair got. Used for threshold sweeps and for recall."""

    a: str                  # entry ids
    b: str
    relation: str           # before | after | concurrent, a relative to b
    cos: float = -1.0       # best sentence similarity
    nli: float = -1.0       # best contradiction score among the kept sentence pairs
    sent_a: str = ""
    sent_b: str = ""
    stage: str = "gate"     # last stage passed: gate | paired | nli | decided
    shown_a: str = ""       # what the LLM sees; several sentences joined by " | "
    shown_b: str = ""
    value_diff: bool = False
    scored: list = field(default_factory=list)   # (cos, nli) per sentence pair, for sweeps


@dataclass
class FilterReport:
    n_entries: int = 0
    n_pairs: int = 0
    n_concurrent: int = 0
    n_paired: int = 0
    n_nli: int = 0
    n_nli_calls: int = 0
    n_ordered_free: int = 0     # settled by causal order, no LLM
    n_llm: int = 0
    n_llm_errors: int = 0
    n_bad_replies: int = 0
    llm_prompt_tokens: int = 0
    llm_completion_tokens: int = 0
    decision_bytes: int = 0
    ms: dict = field(default_factory=dict)
    traces: list[PairTrace] = field(default_factory=list)

    def counts(self) -> dict:
        d = asdict(self)
        d.pop("traces")
        return d


def _relation(hub, a: MemoryEntry, b: MemoryEntry, cfg: FilterConfig) -> tuple[str, bool]:
    """(true relation, treat as concurrent). Gate off sends everything to the LLM."""
    rel = hub.relation(a, b)
    return rel, rel == "concurrent" or not cfg.gate


def run_filter(
    res: ReplayResult,
    embedder: Embedder,
    nli: NLI | None,
    reconciler: Reconciler | None,
    cfg: FilterConfig = FilterConfig(),
    write_back: bool = True,
) -> FilterReport:
    """Run the filter on a synced replica pair. With reconciler=None, concurrent
    hits are recorded as pending, which is how the LLM-free funnel is counted."""
    hub = min(res.replicas.values(), key=lambda r: r.peer_id)
    others = [r for r in res.replicas.values() if r is not hub]
    entries = hub.entries()
    rep = FilterReport(n_entries=len(entries))
    t0 = time.perf_counter()

    pairs = list(itertools.combinations(entries, 2))
    rep.n_pairs = len(pairs)
    traces = []
    routed = {}
    for a, b in pairs:
        rel, as_concurrent = _relation(hub, a, b, cfg)
        rep.n_concurrent += rel == "concurrent"
        traces.append(PairTrace(a.entry_id, b.entry_id, rel))
        routed[(a.entry_id, b.entry_id)] = as_concurrent
    rep.traces = traces
    t1 = time.perf_counter()

    # Pairing. Every entry pair is compared, because an ordered pair still has
    # to be recognised as an update before causal order can settle it.
    sents = {e.entry_id: user_sentences(e.text, cfg.min_chars) for e in entries}
    flat = [s for e in entries for s in sents[e.entry_id]]
    vecs = embedder.encode(flat) if flat else np.zeros((0, 1))
    spans, pos = {}, 0
    for e in entries:
        n = len(sents[e.entry_id])
        spans[e.entry_id] = (pos, pos + n)
        pos += n

    cands: list[tuple[PairTrace, str, str, float, float]] = []
    for tr in traces:
        ai, aj = spans[tr.a]
        bi, bj = spans[tr.b]
        if ai == aj or bi == bj:
            continue
        sim = vecs[ai:aj] @ vecs[bi:bj].T
        tr.cos = float(sim.max())
        if tr.cos < cfg.pair_threshold:
            continue
        floor = min(cfg.pool_threshold, cfg.pair_threshold)
        hits = []
        for k in np.argsort(-sim, axis=None):
            x, y = np.unravel_index(k, sim.shape)
            c = float(sim[x, y])
            s, t = sents[tr.a][x], sents[tr.b][y]
            v = value_overlap(s, t) if cfg.rank_values else 0.0
            if c < floor and v == 0:
                continue
            if c >= cfg.dup_cos and values(s) == values(t):
                continue        # the same statement twice is not a conflict
            hits.append((s, t, c, v))
        hits.sort(key=lambda h: (-h[3], -h[2]))     # value differences first, then similarity
        hits = hits[: cfg.top_k]
        if not hits:
            continue
        tr.stage = "paired"
        rep.n_paired += 1
        cands.extend((tr, s, t, c, v) for s, t, c, v in hits)
    t2 = time.perf_counter()

    # NLI, run both ways round: the classifier is not perfectly symmetric.
    if cands and (cfg.use_nli or cfg.rank_nli) and nli is not None:
        both = [(s, t) for _, s, t, _, _ in cands] + [(t, s) for _, s, t, _, _ in cands]
        rep.n_nli_calls = len(both)
        scores = np.asarray(nli.contradiction(both), dtype=float)
        scores = np.maximum(scores[: len(cands)], scores[len(cands):])
        for (tr, s, t, c, _), score in zip(cands, scores):
            tr.scored.append((c, float(score)))
            tr.nli = max(tr.nli, float(score))
        order = sorted(range(len(cands)), key=lambda i: -scores[i])
    else:
        order = range(len(cands))               # cands are already best first
    picked: dict[int, list] = defaultdict(list)
    for i in order:
        picked[id(cands[i][0])].append(cands[i])
    for group in picked.values():
        tr, top = group[0][0], group[: cfg.shown_k]
        tr.sent_a, tr.sent_b, tr.value_diff = top[0][1], top[0][2], top[0][4] > 0
        tr.shown_a = " | ".join(dict.fromkeys(g[1] for g in top))
        tr.shown_b = " | ".join(dict.fromkeys(g[2] for g in top))
    survivors = [tr for tr in traces if tr.stage == "paired"
                 and (not cfg.use_nli or tr.nli >= cfg.nli_threshold)]
    for tr in survivors:
        tr.stage = "nli"
    rep.n_nli = len(survivors)
    t3 = time.perf_counter()

    by_id = {e.entry_id: e for e in entries}
    decisions: list[dict] = []
    for tr in survivors:
        a, b = by_id[tr.a], by_id[tr.b]
        base = {"a": tr.a, "b": tr.b, "sent_a": tr.sent_a, "sent_b": tr.sent_b,
                "shown_a": tr.shown_a, "shown_b": tr.shown_b}
        if not routed[(tr.a, tr.b)]:
            late, early = (b, a) if tr.relation == "before" else (a, b)
            if cfg.use_nli:
                d = {"status": SUPERSEDED, "current": late.entry_id, "superseded": early.entry_id}
            else:
                d = {"status": ORDERED, "later": late.entry_id, "earlier": early.entry_id}
            decisions.append(base | d | {"stage": "causal"})
            rep.n_ordered_free += 1
        elif reconciler is None:
            decisions.append(base | {"status": PENDING, "stage": "llm"})
        else:
            gap = b.wall_ts - a.wall_ts if cfg.use_clock_hint else None
            verdict, info = reconciler.decide(tr.shown_a, tr.shown_b, gap)
            rep.n_llm += 1
            rep.n_llm_errors += "error" in info
            rep.n_bad_replies += bool(info.get("bad_reply"))
            rep.llm_prompt_tokens += info.get("prompt_tokens", 0)
            rep.llm_completion_tokens += info.get("completion_tokens", 0)
            d = base | {"stage": "llm", "verdict": verdict}
            if verdict in ("A", "B"):
                cur, old = (a, b) if verdict == "A" else (b, a)
                d |= {"status": SUPERSEDED, "current": cur.entry_id, "superseded": old.entry_id}
            elif cfg.clock_fallback and tr.value_diff and gap:
                late, early = (b, a) if gap > 0 else (a, b)
                d |= {"status": CLOCK_ORDER, "later": late.entry_id, "earlier": early.entry_id}
            else:
                d |= {"status": BOTH_TRUE if verdict == "BOTH" else UNRESOLVED}
            decisions.append(d)
        tr.stage = "decided"
    t4 = time.perf_counter()

    if write_back and decisions:
        for d in decisions:
            hub.record_decision(d["a"], d["b"], d | {"by": hub.device})
        for r in others:
            rep.decision_bytes += r.pull_from(hub).bytes_received
    rep.ms = {"gate": (t1 - t0) * 1e3, "pairing": (t2 - t1) * 1e3, "nli": (t3 - t2) * 1e3,
              "decide": (t4 - t3) * 1e3, "write_back": (time.perf_counter() - t4) * 1e3}
    return rep


def sync_notes(decisions: Sequence[dict]) -> str:
    """The reconciliation result as the reader sees it."""
    lines = []
    for d in sorted(decisions, key=lambda d: (d["a"], d["b"])):
        a, b = d["sent_a"], d["sent_b"]
        if d["status"] == SUPERSEDED:
            new, old = (a, b) if d["current"] == d["a"] else (b, a)
            lines.append(f'- Current: "{new}" This replaced: "{old}"')
        elif d["status"] == ORDERED:
            late, early = (a, b) if d["later"] == d["a"] else (b, a)
            lines.append(f'- Written later, by a device that had seen the earlier note: "{late}" '
                         f'Earlier note: "{early}"')
        elif d["status"] == CLOCK_ORDER:
            late, early = (a, b) if d["later"] == d["a"] else (b, a)
            lines.append(f'- Conflict. Device clocks put this one later, but they can be wrong: '
                         f'"{late}" The other note: "{early}"')
        elif d["status"] == BOTH_TRUE:
            lines.append(f'- Both still true: "{a}" and "{b}"')
        elif d["status"] == UNRESOLVED:
            lines.append(f'- Unresolved conflict, order unknown: "{a}" versus "{b}"')
    return "\n".join(lines)


# --------------------------------------------------------------------------
# recall. Reads the benchmark labels; never called by the filter.
# --------------------------------------------------------------------------


def trace_conflicts(res: ReplayResult, rep: FilterReport, decisions: Sequence[dict]) -> dict[str, dict]:
    """pair_id -> how the real conflict fared."""
    roles: dict[str, dict[str, str]] = defaultdict(dict)
    for w in res.writes:
        if w.pair_id:
            roles[w.pair_id][w.role_in_conflict] = res.entry_by_event[w.event_id].entry_id
    by_pair = {frozenset((t.a, t.b)): t for t in rep.traces}
    decided = {frozenset((d["a"], d["b"])): d for d in decisions}
    out = {}
    for pid, r in roles.items():
        key = frozenset((r["old"], r["new"]))
        tr, d = by_pair[key], decided.get(key)
        outcome = "missed"
        if d is not None:
            if d["status"] == SUPERSEDED:
                outcome = "new_current" if d["current"] == r["new"] else "old_current"
            elif d["status"] == ORDERED:
                outcome = "new_later" if d["later"] == r["new"] else "old_later"
            elif d["status"] == CLOCK_ORDER:
                outcome = "new_clock" if d["later"] == r["new"] else "old_clock"
            else:
                outcome = d["status"]
        out[pid] = {"stage": tr.stage, "relation": tr.relation, "cos": tr.cos, "nli": tr.nli,
                    "outcome": outcome, "verdict": (d or {}).get("verdict"),
                    "shown_a": tr.shown_a, "shown_b": tr.shown_b, "value_diff": tr.value_diff}
    return out


# --------------------------------------------------------------------------
# CLI: stage counts with no LLM
# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--fracs", default="0,1.0")
    ap.add_argument("--partition-lens", default="0,2,4,6")
    ap.add_argument("--seed", type=int, default=20260921)
    ap.add_argument("--serial-mode", default="stripped")
    ap.add_argument("--pair-thresholds", default="0.4,0.5,0.55,0.6,0.7")
    ap.add_argument("--nli-thresholds", default="0.3,0.5,0.7,0.9")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="results/filter_funnel.json")
    args = ap.parse_args(argv)

    pair_ts = [float(x) for x in args.pair_thresholds.split(",")]
    nli_ts = [float(x) for x in args.nli_thresholds.split(",")]
    instances = load_instances(args.instances)[: args.limit]
    embedder, nli = SentenceEmbedder(cache=True), CrossEncoderNLI(cache=True)
    # Lowest pairing threshold and NLI scored but not cut, so every grid cell can be read
    # from one pass.
    cfg = FilterConfig(pair_threshold=min(pair_ts), nli_threshold=0.0, use_nli=True)

    rows = []
    for inst in instances:
        fm = "per_instance" if len(inst.pairs) == 1 else "within_instance"
        same_day = {p.pair_id: p.same_day for p in inst.pairs}
        for frac in (float(x) for x in args.fracs.split(",")):
            for plen in (int(x) for x in args.partition_lens.split(",")):
                inj: InjectedInstance = inject(inst, concurrent_frac=frac, seed=args.seed,
                                               serial_mode=args.serial_mode, frac_mode=fm,
                                               partition_len=plen)
                clock, _ = device_clock(inst, 0.0)
                res = replay(inj, clock=clock)
                rep = run_filter(res, embedder, nli, None, cfg, write_back=False)
                truth = trace_conflicts(res, rep, [])
                real = {frozenset(_entry_pair(res, pid)) for pid in truth}
                for t in rep.traces:
                    rows.append({"instance": inst.instance_id, "frac": frac, "plen": plen,
                                 "relation": t.relation, "cos": t.cos, "scored": t.scored,
                                 "real": frozenset((t.a, t.b)) in real,
                                 "same_day": any(same_day.values())})
        print(f"[funnel] {inst.instance_id} done", flush=True)

    table = funnel_table(rows, pair_ts, nli_ts)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"table": table, "rows": rows}, f)
    print_table(table)
    print(f"written to {args.out}")
    return 0


def _entry_pair(res: ReplayResult, pid: str) -> tuple[str, str]:
    ids = [res.entry_by_event[w.event_id].entry_id for w in res.writes if w.pair_id == pid]
    return ids[0], ids[1]


def funnel_table(rows: list[dict], pair_ts: list[float], nli_ts: list[float]) -> list[dict]:
    """One row per (frac, partition length, thresholds). Same-day pairs are left out."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if not r["same_day"]:
            groups[(r["frac"], r["plen"])].append(r)
    out = []
    for (frac, plen), rs in sorted(groups.items()):
        n = len({r["instance"] for r in rs})
        conc = [r for r in rs if r["relation"] == "concurrent"]
        reals = [r for r in rs if r["real"]]
        for pt in pair_ts:
            for nt in nli_ts:
                # a pair passes only if one sentence pair clears both thresholds
                passes = lambda r: any(c >= pt and n >= nt for c, n in r["scored"])
                keep = [r for r in rs if passes(r)]
                llm = [r for r in keep if r["relation"] == "concurrent"]
                paired_conc = [r for r in conc if r["cos"] >= pt]
                hit = [r for r in reals if passes(r)]
                out.append({
                    "frac": frac, "plen": plen, "pair_t": pt, "nli_t": nt, "instances": n,
                    "pairs_per_inst": len(rs) / n, "concurrent_per_inst": len(conc) / n,
                    "paired_concurrent_per_inst": len(paired_conc) / n,
                    "llm_per_inst": len(llm) / n,
                    "ordered_free_per_inst": (len(keep) - len(llm)) / n,
                    "real_conflicts": len(reals),
                    "recall_paired": sum(r["cos"] >= pt for r in reals) / max(len(reals), 1),
                    "recall_final": len(hit) / max(len(reals), 1),
                })
    return out


def print_table(table: list[dict]) -> None:
    head = ("frac", "plen", "pair_t", "nli_t", "conc", "paired", "llm", "free", "rec_pair", "rec_final")
    print(("{:>9}" * len(head)).format(*head))
    for t in table:
        print(("{:>9}" * len(head)).format(
            t["frac"], t["plen"], t["pair_t"], t["nli_t"],
            f"{t['concurrent_per_inst']:.1f}", f"{t['paired_concurrent_per_inst']:.1f}",
            f"{t['llm_per_inst']:.1f}", f"{t['ordered_free_per_inst']:.1f}",
            f"{t['recall_paired']:.2f}", f"{t['recall_final']:.2f}"))


if __name__ == "__main__":
    sys.exit(main())
