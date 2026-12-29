"""The proposed system: Loro replicas, the conflict filter, then the shared reader.

Same steps and same reader as src/systems/resolved_sys.py, so accuracy
differences come from the memory the reader sees. Two differences:

  - nothing is dropped; decisions appear as notes after the memory
  - the filter's own LLM calls count in n_llm_calls, as Mem0's do

Ablations by system name:
  causal_filter   gate, pairing, then the LLM on concurrent pairs
  filter_nogate   no causal gate: every related pair reaches the LLM
  filter_nli      NLI must also flag the pair before the LLM sees it
  filter_norank   sentence pairs ranked by similarity only, no value rule
  filter_noclock  the reconciler is not shown device clocks
"""

from __future__ import annotations

import random

from ..injector import InjectedInstance
from ..replica.baselines import device_clock
from ..replica.reconcile import (
    CrossEncoderNLI,
    FilterConfig,
    FilterReport,
    LLMReconciler,
    SentenceEmbedder,
    run_filter,
    sync_notes,
    trace_conflicts,
)
from ..replica.replay import ReplayResult, replay
from ..schema import Instance
from .base import SYSTEM_PROMPT, Answer, make_client

ABLATIONS = {
    "causal_filter": {},
    "filter_nogate": {"gate": False},
    "filter_nli": {"use_nli": True},
    "filter_norank": {"rank_values": False, "clock_fallback": False},
    "filter_noclock": {"use_clock_hint": False},
}


class FilteredMemorySystem:
    def __init__(self, cfg: dict, name: str = "causal_filter", client=None, embedder=None, nli=None):
        self.cfg = cfg
        self.name = name
        self.model = cfg["model"]
        self.skew_hours = float(cfg.get("skew_hours", 0))
        self.clock_seed = int(cfg.get("clock_seed", 0))
        self.present_seed = cfg.get("present_seed", 1234)
        self.label = name if self.skew_hours == 0 else f"{name}@{self.skew_hours:g}h"
        self.filter_cfg = FilterConfig(
            pair_threshold=float(cfg.get("pair_threshold", FilterConfig.pair_threshold)),
            nli_threshold=float(cfg.get("nli_threshold", FilterConfig.nli_threshold)),
            top_k=int(cfg.get("top_k", FilterConfig.top_k)),
            **ABLATIONS[name],
        )
        self.client = client if client is not None else make_client(cfg)
        self.reconciler = LLMReconciler(self.client, self.model)
        self.embedder = embedder or SentenceEmbedder(
            cfg.get("embedder_model", "sentence-transformers/all-MiniLM-L6-v2"))
        self.nli = nli
        if nli is None and (self.filter_cfg.use_nli or self.filter_cfg.rank_nli):
            self.nli = CrossEncoderNLI(cfg.get("nli_model", "cross-encoder/nli-deberta-v3-small"))
        self._instance: Instance | None = None
        self._res: ReplayResult | None = None
        self._rep: FilterReport | None = None

    def bind_instance(self, instance: Instance) -> None:
        self._instance = instance

    def reset(self, run_key: str) -> None:
        self._res = self._rep = None

    def ingest(self, inj: InjectedInstance) -> None:
        if self._instance is None or self._instance.instance_id != inj.instance_id:
            raise RuntimeError("bind_instance(instance) must be called with the matching instance first")
        clock, _ = device_clock(self._instance, self.skew_hours, self.clock_seed)
        self._res = replay(inj, clock=clock)
        self._rep = run_filter(self._res, self.embedder, self.nli, self.reconciler, self.filter_cfg)

    def render(self, inj: InjectedInstance) -> str:
        if self._res is None:
            raise RuntimeError("call ingest() before answer()")
        hub = self._res.replicas["A"]
        texts = [e.text for e in hub.entries()]
        random.Random(f"present|{self.present_seed}|{inj.instance_id}").shuffle(texts)
        memory = "### Memory after sync\n\n" + "\n\n".join(texts)
        notes = sync_notes(hub.decisions())
        return f"{memory}\n\n### Sync notes\n{notes}" if notes else memory

    def answer(self, inj: InjectedInstance, question: dict) -> Answer:
        memory = self.render(inj)
        decisions = self._res.replicas["A"].decisions()
        truth = trace_conflicts(self._res, self._rep, decisions)
        meta = {"filter": self._rep.counts(), "conflict": truth.get(question["pair_id"]),
                "skew_hours": self.skew_hours, "sync_bytes": self._res.sync_bytes}
        calls = self._rep.n_llm + 1
        tokens, completion = self._rep.llm_prompt_tokens, self._rep.llm_completion_tokens
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"{memory}\n\nQuestion: {question['question']}\nAnswer:"},
                ],
                temperature=0.0,
                max_tokens=self.cfg.get("max_tokens", 128),
            )
        except Exception as e:
            return Answer(text="", n_llm_calls=calls, error=f"{type(e).__name__}: {e}", meta=meta)
        usage = getattr(r, "usage", None)
        return Answer(
            text=(r.choices[0].message.content or "").strip(),
            n_llm_calls=calls,
            prompt_tokens=tokens + (getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=completion + (getattr(usage, "completion_tokens", 0) or 0),
            meta=meta,
        )
