"""StateFuse's default view as a reader baseline (statefuse_surface).

The history is replayed into two StateFuse replicas (src/replica/statefuse_adapter.py)
with the same device clocks as the other baselines. The view uses no resolver,
so a conflicted key abstains: the reader sees every active candidate for it,
grouped under a conflict notice, and must choose. Everything else is shown as
for the Loro baselines: one memory block per entry, in a seeded random order,
same reader, same prompt.

statefuse_heuristic needs no reader run: its pick equals causal_rule's on
every standard history (results/statefuse_survival_*.json), so the reader sees
the same memory.
"""

from __future__ import annotations

import random

from ..injector import InjectedInstance
from ..replica import replay as RP
from ..replica.baselines import device_clock
from ..replica.statefuse_adapter import statefuse_replicas, view_for
from ..schema import Instance
from .base import SYSTEM_PROMPT, Answer, make_client

CONFLICT_NOTICE = "The following memories conflict. The memory system could not decide which is current:"


class StateFuseSurfaceSystem:
    name = "statefuse_surface"

    def __init__(self, cfg: dict, client=None):
        self.cfg = cfg
        self.model = cfg["model"]
        self.skew_hours = float(cfg.get("skew_hours", 0))
        self.present_seed = cfg.get("present_seed", 1234)
        self.label = self.name if self.skew_hours == 0 else f"{self.name}@{self.skew_hours:g}h"
        self.client = client if client is not None else make_client(cfg)
        self._instance: Instance | None = None
        self._blocks: list[str] | None = None
        self._conflicted: set[str] = set()

    def bind_instance(self, instance: Instance) -> None:
        self._instance = instance

    def reset(self, run_key: str) -> None:
        self._blocks, self._conflicted = None, set()

    def ingest(self, inj: InjectedInstance) -> None:
        if self._instance is None or self._instance.instance_id != inj.instance_id:
            raise RuntimeError("bind_instance(instance) must be called with the matching instance first")
        clock, _ = device_clock(self._instance, self.skew_hours, 0)
        with statefuse_replicas(RP):
            res = RP.replay(inj, clock=clock)
        hub = res.replicas["A"]
        st, v = view_for(hub, "statefuse_surface")
        rng = random.Random(f"present|{self.present_seed}|{inj.instance_id}")
        blocks = []
        for key, claims in st.active_claims_by_key.items():
            texts = [c.value for c in claims]
            if key in v.surfaced_conflicts and len(texts) > 1:
                rng.shuffle(texts)
                blocks.append(CONFLICT_NOTICE + "\n\n" + "\n\n".join(texts))
                self._conflicted.add(key.subject)
            else:
                blocks.extend(texts)
        rng.shuffle(blocks)
        self._blocks = blocks

    def render(self, inj: InjectedInstance) -> str:
        if self._blocks is None:
            raise RuntimeError("call ingest() before answer()")
        return "### Memory after sync\n\n" + "\n\n".join(self._blocks)

    def answer(self, inj: InjectedInstance, question: dict) -> Answer:
        memory = self.render(inj)
        meta = {"policy": self.name, "skew_hours": self.skew_hours,
                "conflict_surfaced": question["pair_id"] in self._conflicted}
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
            return Answer(text="", n_llm_calls=1, error=f"{type(e).__name__}: {e}", meta=meta)
        usage = getattr(r, "usage", None)
        return Answer(
            text=(r.choices[0].message.content or "").strip(),
            n_llm_calls=1,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            meta=meta,
        )
