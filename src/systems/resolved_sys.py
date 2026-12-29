"""Baselines that resolve memory with a sync policy, then answer with one reader.

One class, four policies (wall_lww, loro_lww, keep_both, causal_rule; see
src/replica/baselines.py). Per instance:

  1. replay the injector's history into two Loro replicas, with device
     clocks = session date + per-device skew
  2. apply the policy to get the memory a device holds after sync
  3. show that memory, in a seeded random order, to the same reader LLM
     with the same prompt as the long-context baseline

The order is shuffled because "later in the prompt means newer" would be an
ordering signal the policy did not provide. Dates appear in the memory only
when serial_mode shows them, exactly as for the other systems.
"""

from __future__ import annotations

import random

from ..injector import InjectedInstance
from ..replica.baselines import CLOCK_POLICIES, POLICIES, Resolved, device_clock, resolve
from ..replica.replay import replay
from ..schema import Instance
from .base import SYSTEM_PROMPT, Answer, make_client


class ResolvedMemorySystem:
    def __init__(self, cfg: dict, policy: str, client=None):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}")
        self.cfg = cfg
        self.policy = policy
        self.name = policy
        self.model = cfg["model"]
        self.skew_hours = float(cfg.get("skew_hours", 0))
        self.clock_seed = int(cfg.get("clock_seed", 0))
        self.present_seed = cfg.get("present_seed", 1234)
        # result keys must differ across skews or the runner's resume logic
        # would treat a new skew as already done
        self.label = policy if policy not in CLOCK_POLICIES or self.skew_hours == 0 else f"{policy}@{self.skew_hours:g}h"
        self.client = client if client is not None else make_client(cfg)
        self._instance: Instance | None = None
        self._resolved: Resolved | None = None

    def bind_instance(self, instance: Instance) -> None:
        """The runner passes the source instance so device clocks can use real session dates."""
        self._instance = instance

    def reset(self, run_key: str) -> None:
        self._resolved = None

    def ingest(self, inj: InjectedInstance) -> None:
        if self._instance is None or self._instance.instance_id != inj.instance_id:
            raise RuntimeError("bind_instance(instance) must be called with the matching instance first")
        clock, _ = device_clock(self._instance, self.skew_hours, self.clock_seed)
        self._resolved = resolve(replay(inj, clock=clock), self.policy)

    def render(self, inj: InjectedInstance) -> str:
        if self._resolved is None:
            raise RuntimeError("call ingest() before answer()")
        texts = [e.text for e in self._resolved.kept]
        random.Random(f"present|{self.present_seed}|{inj.instance_id}").shuffle(texts)
        return "### Memory after sync\n\n" + "\n\n".join(texts)

    def answer(self, inj: InjectedInstance, question: dict) -> Answer:
        memory = self.render(inj)
        meta = {
            "policy": self.policy,
            "skew_hours": self.skew_hours,
            "survivor": self._resolved.survivors.get(question["pair_id"]),
            "n_kept": len(self._resolved.kept),
            "n_dropped": self._resolved.n_dropped,
            "sync_bytes": self._resolved.sync_bytes,
        }
        if "uncertain" in self._resolved.extra:
            meta["uncertain"] = question["pair_id"] in self._resolved.extra["uncertain"]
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
