"""Long-context baseline: both replica logs concatenated, then the question."""

from __future__ import annotations

from ..injector import InjectedInstance, render_logs
from .base import SYSTEM_PROMPT, Answer, make_client


class LongContextSystem:
    name = "longctx"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = cfg["model"]
        self.client = make_client(cfg)
        self.show_vv = cfg.get("show_version_vectors", True)
        self.present_seed = cfg.get("present_seed", 1234)

    def reset(self, run_key: str) -> None:
        return

    def answer(self, inj: InjectedInstance, question: dict) -> Answer:
        first, second = render_logs(inj, show_vv=self.show_vv, seed=self.present_seed)
        prompt = (
            f"{first}\n\n{second}\n\n"
            f"Question: {question['question']}\nAnswer:"
        )
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                max_tokens=self.cfg.get("max_tokens", 128),
            )
        except Exception as e:
            return Answer(text="", n_llm_calls=1, error=f"{type(e).__name__}: {e}")

        usage = getattr(r, "usage", None)
        return Answer(
            text=(r.choices[0].message.content or "").strip(),
            n_llm_calls=1,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )
