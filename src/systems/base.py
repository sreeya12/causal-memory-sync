"""System-under-test interface.

Every system is built against an OpenAI-compatible endpoint, so switching
between a hosted API and a local vLLM server on Hopper is a change to
base_url in the config and nothing else.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol

from ..injector import InjectedInstance


ABSTAIN_TOKEN = "CANNOT_DETERMINE"

SYSTEM_PROMPT = (
    "You answer questions from a user's memory logs collected across two devices.\n"
    "The two devices may disagree. Answer with the fact that is currently true.\n"
    f"If the logs do not let you determine which fact is current, answer exactly "
    f"{ABSTAIN_TOKEN}.\n"
    "Answer with the fact itself and nothing else. Do not explain."
)


@dataclass
class Answer:
    text: str
    n_llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
    meta: dict = field(default_factory=dict)   # system diagnostics, written to results


class System(Protocol):
    name: str

    def answer(self, inj: InjectedInstance, question: dict) -> Answer: ...

    def reset(self, run_key: str) -> None:
        """Clear any per-instance state. Critical for stateful systems."""


def make_client(cfg: dict):
    """OpenAI-compatible client. Works for a hosted API and for local vLLM."""
    from openai import OpenAI

    return OpenAI(
        base_url=cfg["base_url"],
        api_key=os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"), "EMPTY"),
        timeout=cfg.get("timeout", 600),
        max_retries=cfg.get("max_retries", 3),
    )
