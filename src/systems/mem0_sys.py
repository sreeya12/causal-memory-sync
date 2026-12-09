"""Mem0 adapter.

Three things here are correctness issues, not conveniences:

1. ISOLATION. Mem0 is stateful. If two instances share a user_id or a vector
   store collection, facts leak across instances and every number is wrong.
   Every run gets its own collection, its own history db, and its own user_id.

2. NO OUTBOUND CALLS. Mem0 defaults to OpenAI for both its LLM and its
   embedder. On Hopper compute nodes that either fails or silently bills a
   key. Both are pinned to local endpoints here, and _assert_local refuses to
   start if a remote host sneaks in through the config.

3. NODE-LOCAL STORAGE. The Qdrant path and the history sqlite db go under
   $TMPDIR on the compute node, never on the shared filesystem. Sqlite over a
   network filesystem locks badly and will corrupt a long sweep.

Ingest modes
------------
per_device (default, the original adapter): each device has its own store and
the stores never sync. Answers search both.

arrival: one shared store, like a cloud memory service. Writes arrive in the
order a cloud would receive them (src/replica/arrival.py): causal order, with
the offline device's writes uploaded late. Mem0's add step (extract, then
ADD / UPDATE / DELETE / NOOP against existing memories) runs on every write,
so this is the "reconcile on every write" baseline. Requires mem0ai 1.0.x:
2.x replaced the update step with additive-only extraction.

Telemetry is off. With it on, every Memory opens a second Qdrant store at
~/.mem0/migrations_qdrant, shared by all runs, and only one client may hold
it. The old teardown called Memory.reset(), which opens it again, and never
closed the client, so after enough instances one run locked itself out and
every later instance failed setup ("already accessed by another instance").
Telemetry also posts events to an outside server, which a local run should
not do.
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile

# read by mem0 when it is first imported, so set it before reset() imports it
os.environ["MEM0_TELEMETRY"] = "False"

from ..injector import InjectedInstance
from ..replica.arrival import arrival_order, pair_arrival
from .base import SYSTEM_PROMPT, Answer, make_client

LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1")


def _assert_local(url: str, allow_remote: bool) -> None:
    if allow_remote:
        return
    if not any(h in url for h in LOCAL_HOSTS):
        raise RuntimeError(
            f"Mem0 is configured to call {url}, which is not local. Set "
            "allow_remote: true in the config only for the deliberate API control run."
        )


class Mem0System:
    name = "mem0"

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = cfg["model"]
        self.allow_remote = bool(cfg.get("allow_remote", False))
        self.ingest_mode = cfg.get("ingest_mode", "per_device")
        if self.ingest_mode not in ("per_device", "arrival"):
            raise ValueError(f"unknown ingest_mode {self.ingest_mode!r}")
        self.arrival_seed = int(cfg.get("arrival_seed", 0))
        if self.ingest_mode == "arrival":
            self.name = self.label = "mem0_arrival"
        self._arrival: dict[str, str] = {}
        _assert_local(cfg["base_url"], self.allow_remote)

        self.root = cfg.get("state_root") or os.path.join(
            os.environ.get("TMPDIR", tempfile.gettempdir()), "mem0_runs"
        )
        os.makedirs(self.root, exist_ok=True)
        self.client = make_client(cfg)
        self._memory = None
        self._run_key = None
        self._ingest_calls = 0

    # -- state ------------------------------------------------------------

    def reset(self, run_key: str) -> None:
        self._teardown()
        from mem0 import Memory

        safe = run_key.replace("/", "_").replace("|", "_")
        workdir = os.path.join(self.root, safe)
        shutil.rmtree(workdir, ignore_errors=True)
        os.makedirs(workdir, exist_ok=True)

        emb = self.cfg.get("embedder", {})
        emb_provider = emb.get("provider", "huggingface")
        if emb_provider == "huggingface":
            embedder = {
                "provider": "huggingface",
                "config": {
                    "model": emb.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
                },
            }
            dims = emb.get("dims", 384)
        else:
            _assert_local(emb.get("base_url", self.cfg["base_url"]), self.allow_remote)
            embedder = {
                "provider": "openai",
                "config": {
                    "model": emb.get("model"),
                    "openai_base_url": emb.get("base_url", self.cfg["base_url"]),
                    "api_key": os.environ.get(self.cfg.get("api_key_env", "OPENAI_API_KEY"), "EMPTY"),
                },
            }
            dims = emb.get("dims", 1536)

        config = {
            "llm": {
                "provider": "openai",
                "config": {
                    "model": self.model,
                    "openai_base_url": self.cfg["base_url"],
                    "api_key": os.environ.get(self.cfg.get("api_key_env", "OPENAI_API_KEY"), "EMPTY"),
                    "temperature": 0.0,
                },
            },
            "embedder": embedder,
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": os.path.join(workdir, "qdrant"),
                    "collection_name": f"c_{safe[:40]}",
                    "embedding_model_dims": dims,
                    "on_disk": False,
                },
            },
            "history_db_path": os.path.join(workdir, "history.db"),
        }
        self._memory = Memory.from_config(config)
        self._run_key = safe
        self._workdir = workdir
        self._ingest_calls = 0

    def _teardown(self) -> None:
        """Close every store the Memory holds. Each run has its own workdir,
        which reset() deletes, so nothing needs wiping here."""
        m, self._memory = self._memory, None
        if m is None:
            return
        for attr in ("vector_store", "_telemetry_vector_store"):
            client = getattr(getattr(m, attr, None), "client", None)
            try:
                if client is not None:
                    client.close()
            except Exception:
                pass
        try:
            m.close()
        except Exception:
            pass
        del m
        gc.collect()

    # -- ingestion and query ---------------------------------------------

    def ingest(self, inj: InjectedInstance) -> None:
        """Feed each replica's writes in log order under its own device id."""
        if self._memory is None:
            raise RuntimeError("call reset(run_key) before ingest()")
        if self.ingest_mode == "arrival":
            self._ingest_arrival(inj)
            return
        for replica, log in inj.logs().items():
            uid = f"{self._run_key}__dev{replica}"
            for w in log:
                self._memory.add(
                    w.text,
                    user_id=uid,
                    metadata={
                        "device": replica,
                        "event_id": w.event_id,
                        "vv_a": w.vv.get("A", 0),
                        "vv_b": w.vv.get("B", 0),
                        "serial": w.serial or "",
                    },
                )
                self._ingest_calls += 1

    def _ingest_arrival(self, inj: InjectedInstance) -> None:
        order, offline = arrival_order(inj, self.arrival_seed)
        self._arrival = pair_arrival(order)
        self._offline = offline
        uid = f"{self._run_key}__cloud"
        for w, device in order:
            self._memory.add(
                w.text,
                user_id=uid,
                metadata={
                    "device": device,
                    "event_id": w.event_id,
                    "vv_a": w.vv.get("A", 0),
                    "vv_b": w.vv.get("B", 0),
                    "serial": w.serial or "",
                },
            )
            self._ingest_calls += 1

    def answer(self, inj: InjectedInstance, question: dict) -> Answer:
        if self._memory is None:
            raise RuntimeError("call reset(run_key) before answer()")
        q = question["question"]
        hits = []
        stores = ("cloud",) if self.ingest_mode == "arrival" else ("A", "B")
        meta = {"ingest_mode": self.ingest_mode}
        if self.ingest_mode == "arrival":
            meta |= {"arrival": self._arrival.get(question["pair_id"]), "offline_device": self._offline}
        try:
            for replica in stores:
                uid = f"{self._run_key}__dev{replica}" if replica != "cloud" else f"{self._run_key}__cloud"
                res = self._memory.search(q, user_id=uid, limit=self.cfg.get("top_k", 10))
                items = res.get("results", res) if isinstance(res, dict) else res
                for it in items or []:
                    mem = it.get("memory") if isinstance(it, dict) else str(it)
                    md = (it.get("metadata") or {}) if isinstance(it, dict) else {}
                    # arrival mode shows no version vectors: a cloud store
                    # would not expose them, and the other baselines' readers
                    # do not get them either
                    vv = "" if self.ingest_mode == "arrival" else f" | vv={{A:{md.get('vv_a', 0)}, B:{md.get('vv_b', 0)}}}"
                    hits.append(
                        f"[device {md.get('device', replica)}{vv}"
                        + (f" | {md['serial']}" if md.get("serial") else "")
                        + f"] {mem}"
                    )
        except Exception as e:
            return Answer(text="", n_llm_calls=self._ingest_calls, error=f"search: {type(e).__name__}: {e}", meta=meta)

        ctx = "\n".join(hits) if hits else "(no memories retrieved)"
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Retrieved memories:\n{ctx}\n\nQuestion: {q}\nAnswer:"},
                ],
                temperature=0.0,
                max_tokens=self.cfg.get("max_tokens", 128),
            )
        except Exception as e:
            return Answer(text="", n_llm_calls=self._ingest_calls + 1, error=f"{type(e).__name__}: {e}", meta=meta)

        usage = getattr(r, "usage", None)
        return Answer(
            text=(r.choices[0].message.content or "").strip(),
            n_llm_calls=self._ingest_calls + 1,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            meta=meta,
        )
