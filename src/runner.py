"""Resumable sweep runner.

Writes one JSON line per answered question, immediately. Any job can be killed
by the gpuq one day limit or preempted on contrib-gpuq and restarted with the
same command; it skips whatever is already in the results file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import yaml

from .injector import inject
from .schema import ConflictPair, Event, Instance, Turn, stable_hash


def instance_from_dict(d: dict) -> Instance:
    return Instance(
        instance_id=d["instance_id"],
        dataset=d["dataset"],
        events=[
            Event(
                event_id=e["event_id"],
                turns=[Turn(**t) for t in e["turns"]],
                serial=e.get("serial"),
                role_in_conflict=e.get("role_in_conflict", "distractor"),
            )
            for e in d["events"]
        ],
        pairs=[ConflictPair(**p) for p in d["pairs"]],
        meta=d.get("meta", {}),
    )


def load_instances(path: str) -> list[Instance]:
    with open(path, encoding="utf-8") as f:
        return [instance_from_dict(json.loads(line)) for line in f if line.strip()]


RESOLVED_SYSTEMS = ("wall_lww", "loro_lww", "keep_both", "causal_rule")
# the conflict filter and its ablations; each needs an entry in the config
FILTER_SYSTEMS = ("causal_filter", "filter_nogate", "filter_nli", "filter_norank", "filter_noclock")


def build_system(name: str, cfg: dict):
    if name == "longctx":
        from .systems.longctx_sys import LongContextSystem

        return LongContextSystem(cfg)
    if name in ("mem0", "mem0_arrival"):
        from .systems.mem0_sys import Mem0System

        if name == "mem0_arrival":
            cfg = cfg | {"ingest_mode": "arrival"}
        return Mem0System(cfg)
    if name in RESOLVED_SYSTEMS:
        from .systems.resolved_sys import ResolvedMemorySystem

        return ResolvedMemorySystem(cfg, name)
    if name == "statefuse_surface":
        from .systems.statefuse_sys import StateFuseSurfaceSystem

        return StateFuseSurfaceSystem(cfg)
    if name in FILTER_SYSTEMS:
        from .systems.filter_sys import FilteredMemorySystem

        return FilteredMemorySystem(cfg, name)
    raise ValueError(f"unknown system {name!r}")


def result_key(dataset, system, frac, serial_mode, instance_id, question_id) -> str:
    return f"{dataset}|{system}|{frac}|{serial_mode}|{instance_id}|{question_id}"


def load_done(path: str) -> set[str]:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["key"])
            except Exception:
                continue
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--system", required=True, choices=["longctx", "mem0", "mem0_arrival", *RESOLVED_SYSTEMS, "statefuse_surface", *FILTER_SYSTEMS])
    ap.add_argument("--fracs", default="0,1.0", help="comma separated concurrent fractions")
    ap.add_argument("--serial-modes", default="preserved,stripped")
    ap.add_argument("--frac-mode", default="per_instance", choices=["per_instance", "within_instance"])
    ap.add_argument("--seed", type=int, default=20260921)
    ap.add_argument("--limit", type=int, default=None, help="cap instances, for the hand pilot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset-revision", default="unpinned")
    ap.add_argument("--skew-hours", type=float, default=None,
                    help="device clock skew bound for wall_lww; overrides the config")
    args = ap.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    sys_cfg = cfg["systems"][args.system] | {"base_url": cfg["base_url"], "model": cfg["model"]}
    for k in ("api_key_env", "timeout", "max_retries"):
        if k in cfg:
            sys_cfg.setdefault(k, cfg[k])
    if args.skew_hours is not None:
        sys_cfg["skew_hours"] = args.skew_hours
    cfg_hash = stable_hash(cfg)

    instances = load_instances(args.instances)
    if args.limit:
        instances = instances[: args.limit]
    fracs = [float(x) for x in args.fracs.split(",")]
    modes = [m.strip() for m in args.serial_modes.split(",")]

    system = build_system(args.system, sys_cfg)
    # systems that vary by a setting (wall_lww skew) expose a label so their
    # result keys do not collide; existing systems keep their plain name
    label = getattr(system, "label", args.system)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = load_done(args.out)
    print(f"[runner] {len(done)} results already present, resuming", flush=True)

    total = len(instances) * len(fracs) * len(modes)
    n_done = n_err = 0
    t0 = time.time()

    with open(args.out, "a", encoding="utf-8") as out:
        for frac in fracs:
            for mode in modes:
                for inst in instances:
                    inj = inject(
                        inst,
                        concurrent_frac=frac,
                        seed=args.seed,
                        serial_mode=mode,
                        frac_mode=args.frac_mode,
                    )
                    keys = [
                        result_key(inst.dataset, label, frac, mode, inst.instance_id, q["question_id"])
                        for q in inj.questions
                    ]
                    if all(k in done for k in keys):
                        continue

                    run_key = f"{label}_{inst.instance_id}_{frac}_{mode}"
                    try:
                        system.reset(run_key)
                        if hasattr(system, "bind_instance"):
                            system.bind_instance(inst)
                        if hasattr(system, "ingest"):
                            system.ingest(inj)
                    except Exception as e:
                        print(f"[runner] setup failed for {run_key}: {e}", file=sys.stderr, flush=True)
                        n_err += 1
                        continue

                    for q, key in zip(inj.questions, keys):
                        if key in done:
                            continue
                        ans = system.answer(inj, q)
                        rec = {
                            "key": key,
                            "dataset": inst.dataset,
                            "system": label,
                            "instance_id": inst.instance_id,
                            "pair_id": q["pair_id"],
                            "question_id": q["question_id"],
                            "question": q["question"],
                            "gold_answer": q["gold_answer"],
                            "target": q.get("target", "new"),
                            "new_has_order_cue": q.get("new_has_order_cue", False),
                            "same_day": q.get("same_day", False),
                            "pair_label": q["label"],
                            "concurrent_frac": frac,
                            "serial_mode": mode,
                            "frac_mode": args.frac_mode,
                            "seed": args.seed,
                            "hypothesis": ans.text,
                            "error": ans.error,
                            "n_llm_calls": ans.n_llm_calls,
                            "prompt_tokens": ans.prompt_tokens,
                            "completion_tokens": ans.completion_tokens,
                            "model": cfg["model"],
                            "base_url": cfg["base_url"],
                            "config_hash": cfg_hash,
                            "dataset_revision": args.dataset_revision,
                            "placement": inj.pair_placement.get(q["pair_id"], {}),
                            "memory_meta": ans.meta,
                            "ts": time.time(),
                        }
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out.flush()
                        done.add(key)
                        if ans.error:
                            n_err += 1

                    n_done += 1
                    if n_done % 10 == 0:
                        rate = n_done / max(time.time() - t0, 1e-6)
                        print(
                            f"[runner] {n_done}/{total} cells  {rate * 60:.1f}/min  errors={n_err}",
                            flush=True,
                        )

    print(f"[runner] finished. cells={n_done} errors={n_err} elapsed={time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
