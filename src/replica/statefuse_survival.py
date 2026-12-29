"""No-model survival for StateFuse, on the baseline histories and on stale reassertion.

  python -m src.replica.statefuse_survival --instances data/factconsolidation_instances.jsonl \
      --out results/statefuse_survival_fc.json

Standard histories: the injector at concurrent_frac 0 and 1, replayed exactly as
for the Loro baselines (same seed, serial mode and device clocks).
Stale reassertion: src/replica/reassert.build with the same sweep as reassert.py.
A surfaced conflict with no pick counts as "reader decides".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict

from . import reassert as RA
from . import replay as RP
from .baselines import correct, device_clock
from .statefuse_adapter import READOUTS, kept_for_key, statefuse_replicas
from ..injector import inject


def _role(event_id: str | None, roles: dict[str, str]) -> str | None:
    if event_id is None:
        return None
    return roles.get(event_id.removesuffix(RA.REVERT_SUFFIX))


def survivor(kept, roles) -> str:
    got = {_role(e.event_id, roles) for e in kept} - {None, "distractor"}
    return "both" if got == {"old", "new"} else (next(iter(got)) if got else "none")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", required=True)
    ap.add_argument("--skews", default="0,24,168,720")
    ap.add_argument("--seed", type=int, default=20260921)
    ap.add_argument("--serial-mode", default="stripped")
    ap.add_argument("--reassert-partition-lens", default="0,2,4,6")
    ap.add_argument("--reassert-delays", default="1,24,168")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    instances = RP.load_instances(args.instances)
    skews = [float(x) for x in args.skews.split(",")]
    rows: list[dict] = []
    sync_bytes: dict[float, list[int]] = defaultdict(list)
    t0 = time.time()

    with statefuse_replicas(RP, RA):
        for inst in instances:
            fm = "per_instance" if len(inst.pairs) == 1 else "within_instance"
            for frac in (0.0, 1.0):
                inj = inject(inst, concurrent_frac=frac, seed=args.seed,
                             serial_mode=args.serial_mode, frac_mode=fm)
                roles = {w.event_id: w.role_in_conflict for w in inj.log_a + inj.log_b}
                for skew in skews:
                    clock, _ = device_clock(inst, skew, 0)
                    res = RP.replay(inj, clock=clock)
                    if skew == skews[0]:
                        sync_bytes[frac].append(res.sync_bytes)
                    for p in inst.pairs:
                        if p.same_day:
                            continue
                        for ro in READOUTS:
                            kept, conflict = kept_for_key(res.replicas["A"], p.pair_id, ro)
                            s = survivor(kept, roles)
                            rows.append({"set": "standard", "instance_id": inst.instance_id,
                                         "readout": ro, "frac": frac, "skew_hours": skew,
                                         "label": inj.pair_labels[p.pair_id], "target": p.target,
                                         "survivor": s, "conflict": conflict,
                                         "correct": correct(s, p.target)})

        ra_insts = [i for i in instances if len(i.pairs) == 1 and i.pairs[0].target == "new"
                    and not i.pairs[0].same_day]
        for inst in ra_insts:
            p = inst.pairs[0]
            roles = {p.old_event_id: "old", p.new_event_id: "new"}
            for var in RA.VARIANTS:
                for plen in [int(x) for x in args.reassert_partition_lens.split(",")]:
                    for skew in skews:
                        for delay in [float(x) for x in args.reassert_delays.split(",")]:
                            h = RA.build(inst, partition_len=plen, skew_hours=skew, delay_h=delay,
                                         variant=var, seed=0)
                            target = "new" if var == "reassert" else "old"
                            for ro in READOUTS:
                                kept, conflict = kept_for_key(h.reps["A"], p.pair_id, ro)
                                s = survivor(kept, roles)
                                rows.append({"set": "reassert", "instance_id": inst.instance_id,
                                             "readout": ro, "variant": var, "partition_len": plen,
                                             "skew_hours": skew, "delay_h": delay, "target": target,
                                             "survivor": s, "conflict": conflict,
                                             "correct": None if s == "both" else s == target})

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"statefuse_commit": "21b62cabc990997e163ff77ebf1c386154a0a977",
                   "mean_sync_bytes": {str(k): sum(v) / len(v) for k, v in sync_bytes.items()},
                   "rows": rows}, f, indent=1)
    print(f"{len(rows)} rows in {time.time() - t0:.0f}s, written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
