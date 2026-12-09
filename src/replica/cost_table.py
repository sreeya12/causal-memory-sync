"""Memory-maintenance cost per 1,000 writes (plan step 10). No model calls.

Combines the simulated two-device week (results/ask_rate.json, step 5) with
per-operation costs measured in earlier runs on the laptop (Intel i7-13650HX,
Qwen2.5-7B on Ollama). Reader calls that answer questions are excluded: every
policy pays the same reader cost.

Measured inputs:
  reconciler call, 7B   median 0.61 s (FC) and 0.99 s (LME) per call;
                        222 and 329 prompt tokens per call
                        (memory_meta of fc_causal_filter_168h / causal_filter_v3_168h)
  Mem0 1.0.11 ingest    median wall time per question 204 s (FC) and 814 s (LME)
                        for 8 writes, minus the reader time of the same model on
                        the same memory size (1.2 s and 30 s) -> 25 s and 98 s per write.
                        Each add() makes one extraction call and, when facts are
                        found, one update call: 1 to 2 calls per write. Earlier
                        tables counted add() calls, so "9 calls per question"
                        undercounts Mem0.

Policies:
  causal_ask     causal rule on ordered pairs, ask the user on concurrent pairs
                 that pass pairing and the precision filter; no model calls
  filter_v1      causal gate + pairing, LLM on every concurrent pair that pairs
  llm_conc       causal gate only, LLM on every concurrent pair
  mem0           LLM extraction and update on every write, no gate

    python src/replica/cost_table.py      # writes results/cost_per_1000.json
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results"
CALL_S = {"factconsolidation": 0.61, "longmemeval": 0.99}
CALL_TOK = {"factconsolidation": 222, "longmemeval": 329}
MEM0_S_PER_WRITE = {"factconsolidation": 25.4, "longmemeval": 98.0}


def main() -> int:
    week = {r["scenario"]: r for r in json.load(open(RES / "ask_rate.json"))["base"]}
    out = []
    for scen in ("commuter", "spotty_laptop", "flight"):
        w = week[scen]
        lme = w["longmemeval"]
        conc = w["concurrent_pairs_per_1000"]
        for ds in ("longmemeval", "factconsolidation"):
            rows = {
                "causal_ask": {"model_calls": 0.0, "asks": w[ds]["asks_per_1000_after"]},
                "filter_v1": {"model_calls": w[ds]["asks_per_1000_before"], "asks": 0.0},
                "llm_conc": {"model_calls": conc, "asks": 0.0},
                "mem0": {"model_calls": "1000 to 2000", "asks": 0.0},
            }
            for pol, r in rows.items():
                if pol == "mem0":
                    r["model_time_s"] = round(1000 * MEM0_S_PER_WRITE[ds])
                    r["prompt_tokens"] = None
                else:
                    r["model_time_s"] = round(r["model_calls"] * CALL_S[ds], 1)
                    r["prompt_tokens"] = round(r["model_calls"] * CALL_TOK[ds])
                out.append({"scenario": scen, "rates_from": ds, "policy": pol} | r)
    (RES / "cost_per_1000.json").write_text(json.dumps(out, indent=1))
    print(f"{'scenario':14s}{'rates':19s}{'policy':12s}{'calls':>14s}{'asks':>7s}{'model s':>10s}{'tokens':>9s}")
    for r in out:
        print(f"{r['scenario']:14s}{r['rates_from']:19s}{r['policy']:12s}{str(r['model_calls']):>14s}"
              f"{r['asks']:7.2f}{r['model_time_s']:10}{str(r['prompt_tokens']):>9s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
