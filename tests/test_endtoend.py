"""End to end smoke test with a stub system. No network, no GPU.

Proves the pipeline holds together: inject, answer, write results, score,
chart. Run this before touching Hopper.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.injector import inject, render_logs
from src.schema import ConflictPair, Event, Instance, Turn
from src.score import cluster_bootstrap, mcnemar, score_record
from src.systems.base import ABSTAIN_TOKEN


def build_instances(n: int = 12) -> list[Instance]:
    out = []
    for i in range(n):
        events = [
            Event(f"d{i}a", [Turn("user", "we talked about the weather")], serial="2024-01-05"),
            Event(f"d{i}b", [Turn("user", "I booked a dentist appointment")], serial="2024-01-09"),
            Event(f"old{i}", [Turn("user", f"I live in Denver, Colorado (instance {i})")], serial="2024-02-01"),
            Event(f"new{i}", [Turn("user", f"I live in Austin, Texas (instance {i})")], serial="2024-08-01"),
        ]
        out.append(
            Instance(
                instance_id=f"e2e-{i}",
                dataset="synthetic",
                events=events,
                pairs=[
                    ConflictPair(
                        pair_id=f"e2e-{i}-p0",
                        old_event_id=f"old{i}",
                        new_event_id=f"new{i}",
                        question="Where do I live?",
                        gold_answer="Austin",
                        question_id=f"q{i}",
                    )
                ],
            )
        )
    return out


class StubSystem:
    """Reads the serial when there is one, otherwise abstains half the time.

    Stands in for the real systems so the harness can be exercised offline.
    """

    name = "stub"

    def reset(self, run_key: str) -> None:
        self.key = run_key

    def answer(self, inj, question):
        from src.systems.base import Answer

        writes = [w for w in inj.log_a + inj.log_b if w.pair_id == question["pair_id"]]
        has_serial = all(w.serial for w in writes)
        if has_serial:
            newest = max(writes, key=lambda w: w.serial or "")
            return Answer(text=newest.text.split("I live in ")[-1].split(" (")[0], n_llm_calls=1)
        if question["label"] == "concurrent":
            return Answer(text=ABSTAIN_TOKEN, n_llm_calls=1)
        return Answer(text="Austin", n_llm_calls=1)


def test_pipeline_runs_and_scores(tmp_path: Path):
    instances = build_instances()
    system = StubSystem()
    records = []

    for frac in (0.0, 1.0):
        for mode in ("preserved", "stripped"):
            for inst in instances:
                inj = inject(inst, frac, seed=42, serial_mode=mode, frac_mode="per_instance")
                first, second = render_logs(inj, seed=1)
                assert "Device" in first and "Device" in second
                system.reset(f"stub_{inst.instance_id}_{frac}_{mode}")
                for q in inj.questions:
                    a = system.answer(inj, q)
                    records.append(
                        score_record(
                            {
                                "key": f"{inst.instance_id}|{frac}|{mode}|{q['question_id']}",
                                "dataset": "synthetic",
                                "system": "stub",
                                "instance_id": inst.instance_id,
                                "question_id": q["question_id"],
                                "gold_answer": q["gold_answer"],
                                "hypothesis": a.text,
                                "pair_label": q["label"],
                                "concurrent_frac": frac,
                                "serial_mode": mode,
                                "error": a.error,
                            }
                        )
                    )

    assert len(records) == 12 * 4

    preserved = [r for r in records if r["serial_mode"] == "preserved" and r["concurrent_frac"] == 1.0]
    stripped = [r for r in records if r["serial_mode"] == "stripped" and r["concurrent_frac"] == 1.0]

    acc_p, lo, hi = cluster_bootstrap(preserved)
    acc_s, _, _ = cluster_bootstrap(stripped)

    # With serials the stub always wins; without them under full concurrency it
    # always abstains. That is the shape the real experiment looks for.
    assert acc_p == 1.0
    assert lo <= acc_p <= hi
    assert acc_s == 0.0
    assert all(r["abstained"] for r in stripped)

    st = mcnemar(preserved, stripped)
    assert st["n_pairs"] == 12
    assert st["p"] < 0.01


def test_score_cli_and_chart_cli(tmp_path: Path):
    """Exercise the two command line entry points on a tiny results file."""
    res = tmp_path / "r.jsonl"
    rows = []
    for i in range(10):
        for frac, mode, correct in [(0.0, "preserved", True), (1.0, "preserved", True),
                                    (1.0, "stripped", i % 2 == 0)]:
            rows.append({
                "key": f"k{i}{frac}{mode}", "dataset": "synthetic", "system": "longctx",
                "instance_id": f"i{i}", "question_id": f"q{i}", "pair_id": f"p{i}",
                "question": "?", "gold_answer": "Austin",
                "hypothesis": "Austin" if correct else "Denver",
                "pair_label": "concurrent", "concurrent_frac": frac,
                "serial_mode": mode, "error": None,
            })
    res.write_text("\n".join(json.dumps(r) for r in rows))

    summary = tmp_path / "summary.json"
    subprocess.run(
        [sys.executable, "-m", "src.score", "--results", str(res), "--out", str(summary)],
        check=True, cwd=Path(__file__).resolve().parents[1],
    )
    data = json.loads(summary.read_text())
    assert len(data["cells"]) == 3
    assert any("HEADLINE" in g["gap"] for g in data["gaps"])

    png = tmp_path / "gaps.png"
    subprocess.run(
        [sys.executable, "-m", "src.chart", "--summary", str(summary), "--out", str(png)],
        check=True, cwd=Path(__file__).resolve().parents[1],
    )
    assert png.exists() and png.stat().st_size > 5000
    assert (tmp_path / "gaps_table.csv").exists()
