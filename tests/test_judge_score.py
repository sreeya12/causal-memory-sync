"""Judge and the filtered headline, offline. The judge client is a stub."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from src.judge import judge_prompt, judge_records, parse_label

ROOT = Path(__file__).resolve().parents[1]


class StubClient:
    """Says yes when the gold answer appears in the response, like a lenient judge."""

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages, n, temperature, max_tokens):
        assert (n, temperature, max_tokens) == (1, 0, 10)
        self.calls += 1
        prompt = messages[0]["content"]
        gold = prompt.split("Correct Answer: ")[1].split("\n")[0]
        resp = prompt.split("Model Response: ")[1].split("\n")[0]
        reply = "Yes." if gold.lower() in resp.lower() else "No"
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=1),
        )


def _rec(i, frac, mode, hyp, dataset="longmemeval", cue=False, same_day=False):
    return {
        "key": f"{dataset}|longctx|{frac}|{mode}|i{i}|q{i}", "dataset": dataset,
        "system": "longctx", "instance_id": f"i{i}", "question_id": f"q{i}",
        "question": "Where do I live?", "gold_answer": "Austin", "hypothesis": hyp,
        "pair_label": "concurrent", "concurrent_frac": frac, "serial_mode": mode,
        "error": None, "new_has_order_cue": cue, "same_day": same_day,
    }


def test_prompt_is_the_longmemeval_template():
    p = judge_prompt("Q?", "A", "R")
    assert "updated answer is the required answer" in p
    assert p.endswith("Question: Q?\n\nCorrect Answer: A\n\nModel Response: R\n\n"
                      "Is the model response correct? Answer yes or no only.")
    assert parse_label("Yes.") and not parse_label("No")


def test_judge_resumes_and_skips_other_datasets(tmp_path):
    out = tmp_path / "j.jsonl"
    recs = [_rec(0, 1.0, "stripped", "You live in Austin now"),
            _rec(1, 1.0, "stripped", "Denver"),
            _rec(2, 1.0, "stripped", "Austin", dataset="memoryagentbench")]
    client = StubClient()
    stats = judge_records(recs, client, "m", str(out), {"longmemeval"})
    assert client.calls == 2 and stats["yes"] == 1

    judge_records(recs, client, "m", str(out), {"longmemeval"})
    assert client.calls == 2  # resumed, nothing new

    recs[1]["hypothesis"] = "Austin"  # a re-run answer is judged again
    judge_records(recs, client, "m", str(out), {"longmemeval"})
    assert client.calls == 3


def test_score_uses_judge_and_reports_cue_free_headline(tmp_path):
    rows = []
    for i in range(10):
        cue, same_day = i < 3, i == 9
        # string match fails on "the Texas capital"; only the judge can credit it
        pres = "the Texas capital" if i == 0 else "Austin"
        # stripped: cue pairs still right (wording), cue-free pairs wrong
        strip = "Austin" if cue else "Denver"
        rows += [_rec(i, 0.0, "preserved", "Austin", cue=cue, same_day=same_day),
                 _rec(i, 1.0, "preserved", pres, cue=cue, same_day=same_day),
                 _rec(i, 1.0, "stripped", strip, cue=cue, same_day=same_day)]
    res = tmp_path / "r.jsonl"
    res.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    judgements = tmp_path / "j.jsonl"
    judge_records(rows, StubClient(), "m", str(judgements), {"longmemeval"})
    # overrule the stub on the one paraphrase, as GPT-4o would
    lines = [json.loads(x) for x in judgements.read_text(encoding="utf-8").splitlines()]
    for j in lines:
        if j["key"].endswith("|1.0|preserved|i0|q0"):
            j["label"] = True
    judgements.write_text("\n".join(json.dumps(j) for j in lines), encoding="utf-8")

    summary = tmp_path / "s.json"
    out = subprocess.run(
        [sys.executable, "-m", "src.score", "--results", str(res),
         "--judgements", str(judgements), "--out", str(summary)],
        check=True, cwd=ROOT, capture_output=True, text=True,
    ).stdout
    assert "WARNING" not in out
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert all(c["n_judged"] == c["n_questions"] for c in data["cells"])
    assert data["judge_model"] == "m"

    head = {g["subset"]: g for g in data["gaps"] if g["gap"].startswith("HEADLINE")}
    # same-day instance 9 dropped from both; cue-free also drops instances 0-2
    assert head["all"]["n_pairs"] == 9 and head["cue_free"]["n_pairs"] == 6
    assert head["all"]["excluded_same_day"] == 1
    assert head["all"]["acc_from"] == 1.0  # judge credited the paraphrase
    assert round(head["all"]["acc_to"], 3) == round(3 / 9, 3)
    assert head["cue_free"]["acc_to"] == 0.0


def test_score_warns_when_judge_labels_are_missing(tmp_path):
    res = tmp_path / "r.jsonl"
    res.write_text(json.dumps(_rec(0, 0.0, "preserved", "Austin")), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, "-m", "src.score", "--results", str(res),
         "--out", str(tmp_path / "s.json")],
        check=True, cwd=ROOT, capture_output=True, text=True,
    ).stdout
    assert "1 longmemeval results have no judge label" in out
