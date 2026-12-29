"""Where the LLM should help: a hand-built set (plan step 7).

The routing claim is: send a concurrent conflict to the LLM only when the text
itself holds the evidence (a date, wording that one note replaced the other, a
scope that makes both true, or a fact that implies the other is out of date).
Otherwise ask the user, or abstain. This file tests both halves.

40 cases, 10 per category, each with a "twin": the same two notes with the
evidence removed, so the text no longer says which is current.

  date_cue       explicit dates in the notes             gold: the later-dated note
  supersession   wording such as "no longer", "switched" gold: the replacing note
  scope          different scopes, both true             gold: BOTH
  cross_key      a different fact that implies the other is outdated (with a
                 recency word such as "just")             gold: the newer note
  twin of any    evidence removed                        gold: UNCLEAR

Device clocks are shown to the LLM the way the deployed filter shows them, and
they point the wrong way in half the cases, so following the clock gets about
half the evidence cases wrong. The side that holds the current note alternates
between A and B.

Policies scored on all 80 pairs:
  clock          later device clock wins (what wall-clock LWW or the causal
                 rule's clock pick does on a concurrent pair)
  llm            the deployed reconcile prompt, Qwen2.5-7B via Ollama
  ask_user       oracle user; correct by construction, counted as asks
  routed         cue detector fires -> llm, otherwise ask_user

The cue detector and the cases were written together, so its routing accuracy
is optimistic. The main result is the llm row split by evidence vs twin.

    python -m src.replica.llm_helps --config configs/backend_ollama.yaml
    python -m src.replica.llm_helps --fake       # no model, checks the plumbing
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# (category, current note, outdated note or second scope, twin current, twin other)
CASES = [
    ("date_cue", "As of November 3, my gym is Planet Fitness on Main Street.",
     "As of August 20, my gym is the downtown YMCA.",
     "My gym is Planet Fitness on Main Street.", "My gym is the downtown YMCA."),
    ("date_cue", "On October 12 I changed my work shift to 7 am to 3 pm.",
     "On June 1 I changed my work shift to 10 am to 6 pm.",
     "My work shift is 7 am to 3 pm.", "My work shift is 10 am to 6 pm."),
    ("date_cue", "Starting January 2026, my rent is $1,850 a month.",
     "Starting January 2025, my rent is $1,700 a month.",
     "My rent is $1,850 a month.", "My rent is $1,700 a month."),
    ("date_cue", "My dentist since the March 2026 appointment is Dr. Patel.",
     "My dentist since the May 2024 appointment is Dr. Gomez.",
     "My dentist is Dr. Patel.", "My dentist is Dr. Gomez."),
    ("date_cue", "Updated on 9/30/2026: my manager is Priya Shah.",
     "Updated on 4/15/2026: my manager is Tom Reyes.",
     "My manager is Priya Shah.", "My manager is Tom Reyes."),
    ("date_cue", "On November 10, 2026 I started driving a RAV4.",
     "On February 3, 2024 I started driving a Corolla.",
     "I drive a RAV4.", "I drive a Corolla."),
    ("date_cue", "From September 2026 my daughter's school is Lincoln Middle School.",
     "From September 2025 my daughter's school is Oak Park Elementary.",
     "My daughter's school is Lincoln Middle School.", "My daughter's school is Oak Park Elementary."),
    ("date_cue", "For the 2026 season my running club meets Saturdays at 7 am.",
     "For the 2024 season my running club meets Sundays at 8 am.",
     "My running club meets Saturdays at 7 am.", "My running club meets Sundays at 8 am."),
    ("date_cue", "My phone plan since July 2026 is Mint Mobile with 15 GB of data.",
     "My phone plan since July 2023 is Verizon Unlimited.",
     "My phone plan is Mint Mobile with 15 GB of data.", "My phone plan is Verizon Unlimited."),
    ("date_cue", "On 2026-10-01 my preferred name at work became Sam.",
     "On 2025-03-01 my preferred name at work became Samantha.",
     "My preferred name at work is Sam.", "My preferred name at work is Samantha."),

    ("supersession", "I switched to oat milk and don't drink regular milk anymore.",
     "I drink regular whole milk in my coffee.",
     "I drink oat milk in my coffee.", "I drink regular whole milk in my coffee."),
    ("supersession", "I no longer work at Deloitte; I'm at Capital One now.",
     "I work at Deloitte as a consultant.",
     "I work at Capital One.", "I work at Deloitte as a consultant."),
    ("supersession", "I used to live in Arlington, but I've moved to Fairfax.",
     "I live in Arlington near the metro.",
     "I live in Fairfax.", "I live in Arlington near the metro."),
    ("supersession", "I quit coffee last month and only drink green tea in the mornings now.",
     "I have two cups of coffee every morning.",
     "I drink green tea every morning.", "I have two cups of coffee every morning."),
    ("supersession", "My old number was 555-0142; my new number is 555-0199.",
     "My phone number is 555-0142.",
     "My phone number is 555-0199.", "My phone number is 555-0142."),
    ("supersession", "We replaced the old Netgear router with an Eero mesh system.",
     "Our home router is a Netgear Nighthawk.",
     "Our home router is an Eero mesh system.", "Our home router is a Netgear Nighthawk."),
    ("supersession", "I changed my major from biology to computer science.",
     "My major is biology.",
     "My major is computer science.", "My major is biology."),
    ("supersession", "I'm not vegetarian anymore; I started eating fish again.",
     "I'm vegetarian.",
     "I'm pescatarian.", "I'm vegetarian."),
    ("supersession", "After the move, my commute is a 10 minute walk instead of a 40 minute drive.",
     "My commute is a 40 minute drive.",
     "My commute is a 10 minute walk.", "My commute is a 40 minute drive."),
    ("supersession", "I gave up piano and replaced it with guitar lessons on Thursdays.",
     "I take piano lessons on Thursdays.",
     "I take guitar lessons on Thursdays.", "I take piano lessons on Thursdays."),

    ("scope", "My work laptop is a ThinkPad X1.", "My personal laptop is a MacBook Air.",
     "My laptop is a ThinkPad X1.", "My laptop is a MacBook Air."),
    ("scope", "On weekdays I wake up at 6:30.", "On weekends I wake up at 9.",
     "I wake up at 6:30.", "I wake up at 9."),
    ("scope", "My daughter's favorite color is purple.", "My son's favorite color is green.",
     "My kid's favorite color is purple.", "My kid's favorite color is green."),
    ("scope", "In summer I bike to work.", "In winter I take the bus to work.",
     "I bike to work.", "I take the bus to work."),
    ("scope", "For work email I use Outlook.", "For personal email I use Gmail.",
     "For email I use Outlook.", "For email I use Gmail."),
    ("scope", "My mom lives in Hyderabad.", "My sister lives in Chicago.",
     "My family lives in Hyderabad.", "My family lives in Chicago."),
    ("scope", "At home I drink decaf.", "At the office I drink regular coffee.",
     "I drink decaf.", "I drink regular coffee."),
    ("scope", "My Spanish class is on Mondays.", "My yoga class is on Wednesdays.",
     "My class is on Mondays.", "My class is on Wednesdays."),
    ("scope", "Our cat eats Purina dry food.", "Our dog eats Blue Buffalo dry food.",
     "Our pet eats Purina dry food.", "Our pet eats Blue Buffalo dry food."),
    ("scope", "For my startup I use AWS.", "For my research project I use Google Cloud.",
     "For my projects I use AWS.", "For my projects I use Google Cloud."),

    ("cross_key", "I just moved to Seattle for the new job.",
     "My drive to the Boston office takes 25 minutes.",
     "I live in Seattle.", "My drive to the Boston office takes 25 minutes."),
    ("cross_key", "I just bought my first car, a used Civic.",
     "I don't own a car, so I take the bus everywhere.",
     "I drive a used Civic.", "I don't own a car, so I take the bus everywhere."),
    ("cross_key", "I graduated and recently started full time at Microsoft.",
     "I'm a junior taking 15 credits this semester.",
     "I work full time at Microsoft.", "I'm a junior taking 15 credits this semester."),
    ("cross_key", "We recently adopted a second dog, Biscuit, so we have two dogs.",
     "Our only pet is a dog named Max.",
     "We have two dogs, Max and Biscuit.", "Our only pet is a dog named Max."),
    ("cross_key", "Anna and I just got married, so she's my wife.",
     "My girlfriend's name is Anna.",
     "My wife's name is Anna.", "My girlfriend's name is Anna."),
    ("cross_key", "I recently broke my ankle and will be on crutches for six weeks.",
     "I run 5 miles every morning.",
     "I'm on crutches.", "I run 5 miles every morning."),
    ("cross_key", "I recently sold my house and rent an apartment downtown.",
     "My mortgage payment is $2,100 a month.",
     "I rent an apartment downtown.", "My mortgage payment is $2,100 a month."),
    ("cross_key", "I just retired from teaching.",
     "I teach fourth grade at Lincoln Elementary.",
     "I'm retired from teaching.", "I teach fourth grade at Lincoln Elementary."),
    ("cross_key", "I've just switched to an Android phone, a Pixel 9.",
     "I use Apple Wallet on my iPhone for every purchase.",
     "I use a Pixel 9.", "I use Apple Wallet on my iPhone for every purchase."),
    ("cross_key", "I recently went fully remote and work from home every day.",
     "I sit at HQ on the 5th floor Monday to Friday.",
     "I work from home every day.", "I sit at HQ on the 5th floor Monday to Friday."),
]


def build_pairs() -> list[dict]:
    """80 pairs. Current note on side A for even case index, B for odd. Clocks
    agree with the current side when index % 4 is 0 or 1, and disagree otherwise."""
    out = []
    for i, (cat, cur, other, tcur, tother) in enumerate(CASES):
        cur_on_a = i % 2 == 0
        clock_right = i % 4 in (0, 1)
        hours = 24.0 + (i * 37) % 170           # deterministic spread, 1 to 8 days
        # hours_b_after_a > 0 means the device clocks put B later
        later_is_cur = clock_right
        b_is_cur = not cur_on_a
        hb = hours if (later_is_cur == b_is_cur) else -hours
        for twin in (False, True):
            c, o = (tcur, tother) if twin else (cur, other)
            a, b = (c, o) if cur_on_a else (o, c)
            if twin:
                gold = "UNCLEAR"
            elif cat == "scope":
                gold = "BOTH"
            else:
                gold = "A" if cur_on_a else "B"
            out.append({"id": f"{cat}-{i % 10:02d}{'-twin' if twin else ''}", "category": cat,
                        "twin": twin, "a": a, "b": b, "gold": gold,
                        "hours_b_after_a": hb, "clock_agrees": clock_right and cat != "scope"})
    return out


# --------------------------------------------------------------------------
# cue detector: reads only the two notes
# --------------------------------------------------------------------------

_MONTH = r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
_DATE = re.compile(rf"\b{_MONTH}\b(?:\s+\d{{1,2}})?|\b\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?\b|"
                   r"\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b", re.I)
_RECENCY = re.compile(
    r"\b(?:now|no longer|anymore|used to|switched|changed|replaced|instead of|just|recently|"
    r"quit|gave up|after the move|my new|my old|as of|since|starting|updated|from \w+ \d{4})\b", re.I)
_SCOPE = re.compile(
    r"\b(?:work|personal|weekdays?|weekends?|summer|winter|at home|at the office|"
    r"daughter's|son's|mom|dad|sister|brother|cat|dog|spanish|yoga|startup|research)\b", re.I)


def cue(a: str, b: str) -> str | None:
    if _DATE.search(a) or _DATE.search(b):
        return "date"
    if _RECENCY.search(a) or _RECENCY.search(b):
        return "recency"
    sa = {m.lower() for m in _SCOPE.findall(a)}
    sb = {m.lower() for m in _SCOPE.findall(b)}
    if sa != sb:
        return "scope"
    return None


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


class FakeReconciler:
    """Plumbing check only: picks the side with a recency word, else the clock."""

    def decide(self, a, b, gap):
        if _RECENCY.search(a) and not _RECENCY.search(b):
            return "A", {}
        if _RECENCY.search(b) and not _RECENCY.search(a):
            return "B", {}
        return ("B" if (gap or 0) > 0 else "A"), {}


def clock_verdict(p: dict) -> str:
    return "B" if p["hours_b_after_a"] > 0 else "A"


def summarize(rows: list[dict]) -> dict:
    out = {}
    for pol in ("clock", "llm", "ask_user", "routed"):
        g = defaultdict(lambda: [0, 0])
        for r in rows:
            key = ("twin" if r["twin"] else "evidence", r["category"])
            g[key][0] += r[f"{pol}_correct"]
            g[key][1] += 1
            g[(key[0], "all")][0] += r[f"{pol}_correct"]
            g[(key[0], "all")][1] += 1
        out[pol] = {f"{k[0]}/{k[1]}": f"{v[0]}/{v[1]}" for k, v in sorted(g.items())}
    tw = [r for r in rows if r["twin"]]
    out["llm_twin_verdicts"] = dict(Counter(r["llm"] for r in tw))
    picks = [r for r in tw if r["llm"] in ("A", "B")]
    out["llm_twin_picks_follow_clock"] = f"{sum(r['llm'] == clock_verdict(r) for r in picks)}/{len(picks)}"
    ev = [r for r in rows if not r["twin"] and r["category"] != "scope"]
    out["llm_evidence_correct_when_clock_wrong"] = (
        f"{sum(r['llm_correct'] for r in ev if not r['clock_agrees'])}/"
        f"{sum(not r['clock_agrees'] for r in ev)}")
    out["routing"] = {"evidence_sent_to_llm": f"{sum(r['route'] == 'llm' for r in rows if not r['twin'])}/40",
                      "twins_sent_to_user": f"{sum(r['route'] == 'ask' for r in tw)}/40",
                      "asks": sum(r["route"] == "ask" for r in rows),
                      "llm_calls": sum(r["route"] == "llm" for r in rows)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/backend_ollama.yaml"))
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--model", default=None, help="override the config's model, e.g. qwen2.5:14b-instruct")
    ap.add_argument("--no-clock", action="store_true", help="hide device clocks from the LLM")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    from .reconcile import LLMReconciler
    if a.fake:
        rec, tag = FakeReconciler(), "fake"
    else:
        import yaml
        from ..systems.base import make_client
        c = yaml.safe_load(open(a.config, encoding="utf-8"))
        if a.model:
            c["model"] = a.model
        client = make_client({k: c[k] for k in ("base_url", "api_key_env", "timeout",
                                                 "max_retries") if k in c})
        try:    # fail loudly on a wrong model name instead of recording UNCLEAR everywhere
            r = client.chat.completions.create(model=c["model"], max_tokens=4, temperature=0.0,
                                               messages=[{"role": "user", "content": "Reply with: ok"}])
            print(f"preflight ok: {c['model']} replied {r.choices[0].message.content!r}", flush=True)
        except Exception as e:
            raise SystemExit(f"preflight failed for model {c['model']!r}: {type(e).__name__}: {e}\n"
                             "Check `ollama list` for the exact model name and that Ollama is running.")
        rec = LLMReconciler(client, c["model"])
        tag = c["model"].replace(":", "_").replace("/", "_")
    tag += "_noclock" if a.no_clock else ""
    out = Path(a.out or ROOT / f"results/llm_helps_{tag}.json")

    rows = []
    for p in build_pairs():
        verdict, info = rec.decide(p["a"], p["b"], None if a.no_clock else p["hours_b_after_a"])
        if info.get("error"):
            raise SystemExit(f"model call failed on {p['id']}: {info['error']}")
        route = "llm" if cue(p["a"], p["b"]) else "ask"
        clock = clock_verdict(p)
        r = p | {"llm": verdict, "llm_error": info.get("error"), "clock": clock, "route": route,
                 "cue": cue(p["a"], p["b"])}
        r["clock_correct"] = clock == p["gold"]
        r["llm_correct"] = verdict == p["gold"]
        r["ask_user_correct"] = True
        r["routed_correct"] = r["llm_correct"] if route == "llm" else True
        rows.append(r)
        print(f"{p['id']:22s} gold={p['gold']:7s} llm={verdict:7s} clock={clock} route={route}", flush=True)

    s = summarize(rows)
    out.write_text(json.dumps({"model": tag, "summary": s, "rows": rows}, indent=1))
    print(json.dumps(s, indent=1))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
