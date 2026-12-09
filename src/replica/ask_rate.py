"""Asks per 1,000 writes over a synthetic two-device week (plan step 5). No model.

Plain language: simulate one person using an agent on a phone and a laptop for
a week, with the offline windows real life has (subway commute, laptop closed
overnight, a flight). Count how often the two devices write without having
seen each other's latest writes, how many of those pairs are real conflicts,
and how many questions the system would put to the user.

A write is one stored session, the same unit as a memory entry in the
benchmark, so the measured rates carry over:
  - pairing recall (a real conflict reaches the ask stage): LME 71/72, FC 236/246
  - false-alarm rate per unrelated concurrent pair, from
    results/precision_asks*.jsonl at partition_len=6, both seeds pooled:
    LME 85/1941 before the precision filter, 24/1941 after;
    FC 7/6694 before and after

Concurrency is computed exactly with two-device version vectors, the same
relation Loro's gate reports: write a on device A and write b on device B are
concurrent iff A had not received b when it wrote a, and B had not received a
when it wrote b. Sync goes through a relay: an online device pushes each write
at once and is always up to date with everything pushed so far.

Real conflict model (an assumption, swept): each session updates one existing
fact with probability q, chosen with Zipf(s) popularity over K facts. A real
conflict is a concurrent pair that updates the same fact.

    python src/replica/ask_rate.py      # writes results/ask_rate.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results"

RATES = {   # (pairing recall, false-alarm rate before filter, after filter)
    "longmemeval": (71 / 72, 85 / 1941, 24 / 1941),
    "factconsolidation": (236 / 246, 7 / 6694, 7 / 6694),
}

H = 1.0
# Usage windows (hour of day): (start, end, sessions per hour). Weekdays.
PHONE_USE = [(7.5, 8.75, 2.0), (9.0, 12.0, 0.3), (12.0, 13.0, 2.0), (13.0, 17.5, 0.3), (17.5, 18.25, 2.0), (19.0, 23.0, 1.0)]
LAPTOP_USE = [(9.0, 17.5, 0.8), (20.0, 22.5, 1.0)]
WEEKEND_PHONE = [(9.0, 23.0, 1.0)]
WEEKEND_LAPTOP = [(14.0, 17.0, 1.0)]


def scenario(name: str):
    """Offline windows per device as (day, start hour, end hour). Laptop is
    closed (offline, no writes) outside its use windows."""
    phone_off, laptop_off = [], []
    for d in range(5):                                   # weekday subway commute
        phone_off += [(d, 8.0, 8.75), (d, 17.5, 18.25)]
    if name == "commuter":
        pass
    elif name == "spotty_laptop":                        # laptop on bad cafe wifi 2 h a day
        laptop_off += [(d, 14.0, 16.0) for d in range(5)]
    elif name == "flight":                               # 3 h flight Wednesday, both offline, both used
        phone_off += [(2, 10.0, 13.0)]
        laptop_off += [(2, 10.0, 13.0)]
    elif name == "always_online":
        phone_off = []
    else:
        raise ValueError(name)
    extra_use = {"flight": [(2, 10.0, 13.0, 1.5)]}.get(name, [])   # working on the plane
    return phone_off, laptop_off, extra_use


def offline(windows, day, h):
    return any(d == day and a <= h < b for d, a, b in windows)


def gen_writes(rng, name):
    phone_off, laptop_off, extra = scenario(name)
    writes = []          # (time in hours since Monday 0:00, device)
    for day in range(7):
        wk = day < 5
        for dev, use in (("P", PHONE_USE if wk else WEEKEND_PHONE),
                         ("L", LAPTOP_USE if wk else WEEKEND_LAPTOP)):
            for a, b, rate in use:
                t = a
                while True:
                    t += rng.expovariate(rate)
                    if t >= b:
                        break
                    writes.append((day * 24 + t, dev))
        for d, a, b, rate in extra:
            if d == day:
                for dev in "PL":
                    t = a
                    while True:
                        t += rng.expovariate(rate)
                        if t >= b:
                            break
                        writes.append((day * 24 + t, dev))
    writes.sort()

    def is_off(dev, t):
        day, h = int(t // 24), t % 24
        return offline(phone_off if dev == "P" else laptop_off, day, h)

    return writes, is_off


def concurrency(writes, is_off, step=1 / 60):
    """For each write, how many of the other device's writes it had seen.
    An offline device catches up at the first minute it is back online; for
    the laptop that is when it next writes, because it syncs on open."""
    pushed = {"P": [], "L": []}      # push times of each device's writes, in write order
    seen_at = []                     # per write: (dev, index on dev, n other writes seen)
    idx = {"P": 0, "L": 0}
    last_online = {}
    for t, dev in writes:
        other = "L" if dev == "P" else "P"
        # last moment this device was online: now, or the start of the offline window
        lo = t
        while is_off(dev, lo):
            lo -= step
        last_online[dev] = lo
        # this device has seen every other write pushed by the last time it was online
        seen = sum(1 for pt in pushed[other] if pt is not None and pt <= last_online[dev])
        # push time: now if online, else the first minute back online
        if not is_off(dev, t):
            pt = t
        else:
            pt = t
            while is_off(dev, pt):
                pt += step
        pushed[dev].append(pt)
        seen_at.append((dev, idx[dev], seen))
        idx[dev] += 1
    return seen_at


def week(rng, name, q, zipf_s, k_facts):
    writes, is_off = gen_writes(rng, name)
    seen = concurrency(writes, is_off)
    weights = [1 / (i + 1) ** zipf_s for i in range(k_facts)]
    fact = [rng.choices(range(k_facts), weights)[0] if rng.random() < q else None for _ in writes]
    P = [(i, s) for i, s in enumerate(seen) if s[0] == "P"]
    L = [(i, s) for i, s in enumerate(seen) if s[0] == "L"]
    conc = real = 0
    for i, (_, pi, p_seen) in P:
        for j, (_, li, l_seen) in L:
            if li >= p_seen and pi >= l_seen:     # neither had seen the other
                conc += 1
                real += fact[i] is not None and fact[i] == fact[j]
    return len(writes), conc, real


def run(seeds, q, zipf_s, k_facts, scenarios):
    out = []
    for name in scenarios:
        ws = [week(random.Random(f"{name}|{s}"), name, q, zipf_s, k_facts) for s in range(seeds)]
        n = statistics.mean(w[0] for w in ws)
        conc = statistics.mean(w[1] for w in ws)
        real = statistics.mean(w[2] for w in ws)
        row = {"scenario": name, "q": q, "zipf_s": zipf_s, "k_facts": k_facts,
               "writes_per_week": round(n, 1),
               "concurrent_pairs_per_1000": round(1000 * conc / n, 1),
               "real_conflicts_per_1000": round(1000 * real / n, 2)}
        for ds, (rec, fa0, fa1) in RATES.items():
            unrel = conc - real
            before = real * rec + unrel * fa0
            after = real * rec + unrel * fa1
            row[ds] = {"asks_per_1000_before": round(1000 * before / n, 2),
                       "asks_per_1000_after": round(1000 * after / n, 2),
                       "asks_per_week_before": round(before, 2),
                       "asks_per_week_after": round(after, 2),
                       "false_alarm_share_after": round(unrel * fa1 / after, 2) if after else None}
        row["llm_calls_per_1000_if_every_concurrent_pair"] = row["concurrent_pairs_per_1000"]
        out.append(row)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--out", default=str(RES / "ask_rate.json"))
    a = ap.parse_args(argv)
    scen = ["always_online", "commuter", "spotty_laptop", "flight"]
    base = run(a.seeds, 0.3, 1.1, 150, scen)
    sens = []
    for q, s, k in [(0.1, 1.1, 150), (0.5, 1.1, 150), (0.3, 0.8, 150), (0.3, 1.5, 150), (0.3, 1.1, 50)]:
        sens += run(a.seeds, q, s, k, ["commuter", "flight"])
    Path(a.out).write_text(json.dumps({"seeds": a.seeds, "base": base, "sensitivity": sens}, indent=1))
    hdr = f"{'scenario':14s}{'q':>5s}{'s':>5s}{'K':>5s}{'w/wk':>7s}{'conc/1k':>9s}{'real/1k':>9s}" \
          f"{'LMEask0':>9s}{'LMEask1':>9s}{'ask/wk':>8s}{'FA%':>6s}"
    print(hdr)
    for r in base + sens:
        l = r["longmemeval"]
        print(f"{r['scenario']:14s}{r['q']:5.1f}{r['zipf_s']:5.1f}{r['k_facts']:5d}{r['writes_per_week']:7.1f}"
              f"{r['concurrent_pairs_per_1000']:9.1f}{r['real_conflicts_per_1000']:9.2f}"
              f"{l['asks_per_1000_before']:9.2f}{l['asks_per_1000_after']:9.2f}"
              f"{l['asks_per_week_after']:8.2f}{100 * (l['false_alarm_share_after'] or 0):6.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
