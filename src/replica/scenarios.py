"""Conflict scenarios on Loro: what plain CRDT sync does to agent memory.

Each scenario is one user with a phone and a laptop (a Lody-style setup:
the same agent reachable from both devices, state synced with Loro). Each
isolates one failure, plus a control where nothing should go wrong.

  ordered_update      control. Laptop learns the phone's fact before
                      updating it. Every method is right and the gate stays
                      silent.
  stale_reassertion   the laptop was offline and busy, then re-extracted an
                      old fact. Its extra writes give it a higher Lamport
                      time, so Loro keeps the stale value on both devices.
  clock_skew          the laptop's clock runs 3 hours fast. Wall-clock LWW
                      keeps the older fact. Loro happens to be right, but
                      only because of the peer-id tie-break.
  cross_key           "I moved to Seattle" and "my address is in Boston" are
                      stored under different keys. The CRDT sees no conflict
                      and both survive.
  scope_conflict      a personal coffee order and a work coffee order share a
                      key. Both are true. Slot LWW deletes one.

Run:  python -m src.replica.scenarios
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

from .loro_replica import MemoryEntry, MemoryReplica, wall_clock_lww

# Phone gets the larger peer id on purpose. Loro breaks Lamport ties toward
# the larger peer id, so any time the laptop wins it wins on Lamport time.
PHONE_PEER = 200
LAPTOP_PEER = 100


@dataclass
class Sim:
    """Two devices, one true clock, per-device skew in minutes."""

    skew: dict[str, float] = field(default_factory=lambda: {"phone": 0.0, "laptop": 0.0})
    t: float = 0.0

    def __post_init__(self) -> None:
        self.dev = {
            "phone": MemoryReplica("phone", PHONE_PEER),
            "laptop": MemoryReplica("laptop", LAPTOP_PEER),
        }
        self.flagged: list[tuple[MemoryEntry, MemoryEntry]] = []

    def write(self, device: str, text: str, **kw) -> MemoryEntry:
        self.t += 1.0
        return self.dev[device].write(text, wall_ts=self.t + self.skew[device], **kw)

    def sync(self) -> None:
        r1, r2 = self.dev["phone"].sync_with(self.dev["laptop"])
        self.flagged += r1.concurrent_pairs + r2.concurrent_pairs

    def flagged_texts(self) -> set[frozenset[str]]:
        return {frozenset((a.text, b.text)) for a, b in self.flagged}


@dataclass
class Result:
    name: str
    question: str
    truth: str
    loro_lww: str
    wall_lww: str
    kept: list[str]
    gate_fired: bool
    gate_should_fire: bool
    n_flagged: int
    n_flagged_same_slot: int
    converged: bool
    note: str

    def ok(self, method: str) -> bool:
        if method == "loro":
            return self.loro_lww == self.truth
        if method == "wall":
            return self.wall_lww == self.truth
        if method == "gate":
            return self.gate_fired == self.gate_should_fire
        raise ValueError(method)


def _finish(sim: Sim, name: str, question: str, slot: str | None, truth: str,
            gate_should_fire: bool, note: str) -> Result:
    phone, laptop = sim.dev["phone"], sim.dev["laptop"]
    converged = phone.state() == laptop.state()
    kept = [e.text for e in phone.entries() if slot is None or e.slot == slot]
    if slot is None:
        loro = wall = "(no shared key)"
    else:
        loro = phone.slot_view()[slot].text
        wall = wall_clock_lww(phone.entries())[slot].text
    pairs = {frozenset((a.entry_id, b.entry_id)): (a, b) for a, b in sim.flagged}
    same_slot = sum(1 for a, b in pairs.values() if a.slot is not None and a.slot == b.slot)
    return Result(name, question, truth, loro, wall, kept, bool(pairs),
                  gate_should_fire, len(pairs), same_slot, converged, note)


# ---------------------------------------------------------------------------


def ordered_update() -> Result:
    s = Sim()
    s.write("phone", "User lives in Boston", slot="user.city")
    s.sync()
    s.write("laptop", "User moved to Seattle", slot="user.city")
    s.sync()
    return _finish(s, "ordered_update", "Where does the user live?", "user.city",
                   "User moved to Seattle", gate_should_fire=False,
                   note="Laptop saw Boston before writing Seattle. Ordered, no reconciliation needed.")


def stale_reassertion() -> Result:
    s = Sim()
    s.write("phone", "User lives in Boston", slot="user.city")
    s.sync()
    # partition: laptop daemon keeps working offline
    for i in range(5):
        s.write("laptop", f"Laptop session note {i}", slot=f"note.{i}")
    s.write("laptop", "User lives in Boston (re-extracted from an old chat)", slot="user.city")
    # later in real time, the user tells the phone agent about the move
    s.write("phone", "User moved to Seattle", slot="user.city")
    s.sync()
    r = _finish(s, "stale_reassertion", "Where does the user live?", "user.city",
                "User moved to Seattle", gate_should_fire=True, note="")
    lw = s.dev["phone"].slot_view()["user.city"]
    r.note = (f"Loro kept the {lw.device} write (Lamport {s.dev['phone'].lamport(lw)}) "
              f"because the laptop made more writes while offline.")
    return r


def clock_skew() -> Result:
    s = Sim(skew={"phone": 0.0, "laptop": 180.0})
    s.write("phone", "User lives in Boston", slot="user.city")
    s.sync()
    s.write("laptop", "User lives in Boston (re-extracted from an old chat)", slot="user.city")
    s.write("phone", "User moved to Seattle", slot="user.city")
    s.sync()
    return _finish(s, "clock_skew", "Where does the user live?", "user.city",
                   "User moved to Seattle", gate_should_fire=True,
                   note="Wall clock trusts the fast laptop. Loro's answer here comes from the "
                        "peer-id tie-break, so swapping peer ids flips it.")


def cross_key() -> Result:
    s = Sim()
    s.write("phone", "User lives in Boston", slot="user.city")
    s.sync()
    s.write("laptop", "Shipping address: 12 Main St, Boston", slot="user.address")
    s.write("phone", "User moved to Seattle", slot="user.city")
    s.sync()
    r = _finish(s, "cross_key", "Do any stored facts contradict each other?", None,
                "yes: Seattle vs Boston address", gate_should_fire=True,
                note="Different keys, so the CRDT reports no conflict. Both facts survive.")
    r.kept = [e.text for e in s.dev["phone"].entries() if e.slot in ("user.city", "user.address")]
    return r


def scope_conflict() -> Result:
    s = Sim()
    s.write("laptop", "Usual coffee order: black coffee", slot="coffee.order", scope="work")
    s.write("phone", "Usual coffee order: oat latte", slot="coffee.order", scope="personal")
    s.sync()
    r = _finish(s, "scope_conflict", "What is the user's coffee order?", "coffee.order",
                "both (work: black coffee, personal: oat latte)", gate_should_fire=True,
                note="Both facts are true in different scopes. Slot LWW must drop one.")
    return r


SCENARIOS = [ordered_update, stale_reassertion, clock_skew, cross_key, scope_conflict]


def run_all() -> list[Result]:
    return [f() for f in SCENARIOS]


def _mark(ok: bool) -> str:
    return "right" if ok else "WRONG"


def main() -> int:
    results = run_all()
    for r in results:
        print(f"== {r.name}")
        print(f"   question        {r.question}")
        print(f"   truth           {r.truth}")
        if r.name != "cross_key":
            print(f"   plain Loro      {r.loro_lww}   [{_mark(r.ok('loro'))}]")
            print(f"   wall-clock LWW  {r.wall_lww}   [{_mark(r.ok('wall'))}]")
        print(f"   entries kept    {len(r.kept)}: " + " | ".join(r.kept))
        fired = (f"fired on {r.n_flagged} concurrent pair(s), {r.n_flagged_same_slot} on the same key"
                 if r.gate_fired else "silent")
        print(f"   causal gate     {fired}   [{_mark(r.ok('gate'))}]")
        print(f"   converged       {r.converged}")
        print(f"   note            {r.note}")
        print()
    print("The gate detects concurrency, not contradiction. Concurrent pairs that are")
    print("unrelated (different topics) are dropped by the pairing stage that comes next.")
    print()
    bad = [r.name for r in results if not r.converged or not r.ok("gate")]
    if bad:
        print("gate or convergence failure in:", ", ".join(bad))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
