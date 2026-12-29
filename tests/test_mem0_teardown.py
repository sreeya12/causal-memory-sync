"""Mem0 adapter teardown: stores are closed, telemetry is off. No mem0 needed."""

from __future__ import annotations

import os
from types import SimpleNamespace

from src.systems import mem0_sys


class Closable:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_telemetry_is_off():
    assert os.environ["MEM0_TELEMETRY"] == "False"


def test_teardown_closes_both_stores_and_never_resets():
    vs, tel, db = Closable(), Closable(), Closable()

    class FakeMemory:
        vector_store = SimpleNamespace(client=vs)
        _telemetry_vector_store = SimpleNamespace(client=tel)

        def close(self):
            db.close()

        def reset(self):
            raise AssertionError("reset() reopens the shared store")

    s = mem0_sys.Mem0System.__new__(mem0_sys.Mem0System)
    s._memory = FakeMemory()
    s._teardown()
    assert vs.closed and tel.closed and db.closed and s._memory is None
    s._teardown()   # second call is a no-op


def test_teardown_survives_a_failing_close():
    class Boom:
        def close(self):
            raise RuntimeError("x")

    s = mem0_sys.Mem0System.__new__(mem0_sys.Mem0System)
    s._memory = SimpleNamespace(vector_store=SimpleNamespace(client=Boom()), close=Boom().close)
    s._teardown()
    assert s._memory is None
