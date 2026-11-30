"""Session wiring, check error isolation, budgets and the default session."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np
import pytest

import dataguard as dg
from dataguard.checks import base as base_mod
from dataguard.checks.base import Check, CheckRegistry, register_check, registered_checks
from dataguard.core.batchview import BatchView, Leaf
from dataguard.core.finding import Finding
from dataguard.core.sampler import SamplingPolicy
from dataguard.core.session import Session, get_session
from dataguard.core.stats import RunningStats, StateStore


def empty_view(step: int = 0) -> BatchView:
    return BatchView([Leaf("0", np.zeros((0, 3), np.float32))], step=step, batch_size=0)


def full_view() -> BatchView:
    return BatchView([Leaf("0", np.zeros((4, 3), np.float32))], batch_size=4)


class _Exploding(Check):
    id = "test_exploding"
    calls: ClassVar[list[int]] = []

    def run(self, view: BatchView, state: StateStore) -> list[Finding]:
        self.calls.append(1)
        raise RuntimeError("boom")


@pytest.fixture(autouse=True)
def _exploding_registered() -> Iterator[None]:
    register_check(_Exploding)
    yield
    for cid in ("test_exploding", "test_err"):
        base_mod._REGISTRY.pop(cid, None)


def test_empty_batch_end_to_end() -> None:
    s = Session(mode="silent", async_=False, disable=["test_exploding"])
    assert s.inspect(full_view()) == []
    found = s.inspect(empty_view(step=7))
    assert [f.check_id for f in found] == ["empty_batch"]
    s.inspect(empty_view(step=9))
    (f,) = s.findings
    assert f.first_step == 7 and f.count == 2 and f.severity == "warning"
    assert set(f.fix) == {"torch", "tf", "jax"}


def test_failing_check_is_disabled_and_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    _Exploding.calls.clear()
    s = Session(mode="warn", async_=False)
    with caplog.at_level(logging.WARNING, logger="dataguard"):
        for step in range(3):
            s.inspect(empty_view(step))
    assert len(_Exploding.calls) == 1
    assert caplog.text.count("internal error in check 'test_exploding'") == 1
    assert not s.registry.is_enabled("test_exploding")
    assert [f.check_id for f in s.findings] == ["empty_batch"]


def test_async_submit_and_flush() -> None:
    s = Session(mode="silent", disable=["test_exploding"])
    assert s.policy.async_
    assert s.submit(empty_view())
    assert s.flush()
    assert len(s.findings) == 1 and s.stats()["inspected"] == 1
    s.close()


def test_raise_mode_forces_inline_and_raises() -> None:
    @register_check
    class _Err(Check):
        id = "test_err"

        def run(self, view: BatchView, state: StateStore) -> list[Finding]:
            return [self.finding(view, title="t", severity="error", explanation="x.", fix={})]

    s = Session(mode="raise", disable=["test_exploding"])
    assert not s.policy.async_
    s.submit(full_view())
    with pytest.raises(dg.DataGuardError):
        s.reporter.raise_pending()


def test_slow_check_runs_less_often() -> None:
    s = Session(mode="silent", async_=False, max_seconds_per_check=0.01)
    s._check_cost["empty_batch"] = 0.05  # five times over budget
    runs = sum(s._within_budget("empty_batch") for _ in range(20))
    assert runs == 4


def test_context_manager_sets_current_and_prints_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    default = get_session()
    with Session(mode="silent", async_=False, disable=["test_exploding"]) as s:
        assert get_session() is s
        s.inspect(empty_view())
    assert get_session() is default
    assert "empty_batch" in capsys.readouterr().out


def test_configure_updates_default_session() -> None:
    s = dg.configure(
        mode="silent",
        every=7,
        disable=["empty_batch"],
        rich=True,
        checks={"empty_batch": {"min_batches": 5}},
    )
    assert s is get_session() and s.mode == "silent" and s.policy.every == 7
    assert s.reporter.rich and not s.registry.is_enabled("empty_batch")
    assert s.registry.get("empty_batch").config["min_batches"] == 5
    dg.configure(enable=["empty_batch"], mode="raise")
    assert s.registry.is_enabled("empty_batch") and s.mode == "raise"
    assert not s.policy.async_
    with pytest.raises(TypeError):
        dg.configure(bogus=1)


def test_session_option_validation_and_watchers() -> None:
    with pytest.raises(TypeError):
        Session(bogus=1)
    s = Session(policy=SamplingPolicy(every=3), full_first=2)
    assert (s.policy.every, s.policy.full_first) == (3, 2)

    class W:
        role = "val"

    s.register_watcher(W())
    assert len(s.watchers["val"]) == 1
    with pytest.raises(KeyError, match="known checks"):
        s.registry.disable("nope")


def test_check_helpers() -> None:
    reg = CheckRegistry(config={"empty_batch": {"min_batches": 2}})
    check = reg.get("empty_batch")
    view = BatchView([], meta={"pad_id": 0})
    assert check.option(view, "pad_id") == 0
    assert check.option(view, "min_batches") == 2
    assert check.option(view, "missing", 9) == 9
    state = StateStore()
    results = [check.confirm(state, view, "k", hit) for hit in (True, False, True, True)]
    assert results == [False, False, True, True]
    assert Check().applies_to(view)
    with pytest.raises(NotImplementedError):
        Check().run(view, state)
    assert "empty_batch" in registered_checks()


def test_register_check_validation() -> None:
    class NoId(Check):
        pass

    with pytest.raises(ValueError):
        register_check(NoId)

    class Dup(Check):
        id = "empty_batch"

    with pytest.raises(ValueError, match="already registered"):
        register_check(Dup)


def test_running_stats_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(2.0, 3.0, size=(1000, 3))
    rs = RunningStats()
    for chunk in np.array_split(data, 7):
        rs.update(chunk)
    rs.update(np.full((2, 3), np.nan))
    np.testing.assert_allclose(rs.mean, data.mean(0))
    np.testing.assert_allclose(rs.std, data.std(0))
    np.testing.assert_allclose(rs.min, data.min(0))
    assert rs.n == 1000 and rs.batches == 7
    assert (rs.stderr < 0.2).all()
    one = RunningStats()
    one.update(np.arange(4.0))
    assert one.mean.shape == (1,)
    assert np.isinf(RunningStats().stderr).all() and RunningStats().var.size == 0


def test_state_store() -> None:
    st = StateStore()
    a: Any = st.get(("x",), list)
    a.append(1)
    assert st.get(("x",), list) == [1]
    assert st.stats("train", "0") is st.stats("train", "0")
    assert ("x",) in set(st.keys())
    st.clear()
    assert st.keys() == []
