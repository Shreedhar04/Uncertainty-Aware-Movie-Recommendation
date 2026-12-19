import itertools

import numpy as np
import pytest

from bpmf.config import Settings
from bpmf.strategies import assign_arm, available, resolve, select, stage_of


def S(**kw):
    return Settings(**kw)


def test_greedy_always_available():
    assert available(S(exploration_enabled=False)) == ["greedy"]
    assert available(S(thompson_enabled=False, periodic_enabled=False)) == ["greedy"]
    assert available(S()) == ["greedy", "thompson", "periodic"]


def test_resolve_matrix():
    # default: active=greedy, no override -> always greedy, says why
    assert resolve(None, S()) == ("greedy", "active_strategy")
    assert resolve("thompson", S()) == ("greedy", "override_not_allowed")
    assert resolve("greedy", S()) == ("greedy", "requested")
    # active strategy served by default
    assert resolve(None, S(active_strategy="thompson")) == ("thompson", "active_strategy")
    assert resolve("thompson", S(active_strategy="thompson")) == ("thompson", "requested")
    # override allowed
    o = S(allow_request_override=True)
    assert resolve("periodic", o) == ("periodic", "requested")
    assert resolve("thompson", S(allow_request_override=True, thompson_enabled=False)) == ("greedy", "thompson_disabled")
    # master switch
    assert resolve("periodic", S(allow_request_override=True, exploration_enabled=False)) == ("greedy", "exploration_disabled")
    assert resolve(None, S(active_strategy="periodic", exploration_enabled=False)) == ("greedy", "exploration_disabled")
    # active strategy disabled individually
    assert resolve(None, S(active_strategy="periodic", periodic_enabled=False)) == ("greedy", "periodic_disabled")
    # one-at-a-time: disabling one leaves the other usable
    assert resolve(None, S(active_strategy="thompson", periodic_enabled=False)) == ("thompson", "active_strategy")


def test_every_combination_serves_an_allowed_strategy():
    flags, strategies = [True, False], ["greedy", "thompson", "periodic"]
    for te, th, pe, act, ov, ab in itertools.product(flags, flags, flags, strategies, flags, flags):
        s = S(exploration_enabled=te, thompson_enabled=th, periodic_enabled=pe, active_strategy=act,
              allow_request_override=ov, ab_mode=ab)
        for req in (None, "auto", "greedy", "thompson", "periodic"):
            served, reason = resolve(req, s, user_key="abc")
            assert served in available(s) and isinstance(reason, str)


def test_ab_assignment_deterministic_and_balanced():
    s = S(ab_mode=True)
    arms = available(s)
    a1 = [resolve(None, s, user_key=f"u{i}")[0] for i in range(300)]
    a2 = [resolve(None, s, user_key=f"u{i}")[0] for i in range(300)]
    assert a1 == a2
    assert {a: a1.count(a) for a in arms}.keys() == set(arms) and min(a1.count(a) for a in arms) > 60
    assert assign_arm("x", arms, "salt1") == assign_arm("x", arms, "salt1")
    # ab_mode but only greedy available -> plain active strategy
    assert resolve(None, S(ab_mode=True, exploration_enabled=False), "u1") == ("greedy", "active_strategy")


def test_stage():
    s = S()
    assert [stage_of(n, s) for n in (0, 2, 3, 9, 10, 50)] == ["cold", "cold", "warming", "warming", "warm", "warm"]


@pytest.fixture
def draws():
    rng = np.random.default_rng(0)
    M, D = 60, 40
    mean = rng.normal(0, 1, M)
    spread = rng.uniform(0.05, 1.0, M)
    return mean[None, :] + spread[None, :] * rng.standard_normal((D, M)), mean, spread


def test_greedy_is_top_by_mean_and_respects_exclude(draws):
    sc, mean, _ = draws
    excl = np.argsort(-mean)[:3]
    order, score, mu, sd, explore, active = select(sc, "greedy", 5, excl, 0.0, np.random.default_rng(0))
    expect = [i for i in np.argsort(-sc.mean(0)) if i not in set(excl)][:5]
    assert order.tolist() == expect and not explore.any() and active is False


def test_thompson_uses_one_draw_and_flags_non_greedy(draws):
    sc, *_ = draws
    order, score, mu, sd, explore, active = select(sc, "thompson", 8, [], 0.0, np.random.default_rng(3))
    s = [d for d in range(sc.shape[0]) if np.allclose(sc[d][order], score)]
    assert len(s) == 1 and active is True
    greedy = select(sc, "greedy", 8, [], 0.0, np.random.default_rng(0))[0]
    assert (explore == ~np.isin(order, greedy)).all()
    again = select(sc, "thompson", 8, [], 0.0, np.random.default_rng(3))[0]
    assert (again == order).all()                                  # reproducible with the same seed
    diff = {tuple(select(sc, "thompson", 8, [], 0.0, np.random.default_rng(i))[0]) for i in range(30)}
    assert len(diff) > 5                                            # but varies across seeds


def test_periodic_slots(draws):
    sc, mean, spread = draws
    order, score, mu, sd, explore, active = select(sc, "periodic", 10, [], 0.0, np.random.default_rng(0), slots=2, pool=20)
    assert active and explore.sum() == 2 and (explore[-2:]).all() and len(set(order)) == 10
    head = order[:8]
    assert head.tolist() == np.argsort(-sc.mean(0))[:8].tolist()
    pool = np.argsort(-sc.mean(0))[:20]
    assert set(order[-2:]) <= set(pool) and not set(order[-2:]) & set(head)
    stds = sc.std(0, ddof=1)
    cand = [i for i in pool if i not in set(head)]
    assert set(order[-2:]) == set(sorted(cand, key=lambda i: -stds[i])[:2])
    # inactive round -> pure greedy
    r = select(sc, "periodic", 10, [], 0.0, np.random.default_rng(0), slots=2, explore_active=False)
    assert not r[4].any() and r[5] is False and r[0].tolist() == np.argsort(-sc.mean(0))[:10].tolist()
    # slots capped so at least one greedy item remains
    assert select(sc, "periodic", 3, [], 0.0, np.random.default_rng(0), slots=9)[4].sum() == 2
