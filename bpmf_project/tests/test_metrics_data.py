import numpy as np

from bpmf.data import IdMap, make_synthetic, split_per_user
from bpmf.metrics import error_by_std, interval_coverage, mixture_nll, ranking_metrics, rmse


def test_ranking_hand_computed():
    scores = np.array([[0.9, 0.8, 0.7, 0.1, 0.0]])
    m = ranking_metrics(scores, [np.array([0, 2])], [np.array([], int)], ks=(2,))
    assert m["precision@2"] == 0.5
    assert np.isclose(m["ndcg@2"], 1.0 / (1 + 1 / np.log2(3)))


def test_ranking_excludes_seen_and_skips_empty():
    scores = np.array([[5.0, 4.0, 3.0, 2.0], [1.0, 2.0, 3.0, 4.0]])
    m = ranking_metrics(scores, [np.array([1]), np.array([], int)], [np.array([0]), np.array([], int)], ks=(1,))
    assert m["precision@1"] == 1.0 and m["n_users"] == 1 and m["n_skipped"] == 1


def test_rmse_clips():
    assert rmse(np.array([7.0, 0.0]), np.array([5.0, 1.0])) == 0.0


def test_nll_and_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    ms = np.zeros((50, 2000))
    nll = mixture_nll(y, ms, np.ones(50))
    assert abs(nll - 0.5 * np.log(2 * np.pi * np.e)) < 0.05      # entropy of N(0,1)
    assert abs(interval_coverage(y, -1.645 * np.ones(2000), 1.645 * np.ones(2000)) - 0.9) < 0.03
    assert len(error_by_std(y, ms[0], np.abs(y), 4)) == 4


def test_split_properties():
    df = make_synthetic(60, 80, seed=0)
    sp = split_per_user(df.user.values, seed=1)
    allidx = np.concatenate(list(sp.values()))
    assert len(allidx) == len(df) and len(np.unique(allidx)) == len(df)
    tr_users = np.unique(df.user.values[sp["train"]])
    assert len(tr_users) == df.user.nunique()                    # every user keeps training data
    sp2 = split_per_user(df.user.values, seed=1)
    assert all((sp[k] == sp2[k]).all() for k in sp)              # deterministic


def test_idmap():
    m = IdMap.fit([5, 3, 9, 3])
    assert m.encode([9, 3]).tolist() == [2, 0] and m.decode([1]) == [5]
    try:
        m.encode([4]); assert False
    except KeyError:
        pass


def test_hit_at_k():
    scores = np.array([[0.9, 0.8, 0.7, 0.1], [0.9, 0.8, 0.7, 0.1]])
    m = ranking_metrics(scores, [np.array([2]), np.array([3])], [np.array([], int)] * 2, ks=(1, 3))
    assert m["hit@1"] == 0.0 and m["hit@3"] == 0.5   # user 0 hits at rank 3; user 1 never within top 3
