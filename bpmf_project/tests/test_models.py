import numpy as np
import pytest

from bpmf import BPMFRecommender
from bpmf.data import make_synthetic, split_per_user
from bpmf.metrics import rmse


@pytest.fixture(scope="module")
def data():
    df = make_synthetic(120, 150, seed=3)
    sp = split_per_user(df.user.values, seed=0)
    return df.iloc[sp["train"]], df.iloc[sp["test"]]


@pytest.fixture(scope="module", params=[False, True], ids=["paper", "bias"])
def fitted(request, data):
    tr, _ = data
    return BPMFRecommender(use_bias=request.param, K=8, n_burn=20, n_samples=40, n_chains=2, seed=1).fit(
        tr.user, tr.item, tr.rating)


def test_beats_global_mean(fitted, data):
    tr, te = data
    base = rmse(np.full(len(te), tr.rating.mean()), te.rating.values)
    assert rmse(fitted.predict(te.user, te.item), te.rating.values) < base - 0.05


def test_interval_and_std(fitted, data):
    _, te = data
    mean, std = fitted.predict(te.user[:50], te.item[:50], return_std=True)
    lo, hi = fitted.predict_interval(te.user[:50], te.item[:50], 0.9, seed=0)
    assert (lo < hi).all() and (std > 0).all()


def test_recommend_excludes_seen(fitted, data):
    tr, _ = data
    uid = tr.user.iloc[0]
    recs = fitted.recommend(uid, k=10)
    seen = set(tr.item[tr.user == uid])
    assert len(recs) == 10 and not seen & {r["item"] for r in recs}
    assert recs[0]["score"] >= recs[-1]["score"]
    assert len(fitted.recommend(uid, k=5, risk_aversion=1.0)) == 5


def test_cold_start_tracks_warm_user(fitted, data):
    tr, _ = data
    uid = tr.user.value_counts().index[0]
    sub = tr[tr.user == uid]
    pairs = list(zip(sub.item, sub.rating))
    sc_cold = fitted.post_.cold_scores(fitted.item_map_.encode([p[0] for p in pairs]), [p[1] for p in pairs],
                                       np.random.default_rng(0)).mean(0)
    sc_warm = fitted.post_.user_scores(int(fitted.user_map_.encode(uid)[0])).mean(0)
    assert np.corrcoef(sc_cold, sc_warm)[0, 1] > 0.7
    recs = fitted.recommend_cold_start(pairs[:10] + [("nope", 3)], k=5)
    assert len(recs) == 5
    with pytest.raises(ValueError):
        fitted.recommend_cold_start([("nope", 3)])


def test_save_load_roundtrip(fitted, data, tmp_path):
    _, te = data
    fitted.save(tmp_path / "m")
    m2 = BPMFRecommender.load(tmp_path / "m")
    np.testing.assert_allclose(fitted.predict(te.user[:30], te.item[:30]), m2.predict(te.user[:30], te.item[:30]))
    assert m2.recommend(te.user.iloc[0], 5) == fitted.recommend(te.user.iloc[0], 5)


def test_learn_alpha_requires_bias():
    with pytest.raises(ValueError):
        BPMFRecommender(use_bias=False, learn_alpha=True)


def test_learned_alpha_moves_toward_residual_precision(data):
    tr, _ = data
    m = BPMFRecommender(use_bias=True, learn_alpha=True, K=8, n_burn=30, n_samples=30, seed=2).fit(
        tr.user, tr.item, tr.rating)
    assert 0.5 < m.post_.alpha.mean() < 6 and m.post_.alpha.std() > 0
