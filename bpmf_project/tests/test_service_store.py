import numpy as np
import pytest

from bpmf import BPMFRecommender
from bpmf.catalog import Catalog
from bpmf.config import Settings
from bpmf.data import make_synthetic
from bpmf.service import RecommenderService
from bpmf.store import Store, coerce_id


@pytest.fixture(scope="module", params=[False, True], ids=["paper", "bias"])
def svc_df(request):
    df = make_synthetic(100, 120, seed=6)
    m = BPMFRecommender(use_bias=request.param, K=6, n_burn=15, n_samples=30, seed=1).fit(df.user, df.item, df.rating)
    return RecommenderService(m, Settings(allow_request_override=True)), df


def test_zero_rating_user_all_strategies(svc_df):
    svc, df = svc_df
    for st in ("greedy", "thompson", "periodic"):
        r = svc.recommend(ratings=[], k=8, strategy=st, seed=0)
        assert r["stage"] == "cold" and r["n_ratings"] == 0 and len(r["items"]) == 8
        assert r["strategy_served"] == st


def test_cold_popularity_blend_fades(svc_df):
    svc, df = svc_df
    top = lambda r: [i["item"] for i in r["items"]]
    pop = np.argsort(-svc.counts)[:20]
    pop_ids = {svc.model.item_map_.ids[j] for j in pop}
    r0 = svc.recommend(ratings=[], k=10, strategy="greedy", seed=0)
    assert len(set(top(r0)) & pop_ids) >= 5                # new account leans popular
    svc.settings.cold_pop_weight = 0.0
    r0b = svc.recommend(ratings=[], k=10, strategy="greedy", seed=0)
    svc.settings.cold_pop_weight = 1.0
    assert top(r0) != top(r0b)


def test_fold_in_uncertainty_shrinks_with_many_ratings(svc_df):
    """Posterior variance shrinks in expectation (not strictly per request), clearly so with many ratings."""
    svc, df = svc_df
    m = svc.model
    uid = df.user.value_counts().index[0]
    sub = df[df.user == uid]
    items, r = m.item_map_.encode(sub.item.values), sub.rating.values
    spread = lambda n: np.mean([m.post_.cold_scores(items[:n], r[:n], np.random.default_rng(s)).std(0).mean()
                                for s in range(5)])
    assert spread(len(items)) < 0.95 * spread(0)
    out = svc.recommend(ratings=[(int(i), float(x)) for i, x in zip(sub.item, sub.rating)], k=5, seed=0)
    assert out["stage"] == "warm"


def test_unknown_items_ignored_and_dedup(svc_df):
    svc, df = svc_df
    i0 = int(df.item.iloc[0])
    r = svc.recommend(ratings=[(i0, 5.0), (i0, 2.0), (987654, 3.0)], k=5, seed=0)
    assert r["ignored_items"] == [987654] and r["n_ratings"] == 1


def test_warm_user_excludes_seen_and_validates(svc_df):
    svc, df = svc_df
    uid = int(df.user.iloc[0])
    r = svc.recommend(user=uid, k=10, strategy="greedy", seed=0)
    assert not set(df.item[df.user == uid]) & {i["item"] for i in r["items"]}
    with pytest.raises(ValueError):
        svc.recommend(k=5)
    with pytest.raises(KeyError):
        svc.recommend(user=10 ** 7)


def test_greedy_matches_model_recommend(svc_df):
    svc, df = svc_df
    uid = int(df.user.iloc[3])
    a = [i["item"] for i in svc.recommend(user=uid, k=10, strategy="greedy", seed=0)["items"]]
    svc2 = RecommenderService(svc.model, Settings(allow_request_override=True, max_draws=10 ** 6))
    b = [i["item"] for i in svc2.recommend(user=uid, k=10, strategy="greedy", seed=0)["items"]]
    c = [r["item"] for r in svc.model.recommend(uid, k=10)]
    assert b == c                                          # all draws -> identical to the original recommender
    assert len(set(a) & set(c)) >= 8


def test_onboarding(svc_df):
    svc, _ = svc_df
    out = svc.onboarding_items(8)
    assert len(out) == 8 and len({o["item"] for o in out}) == 8


def test_slim_keeps_whole_draws(svc_df, tmp_path):
    svc, df = svc_df
    m = svc.model
    m.save(tmp_path / "full")
    from bpmf.slim import main
    main(["--model", str(tmp_path / "full"), "--keep", "10", "--out", str(tmp_path / "slim")])
    s = BPMFRecommender.load(tmp_path / "slim")
    assert s.post_.n_samples == 10 and s.version_ == "slim" and s.post_.U.shape[0] == s.post_.V.shape[0] == 10
    assert s.predict(df.user[:5], df.item[:5]).shape == (5,)


def test_catalog_parsing(tmp_path):
    line = "1|Toy Story (1995)|01-Jan-1995||http://x|0|0|0|1|1|1|0|0|0|0|0|0|0|0|0|0|0|0|0\n"
    line2 = "2|Caf\xe9 Society (1995)|01-Jan-1995||http://y|1|0|0|0|0|0|0|0|1|0|0|0|0|0|0|0|0|0|0\n"
    p = tmp_path / "u.item"
    p.write_bytes((line + line2).encode("latin-1"))
    c = Catalog.load(str(p))
    assert c.info(1) == {"title": "Toy Story (1995)", "genres": ["Animation", "Children's", "Comedy"]}
    assert c.info("2")["title"].startswith("Caf\xe9") and c.info(99) == {"title": None, "genres": []}


def test_store_roundtrip(tmp_path):
    s = Store(str(tmp_path / "x" / "app.db"))
    u1, u2 = s.create_user("a"), s.create_user()
    assert u1 >= 1_000_000 and u2 == u1 + 1 and s.user_exists(u1) and not s.user_exists(5)
    s.upsert_rating(u1, 5, 4.0); s.upsert_rating(u1, 5, 5.0); s.upsert_rating(u1, "x9", 3.0)
    assert dict(s.ratings(u1)) == {5: 5.0, "x9": 3.0}
    s.log_feedback(u1, 5, "click", strategy="thompson", explore=True, slot=3, request_id="r1")
    assert s.export_feedback_csv(str(tmp_path / "f.csv")) == 1
    assert "thompson" in (tmp_path / "f.csv").read_text()
    assert coerce_id("12") == 12 and coerce_id("a1") == "a1"


def test_settings_from_env_and_validation():
    s = Settings.from_env({"EXPLORATION_ENABLED": "false", "STRATEGY_PERIODIC_ENABLED": "0",
                           "ACTIVE_STRATEGY": "Thompson", "CORS_ORIGINS": "http://a.com, http://b.com", "API_KEY": "k"})
    assert not s.exploration_enabled and not s.periodic_enabled and s.thompson_enabled
    assert s.active_strategy == "thompson" and s.cors_origins == ["http://a.com", "http://b.com"]
    assert "api_key" not in s.public()
    with pytest.raises(ValueError):
        Settings.from_env({"ACTIVE_STRATEGY": "bogus"})
