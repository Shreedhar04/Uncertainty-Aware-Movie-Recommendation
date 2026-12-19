import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from bpmf import BPMFRecommender
from bpmf.catalog import Catalog
from bpmf.config import Settings
from bpmf.data import make_synthetic
from bpmf.serve import create_app
from bpmf.store import Store


@pytest.fixture(scope="module")
def parts():
    df = make_synthetic(100, 120, seed=4)
    m = BPMFRecommender(use_bias=True, K=6, n_burn=15, n_samples=25, seed=0).fit(df.user, df.item, df.rating)
    m.version_ = "test-v1"
    cat = Catalog({int(i): f"Movie {i}" for i in df.item.unique()}, {int(i): ["Drama"] for i in df.item.unique()})
    return m, df, cat


def make_client(parts, **settings):
    m, df, cat = parts
    app = create_app(model=m, settings=Settings(**settings), catalog=cat, store=Store(":memory:"))
    return TestClient(app), df


def test_health_config_and_titles(parts):
    c, df = make_client(parts)
    h = c.get("/health").json()
    assert h["status"] == "ok" and h["model"]["version"] == "test-v1" and h["model"]["model"] == "bpmf_bias"
    cfg = c.get("/config").json()
    assert cfg["strategies_available"] == ["greedy", "thompson", "periodic"] and "api_key" not in cfg["settings"]
    r = c.post("/recommend", json={"user": int(df.user[0]), "k": 4, "seed": 1}).json()
    it = r["items"][0]
    assert it["title"].startswith("Movie") and it["genres"] == ["Drama"] and {"std", "explore", "slot", "rank"} <= set(it)
    assert r["stage"] == "warm" and r["model_version"] == "test-v1" and r["request_id"]


def test_predict(parts):
    c, df = make_client(parts)
    r = c.post("/predict", json={"pairs": [{"user": int(df.user[0]), "item": int(df.item[0])}]})
    p = r.json()["predictions"][0]
    assert r.status_code == 200 and 1 <= p["rating"] <= 5 and p["lower"] <= p["upper"] and p["title"]
    e = c.post("/predict", json={"pairs": [{"user": 10 ** 6, "item": 1}]})
    assert e.status_code == 404 and e.json()["error"]["code"] == "unknown_id"
    assert c.post("/predict", json={"pairs": []}).status_code == 422


def test_zero_rating_new_account_and_cold_start(parts):
    c, df = make_client(parts)
    r = c.post("/recommend_cold_start", json={"ratings": [], "k": 6, "seed": 0})
    j = r.json()
    assert r.status_code == 200 and j["stage"] == "cold" and j["n_ratings"] == 0 and len(j["items"]) == 6
    items = [int(x) for x in df.item.unique()[:5]]
    body = {"ratings": [{"item": i, "rating": 5} for i in items] + [{"item": 99999, "rating": 3}], "k": 4}
    j = c.post("/recommend_cold_start", json=body).json()
    assert j["ignored_items"] == [99999] and len(j["items"]) == 4 and j["n_ratings"] == 5 and j["stage"] == "warming"
    assert not set(items) & {i["item"] for i in j["items"]}
    # all-unknown items behave like a brand-new account instead of failing
    assert c.post("/recommend_cold_start", json={"ratings": [{"item": 99999, "rating": 3}]}).json()["n_ratings"] == 0
    assert c.post("/recommend_cold_start", json={"ratings": [{"item": items[0], "rating": 9}]}).status_code == 422
    # /recommend: ratings XOR user
    assert c.post("/recommend", json={"ratings": [], "user": 1}).status_code == 422
    assert c.post("/recommend", json={}).status_code == 422
    assert c.post("/recommend", json={"ratings": [], "k": 3}).status_code == 200


def test_unknown_user_and_validation_format(parts):
    c, _ = make_client(parts)
    e = c.post("/recommend", json={"user": 10 ** 6})
    assert e.status_code == 404 and e.json()["error"]["code"] == "unknown_user"
    e = c.post("/recommend", json={"user": 1, "k": 0})
    assert e.status_code == 422 and e.json()["error"]["code"] == "validation_error"


def test_no_model_returns_503():
    with TestClient(create_app(settings=Settings(model_dir="/nonexistent"), store=Store(":memory:"))) as c:
        assert c.get("/health").json()["status"] == "no_model"
        e = c.post("/recommend", json={"user": 1})
        assert e.status_code == 503 and e.json()["error"]["code"] == "model_not_loaded"


def test_strategy_switches_end_to_end(parts):
    # default: only the active strategy (greedy) is served, requests for others are downgraded with a reason
    c, df = make_client(parts)
    u = int(df.user[0])
    j = c.post("/recommend", json={"user": u, "strategy": "thompson", "seed": 1}).json()
    assert j["strategy_served"] == "greedy" and j["reason"] == "override_not_allowed" and j["strategy_requested"] == "thompson"
    # override allowed -> each strategy can be served
    c, _ = make_client(parts, allow_request_override=True)
    for st in ("greedy", "thompson", "periodic"):
        j = c.post("/recommend", json={"user": u, "strategy": st, "seed": 1, "k": 6}).json()
        assert j["strategy_served"] == st and j["reason"] == "requested"
        assert any(i["explore"] for i in j["items"]) == (st != "greedy") or st == "thompson"
    # switch ONE strategy off at runtime via admin -> that one is downgraded, the other still works
    c, _ = make_client(parts, allow_request_override=True, api_key="secret")
    h = {"X-API-Key": "secret"}
    r = c.post("/admin/strategies", json={"thompson_enabled": False}, headers=h)
    assert r.status_code == 200 and r.json()["strategies_available"] == ["greedy", "periodic"]
    body = lambda st: {"user": u, "strategy": st, "seed": 1}
    j = c.post("/recommend", json=body("thompson"), headers=h).json()
    assert j["strategy_served"] == "greedy" and j["reason"] == "thompson_disabled"
    assert c.post("/recommend", json=body("periodic"), headers=h).json()["strategy_served"] == "periodic"
    # master switch off
    c.post("/admin/strategies", json={"exploration_enabled": False}, headers=h)
    j = c.post("/recommend", json=body("periodic"), headers=h).json()
    assert j["strategy_served"] == "greedy" and j["reason"] == "exploration_disabled" and j["exploration_enabled"] is False
    assert not any(i["explore"] for i in j["items"])
    # active strategy served by default
    c.post("/admin/strategies", json={"exploration_enabled": True, "active_strategy": "periodic"}, headers=h)
    assert c.post("/recommend", json={"user": u, "seed": 1}, headers=h).json()["strategy_served"] == "periodic"


def test_periodic_round_and_slots(parts):
    c, df = make_client(parts, allow_request_override=True)
    u = int(df.user[0])
    on = c.post("/recommend", json={"user": u, "strategy": "periodic", "k": 8, "explore_slots": 3, "explore_every": 3, "round": 0, "seed": 2}).json()
    off = c.post("/recommend", json={"user": u, "strategy": "periodic", "k": 8, "explore_slots": 3, "explore_every": 3, "round": 1, "seed": 2}).json()
    assert on["explore_active"] and sum(i["explore"] for i in on["items"]) == 3
    assert not off["explore_active"] and not any(i["explore"] for i in off["items"])
    capped = c.post("/recommend", json={"user": u, "strategy": "periodic", "k": 10, "explore_slots": 20, "seed": 2}).json()
    assert sum(i["explore"] for i in capped["items"]) == 5               # MAX_EXPLORE_SLOTS


def test_seed_reproducible(parts):
    c, df = make_client(parts, allow_request_override=True)
    b = {"user": int(df.user[0]), "strategy": "thompson", "seed": 7}
    a1, a2 = c.post("/recommend", json=b).json(), c.post("/recommend", json=b).json()
    assert [i["item"] for i in a1["items"]] == [i["item"] for i in a2["items"]] and a1["request_id"] != a2["request_id"]


def test_ab_mode_assigns_arms(parts):
    c, _ = make_client(parts, ab_mode=True)
    arms = {c.post("/recommend", json={"ratings": [], "user_key": f"u{i}", "k": 3}).json()["strategy_served"] for i in range(40)}
    assert arms == {"greedy", "thompson", "periodic"}
    one = [c.post("/recommend", json={"ratings": [], "user_key": "same", "k": 3}).json()["strategy_served"] for _ in range(5)]
    assert len(set(one)) == 1


def test_stored_user_lifecycle_and_feedback(parts):
    c, df = make_client(parts)
    uid = c.post("/users", json={"label": "demo"}).json()["user"]
    assert uid >= 1_000_000
    j = c.get(f"/users/{uid}/recommendations?k=5&seed=1").json()
    assert j["stage"] == "cold" and j["user"] == uid and len(j["items"]) == 5
    items = [int(x) for x in df.item.unique()[:12]]
    for i in items:
        assert c.post(f"/users/{uid}/ratings", json={"item": i, "rating": 4}).status_code == 200
    j = c.get(f"/users/{uid}/recommendations?k=5&seed=1").json()
    assert j["stage"] == "warm" and j["n_ratings"] == 12 and not set(items) & {i["item"] for i in j["items"]}
    assert c.post(f"/users/{uid}/ratings", json={"item": 987654, "rating": 4}).status_code == 404
    assert c.get("/users/5/recommendations").status_code == 404
    fb = {"user": uid, "item": items[0], "event": "click", "strategy": "thompson", "explore": True, "request_id": j["request_id"]}
    assert c.post("/feedback", json=fb).status_code == 200
    assert c.post("/feedback", json={**fb, "event": "rating"}).status_code == 422          # rating required
    other = [int(x) for x in df.item.unique()[20:21]][0]
    assert c.post("/feedback", json={**fb, "item": other, "event": "rating", "rating": 5}).status_code == 200
    assert c.get(f"/users/{uid}/recommendations").json()["n_ratings"] == 13               # rating feedback is stored


def test_onboarding(parts):
    c, _ = make_client(parts)
    j = c.get("/onboarding/items?n=6").json()["items"]
    assert len(j) == 6 and j[0]["title"] and c.get("/onboarding/items?n=0").status_code == 422


def test_api_key_and_admin_protection(parts):
    c, df = make_client(parts, api_key="secret")
    assert c.get("/health").status_code == 200                                   # health stays open
    assert c.post("/recommend", json={"ratings": []}).status_code == 401
    assert c.post("/recommend", json={"ratings": []}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/recommend", json={"ratings": []}, headers={"X-API-Key": "secret"}).status_code == 200
    c2, _ = make_client(parts)                                                     # no key configured
    assert c2.post("/admin/strategies", json={"thompson_enabled": False}).json()["error"]["code"] == "admin_disabled"


def test_cors_and_openapi(parts):
    c, _ = make_client(parts, cors_origins=["http://localhost:3000"])
    r = c.options("/recommend", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:3000"
    spec = c.get("/openapi.json").json()
    assert {"/recommend", "/recommend_cold_start", "/feedback", "/onboarding/items", "/config", "/users"} <= set(spec["paths"])


def test_reload(parts, tmp_path):
    c, _ = make_client(parts, api_key="k")
    import copy
    m = copy.copy(parts[0])
    m.version_ = None                                   # no explicit label -> version defaults to the folder name
    m.save(tmp_path / "v9")
    h = {"X-API-Key": "k"}
    assert c.post("/admin/reload", json={"model_dir": str(tmp_path / "nope")}, headers=h).status_code == 404
    r = c.post("/admin/reload", json={"model_dir": str(tmp_path / "v9")}, headers=h)
    assert r.status_code == 200 and c.get("/health").json()["model"]["version"] == "v9"
