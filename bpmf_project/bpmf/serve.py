"""FastAPI service.

    BPMF_MODEL_DIR=models/current CATALOG_PATH=/data/u.item uvicorn bpmf.serve:app --host 0.0.0.0 --port 8000

Interactive docs: /docs    Machine-readable spec: /openapi.json    Settings: /config
"""
import hmac
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional, Union

import numpy as np
from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from starlette.exceptions import HTTPException as StarletteHTTPException

from .catalog import Catalog
from .config import STRATEGIES, Settings
from .model import BPMFRecommender
from .service import RecommenderService
from .store import Store, coerce_id
from .strategies import available

log = logging.getLogger("bpmf.api")
Id = Union[int, str]
StrategyName = Literal["greedy", "thompson", "periodic", "auto"]


# --------------------------------------------------------------------------- schemas
class RatingIn(BaseModel):
    item: Id
    rating: float = Field(ge=1, le=5)


class PairIn(BaseModel):
    user: Id
    item: Id


class PredictRequest(BaseModel):
    pairs: list[PairIn] = Field(min_length=1, max_length=1000)
    level: float = Field(0.9, gt=0, lt=1, description="credible-interval level")


class _RecBase(BaseModel):
    k: int = Field(10, ge=1, le=50)
    strategy: Optional[StrategyName] = Field(None, description="requested strategy; the server may serve another (see `reason`)")
    user_key: Optional[str] = Field(None, max_length=128, description="stable key for A/B assignment of anonymous users")
    round: int = Field(0, ge=0, description="refresh counter; periodic exploration runs when round % explore_every == 0")
    explore_slots: Optional[int] = Field(None, ge=0, le=20)
    explore_every: Optional[int] = Field(None, ge=1, le=100)
    seed: Optional[int] = Field(None, description="makes the list reproducible")
    exclude_rated: bool = True
    risk_aversion: float = Field(0.0, ge=0, le=5, description="greedy only: rank by mean - c*std")


class RecommendRequest(_RecBase):
    user: Optional[Id] = Field(None, description="a trained user id")
    ratings: Optional[list[RatingIn]] = Field(None, max_length=500, description="ratings of a new user ([] = brand-new account)")
    exclude_seen: Optional[bool] = Field(None, description="alias of exclude_rated")

    @model_validator(mode="after")
    def _one_of(self):
        if (self.user is None) == (self.ratings is None):
            raise ValueError("provide exactly one of `user` or `ratings`")
        return self


class ColdStartRequest(_RecBase):
    ratings: list[RatingIn] = Field(max_length=500)


class FeedbackRequest(BaseModel):
    user: Id
    item: Id
    event: Literal["impression", "click", "rating", "skip"]
    rating: Optional[float] = Field(None, ge=1, le=5)
    strategy: Optional[str] = Field(None, max_length=32)
    explore: Optional[bool] = None
    slot: Optional[int] = Field(None, ge=0, le=100)
    request_id: Optional[str] = Field(None, max_length=64)

    @model_validator(mode="after")
    def _rating_needed(self):
        if self.event == "rating" and self.rating is None:
            raise ValueError("`rating` is required when event == 'rating'")
        return self


class UserCreate(BaseModel):
    label: Optional[str] = Field(None, max_length=128)


class StoredRating(BaseModel):
    item: Id
    rating: float = Field(ge=1, le=5)


class StrategyUpdate(BaseModel):
    exploration_enabled: Optional[bool] = None
    thompson_enabled: Optional[bool] = None
    periodic_enabled: Optional[bool] = None
    active_strategy: Optional[Literal["greedy", "thompson", "periodic"]] = None
    allow_request_override: Optional[bool] = None
    ab_mode: Optional[bool] = None


class ReloadRequest(BaseModel):
    model_dir: Optional[str] = None


class ItemOut(BaseModel):
    item: Id
    title: Optional[str] = None
    genres: list[str] = []
    rank: int
    predicted_rating: float
    score: float = Field(description="value the list was ranked by (sampled score for Thompson)")
    std: float = Field(description="posterior std of the predicted rating (model uncertainty)")
    explore: bool = Field(description="True if this slot is an exploration pick")
    slot: int


class RecommendOut(BaseModel):
    request_id: str
    user: Optional[Id] = None
    n_ratings: int
    stage: Literal["cold", "warming", "warm"]
    strategy_requested: Optional[str] = None
    strategy_served: Literal["greedy", "thompson", "periodic"]
    reason: str
    exploration_enabled: bool
    explore_active: bool
    model_version: Optional[str] = None
    ignored_items: list[Id] = []
    items: list[ItemOut]


class ApiError(Exception):
    def __init__(self, status, code, message):
        self.status, self.code, self.message = status, code, message


def _err(status, code, message, details=None):
    body = {"error": {"code": code, "message": message}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(body, status_code=status)


# --------------------------------------------------------------------------- app factory
def create_app(model_dir=None, model: Optional[BPMFRecommender] = None, settings: Optional[Settings] = None,
               catalog: Optional[Catalog] = None, store: Optional[Store] = None) -> FastAPI:
    st = settings or Settings.from_env()
    logging.basicConfig(level=getattr(logging, st.log_level, logging.INFO))

    @asynccontextmanager
    async def lifespan(app):
        s = app.state
        if s.store is None and st.feedback_db:
            s.store = Store(st.feedback_db)
        if s.service is None:
            d = model_dir or st.model_dir
            if d and os.path.isdir(d):
                cat = catalog or Catalog.load(st.catalog_path)
                s.service = RecommenderService(BPMFRecommender.load(d), st, cat)
                log.info("loaded model %s (%d catalog items)", s.service.model.version_, len(s.service.catalog))
            else:
                log.warning("no model found at %s", d)
        yield

    app = FastAPI(title="BPMF recommender", version="2.0.0", lifespan=lifespan,
                  description="Bayesian PMF recommender with optional exploration strategies (Thompson sampling, "
                              "periodic high-uncertainty slots). See API_GUIDE.md.")
    app.state.settings, app.state.store = st, store
    app.state.service = RecommenderService(model, st, catalog) if model is not None else None
    app.add_middleware(CORSMiddleware, allow_origins=st.cors_origins, allow_methods=["*"], allow_headers=["*"],
                       allow_credentials=False)

    # ---- errors / logging
    @app.exception_handler(ApiError)
    async def _api_error(request, exc):
        return _err(exc.status, exc.code, exc.message)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request, exc):
        return _err(exc.status_code, f"http_{exc.status_code}", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request, exc):
        return _err(422, "validation_error", "invalid request",
                    json.loads(json.dumps(exc.errors(), default=str)))

    @app.middleware("http")
    async def _log(request: Request, call_next):
        t0 = time.perf_counter()
        resp = await call_next(request)
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, resp.status_code,
                 1000 * (time.perf_counter() - t0))
        return resp

    # ---- dependencies
    def need_service() -> RecommenderService:
        if app.state.service is None:
            raise ApiError(503, "model_not_loaded", "model not loaded (set BPMF_MODEL_DIR)")
        return app.state.service

    def auth(x_api_key: Optional[str] = Header(None)):
        if st.api_key and not hmac.compare_digest(x_api_key or "", st.api_key):
            raise ApiError(401, "unauthorized", "missing or invalid X-API-Key")

    def admin(x_api_key: Optional[str] = Header(None)):
        if not st.api_key:
            raise ApiError(403, "admin_disabled", "admin endpoints are disabled until API_KEY is set")
        auth(x_api_key)

    def need_store() -> Store:
        if not st.enable_user_store or app.state.store is None:
            raise ApiError(404, "user_store_disabled", "stored users are disabled")
        return app.state.store

    def run_recommend(svc, **kw):
        try:
            return svc.recommend(**kw)
        except KeyError as e:
            raise ApiError(404, "unknown_user", str(e))

    # ---- endpoints
    @app.get("/health")
    def health():
        svc = app.state.service
        return {"status": "ok" if svc else "no_model", "model": svc.model.summary() if svc else None,
                "exploration_enabled": st.exploration_enabled}

    @app.get("/config", dependencies=[Depends(auth)])
    def config():
        return {"settings": st.public(), "strategies_available": available(st), "strategies_known": list(STRATEGIES)}

    @app.post("/predict", dependencies=[Depends(auth)])
    def predict(req: PredictRequest):
        svc = need_service()
        users, items = [p.user for p in req.pairs], [p.item for p in req.pairs]
        try:
            mean, std = svc.model.predict(users, items, return_std=True)
            lo, hi = svc.model.predict_interval(users, items, level=req.level)
        except KeyError as e:
            raise ApiError(404, "unknown_id", str(e))
        return {"level": req.level, "predictions": [
            {"user": u, "item": i, **svc.catalog.info(i), "rating": float(a), "std": float(sd),
             "lower": float(np.clip(l, 1, 5)), "upper": float(np.clip(h, 1, 5))}
            for u, i, a, sd, l, h in zip(users, items, mean, std, lo, hi)]}

    @app.post("/recommend", response_model=RecommendOut, dependencies=[Depends(auth)])
    def recommend(req: RecommendRequest):
        svc = need_service()
        excl = req.exclude_rated if req.exclude_seen is None else req.exclude_seen
        return run_recommend(
            svc, user=req.user, ratings=None if req.ratings is None else [(r.item, r.rating) for r in req.ratings],
            k=req.k, strategy=req.strategy, user_key=req.user_key, round_=req.round,
            explore_slots=req.explore_slots, explore_every=req.explore_every, seed=req.seed,
            exclude_rated=excl, risk_aversion=req.risk_aversion)

    @app.post("/recommend_cold_start", response_model=RecommendOut, dependencies=[Depends(auth)])
    def recommend_cold_start(req: ColdStartRequest):
        svc = need_service()
        return run_recommend(
            svc, ratings=[(r.item, r.rating) for r in req.ratings], k=req.k, strategy=req.strategy,
            user_key=req.user_key, round_=req.round, explore_slots=req.explore_slots,
            explore_every=req.explore_every, seed=req.seed, exclude_rated=req.exclude_rated,
            risk_aversion=req.risk_aversion)

    @app.get("/onboarding/items", dependencies=[Depends(auth)])
    def onboarding(n: int = Query(10, ge=1, le=30)):
        return {"items": need_service().onboarding_items(n)}

    @app.post("/feedback", dependencies=[Depends(auth)])
    def feedback(req: FeedbackRequest):
        store = need_store()
        store.log_feedback(req.user, req.item, req.event, req.rating, req.strategy, req.explore, req.slot, req.request_id)
        if req.event == "rating" and isinstance(req.user, int) and store.user_exists(req.user):
            store.upsert_rating(req.user, req.item, req.rating)
        return {"status": "ok"}

    # ---- stored users
    @app.post("/users", status_code=201, dependencies=[Depends(auth)])
    def create_user(req: UserCreate):
        return {"user": need_store().create_user(req.label)}

    @app.post("/users/{user_id}/ratings", dependencies=[Depends(auth)])
    def add_rating(user_id: int, req: StoredRating):
        store, svc = need_store(), need_service()
        if not store.user_exists(user_id):
            raise ApiError(404, "unknown_user", f"user {user_id} does not exist")
        if req.item not in svc.model.item_map_._index:
            raise ApiError(404, "unknown_item", f"item {req.item!r} is not known to the model")
        store.upsert_rating(user_id, req.item, req.rating)
        return {"status": "ok", "n_ratings": len(store.ratings(user_id))}

    @app.get("/users/{user_id}/recommendations", response_model=RecommendOut, dependencies=[Depends(auth)])
    def user_recommendations(user_id: int, k: int = Query(10, ge=1, le=50), strategy: Optional[StrategyName] = None,
                             round: int = Query(0, ge=0), explore_slots: Optional[int] = Query(None, ge=0, le=20),
                             explore_every: Optional[int] = Query(None, ge=1, le=100),
                             seed: Optional[int] = None):
        store, svc = need_store(), need_service()
        if not store.user_exists(user_id):
            raise ApiError(404, "unknown_user", f"user {user_id} does not exist")
        out = run_recommend(svc, ratings=store.ratings(user_id), k=k, strategy=strategy, user_key=str(user_id),
                            round_=round, explore_slots=explore_slots, explore_every=explore_every, seed=seed)
        out["user"] = user_id
        return out

    # ---- admin
    @app.post("/admin/strategies", dependencies=[Depends(admin)])
    def set_strategies(req: StrategyUpdate):
        for k, v in req.model_dump(exclude_none=True).items():
            setattr(st, k, v)
        st.validate()
        return {"settings": st.public(), "strategies_available": available(st)}

    @app.post("/admin/reload", dependencies=[Depends(admin)])
    def reload_model(req: ReloadRequest):
        d = req.model_dir or st.model_dir
        if not os.path.isdir(d):
            raise ApiError(404, "model_not_found", f"{d} is not a model directory")
        new = BPMFRecommender.load(d)
        svc = app.state.service
        if svc is None:
            app.state.service = RecommenderService(new, st, catalog or Catalog.load(st.catalog_path))
        else:
            svc.set_model(new)
        return {"status": "ok", "model": new.summary()}

    return app


app = create_app()
