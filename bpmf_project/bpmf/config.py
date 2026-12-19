"""Runtime settings (environment variables) incl. the exploration / per-strategy switches."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

STRATEGIES = ("greedy", "thompson", "periodic")
_TRUE = {"1", "true", "yes", "on", "y"}


def _bool(v, default):
    return default if v is None else str(v).strip().lower() in _TRUE


@dataclass
class Settings:
    # --- exploration switches -------------------------------------------------
    exploration_enabled: bool = True        # master switch: False -> everything is served greedily
    thompson_enabled: bool = True           # allow / block Thompson sampling
    periodic_enabled: bool = True           # allow / block periodic high-uncertainty slots
    active_strategy: str = "greedy"         # the ONE strategy served by default (greedy is always allowed)
    allow_request_override: bool = False    # may a request pick any enabled strategy itself?
    ab_mode: bool = False                   # assign each user to an enabled arm by hashing their key
    ab_salt: str = "bpmf"
    # --- strategy parameters --------------------------------------------------
    explore_slots: int = 2                  # periodic: exploration slots per list
    explore_every: int = 1                  # periodic: explore on every Nth round (round % N == 0)
    max_explore_slots: int = 5              # cap on what a request may ask for
    candidate_pool: int = 200               # periodic: slots are drawn from the top-N items by mean
    max_draws: int = 200                    # posterior draws used per request
    # --- cold-user adaptation ---------------------------------------------------
    cold_pop_weight: float = 1.0            # popularity blend for users with few ratings (0 disables)
    cold_until: int = 5                     # blend fades out linearly and is 0 at this many ratings
    stage_warming_at: int = 3               # n_ratings >= this -> "warming"
    stage_warm_at: int = 10                 # n_ratings >= this -> "warm"
    # --- operations -------------------------------------------------------------
    model_dir: str = "models/current"
    catalog_path: str = ""                  # MovieLens u.item or a csv with item,title,genres
    feedback_db: str = "data/app.db"
    enable_user_store: bool = True
    cors_origins: list = field(default_factory=lambda: ["*"])
    api_key: str = ""                       # empty -> API open; admin endpoints stay disabled
    log_level: str = "INFO"

    def validate(self):
        if self.active_strategy not in STRATEGIES:
            raise ValueError(f"ACTIVE_STRATEGY must be one of {STRATEGIES}, got {self.active_strategy!r}")
        for name in ("explore_slots", "explore_every", "max_explore_slots", "candidate_pool", "max_draws"):
            if getattr(self, name) < (1 if name in ("explore_every", "candidate_pool", "max_draws") else 0):
                raise ValueError(f"{name} out of range")
        return self

    @classmethod
    def from_env(cls, env=None):
        e = os.environ if env is None else env
        g = lambda k: e.get(k)
        d = cls()
        origins = g("CORS_ORIGINS")
        s = cls(
            exploration_enabled=_bool(g("EXPLORATION_ENABLED"), d.exploration_enabled),
            thompson_enabled=_bool(g("STRATEGY_THOMPSON_ENABLED"), d.thompson_enabled),
            periodic_enabled=_bool(g("STRATEGY_PERIODIC_ENABLED"), d.periodic_enabled),
            active_strategy=(g("ACTIVE_STRATEGY") or d.active_strategy).strip().lower(),
            allow_request_override=_bool(g("ALLOW_REQUEST_OVERRIDE"), d.allow_request_override),
            ab_mode=_bool(g("AB_MODE"), d.ab_mode),
            ab_salt=g("AB_SALT") or d.ab_salt,
            explore_slots=int(g("EXPLORE_SLOTS") or d.explore_slots),
            explore_every=int(g("EXPLORE_EVERY") or d.explore_every),
            max_explore_slots=int(g("MAX_EXPLORE_SLOTS") or d.max_explore_slots),
            candidate_pool=int(g("CANDIDATE_POOL") or d.candidate_pool),
            max_draws=int(g("MAX_DRAWS") or d.max_draws),
            cold_pop_weight=float(g("COLD_POP_WEIGHT") or d.cold_pop_weight),
            cold_until=int(g("COLD_UNTIL") or d.cold_until),
            stage_warming_at=int(g("STAGE_WARMING_AT") or d.stage_warming_at),
            stage_warm_at=int(g("STAGE_WARM_AT") or d.stage_warm_at),
            model_dir=g("BPMF_MODEL_DIR") or d.model_dir,
            catalog_path=g("CATALOG_PATH") or d.catalog_path,
            feedback_db=g("FEEDBACK_DB") or d.feedback_db,
            enable_user_store=_bool(g("ENABLE_USER_STORE"), d.enable_user_store),
            cors_origins=[o.strip() for o in origins.split(",") if o.strip()] if origins else d.cors_origins,
            api_key=g("API_KEY") or "",
            log_level=(g("LOG_LEVEL") or d.log_level).upper(),
        )
        return s.validate()

    def public(self):
        """Settings safe to show to clients (no secrets, no paths)."""
        d = asdict(self)
        for k in ("api_key", "model_dir", "catalog_path", "feedback_db", "log_level", "ab_salt"):
            d.pop(k, None)
        return d
