# BPMF Recommender API - guide for the frontend developer

Base URL `http://localhost:8000` - interactive docs `/docs` - machine-readable spec `openapi.json` (also at `/openapi.json`).
All errors share one shape: `{"error": {"code": "unknown_user", "message": "...", "details": [...]}}`.
If the server has `API_KEY` set, send header `X-API-Key: <key>` on every call except `/health`.

## Concepts
- **User types.** *Trained user*: an id from the training data (`{"user": 17}`). *New user*: no account in the model; send
  their ratings with each request (`{"ratings": [{"item": 50, "rating": 5}]}`), `[]` for a brand-new account. *Stored user*:
  `POST /users` creates an app account (id >= 1,000,000); ratings are saved server-side.
- **Cold-user adaptation.** The model is not retrained per user. For every request the user's taste vector is recomputed exactly
  from their ratings (item parameters stay fixed). With 0 ratings the list leans popular (fades out after 5 ratings); each rating
  sharpens it. `stage` tells you where the user is: `cold` (<3 ratings), `warming` (3-9), `warm` (>=10) - use it for "learning your taste" UI.
- **Uncertainty.** Every item has `std`: posterior standard deviation of its predicted rating (model uncertainty, in stars).
  Larger = the model is less sure. It generally shrinks as a user rates more, but not strictly on every request.
- **Strategies** (`strategy_served` tells you which ran):
  - `greedy` - best predicted items, no exploration.
  - `thompson` - ranks by one random plausible version of the user's taste; uncertain items sometimes rise. Items that would not be in
    the greedy list are flagged `explore: true`. Different every call unless `seed` is given.
  - `periodic` - `k - explore_slots` best items plus `explore_slots` (default 2) items that are highly rated on average but have the
    largest `std`, placed last and flagged `explore: true`. With `explore_every: N` and a `round` counter, exploration slots appear only
    when `round % N == 0` (otherwise the list is greedy and `explore_active` is false).
- **Switches (server side, see `.env.example`).** Master switch `EXPLORATION_ENABLED`; per strategy `STRATEGY_THOMPSON_ENABLED`,
  `STRATEGY_PERIODIC_ENABLED`; one default `ACTIVE_STRATEGY`. Greedy cannot be disabled. A request's `strategy` is honoured only if
  `ALLOW_REQUEST_OVERRIDE=true`; otherwise the active one is served. A disabled or not-allowed strategy is replaced by greedy (or the
  active one) and the response says so: `strategy_requested`, `strategy_served`, `reason`
  (`requested | active_strategy | ab_assignment | override_not_allowed | exploration_disabled | thompson_disabled | periodic_disabled`).
  `GET /config` shows what is currently available. With `AB_MODE=true` and no explicit strategy, the user (`user`, or `user_key` for
  anonymous users) is assigned to one enabled arm deterministically.

## Endpoints
| Method / path | Purpose |
|---|---|
| `GET /health` | status, model version/size, convergence numbers (no key needed) |
| `GET /config` | current switches, available strategies |
| `POST /recommend` | list for a trained user (`user`) or a new user (`ratings`) |
| `POST /recommend_cold_start` | same, `ratings` required (may be empty) |
| `GET /onboarding/items?n=10` | popular, varied, informative movies to ask a new user to rate |
| `POST /predict` | predicted rating + std + credible interval for (user, item) pairs |
| `POST /users`, `POST /users/{id}/ratings`, `GET /users/{id}/recommendations` | stored-user mode |
| `POST /feedback` | log impression / click / rating / skip with the strategy and explore flag |
| `POST /admin/strategies`, `POST /admin/reload` | change switches at runtime / load a new model (need `API_KEY`) |

## Examples
New account, nothing known yet (Thompson requested, allowed by the server):
```
POST /recommend
{"ratings": [], "k": 5, "strategy": "thompson", "user_key": "anon-42"}
```
Response (shortened):
```
{"request_id": "9f3c...", "user": null, "n_ratings": 0, "stage": "cold",
 "strategy_requested": "thompson", "strategy_served": "thompson", "reason": "requested",
 "exploration_enabled": true, "explore_active": true, "model_version": "v1", "ignored_items": [],
 "items": [{"item": 318, "title": "Schindler's List (1993)", "genres": ["Drama","War"], "rank": 0,
            "predicted_rating": 4.1, "score": 4.3, "std": 0.62, "explore": false, "slot": 0}, ...]}
```
After the user rates two movies, send them again (stateless) - or use stored mode:
```
POST /recommend  {"ratings": [{"item": 50, "rating": 5}, {"item": 181, "rating": 4}], "k": 10}
```
Report what the user did with a shown item (needed to compare strategies later):
```
POST /feedback  {"user": 1000001, "item": 318, "event": "click", "strategy": "thompson", "explore": false, "request_id": "9f3c..."}
```
`event: "rating"` requires `rating` (1-5); for stored users it is also saved as a rating.

## Suggested UI flow
1. New visitor -> `GET /onboarding/items` -> show 10 movies to rate (optional but speeds learning).
2. After every rating -> `POST /recommend` with all ratings so far (or the stored-user endpoints). Show `stage`.
3. Render `explore: true` items differently if you like (e.g. a "Something different" badge); `std` can drive a confidence hint.
4. Send `impression`/`click`/`rating` feedback with the `strategy_served` and `explore` values you received.
5. Increment `round` on each refresh if you use periodic exploration with `explore_every > 1`.

## Limits to know
- Only movies present in the trained model can be recommended or rated (`ignored_items` lists unknown ones). New movies need a retrain.
- Responses are personalised from ratings only (no content features); the first lists for a brand-new user are mostly popularity-based.
- Offline tests show BPMF predicts ratings well and its uncertainty is informative, but a plain popularity list can beat it on
  top-K hit metrics. Whether exploration helps must be measured with real feedback or the offline simulation.
