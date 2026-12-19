# BPMF recommender - Bayesian PMF (Gibbs sampling) with exploration strategies and a FastAPI service

Implements Salakhutdinov & Mnih (ICML 2008), an optional biased extension, an evaluation harness
(RMSE, MAE, Precision@K, NDCG@K, Hit@K, coverage, NLL, R-hat/ESS) and a deployable API with
Thompson sampling / periodic high-uncertainty slots, each switchable on the server.

## Install
```bash
pip install -e ".[serve,dev]"     # numpy, scipy, pandas + fastapi, uvicorn, pytest, httpx
pytest                            # 65 tests
```

## 1. Evaluate (MovieLens 100K)
```bash
python -m bpmf.evaluate --data u.data --models all --chains 3 --jobs 3 --seeds 1 2 3
python -m bpmf.evaluate --synthetic --quick       # smoke test, no dataset needed
```
Outputs `results/results.md|json`. Protocol: seeded per-user 80/10/10 split; relevant = held-out rating >= 4 (evaluation only);
candidates exclude train+val items; users with no relevant item are skipped. Metrics: RMSE, MAE, P@/NDCG@/Hit@ {5,10},
90% interval coverage, NLL, RMSE by predictive-std quartile, R-hat/ESS, ranking by `mean - c*std`.

## 2. Train the model you will deploy (fit on ALL ratings)
```bash
python -m bpmf.train --data u.data --model bias --learn-alpha --burn 500 --samples 500 --chains 3 --jobs 3 --out models/v1
python -m bpmf.slim  --model models/v1 --keep 200 --out models/v1-slim      # optional: ~5x smaller/faster to serve
```
`--model paper` trains the paper-faithful model. Check convergence in `models/v1/meta.json` (`max_rhat`, `min_ess`, `diagnostics`).
Keep whole posterior draws together: slimming never mixes parts of different draws.

## 3. Serve
```bash
BPMF_MODEL_DIR=models/v1 CATALOG_PATH=ml-100k/u.item uvicorn bpmf.serve:app --port 8000     # docs at /docs
cp .env.example .env && docker compose up --build        # Docker (untested in the authoring environment)
```
Read `API_GUIDE.md` (endpoints, response fields, UI flow) and `openapi.json`. All switches are environment variables (`.env.example`):
`EXPLORATION_ENABLED`, `STRATEGY_THOMPSON_ENABLED`, `STRATEGY_PERIODIC_ENABLED`, `ACTIVE_STRATEGY`, `ALLOW_REQUEST_OVERRIDE`, `AB_MODE`;
with `API_KEY` set they can be changed at runtime via `POST /admin/strategies`.

## 4. Operate
```bash
python -m bpmf.export_feedback --db data/app.db --out feedback.csv                          # impressions/clicks/ratings
python -m bpmf.retrain --data u.data --db data/app.db --burn 500 --samples 500 --chains 3 --jobs 3 --out models/v2
curl -X POST localhost:8000/admin/reload -H "X-API-Key: $API_KEY" -H content-type:application/json -d '{"model_dir":"models/v2"}'
```
Retraining merges the original ratings with ratings collected from stored users; they become warm users in the new model.

## Deviations and choices to state in a write-up
| Item | What the code does |
|---|---|
| Eq. 14 scatter | Uses the standard *centred* scatter; the paper's typeset `N*S_bar` is uncentred. |
| Mean-centring | Global mean subtracted (needed since mu0 = 0); not described in this paper. |
| beta0 | Not given in the paper; default 2.0. |
| Initialisation | Ridge ALS (lambda=10) instead of the paper's SGD-trained PMF. |
| Sweep order | U, V, Theta_U, Theta_V (rotation of the paper's cycle); a sample is stored after each full cycle. |
| alpha | Fixed at 2 in `bpmf` (paper). Learned (Gamma prior) only with `--learn-alpha` (extension). |
| Biases (extension) | Sampled with learned shrinkage precisions; (b_u, U_u) drawn jointly (exact blocked Gibbs). |
| Storage | Whole draws stored as float32 for exact Eq. 10, Thompson sampling and cold-user fold-in. |
| Exploration (extension) | Thompson sampling / periodic slots are product features, not part of the paper. |

## Convergence note
Predictions converge quickly, but `||U||`/`||V||` drift slowly in rarely used latent dimensions and can show R-hat > 1.05 even after
hundreds of sweeps. Judge convergence mainly by the `pred(...)` row in the diagnostics; chains started from near-MAP ALS solutions give an
optimistic R-hat.

## Layout
`core.py` samplers + `Posterior` - `bpmf.py` paper model - `bpmf_bias.py` extension - `strategies.py` greedy/Thompson/periodic + switch logic -
`config.py` settings - `service.py` recommendation orchestration - `serve.py` API - `store.py` SQLite (users, feedback) - `catalog.py` titles -
`model.py` wrapper - `metrics.py`, `diagnostics.py`, `data.py` - CLIs: `evaluate`, `train`, `slim`, `retrain`, `export_feedback`, `export_openapi` - `als.py` (yours, unchanged).
