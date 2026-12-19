$env:BPMF_MODEL_DIR="models/v1-slim"
$env:CATALOG_PATH="u.item"
$env:EXPLORATION_ENABLED="true"
$env:STRATEGY_THOMPSON_ENABLED="true"
$env:STRATEGY_PERIODIC_ENABLED="true"
$env:AB_MODE="false"
$env:ALLOW_REQUEST_OVERRIDE="false"
$env:ACTIVE_STRATEGY="thompson"
python -m uvicorn bpmf.serve:app --port 8001
