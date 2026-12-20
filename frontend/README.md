# Uncertainty-Aware Movie Recommendation - Frontend

React + Vite + TypeScript + Tailwind + Lucide. Talks to the existing FastAPI backend (`bpmf_project`); the backend is unchanged.

## Run (two terminals)
**Backend** (from `bpmf_project/`, with your trained model in `models/current`):
```
BPMF_MODEL_DIR=models/current CATALOG_PATH=u.item uvicorn bpmf.serve:app --port 8000
```
(Windows: use your `run_greedy.ps1` / `run_thompson.ps1` / `run_periodic.ps1`.) Use `ACTIVE_STRATEGY=thompson` or `periodic` to see "Something different" explore badges.

**Frontend** (from `frontend/`):
```
cp .env.example .env      # VITE_API_URL=http://localhost:8000
npm install
npm run dev               # http://localhost:3000
```
Port 3000 is used on purpose: it is the backend's default `CORS_ORIGINS`, so **no backend change is needed**. For another origin, set `CORS_ORIGINS` on the backend.

## How it works
- **Browse** uses `public/catalog.json`, generated from `u.item` + `u.data` (average rating, count) + the poster CSV, matched by **MovieLens movie id**. Rebuild: `python scripts/build_catalog.py ../bpmf_project/u.item ../bpmf_project/u.data movie_poster.csv` (CSV from github.com/babu-thomas/movielens-posters). The backend has no "list all movies" endpoint, hence this file.
- **Rating a star** -> `POST /feedback` (`event: "rating"`, with `strategy`, `explore`, `slot`, `request_id` from the list shown) -> `POST /recommend` with all ratings (stateless new-user mode, `user_key`, `round`) -> list refreshes, no reload. Ratings and an anonymous `user_key` live in the browser's localStorage.
- **Uncertainty**: the card shows the backend's `std` in stars. The backend defines no thresholds, so Low/Medium/High is *relative to the current list* (terciles of the returned `std` values) and labelled as such.
- Missing posters (91 movies have none in the source) and broken image links fall back to a styled placeholder.
- No secrets: the frontend has none. If you set `API_KEY` on the server, put a proxy in front rather than a key in browser code.

## Attribution
Poster links: babu-thomas/movielens-posters (MIT, (c) 2018 Babu Thomas), scraped from IMDb. MovieLens 100K: GroupLens.
