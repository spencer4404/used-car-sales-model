# CLAUDE.md

Used-car price estimator: a scikit-learn model behind a FastAPI service, with a static HTML/JS frontend.
Live at https://carprices.siannantuono.com. A V2 model trained on recent listings is in progress (see `PLAN.md`).

## Layout

- `frontend/` — **the deployed UI** (Vercel; `vercel.json` routes `/` → `frontend/index.html`). Plain HTML/CSS/JS, no build step.
- `docs/` — stale copy of an older frontend (GitHub Pages era). Not deployed; don't edit unless asked.
- `index.html` (root) — legacy redirect to the old Vercel URL. Not used by the current deploy.
- `backend/api.py` — FastAPI app: `POST /predict`, `GET /health`. Loads `modelv1.joblib`, logs every request + prediction to Postgres.
- `backend/car_price_model.py` — V2 training script (`# %%` cells, also runnable as a script). Reads `vehicles.csv`, cleans +
  dedupes, group-split by car (VIN / make-model-year-odometer) so reposts can't leak, prints metrics by segment, writes
  `backend/modelv2_<kind>.joblib` + `.json` sidecar (features, smear, metrics). Run:
  `.venv/Scripts/python.exe backend/car_price_model.py` (HistGradientBoosting, default) or `... rf` (v1-style baseline).
- `backend/features.py` — the single place raw text becomes model inputs (make aliases, model/trim split, `truck`→`pickup`,
  `unknown` fill). Training uses `build_row()`; `api.py` must call the same function so user input is encoded identically.
- `backend/db/create_tables.sql` — `user_input_data` and `predictions` tables.
- `model-versions/modelv1.py`, `modelv2.py` — frozen snapshots of past training scripts. `modelv1.py` produced the model in production.
- `data/validate_listings.py` — validates hand-collected listing CSVs against the listing schema.
- `training-data/` — raw datasets. **Gitignored** (`*.csv`, `*.joblib` are ignored repo-wide). Never commit data or model files.

## Deployment

- **Frontend**: Vercel serves `frontend/`. Vercel Web Analytics script is injected only off-localhost.
- **Backend**: Fly.io app `car-price-model` (`backend/fly.toml`), https://car-price-model.fly.dev. Machines auto-stop when idle,
  so the first request after idle is slow (cold start). Deploy from `backend/` with `fly deploy`.
- `backend/Dockerfile` copies `api.py` and `modelv1.joblib` — the joblib must exist in `backend/` locally at deploy time (it is not in git).
- `DATABASE_URL` env var (Fly secret) is required; `api.py` raises at import if it's missing, so the API can't start locally without it.
- The frontend always calls the deployed Fly URL (hardcoded in `frontend/app.js`), even when run locally. Point it at
  `http://localhost:8000/predict` temporarily to test local backend changes.

## Serving contract (keep training and serving in sync)

The production model (`modelv1.joblib`) is a sklearn `Pipeline` (OneHotEncoder + RandomForest on log price) expecting exactly:

- categorical: `manufacturer, model, trim, condition, fuel, drive, type, paint_color, state`
- numeric: `age, odometer, lat, long`

`api.py` lowercases categoricals, maps empty trim → `"unknown"`, predicts log price, then applies `np.exp(pred) * SMEAR`
(`SMEAR` is hardcoded per model — recompute it when retraining). The frontend computes `age = currentYear - year` and
hardcodes `lat: 42.0, long: -71.0` for every request.

When the feature set changes, update together: the training script, `CarInput` + the row built in `api.py`, the `SMEAR`
constant, the `model_version` string logged to the DB, `frontend/app.js` payload/inputs, and `create_tables.sql` if new
inputs should be logged. A model trained on columns the API doesn't send fails at predict time (v2 had this mismatch — see `PLAN.md`).

## Data

- `training-data/vehicles.csv` — Kaggle `austinreese/craigslist-carstrucks-data` **version 11** (downloaded 2026-11-16 via
  kagglehub; cache at `~/.cache/kagglehub/datasets/austinreese/craigslist-carstrucks-data/versions/11/`). ~1.2 GB,
  295,451 Craigslist listings posted 2026-09-30 → 2026-11-03, 41 columns (adds `seller_type`, `title_status`,
  `transmission`, `VIN`, `posting_date`, `monthly_payment`, … vs. the 2020 version v1 trained on). Heavy reposting:
  ~105k rows duplicate another on make/model/year/odometer/price. Load with `usecols=` — reading all columns is slow.
- **`vehicles.csv` is the only training source for V2.** The older files (`car_price_training.csv` v2 merge, `cars.csv`,
  `car_prices.csv` wholesale auctions, hand-collected Civic listings) were deleted on 2026-12-04 to avoid confusion.
  `PLAN.md` and `backend/car_price_model.py` still reference them and predate this decision.
- Coverage after a first-pass clean (price $1k–150k, VIN/feature-key dedupe): ~161.7k unique cars; every model year
  1995–2025 has 500+ rows (2005–2024: 3k–11k each); 42 makes; all 50 states + DC (WY smallest at ~70).
- `data/validate_listings.py` belongs to the abandoned hand-collection workflow; its default input file no longer exists.

## Conventions

- Categoricals are stored lowercase and stripped; `"truck"` is normalized to `"pickup"`; missing trim is `"unknown"`.
- Target is **asking price**, trained on `log(price)` with a smearing correction.
- Report MAE **and** median absolute % error; v1 baseline MAE $2,183, v2 median error 10.67% (both on random splits that
  leak reposts — not trustworthy as comparisons).

## Environment

- Windows dev machine: Python 3.11 venv at `.venv/` (pandas 3.1, scikit-learn 1.6.1). Run scripts with `.venv/Scripts/python.exe`.
  Scripts must use repo-relative paths (older scripts contain the author's macOS absolute paths — replace, don't copy).
- `backend/requirements.txt` pins `scikit-learn==1.6.1`; a model must be trained with the same sklearn version that serves it.
- Kaggle credentials live in `~/.kaggle/credentials.json` (never print or commit them).
- Frontend dev server: `npm run dev` (live-server on :5173).

## Frontend design

`frontend/` matches the design system of the author's site (repo at `../my-website`, `style.css`): forest/sage/clay/cream
palette, Fraunces for display type, Public Sans for text. Reuse its CSS variables rather than inventing new colors. The
CarPrices preview card on `../my-website` (`js/views/home.js`, `.mock-*` styles) mirrors this UI — keep them in step.
