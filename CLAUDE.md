# CLAUDE.md

Used-car price estimator: a scikit-learn model behind a FastAPI service, with a static HTML/JS frontend.
Live at https://carprices.siannantuono.com. The product prices cars for **private sellers** (asking price).

## Layout

- `frontend/` — **the deployed UI** (Vercel; `vercel.json` routes `/` → `frontend/index.html`). Plain HTML/CSS/JS, no build step.
- `index.html` (root) — redirect to carprices.siannantuono.com. Not used by Vercel, but GitHub Pages is still enabled on
  this repo and serves it at spencer4404.github.io/used-car-sales-model, so old links keep working. Keep it.
- `backend/api.py` — FastAPI app: `POST /predict`, `GET /health`. Loads `modelv2.joblib` + `modelv2.json`, logs every
  request + prediction to Postgres when `DATABASE_URL` is set.
- `backend/features.py` — the single place raw text becomes model inputs (make aliases, model/trim split, `f-150`→`f150`,
  `truck`→`pickup`, `unknown` fill). Training and `api.py` both call `build_row()`, so user input is encoded exactly like
  training data. Also holds the feature list and `MIN_MODEL_YEAR`.
- `backend/car_price_model.py` — V2 training script (`# %%` cells, also runnable as a script). Writes
  `backend/modelv2.joblib` (gitignored) + `backend/modelv2.json` (committed: features, smear, version, metrics, price range) + `backend/listing_counts.json`.
- `backend/db/create_tables.sql` — `user_input_data` and `predictions` tables.
- `model-versions/` — frozen snapshots of each shipped model's training script (`modelv1.py` = old RandomForest on 2020
  data; `modelv2.py` = copy of `backend/car_price_model.py` for v2, refreshed 2026-12-05 for the range/listings/names
  outputs). Don't edit; snapshot again for v3.
- `model-synthetic.ipynb` — separate synthetic-data modeling notebook (portfolio piece, unrelated to the app).
- `training-data/` — raw datasets. **Gitignored** (`*.csv`, `*.joblib` are ignored repo-wide). Never commit data or model files.

## Training (V2)

`.venv/Scripts/python.exe backend/car_price_model.py` (~10 s fit, writes `modelv2.joblib`/`.json`, overwriting them).

- Cleaning: price $1k–$150k; model year ≥ 2000; clean/lien titles only; no motorcycles; sane odometer; reposts deduped
  (VIN, else make/model/year/odometer/price); bait/outlier prices removed (outside 0.35×–3× the make+model+year median).
- Model: HistGradientBoosting on `log(price)`; low-cardinality categoricals ordinal-encoded (native categorical splits),
  `make_model` / `make_model_trim` target-encoded; `seller_type` is a feature and serving always sends `"owner"`.
- Split: each car is assigned to train/test by a stable hash of its identity (VIN, else make/model/year/odometer), so
  reposts can't leak and retrains are scored on the same cars.
- Result (2026-12-04): median abs % error 14.7%, MAE $2,749 on 27,409 test cars; private-seller listings 18.3%,
  dealer 13.1%. Weakest: cars under $5k (~24%) and 20+ years old (~23%). Full breakdown in `modelv2.json`.
- Odometer has a monotonic constraint (price can only fall as miles rise): costs ~0.3 pt overall vs. unconstrained
  (14.4%) but fixes low-mileage cars pricing below higher-mileage ones. Constraining age too cost ~0.7 pt; rejected.
- To experiment, change settings and compare against the metrics in the committed `modelv2.json` (git history keeps
  previous runs). The old v1 MAE $2,183 / v2 10.67% figures came from leaky random splits — not comparable.

## Serving contract (keep training and serving in sync)

- `api.py` builds the input row with `features.build_row(...)`, selects `META["features"]`, predicts log price, and
  returns `exp(pred) * META["smear"]`. Model version logged to the DB comes from `META["model_version"]`.
- Response also has `plus_minus` (dollars, nearest $100): the half-width of the typical price range, shown as
  "$12,137 ± $2,800". It's looked up in `META["price_range"]`, a table of 70th-percentile errors by age × predicted price,
  computed by the training script on **private-seller** test cars (sparse cells fall back to the age row). Held-out
  coverage ≈ 70%. The frontend hides the ± when the field is missing.
- Response also has `similar_listings`: training listings of the same `make_model` within ±2 model years, from
  `backend/listing_counts.json` (written by the training script, committed, copied into the Docker image). The page shows
  "Based on N similar listings", or a "rough guide" warning below 10 (where error clearly jumps: private-seller median
  ~25–30% vs ~16–20%). 0 usually means a misspelled or unseen model.
- Make/model autocomplete: the training script also writes `frontend/car_names.json` (committed, served by Vercel):
  each make's models with 10+ listings, most listings first, shown in their most common listing spelling, tidied
  ("F-150", "CR-V", "328i"). Every shown name is checked to map back through `build_row` to the same `make_model`.
  Suggestions only assist; free text still submits. Regenerate it whenever `features.py` normalization changes.
- `CarInput`: `age`, `odometer`, `manufacturer`, `model` required; `trim`, `condition`, `fuel`, `drive`, `type`,
  `paint_color`, `state` optional (blank → `unknown`). `state` is the only location input; v1's `lat`/`long` are gone
  (pydantic ignores them if an old client sends them; the DB columns remain for historical rows and are left NULL).
- Frontend sends lowercase dropdown values; "Not sure" options send `"unknown"`. It computes `age = currentYear - year`
  and restricts the year input to ≥ 2000 (`MIN_MODEL_YEAR`).
- When features change: update `features.py`, retrain, check `api.py`'s `build_row` call, the frontend payload/inputs, and
  `create_tables.sql` if new inputs should be logged.

## Deployment

- **Frontend**: Vercel serves `frontend/`. Vercel Web Analytics script is injected only off-localhost.
- **Backend**: Fly.io app `car-price-model` (`backend/fly.toml`), https://car-price-model.fly.dev. Machines auto-stop when idle,
  so the first request after idle is slow (cold start). Deploy from `backend/` with `fly deploy`.
- `backend/Dockerfile` copies `api.py`, `features.py`, `modelv2.joblib`, `modelv2.json`, `listing_counts.json` — the joblib is not in git, so it
  must be trained locally before deploying.
- `requirements.txt` pins pandas/numpy/scikit-learn to the training venv's versions (the model is a pickle); re-pin if the venv changes.
- `DATABASE_URL` (Fly secret) enables DB logging. Without it the API still runs (logs a warning) — handy locally.
- The frontend always calls the deployed Fly URL (hardcoded in `frontend/app.js`), even when run locally. Point it at
  `http://localhost:8000/predict` temporarily to test local backend changes
  (`cd backend && ../.venv/Scripts/python.exe -m uvicorn api:app --port 8000`).
- **Deploy order matters** when the request shape changes: deploy the backend first, then the frontend.

## Data

- `training-data/vehicles.csv` — Kaggle `austinreese/craigslist-carstrucks-data` **version 11** (downloaded 2026-11-16 via
  kagglehub; cache at `~/.cache/kagglehub/datasets/austinreese/craigslist-carstrucks-data/versions/11/`). ~1.2 GB,
  295,451 Craigslist listings posted 2026-09-30 → 2026-11-03, 41 columns. Heavy reposting (~36% duplicates). Load with
  `usecols=` — reading all columns is slow. **The only training source**; older datasets were deleted 2026-12-04.
- After cleaning: 136,824 unique cars (model years 2000–2027), 42 makes, all 50 states + DC. Per-year counts from a
  looser pre-filter pass: 2005–2024 had 3k–11k cars each, 2000–2004 roughly 1.4k–3k.
- Future (V3): a `data/fetch_listings.py` that downloads a pinned Kaggle version via kagglehub and writes a manifest
  (version, sha256, row count, posting-date range), so new data never needs manual/agentic collection.

## Environment

- Windows dev machine: Python 3.11 venv at `.venv/` (pandas 3.1.1, numpy 2.4.6, scikit-learn 1.6.1). Run scripts with
  `.venv/Scripts/python.exe`. Scripts must use repo-relative paths (older scripts contain the author's macOS paths).
- Kaggle credentials live in `~/.kaggle/credentials.json` (never print or commit them).
- Frontend dev server: `npm run dev` (live-server on :5173).

## Frontend design

`frontend/` matches the design system of the author's site (repo at `../my-website`, `style.css`): forest/sage/clay/cream
palette, Fraunces for display type, Public Sans for text. Reuse its CSS variables rather than inventing new colors. The
CarPrices preview card on `../my-website` (`js/views/home.js`, `.mock-*` styles) mirrors this UI — keep them in step.
