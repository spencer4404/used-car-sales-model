# CarPrices — Used Car Price Estimator

Machine-learning web app that estimates the private-party asking price of a used car.
Live at **https://carprices.siannantuono.com**.

- **Model (v2):** scikit-learn HistGradientBoosting on log price, trained on ~137k deduplicated Craigslist listings
  posted Sep–Nov 2026 (Kaggle `austinreese/craigslist-carstrucks-data` v11). Median error 14.7% on held-out cars.
- **Backend:** FastAPI + Docker on Fly.io; requests and predictions are logged to Postgres.
- **Frontend:** plain HTML/CSS/JavaScript on Vercel.

This repo also includes a Jupyter notebook (`model-synthetic.ipynb`) with a model built around synthetic data. I did this first when I was learning the general flow of training a model.

---

## Tech stack

- Python, pandas, numpy, scikit-learn
- FastAPI, Uvicorn, Docker, Fly.io, PostgreSQL
- HTML, CSS, vanilla JavaScript, Vercel

## Structure

```
backend/
  api.py               FastAPI app (POST /predict, GET /health)
  features.py          input normalization shared by training and the API
  car_price_model.py   training script -> modelv2.joblib + modelv2.json
  db/create_tables.sql
frontend/              the web UI (served by Vercel)
model-versions/        frozen snapshots of each model's training script
training-data/         raw data (gitignored)
index.html             redirect for the old GitHub Pages URL
```

The trained model (`backend/modelv2.joblib`) and the data are kept locally and not committed;
`backend/modelv2.json` records the model's features, metrics and training details.

## Local development

Frontend with live reload:

```
npm install
npm run dev          # http://127.0.0.1:5173
```

The frontend calls the deployed API. To run the API locally (no database needed):

```
cd backend
../.venv/Scripts/python.exe -m uvicorn api:app --port 8000
```

Retrain the model (needs `training-data/vehicles.csv`):

```
.venv/Scripts/python.exe backend/car_price_model.py
```
