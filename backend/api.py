import json
import logging
from bisect import bisect_left
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psycopg2
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from features import build_row

log = logging.getLogger("uvicorn.error")
HERE = Path(__file__).resolve().parent

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # allow all origins (fine for demo)
    allow_methods=["*"],
    allow_headers=["*"],
)

# model + its sidecar (feature list, smearing factor, version) are written together by
# car_price_model.py, so they can't drift apart
model = joblib.load(HERE / "modelv2.joblib")
META = json.loads((HERE / "modelv2.json").read_text())
FEATURES = META["features"]
SMEAR = META["smear"]
MODEL_VERSION = META["model_version"]
RANGE = META["price_range"]
# listings per make_model and age, from the training data (written by car_price_model.py)
LISTINGS = json.loads((HERE / "listing_counts.json").read_text())


def similar_listings(make_model: str, age: int) -> int:
    """Training listings of the same make + model within +/- window_years model years."""
    by_age = LISTINGS["counts"].get(make_model, {})
    w = LISTINGS["window_years"]
    return sum(by_age.get(str(a), 0) for a in range(age - w, age + w + 1))


def plus_minus(age: int, price: float) -> float:
    """Half-width of the typical price range: 70% of similar private-seller cars list within
    price ± this. Looked up by age and predicted price; sparse cells use the age row."""
    def bucket(edges, x):   # edges are right-inclusive, like pd.cut
        return min(max(bisect_left(edges, x) - 1, 0), len(edges) - 2)
    a, p = bucket(RANGE["age_edges"], age), bucket(RANGE["price_edges"], price)
    frac = RANGE["cells"][a][p] or RANGE["by_age"][a]
    return round(price * frac / 100) * 100   # nearest $100

# connect to database (required in production; optional for local runs)
DATABASE_URL = os.environ.get("DATABASE_URL")
conn = None
if DATABASE_URL:
    conn = psycopg2.connect(DATABASE_URL)
    conn.autocommit = True
else:
    log.warning("DATABASE_URL is not set - predictions will not be logged")


# define object for prediction
class CarInput(BaseModel):
    age: int = Field(ge=0, le=60)
    manufacturer: str
    model: str
    trim: str = ""
    condition: str = ""
    fuel: str = ""
    odometer: int = Field(ge=0, le=1_000_000)
    drive: str = ""
    type: str = ""
    paint_color: str = ""
    state: str = ""    # location signal for the model (replaces v1's lat/long)
    # unknown fields (e.g. lat/long from the v1 frontend) are ignored by pydantic


# prediction function
@app.post("/predict")
def predict(car: CarInput):
    try:
        features = build_row(
            car.age, car.odometer, car.manufacturer, car.model, car.trim, car.condition,
            car.fuel, car.drive, car.type, car.paint_color, car.state,
            seller_type="owner",   # the site prices cars for private sellers
        )
        row = pd.DataFrame([features])[FEATURES]

        # predict and exponentiate the logged value
        pred_log = model.predict(row)
    except Exception as e:
        # Convert to HTTPException so CORSMiddleware still attaches
        # CORS headers (unhandled 500s surface in browsers as CORS errors).
        raise HTTPException(status_code=500, detail=f"prediction failed: {e}")
    pred = float(np.exp(pred_log)[0] * SMEAR)
    response = {"predicted_price": pred, "plus_minus": plus_minus(car.age, pred),
                "similar_listings": similar_listings(features["make_model"], car.age),
                "model_version": MODEL_VERSION}

    if conn is None:
        return response

    # log data into db
    try:
        with conn.cursor() as cur:
            # insert user input
            cur.execute(
                """
                INSERT INTO user_input_data(
                    age, manufacturer, model, trim, condition, fuel,
                    odometer, drive, vehicle_type, color, state
                )
                VALUES(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id;
                """, (
                    car.age,
                    car.manufacturer,
                    car.model,
                    car.trim,
                    car.condition,
                    car.fuel,
                    car.odometer,
                    car.drive,
                    car.type,
                    car.paint_color,
                    car.state
                )
            )

            # get the input ID
            input_id = cur.fetchone()[0]

            # insert the prediction
            cur.execute("""
                    INSERT INTO predictions (
                        input_id, predicted_price, model_version)
                        VALUES (%s,%s,%s);
                """, (
                    input_id,
                    pred,
                    MODEL_VERSION
                ))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"db logging failed: {e}")

    return response


@app.get("/health")
def health():
    return {"ok": True, "model_version": MODEL_VERSION}
