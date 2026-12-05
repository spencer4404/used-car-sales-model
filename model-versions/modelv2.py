# FROZEN SNAPSHOT of backend/car_price_model.py as shipped for model v2 (2026-12-04; updated 2026-12-05
# for the price range, listing_counts.json and car_names.json - the model itself is unchanged).
# Edit backend/car_price_model.py for new work; this copy is a record of the v2 recipe.
# Running it retrains backend/modelv2.joblib (uses backend/features.py).
# %%
"""Train the V2 used-car price model on Kaggle craigslist-carstrucks-data v11 (Oct 2026 listings).

Usage (from repo root):
    .venv/Scripts/python.exe backend/car_price_model.py
Also runnable cell-by-cell (# %% markers) in VS Code.

Reads training-data/vehicles.csv (never modified). Writes backend/modelv2.joblib and
backend/modelv2.json (feature list, smearing factor, metrics) — api.py loads both.

Recipe: price $1k-$150k, model year >= 2000, clean/lien titles, reposts deduped, bait/outlier
prices removed; HistGradientBoosting on log(price) with target-encoded make/model/trim and
seller_type as a feature (the website always sends "owner"). Each car is assigned to train or
test by a stable hash of its identity, so reposts can't leak and retrains are comparable.
"""
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, TargetEncoder

BACKEND = (Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()) / "backend"
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from features import (CATEGORICAL, FEATURES, HIGH_CARD, MANUFACTURER_ALIASES, MIN_MODEL_YEAR,  # noqa: E402
                      NUMERIC, SELLER, build_row, split_model_trim)

DATA = REPO / "training-data" / "vehicles.csv"
OUT = BACKEND / "modelv2.joblib"
MODEL_VERSION = "v2"
DATA_YEAR = 2026          # all listings were posted Sep 30 - Nov 3, 2026
RANDOM_STATE = 42
TEST_BUCKETS = 5          # 1 in 5 cars goes to test
BAIT_LOW, BAIT_HIGH, BAIT_MIN_PEERS = 0.35, 3.0, 5

# %%
# ---------- load ----------
t0 = time.time()
raw = pd.read_csv(DATA, low_memory=False, usecols=[
    "price", "year", "manufacturer", "model", "condition", "fuel", "odometer", "drive",
    "type", "paint_color", "state", "title_status", "VIN", "seller_type"])
print(f"loaded {len(raw):,} rows in {time.time() - t0:.0f}s")

# %%
# ---------- clean ----------
steps = [("raw", len(raw))]
df = raw[(raw.price >= 1000) & (raw.price <= 150_000)]
steps.append(("price $1k-$150k", len(df)))
df = df.dropna(subset=["year", "manufacturer", "model", "odometer"])
steps.append(("has year/make/model/odometer", len(df)))
df = df[df.year >= MIN_MODEL_YEAR]
steps.append((f"model year >= {MIN_MODEL_YEAR}", len(df)))
df = df[df.title_status.isin(["clean", "lien"]) | df.title_status.isna()]
steps.append(("clean/lien title", len(df)))
df = df[df.manufacturer.str.lower() != "harley-davidson"]
steps.append(("no motorcycles", len(df)))
age = (DATA_YEAR - df.year).clip(lower=0)
df = df[((df.odometer >= 100) | (age <= 1)) & (df.odometer <= 400_000)]
steps.append(("odometer sane", len(df)))

# dedupe reposts: same VIN, or same make/model/year/odometer/price
df = df.assign(_mm=df.manufacturer.str.lower() + "|" + df.model.str.lower())
has_vin = df.VIN.notna()
df = pd.concat([df[has_vin].drop_duplicates("VIN"), df[~has_vin]])
df = df.drop_duplicates(["_mm", "year", "odometer", "price"])
steps.append(("deduped", len(df)))

# %%
# ---------- features (same code path the API uses) ----------
rows = [build_row(DATA_YEAR - y, o, mf, md, None, c, f, d, t, p, s, st)
        for y, o, mf, md, c, f, d, t, p, s, st in zip(
            df.year, df.odometer, df.manufacturer, df.model, df.condition, df.fuel,
            df.drive, df.type, df.paint_color, df.state, df.seller_type)]
X = pd.DataFrame(rows, index=df.index)
X["age"] = X["age"].clip(lower=0)

# bait / outlier prices: far from the median of same make+model+year listings
peer = df.price.groupby([X.make_model, df.year])
ratio = df.price / peer.transform("median")
bait = (peer.transform("size") >= BAIT_MIN_PEERS) & ((ratio < BAIT_LOW) | (ratio > BAIT_HIGH))
df, X = df[~bait], X[~bait]
steps.append(("bait/outlier prices removed", len(df)))
for name, n in steps:
    print(f"  {name:32s} {n:>9,}")

# %%
# ---------- split: a car always lands on the same side ----------
groups = df.VIN.fillna(df._mm + "|" + df.year.astype(str) + "|" + df.odometer.astype(str))
is_test = (pd.util.hash_pandas_object(groups, index=False) % TEST_BUCKETS == 0).to_numpy()
X_train, X_test = X.loc[~is_test, FEATURES], X.loc[is_test, FEATURES]
y_train, y_test = df.price[~is_test].astype(float), df.price[is_test].astype(float)
print(f"train {len(X_train):,}  test {len(X_test):,}")

# %%
# ---------- model ----------
cat_cols = CATEGORICAL + SELLER
model = Pipeline([
    ("preprocess", ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), cat_cols),
        ("te", TargetEncoder(target_type="continuous", random_state=RANDOM_STATE), HIGH_CARD),
        ("num", "passthrough", NUMERIC),
    ])),
    ("regressor", HistGradientBoostingRegressor(
        loss="squared_error",            # on log price; the smearing factor below assumes this
        learning_rate=0.08, max_iter=1500, max_leaf_nodes=63, min_samples_leaf=30,
        l2_regularization=1.0,
        categorical_features=list(range(len(cat_cols))),
        # price may only fall as odometer rises (columns: cat..., make_model, make_model_trim, age, odometer)
        monotonic_cst=[0] * (len(cat_cols) + len(HIGH_CARD)) + [0, -1],
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
        random_state=RANDOM_STATE)),
])

t0 = time.time()
model.fit(X_train, np.log(y_train))
fit_s = time.time() - t0
print(f"fit in {fit_s:.0f}s")

# smearing correction for the log target, computed on TRAIN only
smear = float(np.mean(np.exp(np.log(y_train) - model.predict(X_train))))
pred = np.exp(model.predict(X_test)) * smear

# %%
# ---------- evaluate ----------
def metrics(true, p):
    ape = np.abs(p - true) / true * 100
    return {"n": int(len(true)), "mae": round(float(np.mean(np.abs(p - true))), 0),
            "median_ape": round(float(np.median(ape)), 2),
            "within_10pct": round(float(np.mean(ape <= 10) * 100), 1),
            "within_20pct": round(float(np.mean(ape <= 20) * 100), 1)}

res = pd.DataFrame({"true": y_test.values, "pred": pred, "age": X_test.age.values,
                    "manufacturer": X_test.manufacturer.values,
                    "seller_type": X_test.seller_type.values})

def by(col, bins=None, labels=None, top=None):
    key = pd.cut(res[col], bins, labels=labels) if bins else res[col]
    if top:
        key = key.where(key.isin(res[col].value_counts().index[:top]))
    out = {str(k): metrics(g.true, g.pred) for k, g in res.groupby(key, observed=True)}
    print(f"\nby {col}:")
    print(pd.DataFrame(out).T.to_string())
    return out

overall = metrics(res.true, res.pred)
print(f"\nOVERALL  smear={smear:.4f}  {overall}")
segments = {
    "price": by("true", [0, 5e3, 10e3, 20e3, 35e3, 60e3, 2e5],
                ["<5k", "5-10k", "10-20k", "20-35k", "35-60k", "60k+"]),
    "age": by("age", [-1, 2, 5, 10, 15, 20, 26], ["0-2", "3-5", "6-10", "11-15", "16-20", "21-26"]),
    "manufacturer": by("manufacturer", top=12),
    "seller_type": by("seller_type"),
}

# %%
# ---------- price range ("$15,000 ± $3,500") ----------
# For each (age, predicted price) cell: the error size that 70% of test cars fall within.
# Private-seller cars only - the site always prices as "owner", and those listings are noisier
# than dealer ones, so dealer cars would make the band too tight. Keyed on the *predicted* price
# because that's all the API knows. Sparse cells fall back to the age row.
RANGE_COVERAGE = 0.70
RANGE_MIN_CELL = 100
AGE_EDGES = [-1, 5, 10, 15, 20, 99]                 # right-inclusive: (-1, 5], (5, 10], ...
PRICE_EDGES = [0, 5e3, 10e3, 20e3, 40e3, 1e9]
own = res[res.seller_type == "owner"]
own_err = np.abs(own.true - own.pred) / own.pred
own_age = pd.cut(own.age, AGE_EDGES, labels=False)
own_price = pd.cut(own.pred, PRICE_EDGES, labels=False)
by_age = [round(float(own_err[own_age == a].quantile(RANGE_COVERAGE)), 3) for a in range(len(AGE_EDGES) - 1)]
cells = [[None] * (len(PRICE_EDGES) - 1) for _ in range(len(AGE_EDGES) - 1)]
for a in range(len(AGE_EDGES) - 1):
    for p in range(len(PRICE_EDGES) - 1):
        e = own_err[(own_age == a) & (own_price == p)]
        cells[a][p] = round(float(e.quantile(RANGE_COVERAGE)), 3) if len(e) >= RANGE_MIN_CELL else None
price_range = {"coverage": RANGE_COVERAGE, "fit_on": "owner test cars", "min_cell": RANGE_MIN_CELL,
               "age_edges": AGE_EDGES, "price_edges": PRICE_EDGES, "cells": cells, "by_age": by_age}
print(f"\nprice range (± fraction of estimate, {RANGE_COVERAGE:.0%} of private-seller cars inside):")
print(pd.DataFrame(cells, index=[f"age<={e}" for e in AGE_EDGES[1:]],
                   columns=[f"<=${e:,.0f}" for e in PRICE_EDGES[1:]]).to_string())

# %%
# ---------- save ----------
joblib.dump(model, OUT, compress=3)
meta = {
    "model_version": MODEL_VERSION,
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sklearn_version": sklearn.__version__,
    "data": {"source": "kaggle austinreese/craigslist-carstrucks-data v11", "file": DATA.name,
             "bytes": DATA.stat().st_size, "data_year": DATA_YEAR, "cleaning": dict(steps),
             "bait_rule": f"price outside [{BAIT_LOW}x, {BAIT_HIGH}x] of make_model+year median "
                          f"(groups with >= {BAIT_MIN_PEERS} listings)"},
    "features": FEATURES, "smear": smear, "fit_seconds": round(fit_s),
    "n_train": len(X_train), "price_range": price_range,
    "metrics": {"overall": overall, **segments},
}
OUT.with_suffix(".json").write_text(json.dumps(meta, indent=2))

# listing counts per make_model and age, over all cleaned cars: the API sums a +/- window of
# model years to say "Based on N similar listings" (or warn when there are few)
SIMILAR_WINDOW_YEARS = 2
counts = X.groupby(["make_model", "age"]).size().reset_index(name="n")
listing_counts = {"window_years": SIMILAR_WINDOW_YEARS, "counts": {
    mm: {str(int(a)): int(n) for a, n in zip(grp.age, grp.n)} for mm, grp in counts.groupby("make_model")}}
OUT.with_name("listing_counts.json").write_text(json.dumps(listing_counts, separators=(",", ":")))
print("saved listing_counts.json")

# make + model suggestions for the website's autocomplete (frontend/car_names.json).
# Each model is shown with its most common spelling in the listings ("f-150" over "f150"),
# tidied ("F-150", "CR-V", "Grand Cherokee"), and kept only if build_row maps the shown
# name back to the same make_model - so picking a suggestion always hits what the model knows.
SUGGEST_MIN_LISTINGS = 10
MAKE_NAMES = {"bmw": "BMW", "gmc": "GMC", "ram": "Ram", "mini": "MINI", "kia": "Kia", "alfa-romeo": "Alfa Romeo",
              "aston-martin": "Aston Martin", "mercedes-benz": "Mercedes-Benz"}
SHORT_WORDS = {"and", "car", "eos", "fit", "ion", "new", "rio", "van", "vue"}   # real words, not codes like "GTI"

def pretty(name):
    def piece(p):
        if re.fullmatch(r"\d+[a-z]", p):                  # "328i", "535d"
            return p.upper()[:-1] + p[-1]
        if (len(p) <= 3 and p not in SHORT_WORDS) or (len(p) <= 5 and any(ch.isdigit() for ch in p)):
            return p.upper()                               # codes: "CR-V", "F-150", "X5", "IS", "GTI"
        return p.title()                                   # "Civic", "4Runner", "Fit"
    return " ".join("-".join(piece(p) for p in w.split("-")) for w in name.split())

def model_words(make, raw):
    """The words of the raw model text that build_row keeps as the model, hyphens intact."""
    words = re.sub(r"[^a-z0-9\- ]+", " ", " ".join(str(raw).lower().split())).split()
    n = len(split_model_trim(make, raw)[0].split())
    if make == "tesla" and words and words[0] in {"3", "s", "x", "y"}:
        words, n = ["model"] + words, 2
    return " ".join(words[:n])

spellings = pd.DataFrame({"mm": X.make_model, "make": X.manufacturer,
                          "shown": [model_words(mk, raw) for mk, raw in zip(X.manufacturer, df.model)]})
popular = X.make_model.value_counts()
popular = popular[popular >= SUGGEST_MIN_LISTINGS]
best = (spellings[spellings.mm.isin(popular.index)].groupby(["mm", "make"]).shown
        .agg(lambda s: s.value_counts().index[0]).reset_index())
best["n"] = best.mm.map(popular)
suggest, dropped = {}, 0
for mk, grp in best.sort_values("n", ascending=False).groupby("make", sort=True):
    models = []
    for mm, shown in zip(grp.mm, grp.shown):
        label = pretty(shown)
        if shown in mk.replace("-", " ").split():         # "benz", "romeo": part of the make's name, not a model
            continue
        if build_row(0, 0, mk, label, None, "", "", "", "", "", "")["make_model"] == mm:
            models.append(label)
        else:
            dropped += 1
    suggest[mk] = {"name": MAKE_NAMES.get(mk, pretty(mk)), "models": models}   # models: most listings first
car_names = {"makes": suggest, "aliases": {a: m for a, m in MANUFACTURER_ALIASES.items() if m in suggest}}
NAMES_OUT = BACKEND.parent / "frontend" / "car_names.json"
NAMES_OUT.write_text(json.dumps(car_names, separators=(",", ":")))
print(f"saved {NAMES_OUT.name}: {len(suggest)} makes, {sum(len(v['models']) for v in suggest.values())} models "
      f"({dropped} dropped: shown name didn't map back)")
print(f"\nsaved {OUT.name} ({OUT.stat().st_size / 1e6:.1f} MB) + {OUT.with_suffix('.json').name}")
