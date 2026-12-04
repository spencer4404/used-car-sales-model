# %%
"""Train the V2 used-car price model on Kaggle craigslist-carstrucks-data v11 (Oct 2026 listings).

Usage (from repo root):
    .venv/Scripts/python.exe backend/car_price_model.py            # gradient boosting (default)
    .venv/Scripts/python.exe backend/car_price_model.py rf         # v1-style random forest baseline
Also runnable cell-by-cell (# %% markers) in VS Code.

Reads training-data/vehicles.csv (never modified). Writes backend/modelv2_<kind>.joblib
plus a .json sidecar with the feature list, smearing factor and metrics.
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, TargetEncoder

BACKEND = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd() / "backend"
REPO = BACKEND.parent
sys.path.insert(0, str(BACKEND))
from features import CATEGORICAL, FEATURES, HIGH_CARD, NUMERIC, build_row  # noqa: E402

DATA = REPO / "training-data" / "vehicles.csv"
DATA_YEAR = 2026          # all listings were posted Sep 30 - Nov 3, 2026
RANDOM_STATE = 42
KIND = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in {"hgb", "rf"} else "hgb"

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
df = df[df.year >= DATA_YEAR - 40]
steps.append(("model year >= 1986", len(df)))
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
for name, n in steps:
    print(f"  {name:32s} {n:>9,}")

# %%
# ---------- features (same code path the API will use) ----------
rows = [build_row(DATA_YEAR - y, o, mf, md, None, c, f, d, t, p, s)
        for y, o, mf, md, c, f, d, t, p, s in zip(
            df.year, df.odometer, df.manufacturer, df.model, df.condition, df.fuel,
            df.drive, df.type, df.paint_color, df.state)]
X = pd.DataFrame(rows, index=df.index)[FEATURES]
X["age"] = X["age"].clip(lower=0)
y = df.price.astype(float)
# a car (VIN, else make/model/year/odometer) is one group, so reposts can't straddle train/test
groups = df.VIN.fillna(df._mm + "|" + df.year.astype(str) + "|" + df.odometer.astype(str))
print("distinct make_model:", X.make_model.nunique(), " make_model_trim:", X.make_model_trim.nunique())

# %%
# ---------- split ----------
split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(split.split(X, y, groups))
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
print(f"train {len(X_train):,}  test {len(X_test):,}")

# %%
# ---------- model ----------
if KIND == "hgb":
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1), CATEGORICAL),
        ("te", TargetEncoder(target_type="continuous", random_state=RANDOM_STATE), HIGH_CARD),
        ("num", "passthrough", NUMERIC),
    ])
    reg = HistGradientBoostingRegressor(
        loss="squared_error",            # on log price; the smearing factor below assumes this
        learning_rate=0.08, max_iter=1500, max_leaf_nodes=63, min_samples_leaf=30,
        l2_regularization=1.0,
        categorical_features=list(range(len(CATEGORICAL))),
        early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
        random_state=RANDOM_STATE)
else:  # v1 recipe for comparison: one-hot + random forest
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5),
         CATEGORICAL + HIGH_CARD),
        ("num", "passthrough", NUMERIC),
    ])
    reg = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features=0.5,
                                n_jobs=-1, random_state=RANDOM_STATE)
model = Pipeline([("preprocess", pre), ("regressor", reg)])

t0 = time.time()
model.fit(X_train, np.log(y_train))
fit_s = time.time() - t0
print(f"fit {KIND} in {fit_s:.0f}s")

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

res = pd.DataFrame({"true": y_test.values, "pred": pred}, index=y_test.index)
res = res.join(X_test[["age", "manufacturer"]]).join(df[["seller_type"]])
overall = metrics(res.true, res.pred)
print(f"\nOVERALL  smear={smear:.4f}  {overall}")

def by(col, bins=None, labels=None, top=None):
    key = pd.cut(res[col], bins, labels=labels) if bins else res[col]
    if top:
        key = key.where(key.isin(res[col].value_counts().index[:top]))
    out = {str(k): metrics(g.true, g.pred) for k, g in res.groupby(key, observed=True)}
    print(f"\nby {col}:")
    print(pd.DataFrame(out).T.to_string())
    return out

segments = {
    "price": by("true", [0, 5e3, 10e3, 20e3, 35e3, 60e3, 2e5],
                ["<5k", "5-10k", "10-20k", "20-35k", "35-60k", "60k+"]),
    "age": by("age", [-1, 2, 5, 10, 15, 20, 40], ["0-2", "3-5", "6-10", "11-15", "16-20", "21-40"]),
    "manufacturer": by("manufacturer", top=12),
    "seller_type": by("seller_type"),
}

# %%
# ---------- save ----------
out = BACKEND / f"modelv2_{KIND}.joblib"
joblib.dump(model, out, compress=3)
meta = {
    "model_version": f"v2_{KIND}",
    "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "sklearn_version": sklearn.__version__,
    "data": {"source": "kaggle austinreese/craigslist-carstrucks-data v11", "file": DATA.name,
             "bytes": DATA.stat().st_size, "data_year": DATA_YEAR, "cleaning": dict(steps)},
    "features": FEATURES, "smear": smear, "fit_seconds": round(fit_s),
    "n_train": len(X_train), "metrics": {"overall": overall, **segments},
}
out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
print(f"\nsaved {out.name} ({out.stat().st_size / 1e6:.1f} MB) + {out.with_suffix('.json').name}")
