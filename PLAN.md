## Goal

Build one reproducible, recent training dataset that replaces the split v1/v2 setups, fixes the half-finished v2 merge in `car_price_training.csv`, and beats both current baselines on a holdout the model hasn't memorized: v1 MAE $2,183 in `model-versions/modelv1.py` and v2 median error 10.67% in `model-versions/modelv2.py`.

## What I found (evidence for the plan)

**v1 — Kaggle Craigslist (`austinreese/craigslist-carstrucks-data`, `vehicles.csv`):** No need to download it for this plan; its shape is visible in `model-versions/modelv1.py` and in the `craigslist_2020_trimmed` slice of the v2 file. Gaps: it's a Jan-2020 asking-price snapshot, so prices are ~6 years stale; v1 `dropna()` discards every listing missing any field; it throws away `transmission`, `title_status`, `cylinders`, `VIN`, and `posting_date`, then guesses `trim` by splitting the model string; and the random train/test split lets duplicate/reposted cars land on both sides, flattering the $2,183 MAE.

**v2 — `car_price_training.csv` (165,124 rows), stopped halfway:** The two sources were concatenated, not harmonized. `us_sales_2023` (55,818 rows, apparently derived from `cars.csv`, which is 61% *new* cars) is 100% missing `paint_color`/`state`/`lat`/`long`, 100% `trim=unknown`, 86% `condition=unknown`; `craigslist_2020_trimmed` (109,306 rows) is 100% missing `model_year` and 63% `trim=unknown`. `specs_imputed` is a perfect proxy for source (83% of `us_sales` vs 0% of Craigslist), so the model can learn "which file did this come from" instead of price signal. The `price_usd_2023` target inflates 2020 prices by a flat ×1.177 with no documented index, outlier prices survive to $849,990 (the ≤$100k filter only runs later, at train time), `age` runs −1 to 120, and ~1,087 rows have impossible US lat/long (swapped or junk coordinates). `cars.csv` is UTF-16 with 61% missing mileage and a $8M price; `car_prices.csv` is 2014–15 Manheim *wholesale* auction data whose `mmr` column would be target leakage if used. Neither belongs in a retail asking-price model without a deliberate channel decision.

**Serving mismatch:** v2's features include `specs_imputed` and exclude `state`/`lat`/`long`, but `backend/api.py` sends `state`/`lat`/`long` and no `specs_imputed` — a v2 model would fail at predict time. The frontend hardcodes `lat: 42.0, long: -71.0` for everyone in `frontend/app.js`.

## Approach

One versioned dataset built by a script (not notebook cells), one schema, asking-price target, time-based evaluation. Assumption unless you say otherwise: the product estimates *asking* prices, so sold/wholesale data stays out of the target.

## Steps

1. **Snapshot the sources reproducibly.** Add a `data/build_dataset.py` that downloads v1 via `kagglehub` (needs the Python 3.11 venv from earlier), saves raw files with source + download date + row counts, and reads the local CSVs with explicit encodings. No more absolute paths like the `/Users/siannantuono/...` one in `model-versions/modelv2.py`.
2. **Define one schema and audit against it.** Keep v1's columns plus `vin`, `url`, `posting_date`, `transmission`, `title_status`, `cylinders`; add `price_date`, `source_dataset`, `listing_url`. Emit an audit report: rows, missing/unknown % per column per source, duplicate count, price/odometer/age ranges. Gate: no column >40% unknown without a written reason.
3. **Clean and dedupe.** Validate `lat` 24–50 / `long` −125…−66 (drop or null the ~1,087 bad rows), bound `age` 0–40 and `odometer` 500–300,000, drop price outliers by segment instead of one global cap, dedupe on `vin`/`url`/feature-hash (12,149 near-dupes in v2 today), and normalize `truck` vs `pickup` (both still present in v2). Decide `cars.csv` explicitly: used-only rows or excluded — no silent new-car contamination.
4. **Finish or unwind the v2 merge.** Backfill `model_year` from `age`/`price_date` where derivable, otherwise drop the column; remove `specs_imputed` as a feature (keep it only as an audit flag); replace the flat ×1.177 `price_usd_2023` adjustment with either nominal price + `price_date` as a feature (preferred) or a cited CPI series. This step decides the fate of `car_prices.csv`: excluded by default, since wholesale `sellingprice` + `mmr` answers a different question.
5. **Add recent data.** Repeat the verified-listing collection used for `2015_honda_civic_listings.csv` at larger scale (same schema + `listing_url`, blanks where unstated), snapshotted monthly so `price_date` becomes meaningful and the dataset stops aging.
6. **Fix evaluation before modeling.** Split by time (train ≤ a cutoff, test after it) and group by `vin` so reposts can't leak. Report MAE and median % error overall and by source, price band, age band, and top manufacturers — a single MAE hides exactly the segments that are broken now.
7. **Model upgrades on the fixed data.** Keep the log-target + smearing approach from v2; handle `model` (7,054 values) and `trim` (2,265 values, 76% unknown) with frequency/target encoding instead of one-hot; compare current RandomForest against gradient boosting on the same time-split; only then tune depth/estimators. Expectation: most of the gain comes from steps 3–6, not the algorithm swap.
8. **Align serving with training.** One feature list shared by training and `backend/api.py`: either drop `lat`/`long`/`state` from the model and the API together, or geocode state → centroid server-side. Remove the frontend's hardcoded coordinates accordingly, and update `backend/db/create_tables.sql` only if the input schema changes.

## Validation Plan

- Step 2 audit report diffed against today's numbers above (unknown %, bad coordinates, duplicates) — each must improve or be explicitly waived.
- Step 6: new model vs both baselines on the *same* time-based holdout; ship criterion is beating v2's 10.67% median error without any segment (by source or price band) getting worse.
- Step 8: `POST /predict` smoke test with a 2015 Civic row taken from `2015_honda_civic_listings.csv` and a sane price returned; prediction logged to the DB as today.

## Risks / Open Questions

- Recent-listing collection (step 5) is the slowest, most manual step and the only one that truly fixes staleness; everything else can be done from files already here. If you'd rather ship steps 1–4 and 6–8 first, say so and step 5 becomes phase 2.
- No open product questions: target = asking price and wholesale exclusion are stated as reversible assumptions above.
