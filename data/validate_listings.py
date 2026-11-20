"""Validate collected listing CSVs against the repo model schema.

Usage: python data/validate_listings.py data/listings_recent.csv
Blanks are allowed (field not stated on the listing page) but counted.
"""
import sys
import pandas as pd

COLUMNS = ["price", "year", "age", "manufacturer", "model", "trim", "condition",
           "fuel", "odometer", "drive", "type", "paint_color", "state",
           "lat", "long", "listing_url"]
CONDITIONS = {"", "good", "excellent", "fair", "like new", "salvage", "new", "certified"}
FUELS = {"", "gas", "diesel", "hybrid", "electric", "other"}
DRIVES = {"", "fwd", "rwd", "4wd"}
TYPES = {"", "sedan", "suv", "coupe", "hatchback", "pickup", "truck", "wagon",
         "van", "mini-van", "convertible", "offroad", "bus", "other"}


def main(path):
    df = pd.read_csv(path, keep_default_na=False)
    errors = []
    if list(df.columns) != COLUMNS:
        errors.append(f"header mismatch: {list(df.columns)}")
    for i, r in df.iterrows():
        row = i + 2
        if r["condition"] not in CONDITIONS:
            errors.append(f"row {row}: bad condition {r['condition']!r}")
        if r["fuel"] not in FUELS:
            errors.append(f"row {row}: bad fuel {r['fuel']!r}")
        if r["drive"] not in DRIVES:
            errors.append(f"row {row}: bad drive {r['drive']!r}")
        if r["type"] not in TYPES:
            errors.append(f"row {row}: bad type {r['type']!r}")
        if r["price"] != "" and not (1000 <= int(r["price"]) <= 200000):
            errors.append(f"row {row}: price out of range {r['price']}")
        if r["year"] != "" and r["age"] != "" and int(r["age"]) != 2026 - int(r["year"]):
            errors.append(f"row {row}: age != 2026-year")
        if r["lat"] != "" and not (24 <= float(r["lat"]) <= 50):
            errors.append(f"row {row}: lat out of US range {r['lat']}")
        if r["long"] != "" and not (-125 <= float(r["long"]) <= -66):
            errors.append(f"row {row}: long out of US range {r['long']}")
        if not str(r["listing_url"]).startswith("http"):
            errors.append(f"row {row}: listing_url not a URL")
    print(f"rows: {len(df)}")
    print("blank counts:")
    print((df == "").sum().to_string())
    print(f"manufacturers: {df['manufacturer'].nunique()}  states: {df['state'].nunique()}")
    if errors:
        print("ERRORS:")
        print("\n".join(errors))
        sys.exit(1)
    print("OK - all rows valid")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/listings_recent.csv")
