"""Feature normalization shared by training (car_price_model.py) and serving (api.py).

Anything that turns raw text into model inputs lives here, so a user typing
"F-150" on the website is encoded exactly like "f150" was in the training data.
"""
import re

CATEGORICAL = ["manufacturer", "condition", "fuel", "drive", "type", "paint_color", "state"]
HIGH_CARD = ["make_model", "make_model_trim"]  # target-encoded (thousands of values)
NUMERIC = ["age", "odometer"]
SELLER = ["seller_type"]  # "owner" | "dealer"; the website is for private sellers, so it sends "owner"
FEATURES = NUMERIC + CATEGORICAL + HIGH_CARD + SELLER

MIN_MODEL_YEAR = 2000     # the model is trained on model years >= 2000 only

UNKNOWN = "unknown"

MANUFACTURER_ALIASES = {
    "chevy": "chevrolet",
    "mercedes": "mercedes-benz",
    "mercedes benz": "mercedes-benz",
    "benz": "mercedes-benz",
    "rover": "land rover",
    "land-rover": "land rover",
    "landrover": "land rover",
    "vw": "volkswagen",
    "alfa romeo": "alfa-romeo",
    "aston martin": "aston-martin",
}

# Model names whose first word alone is ambiguous ("grand cherokee" vs "grand caravan").
TWO_WORD_PREFIXES = {"grand", "model", "santa", "town", "range", "land", "new", "rav"}

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def _clean(text) -> str:
    if text is None or (isinstance(text, float) and text != text):  # None / NaN
        return ""
    return " ".join(str(text).strip().lower().split())


def normalize_manufacturer(text) -> str:
    m = _clean(text)
    return MANUFACTURER_ALIASES.get(m, m) or UNKNOWN


def _tokens(text) -> list[str]:
    # drop hyphens inside words ("f-150" -> "f150", "cr-v" -> "crv"), then strip other punctuation
    t = _clean(text).replace("-", "")
    return _NON_ALNUM.sub(" ", t).split()


def split_model_trim(manufacturer: str, model_text, trim_text=None) -> tuple[str, str]:
    """Return (model, trim). Trim comes from trim_text if given, else from the model string's tail."""
    toks = _tokens(model_text)
    if manufacturer == "tesla" and toks and toks[0] in {"3", "s", "x", "y"}:
        toks = ["model"] + toks
    n = 2 if len(toks) >= 2 and toks[0] in TWO_WORD_PREFIXES else 1
    model = " ".join(toks[:n]) or UNKNOWN
    trim_toks = _tokens(trim_text) if _clean(trim_text) else toks[n:n + 2]
    trim = " ".join(trim_toks) or UNKNOWN
    return model, trim


def normalize_category(text) -> str:
    c = _clean(text)
    if c == "truck":
        return "pickup"
    return c or UNKNOWN


def build_row(age, odometer, manufacturer, model, trim, condition, fuel, drive,
              vehicle_type, paint_color, state, seller_type="owner") -> dict:
    """One model-input row. Used for every training row and every API request."""
    make = normalize_manufacturer(manufacturer)
    model_n, trim_n = split_model_trim(make, model, trim)
    return {
        "age": age,
        "odometer": odometer,
        "manufacturer": make,
        "condition": normalize_category(condition),
        "fuel": normalize_category(fuel),
        "drive": normalize_category(drive),
        "type": normalize_category(vehicle_type),
        "paint_color": normalize_category(paint_color),
        "state": normalize_category(state),
        "make_model": f"{make} {model_n}",
        "make_model_trim": f"{make} {model_n} {trim_n}",
        "seller_type": normalize_category(seller_type),
    }
