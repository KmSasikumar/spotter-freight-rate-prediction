"""Spotter freight-rate prediction — training, validation, prediction.

Target: posted_rate in data/train_test.csv.
Validation: time-based holdout (train Jan-Aug 2025, validate Sep-Oct 2025),
which mimics the real task: predicting Nov-Dec 2025 loads.
Final model: refit on all Jan-Oct data, predict validation.csv + December chart.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

TARGET = "posted_rate"
MED_WEIGHT = None
MED_MARKET = None
MED_QUOTE = None
CITY_COORDS = {}


def haversine_km(lat1, lon1, lat2, lon2):
    r = np.radians
    dlat = r(lat2) - r(lat1)
    dlon = r(lon2) - r(lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(r(lat1)) * np.cos(r(lat2)) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def clean(df):
    """Fix known data-quality issues (shared by train and predict paths)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Negative weights are entry errors (valid payload range is 0..47,500 lb).
    df.loc[df["weight"] < 0, "weight"] = np.nan
    df.loc[df["weight"] > 47500, "weight"] = np.nan
    df["weight"] = df["weight"].fillna(MED_WEIGHT)
    # December chart inputs carry neither market_index nor quote_signal;
    # add_features() fills those from training medians.
    if "market_index" in df.columns:
        df["market_index"] = df["market_index"].fillna(MED_MARKET)
    if "quote_signal" in df.columns:
        df["quote_signal"] = df["quote_signal"].fillna(MED_QUOTE)
    return df


def add_features(df):
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_year"] = df["date"].dt.dayofyear
    df["dow"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    if "pickup_lat" in df.columns:
        df["haversine_km"] = haversine_km(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        df["lat_diff"] = (df["delivery_lat"] - df["pickup_lat"]).abs()
        df["lon_diff"] = (df["delivery_lon"] - df["pickup_lon"]).abs()
    else:  # December chart inputs carry city names only; look up coordinates.
        df["pickup_lat"] = df["pickup"].map(lambda c: CITY_COORDS.get(c, (np.nan, np.nan))[0])
        df["pickup_lon"] = df["pickup"].map(lambda c: CITY_COORDS.get(c, (np.nan, np.nan))[1])
        df["delivery_lat"] = df["delivery"].map(lambda c: CITY_COORDS.get(c, (np.nan, np.nan))[0])
        df["delivery_lon"] = df["delivery"].map(lambda c: CITY_COORDS.get(c, (np.nan, np.nan))[1])
        df["haversine_km"] = haversine_km(
            df["pickup_lat"], df["pickup_lon"], df["delivery_lat"], df["delivery_lon"]
        )
        df["lat_diff"] = (df["delivery_lat"] - df["pickup_lat"]).abs()
        df["lon_diff"] = (df["delivery_lon"] - df["pickup_lon"]).abs()
    if "market_index" not in df.columns:
        df["market_index"] = MED_MARKET
    if "quote_signal" not in df.columns:
        df["quote_signal"] = MED_QUOTE
    df["dist_x_market"] = df["distance"] * df["market_index"]
    df["dist_x_quote"] = df["distance"] * df["quote_signal"]
    df["weight_per_mile"] = df["weight"] / df["distance"]
    return df


FEATURES = [
    "distance", "weight", "market_index", "quote_signal",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon",
    "haversine_km", "lat_diff", "lon_diff",
    "month", "day", "day_of_year", "dow", "is_weekend",
    "dist_x_market", "dist_x_quote", "weight_per_mile",
]


def prep(df, equipment_dummies):
    df = add_features(clean(df))
    dummies = pd.get_dummies(df["equipment"], prefix="eq")
    for c in equipment_dummies:
        if c not in dummies.columns:
            dummies[c] = 0
    dummies = dummies[equipment_dummies]
    X = pd.concat([df[FEATURES].reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    return X


def metrics(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        "rmse": rmse,
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs(y_true - y_pred) / y_true)),
    }


def fit_log_model(model, X, y):
    model.fit(X, np.log1p(y))
    return model


def predict_rate(model, X):
    return np.expm1(model.predict(X)).clip(min=10.0)


def main():
    global MED_WEIGHT, MED_MARKET, MED_QUOTE, CITY_COORDS
    train = pd.read_csv(DATA / "train-test.csv", parse_dates=["date"])
    valid = pd.read_csv(DATA / "validation.csv", parse_dates=["date"])
    dec = pd.read_csv(DATA / "december-chart-inputs.csv", parse_dates=["date"])

    MED_WEIGHT = float(train.loc[train["weight"] > 0, "weight"].median())
    MED_MARKET = float(train["market_index"].median())
    MED_QUOTE = float(train["quote_signal"].median())
    for city, g in train.groupby("pickup"):
        CITY_COORDS[city] = (float(g["pickup_lat"].median()), float(g["pickup_lon"].median()))
    for city, g in train.groupby("delivery"):
        CITY_COORDS.setdefault(city, (float(g["delivery_lat"].median()), float(g["delivery_lon"].median())))

    equipment_dummies = sorted("eq_" + e.replace(" ", "_") for e in train["equipment"].unique())
    # NOTE: get_dummies uses the raw category string; rebuild names from actual columns.
    tmp = pd.get_dummies(train["equipment"], prefix="eq")
    equipment_dummies = list(tmp.columns)

    # ---- time-based holdout: train Jan-Aug, validate Sep-Oct ----
    cutoff = pd.Timestamp("2025-09-01")
    tr_mask = train["date"] < cutoff
    va_mask = train["date"] >= cutoff
    X_tr = prep(train[tr_mask], equipment_dummies)
    y_tr = train.loc[tr_mask, TARGET]
    X_va = prep(train[va_mask], equipment_dummies)
    y_va = train.loc[va_mask, TARGET]

    # Baselines on the holdout.
    base_median = np.full(len(y_va), y_tr.median())
    rpm = (y_tr / train.loc[tr_mask, "distance"]).median()
    base_rpm = train.loc[va_mask, "distance"].values * rpm
    results = {
        "baseline_median": metrics(y_va, base_median),
        "baseline_distance_x_median_rpm": metrics(y_va, base_rpm),
    }

    candidates = {
        "ridge_log": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "random_forest_log": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42
        ),
        "hist_gb_log": HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.06, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=1.0, random_state=42,
        ),
    }
    holdout_models = {}
    for name, model in candidates.items():
        fit_log_model(model, X_tr, y_tr)
        pred = predict_rate(model, X_va)
        results[name] = metrics(y_va, pred)
        holdout_models[name] = model
        print(f"{name}: {results[name]}")

    best_name = min(
        (n for n in candidates), key=lambda n: results[n]["rmse"]
    )
    print("best holdout model:", best_name)

    # Permutation importance for the report (best model, holdout, subsample).
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X_va), size=min(3000, len(X_va)), replace=False)
    pi = permutation_importance(
        holdout_models[best_name], X_va.iloc[idx], np.log1p(y_va.iloc[idx]),
        n_repeats=5, random_state=42, n_jobs=-1,
    )
    importance = sorted(
        zip(X_va.columns, pi.importances_mean), key=lambda t: -t[1]
    )[:12]
    results["best_model"] = best_name
    results["permutation_importance_top12"] = [
        {"feature": f, "importance": float(v)} for f, v in importance
    ]
    results["holdout"] = {
        "train_period": "2025-01-01 to 2025-08-31",
        "valid_period": "2025-09-01 to 2025-10-31",
        "n_train": int(tr_mask.sum()),
        "n_valid": int(va_mask.sum()),
    }
    results["medians_used"] = {
        "weight": MED_WEIGHT, "market_index": MED_MARKET, "quote_signal": MED_QUOTE,
    }

    # ---- final fit on ALL Jan-Oct data ----
    X_all = prep(train, equipment_dummies)
    y_all = train[TARGET]
    if best_name == "ridge_log":
        final_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    elif best_name == "random_forest_log":
        final_model = RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=42
        )
    else:
        final_model = HistGradientBoostingRegressor(
            max_iter=600, learning_rate=0.06, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=1.0, random_state=42,
        )
    fit_log_model(final_model, X_all, y_all)

    import joblib
    joblib.dump(
        {"model": final_model, "equipment_dummies": equipment_dummies,
         "medians": {"weight": MED_WEIGHT, "market_index": MED_MARKET, "quote_signal": MED_QUOTE},
         "city_coords": CITY_COORDS},
        OUT / "model.joblib",
    )

    # ---- predict validation set ----
    X_valid = prep(valid, equipment_dummies)
    valid_pred = predict_rate(final_model, X_valid)
    preds = pd.DataFrame({"load_id": valid["load_id"], "predicted_rate": np.round(valid_pred, 2)})
    preds.to_csv(BASE / "validation_predictions.csv", index=False)
    print("validation predictions:", preds.shape, "rate range:",
          preds["predicted_rate"].min(), "-", preds["predicted_rate"].max())

    # ---- predict December chart inputs ----
    dec_filled = dec.copy()
    X_dec = prep(dec_filled, equipment_dummies)
    dec_pred = predict_rate(final_model, X_dec)
    dec_filled["predicted_rate"] = np.round(dec_pred, 2)
    dec_filled.to_csv(DATA / "december_chart_inputs.csv", index=False)

    with open(OUT / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
