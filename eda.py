"""EDA for Spotter freight-rate assessment."""
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

tr = pd.read_csv("train-test.csv", parse_dates=["date"])
va = pd.read_csv("validation.csv", parse_dates=["date"])
de = pd.read_csv("december-chart-inputs.csv", parse_dates=["date"])

print("=== shapes ===")
print("train:", tr.shape, "| validation:", va.shape, "| december:", de.shape)
print("\n=== dtypes / nulls (train) ===")
print(tr.dtypes)
print(tr.isna().sum())
print("\n=== nulls (validation) ===")
print(va.isna().sum())

print("\n=== date ranges ===")
print("train:", tr.date.min(), "->", tr.date.max())
print("valid:", va.date.min(), "->", va.date.max())
print("dec  :", de.date.min(), "->", de.date.max())

print("\n=== target posted_rate ===")
print(tr["posted_rate"].describe())
print("skew:", tr["posted_rate"].skew())

print("\n=== correlations with posted_rate ===")
num = tr.select_dtypes("number")
print(num.corr()["posted_rate"].sort_values(ascending=False))

print("\n=== rate per mile ===")
tr["rpm"] = tr["posted_rate"] / tr["distance"]
print(tr["rpm"].describe())
print("corr(quote_signal, rpm):", tr["quote_signal"].corr(tr["rpm"]))
print("corr(quote_signal, posted_rate):", tr["quote_signal"].corr(tr["posted_rate"]))
print("corr(market_index, rpm):", tr["market_index"].corr(tr["rpm"]))

print("\n=== equipment ===")
print(tr["equipment"].value_counts())
print(tr.groupby("equipment")["posted_rate"].agg(["mean", "count"]))

print("\n=== pickup / delivery cardinality ===")
print("pickup uniques:", tr["pickup"].nunique(), "| delivery uniques:", tr["delivery"].nunique())
print("validation pickup uniques:", va["pickup"].nunique(), "| delivery uniques:", va["delivery"].nunique())
print("pickups in validation not in train:", set(va["pickup"]) - set(tr["pickup"]))
print("deliveries in validation not in train:", set(va["delivery"]) - set(tr["delivery"]))

print("\n=== numeric ranges ===")
print(tr[["distance", "weight", "market_index", "quote_signal"]].describe())
print("validation distance range:", va["distance"].min(), va["distance"].max())
print("validation weight range:", va["weight"].min(), va["weight"].max())

print("\n=== monthly mean posted_rate ===")
print(tr.groupby(tr["date"].dt.to_period("M"))["posted_rate"].agg(["mean", "count"]))
print("\n=== monthly mean market_index ===")
print(tr.groupby(tr["date"].dt.to_period("M"))["market_index"].mean())
print("\n=== validation monthly market_index ===")
print(va.groupby(va["date"].dt.to_period("M"))["market_index"].mean())

print("\n=== duplicates ===")
print("train dup load_id:", tr["load_id"].duplicated().sum())
print("valid dup load_id:", va["load_id"].duplicated().sum())
print("train dup rows:", tr.duplicated().sum())
