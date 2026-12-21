"""SYNTHETIC retail data for testing only (not a real retailer)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
dates = pd.date_range("2021-01-01", "2024-12-31", freq="D")
rows = []
for cat, base in [("Electronics", 40), ("Home", 30), ("Apparel", 25)]:
    season = 1 + 0.35*np.sin(2*np.pi*(dates.dayofyear-300)/365) + 0.4*(dates.month==12)
    trend = 1 + 0.0003*np.arange(len(dates))
    units = rng.poisson(base*season*trend)
    rows.append(pd.DataFrame({"date": dates, "category": cat, "units_sold": units,
                              "revenue": units*rng.uniform(40, 60, len(dates)),
                              "stock_level": rng.integers(200, 1500, len(dates))}))
pd.concat(rows).to_csv("retail_sales.csv", index=False); print("saved")
