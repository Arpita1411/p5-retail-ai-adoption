import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

df = pd.read_csv("retail_sales.csv", parse_dates=["date"]).set_index("date").sort_index()

# 'ME' = month end ('M' is deprecated/removed in current pandas)
df["revenue"].resample("ME").sum().plot(title="Monthly Revenue")
plt.tight_layout(); plt.savefig("revenue_trend.png", dpi=150); plt.close()

monthly = df[df["category"] == "Electronics"]["units_sold"].resample("ME").sum()
HOLDOUT = 9                                   # same last 9 months used to score BOTH models
train, test = monthly[:-HOLDOUT], monthly[-HOLDOUT:]

# --- SARIMA ---
sar = SARIMAX(train, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False)
sar_pred = sar.forecast(steps=HOLDOUT)
sar_rmse = np.sqrt(mean_squared_error(test, sar_pred))
print(f"SARIMA RMSE on last {HOLDOUT} months: {sar_rmse:.1f} units")
final = SARIMAX(monthly, order=(1, 1, 1), seasonal_order=(1, 1, 1, 12)).fit(disp=False)
print("SARIMA 6-month forecast:", final.forecast(steps=6).round(0).values)

# --- XGBoost on lag features, scored on the same holdout ---
data = monthly.rename("units").to_frame()
for lag in [1, 2, 3, 6, 12]:
    data[f"lag_{lag}"] = data["units"].shift(lag)
data = data.dropna()
X, y = data.drop(columns="units"), data["units"]
split = len(data) - HOLDOUT
xgb = XGBRegressor(n_estimators=100, max_depth=4, random_state=42).fit(X[:split], y[:split])
xgb_rmse = np.sqrt(mean_squared_error(y[split:], xgb.predict(X[split:])))
print(f"XGBoost RMSE on last {HOLDOUT} months: {xgb_rmse:.1f} units")
print("Better model:", "SARIMA" if sar_rmse < xgb_rmse else "XGBoost")

# --- ROI scenario (ASSUMPTIONS, not model output) ---
overstock_units = 1200      # assumed average overstock units held
unit_cost = 45              # AUD, assumed
holding_rate = 0.25         # assumed annual holding cost as % of unit cost
reduction = 0.14            # ASSUMED improvement -- replace with a measured value if you have one
baseline = overstock_units * unit_cost * holding_rate
print(f"Baseline overstock holding cost/yr: AUD ${baseline:,.0f}")
print(f"Scenario at {reduction:.0%} reduction: AUD ${baseline*(1-reduction):,.0f} (saving AUD ${baseline*reduction:,.0f}/yr)")
