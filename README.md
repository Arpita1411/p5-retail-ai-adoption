# Retail Demand Forecasting & AI Adoption Case Study

Compares SARIMA and XGBoost lag-feature models for monthly demand on the same holdout, plus a clearly-labelled ROI scenario for overstock reduction.

## Data
Expects `retail_sales.csv` (date, category, units_sold, revenue, stock_level). A synthetic generator is included for testing.

## Run
```bash
pip install -r requirements.txt
python analysis.py
```

## Results
**Status:** The full pipeline runs end to end and is tested on a synthetic dataset (made by `generate_synthetic_data.py`), so the numbers from that run are not reported here. Results on real retail data will be added here.

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
- The ROI figures are scenario assumptions (inputs at the bottom of `analysis.py`), not model output.
