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
_Add your real metrics here after running on the real dataset. (The `generate_synthetic_data.py` script only exists so the code can be tested; its numbers are not results.)_

## Notes
- Train/test split happens **before** resampling/scaling to avoid data leakage.
- The ROI figures are scenario assumptions (inputs at the bottom of `analysis.py`), not model output.
