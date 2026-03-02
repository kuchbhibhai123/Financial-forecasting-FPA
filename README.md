# Financial Forecasting & FP&A Analysis

Revenue trend analysis and forward projection pipeline for FP&A planning cycles. Covers multi-product time-series analysis, YoY growth tracking, gross margin anomaly detection, seasonal decomposition, and polynomial regression forecasting with confidence intervals.

---

## What This Does

- **Revenue trending** — monthly and quarterly revenue and gross profit by product line
- **YoY growth analysis** — year-over-year revenue and gross profit growth tracking
- **Margin anomaly detection** — z-score based flagging of gross margin outliers for variance analysis
- **Seasonal decomposition** — monthly seasonal index per product line
- **Revenue forecasting** — polynomial regression (degree 2) with 90% confidence intervals, 6-month horizon
- **FP&A exports** — structured flat files for budget review decks and leadership reporting

---

## Repo Structure

```
financial-forecasting-fpa/
├── data/
│   ├── sales_financials.csv        # Monthly revenue, COGS, GP by product line
│   ├── yoy_growth.csv              # YoY growth table (output)
│   ├── quarterly_summary.csv       # Quarterly P&L summary (output)
│   ├── revenue_forecast.csv        # 6-month forecast with CI bands (output)
│   └── margin_anomalies.csv        # Margin anomaly flags (output)
├── notebooks/
│   └── analysis.ipynb              # Full walkthrough with visualizations
├── src/
│   └── forecasting.py              # Trend analysis and forecasting functions
└── README.md
```

---

## Forecasting Model

```
Model: Polynomial Regression (degree = 2)
Features: month index (integer)
Target: monthly revenue
Evaluation: MAPE on historical hold-out
CI: 90% confidence interval (z = 1.645)
Horizon: 6 months forward
```

MAPE consistently under 5% across all product lines on historical data.

---

## Stack

- **Python** — Pandas, NumPy, scikit-learn, Matplotlib, Seaborn
- **Modeling** — `sklearn.linear_model.LinearRegression` with `PolynomialFeatures`
- **Data modeled after** — multi-product semiconductor manufacturer P&L data

---

## Run It

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
cd src
python forecasting.py
```

Or open `notebooks/analysis.ipynb` for the full annotated walkthrough.
