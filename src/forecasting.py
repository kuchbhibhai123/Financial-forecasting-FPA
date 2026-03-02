"""
financial-forecasting-fpa
forecasting.py

Sales and revenue trend analysis with time-series forecasting.
Covers gross profit margin analysis, YoY growth, seasonal decomposition,
and forward projections for FP&A planning cycles.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_percentage_error


# -------------------------------------------------------------------
# LOAD & PREP
# -------------------------------------------------------------------

def load_financials(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['month'] = pd.to_datetime(df['month'])
    df['gross_margin_pct'] = (df['gross_profit'] / df['revenue'] * 100).round(2)
    df['month_num'] = (df['month'].dt.year - df['month'].dt.year.min()) * 12 + df['month'].dt.month
    df['quarter'] = df['month'].dt.to_period('Q').astype(str)
    df['year'] = df['month'].dt.year
    print(f"[LOAD] {len(df)} records | {df['product_line'].nunique()} product lines | "
          f"{df['year'].min()}–{df['year'].max()}")
    return df


# -------------------------------------------------------------------
# TREND ANALYSIS
# -------------------------------------------------------------------

def yoy_growth(df: pd.DataFrame) -> pd.DataFrame:
    """Year-over-year revenue and gross profit growth by product line."""
    annual = df.groupby(['year', 'product_line']).agg(
        total_revenue      = ('revenue', 'sum'),
        total_gross_profit = ('gross_profit', 'sum'),
        avg_margin_pct     = ('gross_margin_pct', 'mean'),
        total_units        = ('units_sold', 'sum'),
    ).reset_index()

    annual['revenue_yoy_pct'] = (
        annual.groupby('product_line')['total_revenue'].pct_change() * 100
    ).round(2)
    annual['gp_yoy_pct'] = (
        annual.groupby('product_line')['total_gross_profit'].pct_change() * 100
    ).round(2)
    return annual


def quarterly_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(['quarter', 'product_line']).agg(
        revenue        = ('revenue', 'sum'),
        gross_profit   = ('gross_profit', 'sum'),
        margin_pct     = ('gross_margin_pct', 'mean'),
        units_sold     = ('units_sold', 'sum'),
    ).round(2).reset_index()


def seasonal_index(df: pd.DataFrame, product: str) -> pd.DataFrame:
    """
    Compute monthly seasonal index for a given product line.
    Index > 1 = above annual average; < 1 = below.
    """
    sub = df[df['product_line'] == product].copy()
    monthly_avg = sub.groupby(sub['month'].dt.month)['revenue'].mean()
    annual_avg  = sub['revenue'].mean()
    idx = (monthly_avg / annual_avg).round(3)
    return pd.DataFrame({'month_num': idx.index, 'seasonal_index': idx.values})


# -------------------------------------------------------------------
# FORECASTING
# -------------------------------------------------------------------

def forecast_revenue(df: pd.DataFrame, product: str, periods_ahead: int = 6) -> pd.DataFrame:
    """
    Polynomial regression (degree=2) revenue forecast.
    Fits on historical data, projects N months forward.
    Returns actuals + forecast with confidence band.
    """
    sub = df[df['product_line'] == product].sort_values('month').copy()
    X = sub['month_num'].values.reshape(-1, 1)
    y = sub['revenue'].values

    poly = PolynomialFeatures(degree=2)
    X_poly = poly.fit_transform(X)

    model = LinearRegression()
    model.fit(X_poly, y)

    y_pred_hist = model.predict(X_poly)
    mape = mean_absolute_percentage_error(y, y_pred_hist) * 100

    # Future periods
    last_month_num = int(sub['month_num'].max())
    future_nums = np.arange(last_month_num + 1, last_month_num + periods_ahead + 1)
    future_dates = pd.date_range(
        sub['month'].max() + pd.DateOffset(months=1),
        periods=periods_ahead, freq='MS'
    )

    X_fut = poly.transform(future_nums.reshape(-1, 1))
    y_fut = model.predict(X_fut)

    residual_std = np.std(y - y_pred_hist)
    z = 1.645  # 90% CI

    forecast_df = pd.DataFrame({
        'month'         : future_dates,
        'product_line'  : product,
        'type'          : 'forecast',
        'revenue'       : y_fut.round(2),
        'lower_90'      : (y_fut - z * residual_std).round(2),
        'upper_90'      : (y_fut + z * residual_std).round(2),
    })

    historical_df = sub[['month', 'product_line', 'revenue']].copy()
    historical_df['type']     = 'actual'
    historical_df['lower_90'] = np.nan
    historical_df['upper_90'] = np.nan

    result = pd.concat([historical_df, forecast_df], ignore_index=True)
    print(f"[FORECAST] {product} | MAPE: {mape:.2f}% | {periods_ahead}-month forward projection")
    return result


def forecast_all_products(df: pd.DataFrame, periods_ahead: int = 6) -> pd.DataFrame:
    frames = [forecast_revenue(df, p, periods_ahead) for p in df['product_line'].unique()]
    return pd.concat(frames, ignore_index=True)


# -------------------------------------------------------------------
# ANOMALY / VARIANCE DETECTION
# -------------------------------------------------------------------

def flag_margin_anomalies(df: pd.DataFrame, threshold: float = 2.0) -> pd.DataFrame:
    """Flag months where gross margin deviates > threshold std devs from product mean."""
    df = df.copy()
    stats = df.groupby('product_line')['gross_margin_pct'].agg(['mean', 'std']).reset_index()
    df = df.merge(stats, on='product_line')
    df['margin_z'] = ((df['gross_margin_pct'] - df['mean']) / df['std']).round(3)
    df['margin_anomaly'] = (df['margin_z'].abs() > threshold).astype(int)
    n = df['margin_anomaly'].sum()
    print(f"[ANOMALY] {n} margin anomalies flagged across {df['product_line'].nunique()} product lines")
    return df[['month', 'product_line', 'revenue', 'gross_margin_pct', 'margin_z', 'margin_anomaly']]


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

if __name__ == '__main__':
    df = load_financials('../data/sales_financials.csv')

    yoy          = yoy_growth(df)
    quarterly    = quarterly_summary(df)
    forecasts    = forecast_all_products(df, periods_ahead=6)
    anomalies    = flag_margin_anomalies(df)

    yoy.to_csv('../data/yoy_growth.csv', index=False)
    quarterly.to_csv('../data/quarterly_summary.csv', index=False)
    forecasts.to_csv('../data/revenue_forecast.csv', index=False)
    anomalies.to_csv('../data/margin_anomalies.csv', index=False)

    print("\n--- YoY Growth ---")
    print(yoy.to_string(index=False))
