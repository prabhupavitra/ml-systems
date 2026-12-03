from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from statsmodels.tsa.stattools import acf, pacf


def plot_acf_pacf(
    data: Any,
    col: str | None = None,
    order_by: str | None = None,
    lags: int = 20,
    alpha: float = 0.05,
) -> go.Figure:
    """Return a side-by-side Plotly ACF/PACF figure from a DataFrame or array."""
    # 1. Handle PySpark DataFrame without requiring pyspark as a hard dependency
    if hasattr(data, "toPandas") and hasattr(data, "select"):
        if col is None:
            raise ValueError("Please specify `col` for a PySpark DataFrame.")
        df_spark = data.orderBy(order_by) if order_by else data
        clean = df_spark.select(col).dropna().toPandas()[col].to_numpy(dtype=float)

    # 2. Handle Pandas DataFrame
    elif isinstance(data, pd.DataFrame):
        target_col = col or data.columns[0]
        df_pd = data.sort_values(order_by) if order_by else data
        clean = df_pd[target_col].dropna().to_numpy(dtype=float)

    # 3. Handle Pandas Series, list, or NumPy array
    else:
        arr = np.asarray(data, dtype=float)
        clean = arr[~np.isnan(arr)]

    # Initialize 1x2 subplot grid with shared y-axis
    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, subplot_titles=("ACF", "PACF")
    )

    # Compute and plot ACF (col=1) and PACF (col=2)
    results = [
        acf(clean, nlags=lags, alpha=alpha),
        pacf(clean, nlags=lags, alpha=alpha),
    ]

    for subplot_col, (vals, ci) in enumerate(results, start=1):
        x = np.arange(len(vals))
        band = ci[:, 1] - vals  # Center confidence interval around zero

        fig.add_traces(
            [
                # Shaded confidence interval band
                go.Scatter(
                    x=np.r_[x, x[::-1]],
                    y=np.r_[band, -band[::-1]],
                    fill="toself",
                    fillcolor="rgba(31, 119, 180, 0.2)",
                    line_width=0,
                    hoverinfo="skip",
                ),
                # Vertical stem lines
                go.Bar(
                    x=x,
                    y=vals,
                    width=0.08,
                    marker_color="#1f77b4",
                    hoverinfo="skip",
                ),
                # Correlation data markers
                go.Scatter(
                    x=x,
                    y=vals,
                    mode="markers",
                    marker={"color": "#1f77b4", "size": 8},
                    hovertemplate="Lag: %{x}<br>Value: %{y:.4f}<extra></extra>",
                ),
            ],
            rows=1,
            cols=subplot_col,
        )

    # Add zero baseline and format layout
    title_label = f"ACF & PACF ({col})" if col else "ACF & PACF"
    fig.add_hline(y=0, line_width=1, line_color="black")
    fig.update_xaxes(title_text="Lag")
    fig.update_layout(
        title=title_label,
        yaxis_title="Correlation",
        yaxis_range=[-0.2, 1.1],
        template="plotly_white",
        showlegend=False,
        height=420,
        width=1000,
    )

    return fig
