"""Shared presentation for the Treasury dashboard."""

from collections.abc import Mapping

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BLUE, ORANGE, GREEN, PURPLE, SLATE = COLORS = (
    "#1f4e79",
    "#d95f02",
    "#2ca02c",
    "#7b5ea7",
    "#5f6b7a",
)
PORTFOLIOS = {
    "classical": "Redington",
    "curve_matched": "KRD-optimized",
    "unimmunized": "Un-immunized",
}

TEMPLATE = go.layout.Template(
    layout=go.Layout(
        colorway=COLORS,
        plot_bgcolor="white",
        paper_bgcolor="white",
        font={"family": "Arial, sans-serif", "color": "#1c2430", "size": 13},
        title={"x": 0, "xanchor": "left", "font": {"size": 18}},
        xaxis={"showgrid": False, "automargin": True, "zeroline": False},
        yaxis={
            "gridcolor": "#e5eaf0",
            "showgrid": True,
            "zerolinecolor": "#aab6c2",
            "automargin": True,
        },
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        hovermode="x unified",
        hoverlabel={"namelength": -1},
        margin={"l": 40, "r": 16, "t": 100, "b": 48},
        barmode="group",
    )
)


def chart(
    figure: go.Figure,
    title: str,
    x_title: str,
    y_title: str,
    hover: str,
    height: int = 410,
) -> None:
    """Apply the same layout and value units to every interactive chart."""
    figure.update_layout(
        template=TEMPLATE, title=title, xaxis_title=x_title, yaxis_title=y_title, height=height
    )
    figure.update_traces(hovertemplate=hover + "<extra>%{fullData.name}</extra>")
    st.plotly_chart(figure, theme=None)


def table(frame: pd.DataFrame, formats: Mapping[str, str]) -> None:
    """Keep numeric columns sortable and round only for display."""
    st.dataframe(
        frame,
        column_config={
            name: st.column_config.NumberColumn(format=fmt) for name, fmt in formats.items()
        },
        hide_index=True,
    )
