"""Shared presentation for the Treasury dashboard."""

import base64
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Red is kept for losses, so no series is drawn in it.
BLUE, ORANGE, TEAL, PURPLE, SLATE = COLORS = (
    "#1b3a6b",
    "#c9861a",
    "#2a8c8c",
    "#7b5ea7",
    "#6b7280",
)
LOSS = "#c0392b"
INK = "#14213d"
SERIF = "Georgia, 'Times New Roman', serif"
# No mode bar to cover titles; fixed axes below keep a touch from zooming the page's charts.
PLOT_CONFIG = {"displayModeBar": False, "scrollZoom": False}
HEADER_IMAGE = Path(__file__).resolve().parents[1] / "assets" / "header.jpg"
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
        font={"family": "Arial, sans-serif", "color": INK, "size": 13},
        title={"x": 0, "xanchor": "left", "font": {"size": 18, "family": SERIF}},
        dragmode=False,
        xaxis={"showgrid": False, "automargin": True, "zeroline": False, "fixedrange": True},
        yaxis={
            "gridcolor": "#e5eaf0",
            "showgrid": True,
            "zerolinecolor": "#aab6c2",
            "automargin": True,
            "fixedrange": True,
        },
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom"},
        hovermode="x unified",
        hoverlabel={"namelength": -1},
        margin={"l": 40, "r": 16, "t": 100, "b": 48},
        barmode="group",
    )
)


def header(title: str, sentence: str, image: Path = HEADER_IMAGE) -> None:
    """Page title, one sentence and a thin strip drawn from the project's data."""
    st.html(
        '<style>[class*="st-key-loss-"] [data-testid="stMetricValue"] '
        f"{{color: {LOSS};}}</style>"
    )
    st.title(title)
    st.write(sentence)
    if image.is_file():
        data = base64.b64encode(image.read_bytes()).decode("ascii")
        # The fixed aspect ratio reserves the space before the image is decoded.
        st.html(
            f'<img src="data:image/jpeg;base64,{data}" alt="" '
            'style="display:block;width:100%;aspect-ratio:8/1;object-fit:cover">'
        )


def surplus_metric(column, label: str, value: str, **options: object) -> None:
    """A surplus change card; a loss is printed in red and keeps its minus sign."""
    if value.startswith("-"):
        column = column.container(key="loss-" + "".join(c for c in label if c.isalnum()))
    column.metric(label, value, **options)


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
    st.plotly_chart(figure, theme=None, config=PLOT_CONFIG)


def table(
    frame: pd.DataFrame, formats: Mapping[str, str], links: tuple[str, ...] = ()
) -> None:
    """Keep numeric columns sortable and round only for display."""
    config = {name: st.column_config.NumberColumn(format=fmt) for name, fmt in formats.items()}
    config |= {name: st.column_config.LinkColumn(display_text="Open") for name in links}
    st.dataframe(frame, column_config=config, hide_index=True)
