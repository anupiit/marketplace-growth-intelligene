"""Charts (Phase 7F): thin marks, one axis, validated palette, formatted values in tooltips.

Values are plotted from the ``value`` float column of a display frame. Tooltips and tables show the
7D formatted text (``value_text``). A table view is always one click away.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from mgip.app.styles import SERIES

AXIS_FORMAT = {"ratio": ".0%", "share": ".0%", "currency": "$,.0f", "count": ",.0f", "days": ".1f"}


def _axis(df: pd.DataFrame) -> alt.Axis:
    return alt.Axis(
        grid=True, gridOpacity=0.25, format=AXIS_FORMAT.get(df.attrs.get("unit", ""), ",.2f")
    )


def line(df: pd.DataFrame, title: str, *, series: str | None = None, height: int = 260) -> None:
    if df.empty:
        st.info(f"{title}: no data for this selection (not a value of zero).")
        return
    color = (
        alt.Color(
            f"{series}:N",
            scale=alt.Scale(range=list(SERIES)),
            legend=alt.Legend(orient="top", title=None),
        )
        if series
        else alt.value(SERIES[0])
    )
    base = alt.Chart(df.dropna(subset=["value"])).encode(
        x=alt.X("x:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0, tickCount=8)),
        y=alt.Y("value:Q", title=None, axis=_axis(df)),
        color=color,
        tooltip=[
            alt.Tooltip("x:T", title="Period", format="%b %Y"),
            *([alt.Tooltip(f"{series}:N", title="Series")] if series else []),
            alt.Tooltip("value_text:N", title="Value"),
        ],
    )
    chart = base.mark_line(strokeWidth=2) + base.mark_point(size=24, filled=True)
    st.markdown(f"**{title}**")
    st.altair_chart(chart.properties(height=height), width="stretch")


def bars(
    df: pd.DataFrame, title: str, *, height: int | None = None, color: str = SERIES[0]
) -> None:
    if df.empty:
        st.info(f"{title}: no data for this selection (not a value of zero).")
        return
    data = df.dropna(subset=["value"])
    h = height or max(140, 30 * len(data))
    base = alt.Chart(data).encode(
        y=alt.Y("key:N", sort="-x", title=None, axis=alt.Axis(labelLimit=240, labelOverlap=False)),
        x=alt.X("value:Q", title=None, axis=_axis(df)),
        tooltip=[alt.Tooltip("key:N", title="Segment"), alt.Tooltip("value_text:N", title="Value")],
    )
    chart = base.mark_bar(color=color, cornerRadiusEnd=3, height={"band": 0.7}) + base.mark_text(
        align="left", dx=4, fontSize=11
    ).encode(text="value_text:N")
    st.markdown(f"**{title}**")
    st.altair_chart(chart.properties(height=h), width="stretch")


def table(df: pd.DataFrame, columns: dict[str, str]) -> None:
    present = {k: v for k, v in columns.items() if k in df.columns}
    st.dataframe(df[list(present)].rename(columns=present), hide_index=True, width="stretch")
