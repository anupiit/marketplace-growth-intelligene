"""Visual system of the MGIP app (Phase 7F): restrained, theme-aware, one palette.

Colours follow the validated categorical palette (blue, orange, aqua first: the first three slots
pass every colour-vision check together) and the fixed status palette. Status colours always come
with a text label, never alone. Text uses the theme's own ink, so light and dark both work.
"""

from __future__ import annotations

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
STATUS = {"good": "#0ca30c", "warning": "#fab219", "serious": "#ec835a", "critical": "#d03b3b"}
TIER_STATUS = {"low": "good", "medium": "warning", "high": "critical", "insufficient_data": None}

CSS = """
<style>
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }
h1 { font-weight: 650; letter-spacing: -0.01em; }
h2, h3 { font-weight: 600; }
[data-testid="stMetricValue"] { font-size: 1.55rem; font-variant-numeric: tabular-nums; }
[data-testid="stMetricLabel"] p { font-size: 0.85rem; opacity: 0.85; }
.mgip-subtle { opacity: 0.75; font-size: 0.9rem; }
.mgip-disclaimer { border-left: 3px solid #eda100; padding: 0.5rem 0.9rem; font-size: 0.85rem;
                   opacity: 0.9; margin-top: 1.5rem; }
.mgip-tag { display: inline-block; padding: 0.05rem 0.5rem; border-radius: 999px;
            font-size: 0.75rem; border: 1px solid rgba(128,128,128,0.45); margin-right: 0.3rem; }
</style>
"""
