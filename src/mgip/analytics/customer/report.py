"""`mgip analyze customers`: a SYNTHETIC-labelled customer analytics report (Markdown + PNG charts).

Every number is queried from the mart or computed at run time (Kaplan-Meier on purchase
intervals). Nothing is hardcoded. Findings describe the synthetic dataset, whose behaviour comes
from documented generator assumptions, not from a real business.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sqlalchemy import Engine, text

from mgip.analytics.customer.config import CustomerAnalyticsConfig
from mgip.analytics.customer.survival import kaplan_meier, quantile_time, survival_at

# Reference palette (dataviz skill, light mode), validated: blue + orange pass all checks
SERIES = ("#2a78d6", "#eb6834")
INK, INK_2, MUTED, GRID, BASE, SURFACE = (
    "#0b0b0b",
    "#52514e",
    "#898781",
    "#e1e0d9",
    "#c3c2b7",
    "#fcfcfb",
)
SYNTHETIC = "SYNTHETIC DATA: patterns reflect generator assumptions, not a real business"
TOP_20PCT_DECILE = 2  # deciles 1-2 = top 20% of customers
RANK_CAP = 10  # v_repeat_by_occasion_rank caps the rank at 10 (= 10 or more)
SEGMENT_ORDER = (
    "champions",
    "loyal",
    "potential_loyalist",
    "new",
    "needs_attention",
    "at_risk",
    "lost",
)


@dataclass
class ReportResult:
    path: Path
    figures: list[Path]
    facts: dict[str, Any]


def _q(engine: Engine, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    with engine.connect() as conn:
        conn.exec_driver_sql("SET TimeZone = 'UTC'")
        return pd.read_sql(text(sql), conn, params=params, coerce_float=False)


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [{str(k): v for k, v in r.items()} for r in df.to_dict("records")]


def _style(ax: Axes, title: str, subtitle: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASE)
    ax.tick_params(colors=MUTED, labelcolor=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=18)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9)
    ax.figure.text(0.01, 0.01, SYNTHETIC, color=MUTED, fontsize=7.5)


def _save(fig: Figure, path: Path) -> Path:
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def build_report(engine: Engine, cfg: CustomerAnalyticsConfig, out_dir: Path) -> ReportResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = _q(
        engine, "SELECT run_id, snapshot_ts, snapshot_date, window_start_date FROM mart.kpi_params"
    ).iloc[0]
    snap = params["snapshot_date"]
    figures: list[Path] = []
    facts: dict[str, Any] = {"run_id": params["run_id"], "snapshot": str(params["snapshot_ts"])}

    # ---------------------------------------------------------------- segments at the data end
    seg = _q(
        engine,
        "SELECT segment, customers, share_of_buyers, merchandise_value, share_of_value, avg_recency_days, "
        "avg_frequency FROM mart.v_customer_segment_summary WHERE asof_date = :d",
        {"d": snap},
    )
    seg["order"] = seg["segment"].map({s: i for i, s in enumerate(SEGMENT_ORDER)})
    seg = seg.sort_values("order")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bars = ax.barh(seg["segment"], seg["customers"].astype(int), color=SERIES[0], height=0.6)
    ax.invert_yaxis()
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.grid(axis="y", visible=False)
    for b, share in zip(bars, seg["share_of_buyers"].tolist(), strict=True):
        ax.text(
            b.get_width(),
            b.get_y() + b.get_height() / 2,
            f"  {float(share):.1%}",
            va="center",
            color=INK_2,
            fontsize=8.5,
        )
    _style(
        ax,
        "Customer segments at the data-end snapshot",
        f"Buyers per RFM segment, as of {snap} (share of buyers)",
    )
    figures.append(_save(fig, out_dir / "segments.png"))

    # ---------------------------------------------------------------- states, churn and reactivation
    states = _q(engine, "SELECT * FROM mart.v_customer_state_summary ORDER BY asof_date")
    outcomes = _q(engine, "SELECT * FROM mart.v_customer_churn_outcomes ORDER BY asof_date")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        pd.to_datetime(states["asof_date"]),
        states["observed_churn_rate"].astype(float),
        color=SERIES[0],
        lw=2,
        label="Observed churned share (state at T)",
    )
    ax.plot(
        pd.to_datetime(outcomes["asof_date"]),
        outcomes["forward_churn_rate"].astype(float),
        color=SERIES[1],
        lw=2,
        label=f"Forward churn: no purchase in next {cfg.inactivity_horizon_days} d (mature only)",
    )
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    _style(
        ax,
        "Observed churn vs forward churn",
        "Immature buyers (tenure < H) excluded; observed share starts once the first buyers reach H tenure",
    )
    figures.append(_save(fig, out_dir / "churn.png"))

    # ---------------------------------------------------------------- time to next purchase (KM)
    iv = _q(engine, "SELECT duration_days, is_censored, gap_days FROM mart.fct_purchase_intervals")
    km = kaplan_meier(
        iv["duration_days"].astype(float).to_numpy(), (~iv["is_censored"].astype(bool)).to_numpy()
    )
    h = cfg.inactivity_horizon_days
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.step(km["time"], 1 - km["survival"], where="post", color=SERIES[0], lw=2)
    ax.axvline(h, color=MUTED, lw=1, ls="--")
    ax.text(h, 0.02, f"  H = {h} d", color=INK_2, fontsize=8.5)
    ax.set_xlim(0, 730)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Days since purchase occasion", color=INK_2, fontsize=9)
    _style(
        ax,
        "Probability of a repeat purchase within t days",
        "Kaplan-Meier over all purchase occasions (open gaps censored)",
    )
    figures.append(_save(fig, out_dir / "time_to_next_purchase.png"))
    gaps = iv["gap_days"].dropna().astype(float)
    km_median = quantile_time(km, 0.5)
    facts["km_median_days"] = None if km_median is None else round(km_median, 1)
    facts["p_no_repurchase_h"] = survival_at(km, h)
    facts["p_no_repurchase_365"] = survival_at(km, 365)
    facts["observed_gap_quantiles"] = [
        round(float(gaps.quantile(x)), 1) for x in (0.25, 0.5, 0.75, 0.9)
    ]

    # ---------------------------------------------------------------- new vs returning
    act = _q(engine, "SELECT * FROM mart.agg_customer_activity_monthly ORDER BY month_start")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = pd.to_datetime(act["month_start"])
    ax.bar(
        x,
        act["new_customers"],
        width=24,
        color=SERIES[0],
        label="New",
        edgecolor=SURFACE,
        linewidth=1,
    )
    ax.bar(
        x,
        act["returning_customers"],
        width=24,
        bottom=act["new_customers"],
        color=SERIES[1],
        label="Returning",
        edgecolor=SURFACE,
        linewidth=1,
    )
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    _style(
        ax,
        "Active customers per month: new vs returning",
        "Customers with >= 1 purchase occasion in the month",
    )
    figures.append(_save(fig, out_dir / "new_vs_returning.png"))

    # ---------------------------------------------------------------- value concentration
    dec = _q(engine, "SELECT * FROM mart.v_customer_value_contribution ORDER BY decile")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(dec["decile"].astype(int), dec["nmv_share"].astype(float), color=SERIES[0], width=0.6)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Customer decile by lifetime NMV (1 = top 10%)", color=INK_2, fontsize=9)
    top = float(dec.loc[dec["decile"] == 1, "nmv_share"].iloc[0])
    _style(
        ax,
        "Share of NMV by customer decile",
        f"Top decile holds {top:.1%} of NMV (data-end, approved NMV)",
    )
    figures.append(_save(fig, out_dir / "value_deciles.png"))

    # ---------------------------------------------------------------- tables for the report
    by_seg = _q(engine, "SELECT * FROM mart.v_customer_value_by_segment")
    by_seg["order"] = by_seg["segment"].map({s: i for i, s in enumerate(SEGMENT_ORDER)})
    by_seg = by_seg.sort_values("order")
    rank = _q(engine, "SELECT * FROM mart.v_repeat_by_occasion_rank ORDER BY occasion_rank")
    aff = _q(
        engine,
        "SELECT * FROM mart.v_customer_category_affinity ORDER BY primary_customer_share DESC",
    )
    prof = _q(
        engine,
        "SELECT avg(avg_items_per_order) items, avg(avg_lines_per_order) lines, avg(avg_sellers_per_order) sellers, "
        "percentile_cont(0.5) WITHIN GROUP (ORDER BY occasions_per_30d) rate30, "
        "sum(registered_converted_sessions)::numeric / NULLIF(sum(registered_sessions), 0) reg_conv, "
        "count(*) FILTER (WHERE is_nonpositive_nmv) nonpos, count(*) n FROM mart.agg_customer_profile",
    ).iloc[0]
    kpi = _q(
        engine,
        "SELECT kpi_id, value FROM mart.v_kpi_summary WHERE kpi_id IN "
        "('repeat_purchase_rate_90d','cohort_retention_rate','customer_nmv_12m','aov')",
    ).set_index("kpi_id")["value"]
    mature = outcomes.dropna(subset=["forward_churn_rate"])
    last_mature = mature.iloc[-1] if len(mature) else None

    def pct(v: Any) -> str:
        return "n/a" if v is None or pd.isna(v) else f"{float(v):.1%}"

    lines = [
        "# Customer Analytics Report (Phase 5A)",
        "",
        f"> **{SYNTHETIC}.** Run `{params['run_id']}`, data-end snapshot {params['snapshot_ts']}. Customer lifetimes and",
        "> purchase rates are generated from documented assumptions (config/data_generation.yaml), so the retention",
        "> and churn patterns below describe the synthetic dataset. They are not evidence about real customers.",
        "",
        f"Generated {datetime.now(UTC).isoformat(timespec='seconds')} by `mgip analyze customers`. All values are computed from the mart.",
        "",
        "## Definitions (config/customer_analytics.yaml)",
        "",
        "- Purchase occasion: orders sharing a validated attributed checkout session (same customer) form one occasion.",
        "- As-of features use only orders placed and not cancelled before T. Value = merchandise before refunds (refunds are undated).",
        f"- Inactivity horizon H = {h} days. observed_churned = recency > H and tenure >= H (reversible). immature = tenure < H.",
        f"- Recency bands {list(cfg.rfm.recency_band_max_days)} days; frequency thresholds {list(cfg.rfm.frequency_score_min_occasions)} occasions; "
        f"monetary = tie-aware quintiles within each as-of population.",
        "",
        f"## Segments at {snap}",
        "",
        "| Segment | Buyers | Share | Merchandise share | Avg recency (d) | Avg occasions |",
        "|---|---:|---:|---:|---:|---:|",
        *[
            f"| {r['segment']} | {int(r['customers']):,} | {pct(r['share_of_buyers'])} | {pct(r['share_of_value'])} | "
            f"{float(r['avg_recency_days']):.0f} | {float(r['avg_frequency']):.1f} |"
            for r in _records(seg)
        ],
        "",
        "![segments](segments.png)",
        "",
        "## Value by segment (data-end: approved NMV and platform net revenue kept separate)",
        "",
        "| Segment | Customers | NMV | NMV share | Platform net revenue | Repeat share of NMV | AOV (merchandise) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *[
            f"| {r['segment']} | {int(r['customers']):,} | {float(r['nmv']):,.2f} | {pct(r['nmv_share'])} | {float(r['net_revenue']):,.2f} | "
            f"{pct(r['repeat_nmv_share'])} | {float(r['aov_merchandise']):,.2f} |"
            for r in _records(by_seg)
        ],
        "",
        f"Value concentration: the top 10% of customers by NMV hold {pct(top)}; the top 20% hold "
        f"{pct(dec.loc[dec['decile'] == TOP_20PCT_DECILE, 'cumulative_nmv_share'].iloc[0])}. {int(prof['nonpos'])} buyers have NMV <= 0 "
        f"(fully refunded). Their M score still reflects merchandise before refunds, because refunds are undated "
        f"and M must stay point-in-time. Only a merchandise value <= 0 forces m = 1.",
        "",
        "![value deciles](value_deciles.png)",
        "",
        "## Retention",
        "",
        f"- Approved KPIs: 90-day repeat purchase rate {pct(kpi.get('repeat_purchase_rate_90d'))}; month-1 cohort retention "
        f"{pct(kpi.get('cohort_retention_rate'))}; 12-month customer NMV {float(kpi.get('customer_nmv_12m') or 0):,.2f}.",
        f"- Gap between consecutive occasions (observed) p25 / p50 / p75 / p90: {facts['observed_gap_quantiles']} days.",
        f"- Kaplan-Meier median time to next purchase: {facts['km_median_days']} days. P(no repurchase within {h} d) = "
        f"{pct(facts['p_no_repurchase_h'])}, within 365 d = {pct(facts['p_no_repurchase_365'])}.",
        "",
        "| Occasion rank | Eligible occasions | Repeat within 90 d |",
        "|---:|---:|---:|",
        *[
            f"| {int(r['occasion_rank'])}{'+' if int(r['occasion_rank']) == RANK_CAP else ''} | {int(r['eligible_occasions']):,} | {pct(r['repeat_rate_90d'])} |"
            for r in _records(rank)
        ],
        "",
        "![time to next purchase](time_to_next_purchase.png)",
        "",
        "![new vs returning](new_vs_returning.png)",
        "",
        "## Churn (observed state vs forward outcome; no prediction model)",
        "",
        f"- At {snap}: {int(states.iloc[-1]['active']):,} active, {int(states.iloc[-1]['churned']):,} observed_churned, "
        f"{int(states.iloc[-1]['immature']):,} immature, {int(states.iloc[-1]['never_purchased']):,} registered but never purchased. "
        f"Observed churned share (active + churned only): {pct(states.iloc[-1]['observed_churn_rate'])}.",
        (
            f"- Latest mature outcome window (T = {last_mature['asof_date']}): forward churn {pct(last_mature['forward_churn_rate'])} of "
            f"{int(last_mature['at_risk_population']):,} active/immature buyers; reactivation {pct(last_mature['reactivation_rate'])} of "
            f"{int(last_mature['churned_population']):,} churned buyers. Churn is reversible."
            if last_mature is not None
            else "- No mature outcome window yet."
        ),
        f"- Forward labels for as-of dates later than snapshot - {h} days are NULL (immature), never 0.",
        "",
        "![churn](churn.png)",
        "",
        "## Behaviour (data-end)",
        "",
        f"- Basket: {float(prof['items']):.2f} items, {float(prof['lines']):.2f} lines and {float(prof['sellers']):.2f} sellers per order (customer average).",
        f"- Median purchase rate: {float(prof['rate30']):.2f} occasions per 30 days (customers with >= {cfg.new_customer_window_days} d tenure).",
        f"- Registered-session conversion: {pct(prof['reg_conv'])}. This is a lower bound, because anonymous browsing can only be linked at checkout.",
        "",
        "| Top category | Share of customers (primary category) | Share of merchandise |",
        "|---|---:|---:|",
        *[
            f"| {r['category_name']} | {pct(r['primary_customer_share'])} | {pct(r['merchandise_share'])} |"
            for r in _records(aff)
        ],
        "",
        "## Limitations",
        "",
        "- Synthetic data: retention, churn and value patterns come from generator assumptions (exponential lifetimes, Gamma purchase rates).",
        "- Refunds and return decisions are undated, so historical value is merchandise before refunds. The data-end view uses approved NMV.",
        "- The three-year window starts at the marketplace launch, so early cohorts have more observable history than recent ones.",
        "- Phase 5A builds labels only: no churn or CLV prediction model was trained.",
    ]
    path = out_dir / "customer_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    facts["segments"] = {r["segment"]: int(r["customers"]) for r in _records(seg)}
    return ReportResult(path, figures, facts)
