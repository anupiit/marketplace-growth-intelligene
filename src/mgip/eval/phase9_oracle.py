"""Independent expected results for the Phase 9F evaluation.

Nothing in this module calls the code under test (the 7D operations, the 9B rules, the 9C
diagnoser, the 9E summary). It re-implements, from the WRITTEN definitions only:

* the two contribution methods of docs/AI_ANALYST.md (diagnosis) (additive; midpoint
  rate/mix split: mix = (w1 - w0)(r0 + r1)/2, rate = (r1 - r0)(w0 + w1)/2);
* the seven 9B rules and their materiality screens, reading the thresholds straight from
  ``config/insight_rules.yaml`` with ``yaml`` (not through the engine's config model);
* the FULL-dataset quantities, with fixed read-only queries written for the evaluation and run as
  the owner/app role. Totals come from the MONTHLY KPI views (the approved templates read the
  daily aggregate), segment rules from the fact tables. The queries are evaluation code: the
  analyst cannot reach them, they are not templates, and they share only the mart's column
  definitions
  (``is_due``, ``is_on_time``, ``is_return_mature`` ...) with the approved templates.

Arithmetic is exact (``Decimal`` with 60 significant digits).
"""

from __future__ import annotations

import statistics
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Any

import yaml

from mgip.config.settings import PROJECT_ROOT

RULES_FILE = PROJECT_ROOT / "config" / "insight_rules.yaml"
PREC = 60
DECEMBER = 12
NumDen = tuple[Decimal | None, Decimal | None]


def D(x: Any) -> Decimal:  # noqa: N802 (short helper)
    return x if isinstance(x, Decimal) else Decimal(str(x))


def thresholds(path: Path = RULES_FILE) -> dict[str, Any]:
    raw: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return raw


def div(n: Decimal | None, d: Decimal | None) -> Decimal | None:
    if n is None or d is None or d == 0:
        return None
    with localcontext() as c:
        c.prec = PREC
        return n / d


# ---------------------------------------------------------------------------- contributions
@dataclass
class Split:
    method: str
    total_change: Decimal | None
    parts: dict[str, Decimal]  # segment -> contribution
    rate: dict[str, Decimal] = field(default_factory=dict)
    mix: dict[str, Decimal] = field(default_factory=dict)
    shares: dict[str, Decimal | None] = field(default_factory=dict)

    @property
    def reconciliation(self) -> Decimal | None:
        if self.total_change is None:
            return None
        with localcontext() as c:
            c.prec = PREC
            return sum(self.parts.values(), Decimal(0)) - self.total_change


def additive(cur: Mapping[str, Decimal], prev: Mapping[str, Decimal]) -> Split:
    """Sum KPIs: each segment contributes its own change (a missing segment counts as absent)."""
    with localcontext() as c:
        c.prec = PREC
        keys = sorted(set(cur) | set(prev))
        parts = {k: cur.get(k, Decimal(0)) - prev.get(k, Decimal(0)) for k in keys}
        total = sum(cur.values(), Decimal(0)) - sum(prev.values(), Decimal(0))
        shares = {k: (v / total if total != 0 else None) for k, v in parts.items()}
    return Split("additive", total, parts, shares=shares)


def shared_denominator(
    cur: Mapping[str, Decimal], prev: Mapping[str, Decimal], d1: Decimal, d0: Decimal
) -> Split:
    """Cancellation reasons: every reason shares the period's placed orders as denominator."""
    with localcontext() as c:
        c.prec = PREC
        keys = sorted(set(cur) | set(prev))
        parts = {k: cur.get(k, Decimal(0)) / d1 - prev.get(k, Decimal(0)) / d0 for k in keys}
        total = sum(cur.values(), Decimal(0)) / d1 - sum(prev.values(), Decimal(0)) / d0
        shares = {k: (v / total if total != 0 else None) for k, v in parts.items()}
    return Split("additive", total, parts, shares=shares)


def rate_mix(
    cur: Mapping[str, tuple[Decimal, Decimal]], prev: Mapping[str, tuple[Decimal, Decimal]]
) -> Split:
    """Pooled rate R = sum(w_i r_i), w_i = den_i / sum(den). Midpoint split per segment; a segment
    present in one period keeps its own rate for the missing one (no rate change)."""
    with localcontext() as c:
        c.prec = PREC
        d1 = sum((v[1] for v in cur.values()), Decimal(0))
        d0 = sum((v[1] for v in prev.values()), Decimal(0))
        if d1 == 0 or d0 == 0:
            return Split("rate_mix", None, {})
        r_pool1 = sum((v[0] for v in cur.values()), Decimal(0)) / d1
        r_pool0 = sum((v[0] for v in prev.values()), Decimal(0)) / d0
        parts: dict[str, Decimal] = {}
        rate: dict[str, Decimal] = {}
        mix: dict[str, Decimal] = {}
        for k in sorted(set(cur) | set(prev)):
            n1, den1 = cur.get(k, (Decimal(0), Decimal(0)))
            n0, den0 = prev.get(k, (Decimal(0), Decimal(0)))
            w1, w0 = den1 / d1, den0 / d0
            r1 = n1 / den1 if den1 else None
            r0 = n0 / den0 if den0 else None
            r1 = r0 if r1 is None else r1
            r0 = r1 if r0 is None else r0
            if r0 is None or r1 is None:  # no denominator in either period
                continue
            mix[k] = (w1 - w0) * (r0 + r1) / 2
            rate[k] = (r1 - r0) * (w0 + w1) / 2
            parts[k] = mix[k] + rate[k]
        total = r_pool1 - r_pool0
        shares = {k: (v / total if total != 0 else None) for k, v in parts.items()}
    return Split("rate_mix", total, parts, rate, mix, shares)


# ---------------------------------------------------------------------------- rule oracles
@dataclass
class RuleVerdict:
    status: str  # fired | not_fired | not_assessed | not_applicable
    reason: str
    segments: tuple[str, ...] = ()
    provisional: bool = False
    measures: Mapping[str, Decimal | None] = field(default_factory=dict)


def _rel(cur: Decimal, prev: Decimal) -> Decimal | None:
    return None if prev == 0 else (cur - prev) / abs(prev)


def _rate_screen(c: NumDen, p: NumDen, t: Mapping[str, Any], count_denominator: bool) -> bool:
    """KPI-level rate materiality. Raises _NA when the change cannot be judged."""
    if count_denominator:
        pops = (c[1], p[1])
        if any(x is None or x < int(t["min_population"]) for x in pops):
            raise _NA("population below the minimum in a period")
    r1, r0 = div(*c), div(*p)
    if r1 is None or r0 is None:
        raise _NA("not measurable in both periods")
    rel = _rel(r1, r0)
    if rel is None:
        raise _NA("the comparison rate is zero")
    return abs(r1 - r0) >= D(t["min_abs_change_pp"]) / 100 and abs(rel) >= D(
        t["min_relative_change"]
    )


class _NA(Exception):  # noqa: N818
    pass


def _days(pair: tuple[date, date, date, date]) -> int:
    cs, ce, ps, pe = pair
    return min((ce - cs).days, (pe - ps).days) + 1


def rule_i01(facts: Mapping[str, Any], cfg: Mapping[str, Any]) -> RuleVerdict:
    g1, g0, n1, n0 = (facts.get(k) for k in ("gmv_cur", "gmv_prev", "nmv_cur", "nmv_prev"))
    if g1 is None or g0 is None or n1 is None or n0 is None:
        return RuleVerdict("not_assessed", "GMV or NMV missing for a period")
    if g1 <= 0 or g0 <= 0:
        return RuleVerdict("not_assessed", "GMV zero or negative: ratio undefined")
    with localcontext() as c:
        c.prec = PREC
        r1, r0 = n1 / g1, n0 / g0
        if r0 <= 0:
            return RuleVerdict("not_assessed", "NMV zero or negative in the comparison period")
        rc = (r1 - r0) / abs(r0)
    m = {"ratio_current": r1, "ratio_previous": r0, "ratio_change": rc}
    fired = abs(rc) >= D(cfg["rules"]["I01"]["min_ratio_change"])
    return RuleVerdict(
        "fired" if fired else "not_fired",
        "ratio change vs threshold",
        (),
        bool(facts.get("nmv_immature")),
        m,
    )


def rule_i02(facts: Mapping[str, Any], cfg: Mapping[str, Any]) -> RuleVerdict:  # noqa: PLR0911
    t = cfg["materiality"]["rate"]
    conv_c, conv_p = facts.get("conv_cur"), facts.get("conv_prev")
    ab_c, ab_p = facts.get("abandon_cur"), facts.get("abandon_prev")
    if conv_c is None or conv_p is None:
        return RuleVerdict("not_assessed", "conversion missing for a period")
    try:
        material = _rate_screen(conv_c, conv_p, t, True)
    except _NA as exc:
        return RuleVerdict("not_assessed", f"conversion: {exc}")
    r1, r0 = div(*conv_c), div(*conv_p)
    if r1 is None or r0 is None:  # unreachable after the screen; explicit, not asserted
        return RuleVerdict("not_assessed", "conversion not measurable")
    if not (material and r1 > r0):
        return RuleVerdict(
            "not_fired",
            "conversion did not improve materially",
            measures={"conversion_change": r1 - r0},
        )
    if ab_c is None or ab_p is None:
        return RuleVerdict("not_assessed", "cart abandonment missing for a period")
    try:
        _rate_screen(ab_c, ab_p, t, True)
    except _NA as exc:
        return RuleVerdict("not_assessed", f"abandonment: {exc}")
    a1, a0 = div(*ab_c), div(*ab_p)
    if a1 is None or a0 is None:
        return RuleVerdict("not_assessed", "abandonment not measurable")
    not_improved = a1 >= a0  # lower is better: equal or higher is "not improved"
    hist = [v for v in facts.get("abandon_hist", []) if v is not None]
    months = int(cfg["rules"]["I02"]["history_months"])
    high: bool | None = None
    med = None
    if len(hist) >= months:
        med = statistics.median(hist)
        high = a1 >= med
    m = {"conversion_change": r1 - r0, "abandonment_change": a1 - a0, "abandonment_median": med}
    if not not_improved and high is None:
        return RuleVerdict("not_assessed", "abandonment improved; history incomplete", measures=m)
    if not (not_improved or high):
        return RuleVerdict("not_fired", "abandonment improved and below its median", measures=m)
    return RuleVerdict("fired", "thresholds met", measures=m)


def rule_i03(facts: Mapping[str, Any], cfg: Mapping[str, Any]) -> RuleVerdict:
    c3 = cfg["rules"]["I03"]
    top = int(c3["top_n"])
    shares: list[Decimal] = []
    for tag in ("cur", "prev"):
        sellers = facts.get(f"sellers_{tag}")
        total = facts.get(f"gmv_{tag}")
        scope = facts.get(f"scope_{tag}")
        if not sellers or total is None:
            return RuleVerdict("not_assessed", f"seller ranking or total missing ({tag})")
        if (scope if scope is not None else len(sellers)) < int(c3["min_sellers_in_scope"]) or len(
            sellers
        ) < top:
            return RuleVerdict("not_assessed", "too few sellers in scope")
        if total == 0:
            return RuleVerdict("not_assessed", "GMV total is zero")
        with localcontext() as c:
            c.prec = PREC
            shares.append(sum(sorted(sellers, reverse=True)[:top], Decimal(0)) / total)
    s1, s0 = shares
    level = s1 >= D(c3["min_share"])
    rising = (s1 - s0) >= D(c3["min_share_change_pp"]) / 100
    m = {"share_current": s1, "share_previous": s0, "share_change": s1 - s0}
    return RuleVerdict(
        "fired" if (level or rising) else "not_fired", "share thresholds", measures=m
    )


def rule_segments(
    rule: str, facts: Mapping[str, Any], cfg: Mapping[str, Any], higher_is_better: bool
) -> RuleVerdict:
    t = cfg["materiality"]["segment_rate"]
    min_days = int(cfg["rules"].get(rule, {}).get("min_period_days", 1))
    if _days(facts["pair"]) < min_days:
        return RuleVerdict("not_applicable", f"periods shorter than {min_days} days")
    cur: Mapping[str, NumDen] = facts.get("seg_cur") or {}
    prev: Mapping[str, NumDen] = facts.get("seg_prev") or {}
    if not cur or not prev:
        return RuleVerdict("not_assessed", "no segment rows for a period")
    assessed = 0
    adverse: list[tuple[Decimal, str]] = []
    for k in sorted(set(cur) & set(prev)):
        r1, r0 = div(*cur[k]), div(*prev[k])
        if r1 is None or r0 is None:
            continue
        d1, d0 = cur[k][1], prev[k][1]
        if (
            d1 is None
            or d0 is None
            or d1 < int(t["min_population"])
            or d0 < int(t["min_population"])
        ):
            continue
        assessed += 1
        delta = r1 - r0
        worse = delta < 0 if higher_is_better else delta > 0
        if worse and abs(delta) >= D(t["min_abs_change_pp"]) / 100:
            adverse.append((abs(delta), k))
    if assessed == 0:
        return RuleVerdict("not_assessed", "no segment has the minimum population")
    adverse.sort(key=lambda x: (-x[0], x[1]))
    segs = tuple(k for _, k in adverse)
    m: dict[str, Decimal | None] = {"assessed": Decimal(assessed)}
    return RuleVerdict("fired" if adverse else "not_fired", "segment screen", segs, measures=m)


def rule_i06(facts: Mapping[str, Any], cfg: Mapping[str, Any]) -> RuleVerdict:
    t = cfg["materiality"]["rate"]
    cur, prev = facts.get("reasons_cur"), facts.get("reasons_prev")
    d1, d0 = facts.get("placed_cur"), facts.get("placed_prev")
    if not cur or not prev or d1 is None or d0 is None:
        return RuleVerdict("not_assessed", "no cancellation rows for a period")
    n1 = sum(cur.values(), Decimal(0))
    n0 = sum(prev.values(), Decimal(0))
    try:
        material = _rate_screen((n1, d1), (n0, d0), t, True)
    except _NA as exc:
        return RuleVerdict("not_assessed", str(exc))
    if not material:
        return RuleVerdict("not_fired", "rate change below materiality")
    split = shared_denominator(cur, prev, d1, d0)
    defined = [(v, k) for k, v in split.shares.items() if v is not None]
    if not defined:
        return RuleVerdict("not_fired", "no share of change defined")
    best, key = max(defined)
    m = {"best_share": best}
    if best < D(cfg["rules"]["I06"]["min_share_of_change"]):
        return RuleVerdict("not_fired", "no reason reaches the share threshold", measures=m)
    return RuleVerdict("fired", "thresholds met", (key,), measures=m)


def rule_i07(facts: Mapping[str, Any], cfg: Mapping[str, Any]) -> RuleVerdict:
    t = cfg["materiality"]["rate"]
    cur, prev = facts.get("cat_cur"), facts.get("cat_prev")
    if not cur or not prev:
        return RuleVerdict("not_assessed", "no category rows for a period")
    n1 = sum((v[0] for v in cur.values()), Decimal(0))
    d1 = sum((v[1] for v in cur.values()), Decimal(0))
    n0 = sum((v[0] for v in prev.values()), Decimal(0))
    d0 = sum((v[1] for v in prev.values()), Decimal(0))
    try:
        material = _rate_screen((n1, d1), (n0, d0), t, False)  # money denominator: no minimum
    except _NA as exc:
        return RuleVerdict("not_assessed", str(exc))
    if not material:
        return RuleVerdict("not_fired", "take-rate change below materiality")
    split = rate_mix(cur, prev)
    mix_sum = sum(split.mix.values(), Decimal(0))
    rate_sum = sum(split.rate.values(), Decimal(0))
    m = {"mix_sum": mix_sum, "rate_sum": rate_sum}
    if abs(mix_sum) < abs(rate_sum):
        return RuleVerdict("not_fired", "rate component larger than mix", measures=m)
    return RuleVerdict(
        "fired",
        "mix component at least as large",
        provisional=bool(facts.get("take_immature")),
        measures=m,
    )


def judge(  # noqa: PLR0911 (one return per rule)
    rule: str, facts: Mapping[str, Any], cfg: Mapping[str, Any] | None = None
) -> RuleVerdict:
    cfg = cfg or thresholds()
    if rule == "I01":
        return rule_i01(facts, cfg)
    if rule == "I02":
        return rule_i02(facts, cfg)
    if rule == "I03":
        return rule_i03(facts, cfg)
    if rule == "I04":
        return rule_segments("I04", facts, cfg, higher_is_better=True)
    if rule == "I05":
        return rule_segments("I05", facts, cfg, higher_is_better=False)
    if rule == "I06":
        return rule_i06(facts, cfg)
    if rule == "I07":
        return rule_i07(facts, cfg)
    raise ValueError(rule)


# ---------------------------------------------------------------------------- FULL dataset
# Fixed, read-only evaluation queries (owner/app role). Totals: MONTHLY views, whole months only.
TOTALS_SQL = {
    "value": "SELECT sum(gmv), sum(nmv), sum(net_revenue), sum(order_count), "
    "sum(aov_numerator), sum(non_cancelled_orders), bool_or(NOT is_refund_mature) "
    "FROM mart.v_kpi_value_monthly WHERE month_start BETWEEN :a AND :b",
    "funnel": "SELECT sum(converted_sessions), sum(eligible_sessions), "
    "sum(abandoned_cart_sessions), sum(cart_sessions) "
    "FROM mart.v_kpi_funnel_monthly WHERE month_start BETWEEN :a AND :b",
    "cancel": "SELECT sum(cancelled_orders), sum(placed_orders) "
    "FROM mart.v_kpi_cancellation_monthly WHERE month_start BETWEEN :a AND :b",
    "ontime": "SELECT sum(on_time_shipments), sum(due_shipments) "
    "FROM mart.v_kpi_on_time_delivery_monthly WHERE month_start BETWEEN :a AND :b",
    "days": "SELECT sum(delivery_days_sum), sum(delivered_shipments) "
    "FROM mart.v_kpi_delivery_days_monthly WHERE month_start BETWEEN :a AND :b",
    "returns": "SELECT sum(returned_lines), sum(return_eligible_lines) "
    "FROM mart.v_kpi_return_rate_monthly WHERE month_start BETWEEN :a AND :b",
    "margin": "SELECT sum(gross_margin_amount), sum(kept_line_total) "
    "FROM mart.v_kpi_gross_margin_monthly WHERE month_start BETWEEN :a AND :b",
}
SEGMENT_SQL = {
    "carrier": "SELECT carrier, count(*) FILTER (WHERE is_on_time), count(*) FILTER (WHERE is_due) "
    "FROM mart.fct_shipments WHERE promised_delivery_date BETWEEN :a AND :b "
    "GROUP BY carrier",
    "category_returns": "SELECT p.top_category_name, "
    "count(*) FILTER (WHERE i.is_return_mature AND i.has_return_request), "
    "count(*) FILTER (WHERE i.is_return_mature) "
    "FROM mart.fct_order_items i JOIN mart.dim_product p USING (product_id) "
    "WHERE i.order_date BETWEEN :a AND :b GROUP BY 1",
    "category_take": "SELECT p.top_category_name, sum(i.net_revenue_amount), sum(i.nmv_amount) "
    "FROM mart.fct_order_items i JOIN mart.dim_product p USING (product_id) "
    "WHERE i.order_date BETWEEN :a AND :b GROUP BY 1",
    "reasons": "SELECT cancellation_reason, count(*) FROM mart.fct_orders "
    "WHERE order_date BETWEEN :a AND :b AND is_cancelled GROUP BY 1",
    "placed": "SELECT count(*) FROM mart.fct_orders WHERE order_date BETWEEN :a AND :b",
    "sellers": "SELECT sum(gross_value) FROM mart.fct_order_items "
    "WHERE order_date BETWEEN :a AND :b GROUP BY seller_id",
    "abandon_months": "SELECT month_start, abandoned_cart_sessions, cart_sessions "
    "FROM mart.v_kpi_funnel_monthly WHERE month_start BETWEEN :a AND :b "
    "ORDER BY 1",
}


def _q(conn: Any, sql: str, a: date, b: date) -> list[tuple[Any, ...]]:
    from sqlalchemy import text  # noqa: PLC0415

    return [tuple(r) for r in conn.execute(text(sql), {"a": a, "b": b}).all()]


def _nd(n: Any, d: Any) -> NumDen:
    return (None if n is None else D(n), None if d is None else D(d))


def full_totals(conn: Any, start: date, end: date) -> dict[str, Any]:
    """KPI numerators/denominators for whole months [start, end] from the monthly views."""
    a, b = start.replace(day=1), end
    v = _q(conn, TOTALS_SQL["value"], a, b)[0]
    f = _q(conn, TOTALS_SQL["funnel"], a, b)[0]
    c = _q(conn, TOTALS_SQL["cancel"], a, b)[0]
    o = _q(conn, TOTALS_SQL["ontime"], a, b)[0]
    dd = _q(conn, TOTALS_SQL["days"], a, b)[0]
    r = _q(conn, TOTALS_SQL["returns"], a, b)[0]
    g = _q(conn, TOTALS_SQL["margin"], a, b)[0]
    return {
        "gmv": _nd(v[0], None),
        "nmv": _nd(v[1], None),
        "net_revenue": _nd(v[2], None),
        "order_count": _nd(v[3], None),
        "aov": _nd(v[4], v[5]),
        "take_rate": _nd(v[2], v[1]),
        "session_conversion_rate": _nd(f[0], f[1]),
        "cart_abandonment_rate": _nd(f[2], f[3]),
        "cancellation_rate": _nd(c[0], c[1]),
        "on_time_delivery_rate": _nd(o[0], o[1]),
        "avg_delivery_days": _nd(dd[0], dd[1]),
        "return_rate": _nd(r[0], r[1]),
        "gross_margin_rate": _nd(g[0], g[1]),
        "_refund_immature": bool(v[6]),
    }


def value_of(nd: NumDen) -> Decimal | None:
    n, d = nd
    return n if d is None and n is not None else div(n, d)


def _seg(rows: list[tuple[Any, ...]]) -> dict[str, NumDen]:
    return {str(k): _nd(n, d) for k, n, d in rows}


def full_facts(conn: Any, pair: tuple[date, date, date, date]) -> dict[str, dict[str, Any]]:
    """Per-rule facts for a whole-month period pair (independent of the engine)."""
    cs, ce, ps, pe = pair
    cur, prev = full_totals(conn, cs, ce), full_totals(conn, ps, pe)
    hist_end = date(cs.year - (cs.month == 1), (cs.month - 2) % DECEMBER + 1, 1)
    hist_start = date(
        hist_end.year - 1 + (hist_end.month == DECEMBER), hist_end.month % DECEMBER + 1, 1
    )  # the 12 months before the period
    hist = _q(conn, SEGMENT_SQL["abandon_months"], hist_start, hist_end)
    sellers = {
        t: [D(x[0]) for x in _q(conn, SEGMENT_SQL["sellers"], a, b)]
        for t, (a, b) in (("cur", (cs, ce)), ("prev", (ps, pe)))
    }

    def seg(name: str) -> dict[str, Any]:
        return {
            "pair": pair,
            "seg_cur": _seg(_q(conn, SEGMENT_SQL[name], cs, ce)),
            "seg_prev": _seg(_q(conn, SEGMENT_SQL[name], ps, pe)),
        }

    def reasons(a: date, b: date) -> dict[str, Decimal]:
        return {str(k): D(n) for k, n in _q(conn, SEGMENT_SQL["reasons"], a, b)}

    def cats(a: date, b: date) -> dict[str, tuple[Decimal, Decimal]]:
        return {str(k): (D(n), D(d)) for k, n, d in _q(conn, SEGMENT_SQL["category_take"], a, b)}

    return {
        "I01": {
            "gmv_cur": cur["gmv"][0],
            "gmv_prev": prev["gmv"][0],
            "nmv_cur": cur["nmv"][0],
            "nmv_prev": prev["nmv"][0],
            "nmv_immature": cur["_refund_immature"],
        },
        "I02": {
            "conv_cur": cur["session_conversion_rate"],
            "conv_prev": prev["session_conversion_rate"],
            "abandon_cur": cur["cart_abandonment_rate"],
            "abandon_prev": prev["cart_abandonment_rate"],
            "abandon_hist": [div(D(n), D(d)) for _, n, d in hist],
        },
        "I03": {
            "sellers_cur": sellers["cur"],
            "sellers_prev": sellers["prev"],
            "scope_cur": len(sellers["cur"]),
            "scope_prev": len(sellers["prev"]),
            "gmv_cur": cur["gmv"][0],
            "gmv_prev": prev["gmv"][0],
        },
        "I04": seg("carrier"),
        "I05": seg("category_returns"),
        "I06": {
            "reasons_cur": reasons(cs, ce),
            "reasons_prev": reasons(ps, pe),
            "placed_cur": D(_q(conn, SEGMENT_SQL["placed"], cs, ce)[0][0]),
            "placed_prev": D(_q(conn, SEGMENT_SQL["placed"], ps, pe)[0][0]),
        },
        "I07": {
            "cat_cur": cats(cs, ce),
            "cat_prev": cats(ps, pe),
            "take_immature": cur["_refund_immature"],
        },
    }


# per (kpi, breakdown): rows (segment, numerator, denominator) for one period; method per the
# written 7D definition (sums additive; rates rate/mix; cancellation reasons share the denominator)
DIM_SQL: dict[tuple[str, str], tuple[str, str]] = {
    ("gmv", "top_category"): (
        "additive",
        "SELECT p.top_category_name, sum(i.gross_value), NULL FROM mart.fct_order_items i "
        "JOIN mart.dim_product p USING (product_id) "
        "WHERE i.order_date BETWEEN :a AND :b GROUP BY 1",
    ),
    ("nmv", "top_category"): (
        "additive",
        "SELECT p.top_category_name, sum(i.nmv_amount), NULL FROM mart.fct_order_items i "
        "JOIN mart.dim_product p USING (product_id) "
        "WHERE i.order_date BETWEEN :a AND :b GROUP BY 1",
    ),
    ("on_time_delivery_rate", "carrier"): ("rate_mix", SEGMENT_SQL["carrier"]),
    ("on_time_delivery_rate", "shipping_method"): (
        "rate_mix",
        "SELECT shipping_method, count(*) FILTER (WHERE is_on_time), "
        "count(*) FILTER (WHERE is_due) "
        "FROM mart.fct_shipments WHERE promised_delivery_date BETWEEN :a AND :b GROUP BY 1",
    ),
    ("return_rate", "top_category"): ("rate_mix", SEGMENT_SQL["category_returns"]),
    ("take_rate", "top_category"): ("rate_mix", SEGMENT_SQL["category_take"]),
    ("cancellation_rate", "cancellation_reason"): (
        "shared",
        "SELECT cancellation_reason, count(*) FILTER (WHERE is_cancelled), "
        "(SELECT count(*) FROM mart.fct_orders WHERE order_date BETWEEN :a AND :b) "
        "FROM mart.fct_orders WHERE order_date BETWEEN :a AND :b AND is_cancelled GROUP BY 1",
    ),
}


def split_from_rows(
    method: str, cur: list[tuple[Any, Any, Any]], prev: list[tuple[Any, Any, Any]]
) -> Split:
    """The independent split of rows (segment, numerator, denominator) of two periods."""
    if method == "additive":
        return additive({str(k): D(n) for k, n, _ in cur}, {str(k): D(n) for k, n, _ in prev})
    if method == "shared":
        d1 = D(cur[0][2]) if cur else Decimal(0)
        d0 = D(prev[0][2]) if prev else Decimal(0)
        return shared_denominator(
            {str(k): D(n) for k, n, _ in cur}, {str(k): D(n) for k, n, _ in prev}, d1, d0
        )
    return rate_mix(
        {str(k): (D(n), D(d)) for k, n, d in cur if d is not None},
        {str(k): (D(n), D(d)) for k, n, d in prev if d is not None},
    )


def full_split(conn: Any, kpi: str, breakdown: str, pair: tuple[date, date, date, date]) -> Split:
    method, sql = DIM_SQL[(kpi, breakdown)]
    cs, ce, ps, pe = pair
    return split_from_rows(method, _q(conn, sql, cs, ce), _q(conn, sql, ps, pe))


def split_json(s: Split) -> dict[str, Any]:
    out: dict[str, Any] = {
        "method": "additive" if s.method != "rate_mix" else "rate_mix",
        "total_change": str(s.total_change),
        "parts": {k: str(v) for k, v in s.parts.items()},
    }
    if s.method == "rate_mix":
        out["rate"] = {k: str(v) for k, v in s.rate.items()}
        out["mix"] = {k: str(v) for k, v in s.mix.items()}
    out["shares"] = {k: (None if v is None else str(v)) for k, v in s.shares.items()}
    return out
