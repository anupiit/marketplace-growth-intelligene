"""Report specification: pages and visuals of the MGIP dashboard (Phase 6).

Layout grid: 1280 x 720 canvas, 16 px gutters. Header band (title, disclaimer, page navigation),
slicer row, KPI-card row, chart grid. Every value uses an explicit measure from model_spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

W, H, G = 1280, 720, 16
MEASURES_TABLE = "_Measures"


# ------------------------------------------------------------------------------- field refs
@dataclass(frozen=True)
class F:
    table: str
    prop: str
    is_measure: bool

    @property
    def query_ref(self) -> str:
        return f"{self.table}.{self.prop}"

    def expr(self) -> dict[str, Any]:
        kind = "Measure" if self.is_measure else "Column"
        return {kind: {"Expression": {"SourceRef": {"Entity": self.table}}, "Property": self.prop}}


def m(name: str) -> F:
    return F(MEASURES_TABLE, name, True)


def col(table: str, name: str) -> F:
    return F(table, name, False)


@dataclass
class Visual:
    name: str
    vtype: str
    x: int
    y: int
    w: int
    h: int
    roles: dict[str, list[F]] = field(default_factory=dict)
    title: str | None = None
    subtitle: str | F | None = None
    sort: tuple[F, str] | None = None
    objects: dict[str, Any] = field(default_factory=dict)
    container: dict[str, Any] = field(default_factory=dict)


@dataclass
class Page:
    name: str
    display: str
    subtitle: str
    visuals: list[Visual]
    drillthrough: F | None = None
    hidden: bool = False


NAV = [
    ("exec", "Executive"),
    ("funnel", "Funnel"),
    ("customers", "Customers"),
    ("sellers", "Seller Risk"),
    ("products", "Products"),
    ("operations", "Operations"),
    ("reconciliation", "KPI Check"),
]


DISCLAIMER = (
    "SYNTHETIC DATA · generated from documented assumptions · not a real marketplace · "
    "ML probabilities are risk estimates, not guarantees"
)


def footer(page: str) -> Visual:
    return Visual(
        f"{page}_disclaimer",
        "textbox",
        G,
        H - 22,
        900,
        20,
        objects={"_text": [(DISCLAIMER, 8, False, "#6b6a65")]},
    )


def header(page: str, title: str, subtitle: str) -> list[Visual]:
    out = [
        Visual(
            f"{page}_title",
            "textbox",
            G,
            8,
            520,
            48,
            objects={"_text": [(title, 18, True, "#0b0b0b"), (subtitle, 10, False, "#52514e")]},
        ),
    ]
    bw, x = 92, W - G - len(NAV) * 96 + 4
    for i, (target, label) in enumerate(NAV):
        out.append(
            Visual(
                f"{page}_nav_{target}",
                "actionButton",
                x + i * 96,
                14,
                bw,
                32,
                objects={"_button": (label, target, target == page)},
            )
        )
    out.append(footer(page))
    return out


def cards(page: str, y: int, items: list[tuple[str, str | F | None]], h: int = 92) -> list[Visual]:
    n = len(items)
    w = (W - G * (n + 1)) // n
    return [
        Visual(
            f"{page}_card_{i}",
            "card",
            G + i * (w + G),
            y,
            w,
            h,
            roles={"Values": [m(meas)]},
            title=meas,
            subtitle=sub,
        )
        for i, (meas, sub) in enumerate(items)
    ]


def slicer(
    name: str, x: int, y: int, w: int, field_: F, title: str, mode: str = "Dropdown"
) -> Visual:
    return Visual(
        name,
        "slicer",
        x,
        y,
        w,
        52,
        roles={"Values": [field_]},
        title=title,
        objects={"_slicer_mode": mode},
    )


def chart(
    name: str,
    vtype: str,
    x: int,
    y: int,
    w: int,
    h: int,
    *,
    category: list[F],
    values: list[F],
    title: str,
    subtitle: str | F | None = None,
    series: F | None = None,
    sort: tuple[F, str] | None = None,
) -> Visual:
    roles: dict[str, list[F]] = {"Category": category, "Y": values}
    if series is not None:
        roles["Series"] = [series]
    return Visual(name, vtype, x, y, w, h, roles=roles, title=title, subtitle=subtitle, sort=sort)


def table(
    name: str,
    x: int,
    y: int,
    w: int,
    h: int,
    fields: list[F],
    title: str,
    subtitle: str | None = None,
    sort: tuple[F, str] | None = None,
) -> Visual:
    return Visual(
        name,
        "tableEx",
        x,
        y,
        w,
        h,
        roles={"Values": fields},
        title=title,
        subtitle=subtitle,
        sort=sort,
    )


# Row geometry
SLICER_Y, CARD_Y = 64, 128
ROW1_Y, ROW1_H = 232, 232
ROW2_Y, ROW2_H = ROW1_Y + ROW1_H + G, 690 - (ROW1_Y + ROW1_H + G)
THIRD = (W - 4 * G) // 3
HALF = (W - 3 * G) // 2
DATE, MONTH, WEEK = col("Date", "Date"), col("Date", "Month"), col("Date", "Week Start")
CATEGORY, SELLER = col("Product", "Category"), col("Seller", "Seller")


def x3(i: int) -> int:
    return G + i * (THIRD + G)


def x2(i: int) -> int:
    return G + i * (HALF + G)


def exec_page() -> Page:
    p = "exec"
    v = header(p, "Executive Overview", "Marketplace value, demand and risk at a glance")
    v += [
        slicer(f"{p}_s_date", G, SLICER_Y, 400, DATE, "Order date", "Between"),
        slicer(f"{p}_s_cat", G + 416, SLICER_Y, 300, CATEGORY, "Category"),
        slicer(f"{p}_s_seller", G + 732, SLICER_Y, 300, SELLER, "Seller"),
    ]
    v += cards(
        p,
        CARD_Y,
        [
            ("GMV", "List value, all orders"),
            ("NMV", "Net of cancellations and refunds"),
            ("Net Revenue", "Platform commission"),
            ("Orders", "Placed, all statuses"),
            ("AOV", "Non-cancelled orders"),
            ("Take Rate", "Net revenue / NMV"),
            ("Session Conversion Rate", m("Conversion Subtitle")),
            ("On-time Delivery Rate", m("On-time Subtitle")),
        ],
    )
    v += [
        chart(
            f"{p}_gmv_nmv",
            "lineChart",
            G,
            ROW1_Y,
            2 * THIRD + G,
            ROW1_H,
            category=[MONTH],
            values=[m("GMV"), m("NMV")],
            title="GMV vs NMV",
            subtitle="By order month · gap = cancellations and completed refunds",
        ),
        chart(
            f"{p}_revenue",
            "areaChart",
            x3(2),
            ROW1_Y,
            THIRD,
            ROW1_H // 2 - G // 2,
            category=[MONTH],
            values=[m("Net Revenue")],
            title="Platform net revenue",
            subtitle="Commission on NMV by order month",
        ),
        chart(
            f"{p}_orders",
            "clusteredColumnChart",
            x3(2),
            ROW1_Y + ROW1_H // 2 + G // 2,
            THIRD,
            ROW1_H // 2 - G // 2,
            category=[MONTH],
            values=[m("Orders")],
            title="Orders",
            subtitle="Placed orders by month",
        ),
        chart(
            f"{p}_category",
            "clusteredBarChart",
            x3(0),
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[CATEGORY],
            values=[m("NMV")],
            title="NMV by category",
            subtitle="Top-level category · selected period",
            sort=(m("NMV"), "Descending"),
        ),
        chart(
            f"{p}_segments",
            "clusteredBarChart",
            x3(1),
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[col("SegmentSummary", "Segment")],
            values=[m("Segment Value Share")],
            title="Customer segment contribution",
            subtitle="Share of merchandise · latest as-of date · not date-filtered",
            sort=(m("Segment Value Share"), "Descending"),
        ),
        chart(
            f"{p}_risk",
            "clusteredColumnChart",
            x3(2),
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[col("SellerRiskLatest", "Risk Tier")],
            values=[m("Sellers in Tier")],
            title="Seller risk tiers (rule policy)",
            subtitle="Data-end snapshot · insufficient = < 20 lines",
        ),
    ]
    return Page(p, "Executive Overview", "", v)


def funnel_page() -> Page:
    p = "funnel"
    v = header(p, "Funnel & Traffic", "Sessions to orders under the approved attribution rules")
    v += [
        slicer(f"{p}_s_date", G, SLICER_Y, 400, DATE, "Session date", "Between"),
        slicer(f"{p}_s_channel", G + 416, SLICER_Y, 240, col("Sessions", "Channel"), "Channel"),
        slicer(f"{p}_s_device", G + 672, SLICER_Y, 240, col("Sessions", "Device"), "Device"),
        slicer(
            f"{p}_s_visitor",
            G + 928,
            SLICER_Y,
            240,
            col("Sessions", "Visitor Type"),
            "Visitor type",
        ),
    ]
    v += cards(
        p,
        CARD_Y,
        [
            ("Sessions", "Incl. bot traffic"),
            ("Eligible Sessions", "Bots excluded"),
            ("Cart Sessions", "Added to cart"),
            ("Converted Sessions", ">= 1 attributed order"),
            ("Session Conversion Rate", "Lower bound · anonymous linked at checkout"),
            ("Cart Abandonment Rate", "Cart sessions without order"),
            ("Attribution Coverage", "Attributed share of orders"),
        ],
    )
    v += [
        chart(
            f"{p}_stages",
            "clusteredBarChart",
            G,
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[],
            values=[
                m("Sessions"),
                m("Eligible Sessions"),
                m("Cart Sessions"),
                m("Converted Sessions"),
            ],
            title="Funnel stages",
            subtitle="Sessions → eligible → cart → converted",
        ),
        chart(
            f"{p}_trend",
            "lineChart",
            x3(1),
            ROW1_Y,
            2 * THIRD + G,
            ROW1_H,
            category=[MONTH, WEEK, DATE],
            values=[m("Eligible Sessions"), m("Converted Sessions")],
            title="Session trend",
            subtitle="Monthly · drill down to weekly and daily",
        ),
        chart(
            f"{p}_by_channel",
            "clusteredBarChart",
            x3(0),
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[col("Sessions", "Channel")],
            values=[m("Session Conversion Rate")],
            title="Conversion by channel",
            subtitle="Converted / eligible sessions",
            sort=(m("Session Conversion Rate"), "Descending"),
        ),
        chart(
            f"{p}_by_landing",
            "clusteredBarChart",
            x3(1),
            ROW2_Y,
            THIRD // 2 - G // 2,
            ROW2_H,
            category=[col("Sessions", "Landing Page")],
            values=[m("Session Conversion Rate")],
            title="By landing page",
            subtitle="No product/category on sessions",
        ),
        chart(
            f"{p}_by_device",
            "clusteredBarChart",
            x3(1) + THIRD // 2 + G // 2,
            ROW2_Y,
            THIRD // 2 - G // 2,
            ROW2_H,
            category=[col("Sessions", "Device")],
            values=[m("Session Conversion Rate")],
            title="By device",
            subtitle="Converted / eligible",
        ),
        chart(
            f"{p}_attribution",
            "clusteredBarChart",
            x3(2),
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[col("Orders", "Attribution")],
            values=[m("Attributed Orders"), m("Unattributed Orders")],
            title="Order attribution",
            subtitle="Approved checkout-session rules · by order date",
        ),
    ]
    return Page(p, "Funnel & Traffic", "", v)


def customer_page() -> Page:
    p = "customers"
    v = header(p, "Customer Intelligence", "RFM segments, retention, value concentration and churn")
    v += [
        slicer(
            f"{p}_s_asof",
            G,
            SLICER_Y,
            260,
            col("SegmentSummary", "As-of Date"),
            "Segment as-of date",
        ),
        slicer(
            f"{p}_s_state_asof",
            G + 276,
            SLICER_Y,
            260,
            col("CustomerStates", "As-of Date"),
            "State as-of date",
        ),
        slicer(f"{p}_s_date", G + 552, SLICER_Y, 400, DATE, "Activity month", "Between"),
    ]
    v += cards(
        p,
        CARD_Y,
        [
            ("Buyers", "≥ 1 purchase · data end"),
            ("Repeat Buyers", "≥ 2 purchases · data end"),
            ("Customer NMV", "Historical, data end"),
            ("NMV per Buyer", None),
            ("Repeat Purchase Rate 90d", "Approved KPI"),
            ("Customer NMV 12m", "Approved KPI"),
            ("Top 10% NMV Share", "Value concentration"),
            ("Top 20% NMV Share", "Value concentration"),
        ],
    )
    seg = col("SegmentSummary", "Segment")
    v += [
        chart(
            f"{p}_segments",
            "clusteredBarChart",
            G,
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[seg],
            values=[m("Segment Customers")],
            title="RFM segment distribution",
            subtitle="Point-in-time segments at the as-of date",
            sort=(m("Segment Customers"), "Descending"),
        ),
        Visual(
            f"{p}_cohorts",
            "pivotTable",
            x3(1),
            ROW1_Y,
            2 * THIRD + G,
            ROW1_H,
            roles={
                "Rows": [col("CohortRetention", "Cohort")],
                "Columns": [col("CohortRetention", "Months Since First Order")],
                "Values": [m("Cohort Retention")],
            },
            title="Cohort retention",
            subtitle="Share of each first-order cohort active N months later · blank = not yet observed",
            objects={"_heatmap": m("Cohort Retention")},
        ),
        chart(
            f"{p}_states",
            "clusteredBarChart",
            G,
            ROW2_Y,
            THIRD // 2 - G // 2,
            ROW2_H,
            category=[col("CustomerStates", "State")],
            values=[m("State Customers")],
            title="Observed churn states",
            subtitle="State at the as-of date",
        ),
        chart(
            f"{p}_outcomes",
            "lineChart",
            G + THIRD // 2 + G // 2,
            ROW2_Y,
            THIRD // 2 - G // 2,
            ROW2_H,
            category=[col("ChurnOutcomes", "As-of Date")],
            values=[m("Forward Churn Rate"), m("Reactivation Rate")],
            title="Forward outcomes (labels)",
            subtitle="Next 180 days · mature dates only",
        ),
        chart(
            f"{p}_activity",
            "clusteredColumnChart",
            x3(1),
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[MONTH],
            values=[m("New Customers"), m("Returning Customers")],
            title="New vs returning customers",
            subtitle="Monthly · data-end restated (final order statuses)",
        ),
        table(
            f"{p}_top",
            x3(2),
            ROW2_Y,
            THIRD,
            ROW2_H,
            [
                col("CustomerProfile", "Customer ID"),
                col("CustomerProfile", "Segment"),
                m("Customer NMV"),
                col("CustomerProfile", "Recency (days)"),
            ],
            "Top customers by NMV",
            "Right-click a row → Drill through → Customer detail",
            sort=(m("Customer NMV"), "Descending"),
        ),
    ]
    return Page(p, "Customer Intelligence", "", v)


def seller_page() -> Page:
    p = "sellers"
    v = header(
        p, "Seller Performance & Risk", "Approved rule tiers and, separately, ML risk estimates"
    )
    risk = "SellerRiskLatest"
    v += [
        slicer(f"{p}_s_tier", G, SLICER_Y, 260, col(risk, "Risk Tier"), "Rule tier"),
        slicer(f"{p}_s_status", G + 276, SLICER_Y, 360, col(risk, "ML Status"), "ML status"),
        slicer(
            f"{p}_s_cat",
            G + 652,
            SLICER_Y,
            280,
            col("Seller", "Seller Primary Category"),
            "Seller primary category",
        ),
    ]
    v += cards(
        p,
        CARD_Y,
        [
            ("Total Sellers", "At the data-end snapshot"),
            ("Sellers With Sufficient Data", "≥ 20 lines in rule window"),
            ("Sellers Insufficient Data", "Not classified"),
            ("High Risk Sellers", "Rule policy"),
            ("Seller Defect Rate (Rule)", "Pooled · approved KPI"),
            ("Scored Sellers", "Low/medium at T"),
            ("ML Flagged Sellers", "At validation threshold"),
            ("Mean Estimated Risk", m("Model Version Label")),
        ],
    )
    v += [
        chart(
            f"{p}_tiers",
            "clusteredColumnChart",
            G,
            ROW1_Y,
            THIRD // 2 - G // 2,
            ROW1_H,
            category=[col(risk, "Risk Tier")],
            values=[m("Sellers in Tier")],
            title="Rule tiers",
            subtitle="Approved policy · data end",
        ),
        chart(
            f"{p}_bands",
            "clusteredColumnChart",
            G + THIRD // 2 + G // 2,
            ROW1_Y,
            THIRD // 2 - G // 2,
            ROW1_H,
            category=[col(risk, "Probability Band")],
            values=[m("Sellers in Tier")],
            title="ML risk estimates",
            subtitle="P(enter high within ~90 days)",
        ),
        chart(
            f"{p}_history",
            "columnChart",
            x3(1),
            ROW1_Y,
            2 * THIRD + G,
            ROW1_H,
            category=[col("SellerRiskHistory", "Snapshot")],
            values=[m("Sellers by Snapshot Tier")],
            series=col("SellerRiskHistory", "Risk Tier"),
            title="Rule tiers over time",
            subtitle="Point-in-time monthly snapshots (Phase 5B observability)",
        ),
        table(
            f"{p}_ranking",
            G,
            ROW2_Y,
            2 * THIRD + G,
            ROW2_H,
            [
                SELLER,
                col(risk, "Risk Tier"),
                col(risk, "ML Probability"),
                col(risk, "ML Status"),
                col(risk, "Seller Defect Rate"),
                col(risk, "Seller Cancellation Rate"),
                col(risk, "Late Handling Rate"),
                col(risk, "Fault Return Rate"),
                col(risk, "Avg Verified Rating"),
            ],
            "Seller ranking",
            "Sorted by ML estimate · right-click → Drill through → Seller detail",
            sort=(col(risk, "ML Probability"), "Descending"),
        ),
        Visual(
            f"{p}_rule_rates",
            "multiRowCard",
            x3(2),
            ROW2_Y,
            THIRD,
            ROW2_H,
            roles={
                "Values": [
                    m("Seller Cancellation Rate (Rule)"),
                    m("Late Handling Rate (Rule)"),
                    m("Fault Return Rate (Rule)"),
                    m("Avg Verified Rating (Rule)"),
                ]
            },
            title="Pooled rule metrics",
            subtitle="Sellers with sufficient data · rule window",
        ),
    ]
    return Page(p, "Seller Performance & Risk", "", v)


def product_page() -> Page:
    p = "products"
    v = header(p, "Product & Pricing", "Category and product value, price and discount")
    v += [
        slicer(f"{p}_s_date", G, SLICER_Y, 400, DATE, "Order date", "Between"),
        slicer(f"{p}_s_cat", G + 416, SLICER_Y, 300, CATEGORY, "Category"),
        slicer(f"{p}_s_seller", G + 732, SLICER_Y, 300, SELLER, "Seller"),
    ]
    v += cards(
        p,
        CARD_Y,
        [
            ("GMV", None),
            ("NMV", None),
            ("Net Revenue", None),
            ("Units Sold", "Non-cancelled"),
            ("Avg Selling Price", "Merchandise / units"),
            ("Discount Rate", "Discount / list value"),
            ("Item Return Rate", "Approved KPI · mature lines"),
            ("Gross Margin Rate", "Approved KPI · kept lines"),
        ],
    )
    v += [
        chart(
            f"{p}_cat_value",
            "clusteredBarChart",
            G,
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[CATEGORY],
            values=[m("GMV"), m("NMV")],
            title="GMV and NMV by category",
            subtitle="Selected period",
            sort=(m("NMV"), "Descending"),
        ),
        chart(
            f"{p}_cat_trend",
            "stackedAreaChart",
            x3(1),
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[MONTH],
            values=[m("NMV")],
            series=CATEGORY,
            title="Category contribution over time",
            subtitle="NMV by order month",
        ),
        chart(
            f"{p}_cat_price",
            "clusteredBarChart",
            x3(2),
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[CATEGORY],
            values=[m("Discount Rate")],
            title="Discount rate by category",
            subtitle="Line discounts incl. allocated promotions",
            sort=(m("Discount Rate"), "Descending"),
        ),
        table(
            f"{p}_ranking",
            G,
            ROW2_Y,
            W - 2 * G,
            ROW2_H,
            [
                col("Product", "Product"),
                CATEGORY,
                col("Product", "Brand"),
                m("NMV"),
                m("Net Revenue"),
                m("Units Sold"),
                m("Avg Selling Price"),
                m("Discount Rate"),
                m("Item Return Rate"),
                m("Cancelled Line Share"),
                m("NMV Share of Total"),
            ],
            "Product performance",
            "Sorted by NMV",
            sort=(m("NMV"), "Descending"),
        ),
    ]
    return Page(p, "Product & Pricing", "", v)


def operations_page() -> Page:
    p = "operations"
    v = header(
        p,
        "Operations & Fulfillment",
        "Delivery SLA, handling, cancellations and the return lifecycle",
    )
    v += [
        slicer(f"{p}_s_date", G, SLICER_Y, 400, DATE, "Date", "Between"),
        slicer(f"{p}_s_seller", G + 416, SLICER_Y, 300, SELLER, "Seller"),
        slicer(f"{p}_s_carrier", G + 732, SLICER_Y, 240, col("Shipments", "Carrier"), "Carrier"),
    ]
    v += cards(
        p,
        CARD_Y,
        [
            ("On-time Delivery Rate", m("On-time Subtitle")),
            ("Avg Delivery Days", "By delivery date"),
            ("Late Handling Share", "Data-end scorecard"),
            ("Cancellation Rate", "Placed orders"),
            ("Item Return Rate", "Mature lines"),
            ("Return Records", "Requests, by request date"),
            ("Completed Refunds", "Status refunded"),
            ("Refunded Amount", "Completed refunds"),
        ],
    )
    v += [
        chart(
            f"{p}_ontime",
            "lineChart",
            G,
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[MONTH],
            values=[m("On-time Delivery Rate")],
            title="On-time delivery",
            subtitle="By promised month",
        ),
        chart(
            f"{p}_days",
            "lineChart",
            x3(1),
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[MONTH],
            values=[m("Avg Delivery Days")],
            title="Average delivery time (days)",
            subtitle="By delivery month",
        ),
        chart(
            f"{p}_lifecycle",
            "clusteredBarChart",
            x3(2),
            ROW1_Y,
            THIRD,
            ROW1_H,
            category=[col("Returns", "Return Status")],
            values=[m("Return Records")],
            title="Return lifecycle status",
            subtitle="Requested ≠ refunded · authorization-first process",
        ),
        chart(
            f"{p}_defects",
            "lineChart",
            G,
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[MONTH],
            values=[m("Defect Line Share"), m("Late Handling Share"), m("Cancellation Rate")],
            title="Operational defect trends",
            subtitle="Data-end scorecard by order month",
        ),
        chart(
            f"{p}_carrier",
            "clusteredBarChart",
            x3(1),
            ROW2_Y,
            THIRD,
            ROW2_H,
            category=[col("Shipments", "Carrier")],
            values=[m("On-time Delivery Rate")],
            title="On-time rate by carrier",
            sort=(m("On-time Delivery Rate"), "Descending"),
        ),
        table(
            f"{p}_sellers",
            x3(2),
            ROW2_Y,
            THIRD,
            ROW2_H,
            [
                SELLER,
                m("Due Shipments"),
                m("On-time Delivery Rate"),
                m("Avg Delivery Days"),
                m("Late Handling Share"),
            ],
            "Delivery performance by seller",
            "Sorted by due shipments",
            sort=(m("Due Shipments"), "Descending"),
        ),
    ]
    return Page(p, "Operations & Fulfillment", "", v)


def reconciliation_page() -> Page:
    p = "reconciliation"
    v = header(
        p,
        "KPI Reconciliation",
        "Every approved KPI: PostgreSQL value vs the Power BI measure (all filters removed)",
    )
    v += [
        table(
            f"{p}_table",
            G,
            72,
            W - 2 * G,
            600,
            [
                col("KPIReference", "KPI"),
                col("KPIReference", "Population"),
                col("KPIReference", "SQL Value"),
                m("Power BI Value"),
                m("Reconciliation Difference"),
                m("Reconciliation Status"),
            ],
            "17 approved KPIs",
            "match = |difference| ≤ 1e-6 relative (storage precision)",
        )
    ]
    return Page(p, "KPI Reconciliation", "", v)


def seller_detail_page() -> Page:
    p = "seller_detail"
    risk = "SellerRiskLatest"
    v = [
        Visual(
            f"{p}_title",
            "textbox",
            G,
            8,
            900,
            48,
            objects={
                "_text": [
                    ("Seller detail", 18, True, "#0b0b0b"),
                    (
                        "Rule tier and ML estimate are separate outputs · probabilities are SYNTHETIC risk estimates",
                        10,
                        False,
                        "#52514e",
                    ),
                ]
            },
        )
    ]
    v += cards(
        p,
        64,
        [
            ("Seller Risk Tier", "Approved rule policy"),
            ("Seller Probability Text", m("Seller ML Status")),
            ("Seller Prediction Snapshot", "Snapshot"),
            ("Seller Model Version", "Model version"),
        ],
    )
    v += [
        Visual(
            f"{p}_features",
            "multiRowCard",
            G,
            172,
            HALF,
            500,
            roles={
                "Values": [
                    col(risk, c)
                    for c in (
                        "Recent Fault Return Rate",
                        "Recent Avg Handling Hours",
                        "Recent Avg Rating",
                        "Recent Late Handling Rate",
                        "Recent Fault Cancel Rate",
                        "Recent Negative Review Share",
                        "Recent On-Time Rate",
                        "Volume Trend",
                        "Recent Lines (90d)",
                        "Tenure (days)",
                    )
                ]
            },
            title="Model inputs at the snapshot",
            subtitle="Feature values over [T-90 d, T); per-seller contributions are not stored",
        ),
        Visual(
            f"{p}_rule",
            "multiRowCard",
            x2(1),
            172,
            HALF,
            230,
            roles={
                "Values": [
                    col(risk, c)
                    for c in (
                        "Seller Defect Rate",
                        "Seller Cancellation Rate",
                        "Late Handling Rate",
                        "Fault Return Rate",
                        "Avg Verified Rating",
                        "Breached High",
                        "Breached Medium",
                    )
                ]
            },
            title="Rule-window metrics",
            subtitle="Approved policy inputs",
        ),
        chart(
            f"{p}_history",
            "lineChart",
            x2(1),
            418,
            HALF,
            254,
            category=[col("MLPredictions", "Prediction Snapshot")],
            values=[m("Mean Predicted Risk (History)")],
            title="Estimated risk over time",
            subtitle="Snapshots where the seller was low/medium",
        ),
    ]
    v.append(footer(p))
    return Page(p, "Seller detail", "", v, drillthrough=SELLER, hidden=True)


def customer_detail_page() -> Page:
    p = "customer_detail"
    prof = "CustomerProfile"
    v = [
        Visual(
            f"{p}_title",
            "textbox",
            G,
            8,
            900,
            48,
            objects={
                "_text": [
                    ("Customer detail", 18, True, "#0b0b0b"),
                    (
                        "Data-end profile · churn state is observed, not predicted",
                        10,
                        False,
                        "#52514e",
                    ),
                ]
            },
        )
    ]
    v += cards(
        p,
        64,
        [
            ("Customer Segment Label", "RFM segment"),
            ("Customer Churn State Label", "Observed state"),
            ("Customer NMV", "Historical NMV"),
        ],
    )
    v += [
        Visual(
            f"{p}_profile",
            "multiRowCard",
            G,
            172,
            W - 2 * G,
            500,
            roles={
                "Values": [
                    col(prof, c)
                    for c in (
                        "First Purchase",
                        "Last Purchase",
                        "Recency (days)",
                        "Tenure (days)",
                        "AOV (merchandise)",
                        "Repeat NMV Share",
                        "Median Gap (days)",
                        "Purchases per 30 days",
                        "Registered Session Conversion",
                    )
                ]
            },
            title="Profile",
            subtitle="Registered-session conversion is a lower bound",
        )
    ]
    v.append(footer(p))
    return Page(p, "Customer detail", "", v, drillthrough=col(prof, "Customer ID"), hidden=True)


def pages() -> list[Page]:
    return [
        exec_page(),
        funnel_page(),
        customer_page(),
        seller_page(),
        product_page(),
        operations_page(),
        reconciliation_page(),
        seller_detail_page(),
        customer_detail_page(),
    ]
