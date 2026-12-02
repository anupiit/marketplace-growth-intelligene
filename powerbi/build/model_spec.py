"""Semantic model specification for the MGIP Power BI report (Phase 6).

Every table imports a mart object through the read-only BI connection (no core, no ops, no
_truth). Measures reproduce the APPROVED SQL KPI formulas (config/kpi_definitions.yaml,
sql/kpis/90_summary.sql) as pooled numerator/denominator ratios; presentation-only measures are
marked as such in their descriptions. SYNTHETIC data.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Col:
    name: str  # model column name (what report users see)
    source: str  # column produced by the M query
    dtype: str  # int64 | double | decimal | string | dateTime | boolean
    fmt: str | None = None
    hidden: bool = False
    key: bool = False
    sort_by: str | None = None
    description: str = ""


@dataclass(frozen=True)
class Table:
    name: str
    mart_object: str  # mart.<object> (table or view)
    columns: tuple[Col, ...]
    description: str
    m_steps: tuple[str, ...] = ()  # extra M steps after column selection (use #"prev" name)
    is_date_table: bool = False
    hidden: bool = False


@dataclass(frozen=True)
class Rel:
    from_table: str  # many side
    from_column: str
    to_table: str  # one side
    to_column: str
    active: bool = True


@dataclass(frozen=True)
class Measure:
    name: str
    folder: str
    expression: str
    fmt: str
    description: str


@dataclass
class Model:
    tables: list[Table] = field(default_factory=list)
    relationships: list[Rel] = field(default_factory=list)
    measures: list[Measure] = field(default_factory=list)


MONEY = "\\$#,0"
MONEY2 = "\\$#,0.00"
PCT = "0.0%"
PCT2 = "0.00%"
INT = "#,0"
DEC2 = "#,0.00"
DATE = "d mmm yyyy"
MONTH = "mmm yyyy"


def c(name: str, source: str, dtype: str, **kw: object) -> Col:
    return Col(name, source, dtype, **kw)  # type: ignore[arg-type]


def hidden(source: str, dtype: str) -> Col:
    return Col(source, source, dtype, hidden=True)


# ---------------------------------------------------------------------------------------------
TABLES: list[Table] = [
    Table(
        "Date",
        "dim_date",
        (
            c("Date", "date_key", "dateTime", fmt=DATE, key=True),
            c("Year", "year", "int64", fmt="0"),
            c("Quarter", "quarter_label", "string"),
            c("Month", "month_start", "dateTime", fmt=MONTH),
            c("Month Name", "month_name", "string", sort_by="Month Number"),
            c("Month Number", "month", "int64", hidden=True),
            c("Week Start", "week_start", "dateTime", fmt=DATE),
            c("ISO Week", "iso_week", "int64"),
            c("Day Name", "day_name", "string", sort_by="Day Number"),
            c("Day Number", "iso_day_of_week", "int64", hidden=True),
            c("Is Weekend", "is_weekend", "boolean"),
            c("Holiday", "holiday_name", "string"),
            c("In Observation Window", "is_in_observation_window", "boolean"),
        ),
        "Calendar (mart.dim_date). Marked as the date table.",
        m_steps=(
            'Table.AddColumn(#"prev", "quarter_label", each "Q" & Text.From([quarter]), type text)',
        ),
        is_date_table=True,
    ),
    Table(
        "Seller",
        "dim_seller",
        (
            c("seller_id", "seller_id", "int64", hidden=True, key=True),
            c(
                "Seller",
                "seller_label",
                "string",
                description="Seller name and id (names are not unique)",
            ),
            c("Seller Country", "country", "string"),
            c("Seller Region", "region", "string"),
            c("Seller Primary Category", "primary_category_name", "string"),
            c("Onboarded", "onboarded_date", "dateTime", fmt=DATE),
        ),
        "Sellers (mart.dim_seller). seller_tier is NOT imported: it has no effective date and is a "
        "noisy proxy of a hidden generator variable; risk tiers come from the approved rule policy.",
        m_steps=(
            'Table.AddColumn(#"prev", "seller_label", each [seller_name] & " #" & Text.From([seller_id]), type text)',
        ),
    ),
    Table(
        "Product",
        "dim_product",
        (
            c("product_id", "product_id", "int64", hidden=True, key=True),
            c("Product", "product_label", "string"),
            c("Brand", "brand", "string"),
            c("Category", "top_category_name", "string"),
            c("Subcategory", "category_name", "string"),
            c("List Price", "list_price", "decimal", fmt=MONEY2),
        ),
        "Products (mart.dim_product); Category = top-level category. Not related to Seller (avoids an "
        "ambiguous filter path); sellers reach products only through order lines.",
        m_steps=(
            'Table.AddColumn(#"prev", "product_label", each [product_name] & " #" & Text.From([product_id]), type text)',
        ),
    ),
    Table(
        "OrderLines",
        "fct_order_items",
        (
            hidden("order_item_id", "int64"),
            hidden("order_id", "int64"),
            hidden("product_id", "int64"),
            hidden("seller_id", "int64"),
            hidden("order_date", "dateTime"),
            hidden("is_cancelled_order", "boolean"),
            hidden("quantity", "int64"),
            hidden("discount_amount", "decimal"),
            hidden("line_total", "decimal"),
            hidden("gross_value", "decimal"),
            hidden("cogs_amount", "decimal"),
            hidden("nmv_amount", "decimal"),
            hidden("net_revenue_amount", "double"),
            hidden("has_return_request", "boolean"),
            hidden("is_kept_line", "boolean"),
            hidden("is_return_mature", "boolean"),
            hidden("is_seller_fault_cancellation", "boolean"),
            hidden("is_late_handling", "boolean"),
            hidden("is_seller_fault_return", "boolean"),
            hidden("has_negative_verified_review", "boolean"),
            hidden("is_defect", "boolean"),
        ),
        "Order lines (mart.fct_order_items), period = order date. Value, product and seller measures. "
        "Defect flags are the data-end scorecard (not point-in-time).",
    ),
    Table(
        "Orders",
        "fct_orders",
        (
            hidden("order_id", "int64"),
            hidden("order_date", "dateTime"),
            hidden("is_cancelled", "boolean"),
            c("Cancellation Reason", "cancellation_reason", "string"),
            c(
                "Attribution",
                "attribution_reason",
                "string",
                description="Approved conversion-attribution outcome (checkout session rules)",
            ),
            hidden("is_attributed", "boolean"),
        ),
        "Orders (mart.fct_orders): attribution coverage. Not related to Seller/Product.",
    ),
    Table(
        "Shipments",
        "fct_shipments",
        (
            hidden("shipment_id", "int64"),
            hidden("seller_id", "int64"),
            hidden("promised_delivery_date", "dateTime"),
            hidden("delivered_date", "dateTime"),
            hidden("is_due", "boolean"),
            hidden("is_on_time", "boolean"),
            hidden("is_delivered", "boolean"),
            hidden("delivery_days", "double"),
            hidden("handling_hours", "double"),
            c("Carrier", "carrier", "string"),
            c("Shipping Method", "shipping_method", "string"),
            c("Shipment Status", "shipment_status", "string"),
        ),
        "Shipments (mart.fct_shipments), one per order x seller. On-time period = promised date (active "
        "relationship); delivery time period = delivered date (inactive, USERELATIONSHIP).",
    ),
    Table(
        "Returns",
        "fct_returns",
        (
            hidden("return_id", "int64"),
            hidden("seller_id", "int64"),
            hidden("product_id", "int64"),
            hidden("requested_date", "dateTime"),
            c("Return Reason", "return_reason", "string"),
            c("Return Status", "return_status", "string", sort_by="Status Order"),
            c("Status Order", "status_order", "int64", hidden=True),
            hidden("is_rejected", "boolean"),
            hidden("is_completed", "boolean"),
            hidden("is_seller_fault", "boolean"),
            hidden("refund_amount", "decimal"),
            hidden("lifecycle_version", "int64"),
        ),
        "Return records (mart.fct_returns), period = request date. A request is not a refund: "
        "completed refunds are status 'refunded' only.",
        m_steps=(
            'Table.AddColumn(#"prev", "status_order", each List.PositionOf({"requested", "approved", "received", "refunded", "rejected"}, [return_status]) + 1, Int64.Type)',
        ),
    ),
    Table(
        "Sessions",
        "bi_sessions_daily",
        (
            hidden("session_date", "dateTime"),
            c("Channel", "channel", "string"),
            c("Device", "device_type", "string"),
            c("Landing Page", "landing_page_type", "string"),
            c("Visitor Type", "visitor_type", "string"),
            c("Traffic Type", "traffic_type", "string"),
            hidden("sessions", "int64"),
            hidden("eligible_sessions", "int64"),
            hidden("cart_sessions", "int64"),
            hidden("converted_sessions", "int64"),
            hidden("abandoned_cart_sessions", "int64"),
            hidden("attributed_orders", "int64"),
        ),
        "Daily session aggregate (mart.bi_sessions_daily, approved funnel definitions). Sessions carry no "
        "product or category.",
        m_steps=(
            'Table.AddColumn(#"prev", "visitor_type", each if [is_anonymous] then "Anonymous" else "Logged in", type text)',
            'Table.AddColumn(#"prev", "traffic_type", each if [is_bot_traffic] then "Bot (excluded)" else "Human", type text)',
        ),
    ),
    Table(
        "SellerRiskLatest",
        "bi_seller_risk_latest",
        (
            hidden("seller_id", "int64"),
            c("Risk Snapshot", "snapshot_date", "dateTime", fmt=DATE),
            c("Risk Tier", "risk_tier", "string", sort_by="Tier Order"),
            c("Tier Order", "tier_order", "int64", hidden=True),
            c("Has Sufficient Data", "has_sufficient_data", "boolean"),
            hidden("rule_window_lines", "int64"),
            hidden("defect_lines", "int64"),
            hidden("seller_fault_cancel_lines", "int64"),
            hidden("late_handling_lines", "int64"),
            hidden("seller_fault_return_lines", "int64"),
            hidden("verified_reviews", "int64"),
            c("Seller Defect Rate", "seller_defect_rate", "double", fmt=PCT2),
            c("Seller Cancellation Rate", "seller_cancellation_rate", "double", fmt=PCT2),
            c("Late Handling Rate", "late_handling_rate", "double", fmt=PCT2),
            c("Fault Return Rate", "seller_fault_return_rate", "double", fmt=PCT2),
            c("Avg Verified Rating", "avg_verified_rating", "double", fmt="0.00"),
            c("Breached High", "breached_high", "string"),
            c("Breached Medium", "breached_medium", "string"),
            c(
                "ML Probability",
                "ml_probability",
                "double",
                fmt=PCT,
                description="SYNTHETIC risk estimate of entering the high tier within ~90 days; not a guarantee",
            ),
            c("ML Flagged", "ml_flagged", "boolean"),
            c("ML Status", "ml_status", "string"),
            c("Model Version", "model_version", "string"),
            hidden("decision_threshold", "double"),
            c("Recent Lines (90d)", "lines_90d", "int64", fmt=INT),
            c("Recent GMV (90d)", "gmv_90d", "decimal", fmt=MONEY),
            c("Recent Fault Return Rate", "fault_return_rate", "double", fmt=PCT2),
            c("Recent Avg Handling Hours", "avg_handling_hours", "double", fmt="0.0"),
            c("Recent Avg Rating", "avg_rating", "double", fmt="0.00"),
            c("Recent Late Handling Rate", "recent_late_handling_rate", "double", fmt=PCT2),
            c("Recent Fault Cancel Rate", "fault_cancel_rate", "double", fmt=PCT2),
            c("Recent Negative Review Share", "negative_review_share", "double", fmt=PCT2),
            c("Recent On-Time Rate", "on_time_rate", "double", fmt=PCT2),
            c("Volume Trend", "volume_trend", "double", fmt="+0.0%;-0.0%;0.0%"),
            c("Tenure (days)", "tenure_days", "int64", fmt=INT),
            c(
                "Probability Band",
                "prob_band",
                "string",
                sort_by="Band Order",
                description="10-point bands of the ML probability; 'not scored' outside the model population",
            ),
            c("Band Order", "band_order", "int64", hidden=True),
        ),
        "One row per seller at the data-end snapshot (mart.bi_seller_risk_latest): approved rule tier and, "
        "separately, the selected model's probability. 'Recent' = model inputs over [T-90 d, T).",
        m_steps=(
            'Table.AddColumn(#"prev", "tier_order", each List.PositionOf({"high", "medium", "low", "insufficient_data"}, [risk_tier]) + 1, Int64.Type)',
            'Table.AddColumn(#"prev", "band_order", each if [ml_probability] = null then 99 else List.Min({9, Number.RoundDown(Number.From([ml_probability]) * 10)}), Int64.Type)',
            'Table.AddColumn(#"prev", "prob_band", each if [band_order] = 99 then "not scored" else Text.From([band_order] * 10) & "–" & Text.From([band_order] * 10 + 10) & "%", type text)',
        ),
    ),
    Table(
        "SellerRiskHistory",
        "seller_risk_rule_tiers",
        (
            hidden("seller_id", "int64"),
            c("Snapshot", "snapshot_date", "dateTime", fmt=MONTH),
            c("Risk Tier", "risk_tier", "string", sort_by="Tier Order"),
            c("Tier Order", "tier_order", "int64", hidden=True),
            hidden("lines", "int64"),
            hidden("defect_lines", "int64"),
        ),
        "Approved point-in-time rule tiers for every monthly snapshot (mart.seller_risk_rule_tiers).",
        m_steps=(
            'Table.AddColumn(#"prev", "tier_order", each List.PositionOf({"high", "medium", "low", "insufficient_data"}, [risk_tier]) + 1, Int64.Type)',
        ),
    ),
    Table(
        "MLPredictions",
        "bi_ml_predictions",
        (
            hidden("seller_id", "int64"),
            c("Prediction Snapshot", "snapshot_date", "dateTime", fmt=MONTH),
            c("Split", "split", "string"),
            hidden("probability", "double"),
            hidden("predicted_high_risk", "boolean"),
            hidden("observed_label", "int64"),
        ),
        "Selected model's predictions per seller x snapshot (mart.bi_ml_predictions); only sellers "
        "low/medium at T are scored.",
    ),
    Table(
        "MLModel",
        "bi_ml_model_current",
        (
            c("Model Version", "model_version", "string"),
            c("Model", "model_name", "string"),
            c("Decision Threshold", "decision_threshold", "double", fmt=PCT),
            c("Trained At", "trained_at", "dateTime", fmt=DATE),
            c("Training Run", "training_run_id", "string"),
            c("Feature Set", "feature_set_id", "string"),
            c("Trained On Dataset Run", "trained_on_run", "string"),
            c(
                "Is Current Data",
                "is_current_data",
                "boolean",
                description="FALSE: trained on another dataset run; its probabilities are not shown",
            ),
            c("Test First", "test_first", "dateTime", fmt=DATE),
            c("Test Last", "test_last", "dateTime", fmt=DATE),
        ),
        "The model whose predictions are shown (mart.bi_ml_model_current).",
    ),
    Table(
        "CustomerActivity",
        "agg_customer_activity_monthly",
        (
            hidden("month_start", "dateTime"),
            hidden("active_customers", "int64"),
            hidden("new_customers", "int64"),
            hidden("returning_customers", "int64"),
            hidden("reactivated_customers", "int64"),
            hidden("newly_churned_customers", "int64"),
            hidden("nmv_new", "decimal"),
            hidden("nmv_returning", "decimal"),
        ),
        "Monthly customer activity (mart.agg_customer_activity_monthly). DATA-END RESTATED: built on final "
        "order statuses.",
    ),
    Table(
        "CustomerProfile",
        "bi_customer_profile",
        (
            c("Customer ID", "customer_id", "int64", fmt="0"),
            c("Segment", "segment_at_snapshot", "string"),
            c("Churn State", "churn_state_at_snapshot", "string"),
            hidden("occasions", "int64"),
            hidden("orders", "int64"),
            hidden("nmv_total", "decimal"),
            hidden("net_revenue_total", "double"),
            hidden("merchandise_total", "decimal"),
            c(
                "First Purchase",
                "first_purchase_date",
                "dateTime",
                fmt=DATE,
                description="UTC date of the first purchase occasion (computed in PostgreSQL)",
            ),
            c(
                "Last Purchase",
                "last_purchase_date",
                "dateTime",
                fmt=DATE,
                description="UTC date of the last purchase occasion (computed in PostgreSQL)",
            ),
            c("Recency (days)", "recency_days", "int64", fmt=INT),
            c("Tenure (days)", "tenure_days", "int64", fmt=INT),
            c("AOV (merchandise)", "aov_merchandise", "double", fmt=MONEY2),
            c("Repeat NMV Share", "repeat_nmv_share", "double", fmt=PCT),
            c("Median Gap (days)", "median_gap_days", "double", fmt="0.0"),
            c("Purchases per 30 days", "occasions_per_30d", "double", fmt="0.00"),
            c(
                "Registered Session Conversion",
                "registered_session_conversion",
                "double",
                fmt=PCT,
                description="Lower bound: anonymous browsing is linked only at checkout",
            ),
        ),
        "One row per buyer at the data end (mart.bi_customer_profile = agg_customer_profile + UTC purchase "
        "dates). Dates come from PostgreSQL as DATE: Power Query never converts a timestamp here, because "
        "the PostgreSQL connector exposes TIMESTAMPTZ as a zone-less (possibly local-time) datetime.",
    ),
    Table(
        "SegmentSummary",
        "v_customer_segment_summary",
        (
            c("As-of Date", "asof_date", "dateTime", fmt=MONTH),
            c("Segment", "segment", "string"),
            hidden("customers", "int64"),
            hidden("merchandise_value", "double"),
        ),
        "Point-in-time RFM segments per monthly as-of date (mart.v_customer_segment_summary).",
    ),
    Table(
        "CustomerStates",
        "v_customer_state_summary",
        (
            c("As-of Date", "asof_date", "dateTime", fmt=MONTH),
            c("State", "state", "string"),
            hidden("customers", "int64"),
        ),
        "Observed churn states per as-of date (mart.v_customer_state_summary), unpivoted. Observed states, "
        "NOT forward outcomes.",
        m_steps=(
            'Table.UnpivotOtherColumns(Table.SelectColumns(#"prev", {"asof_date", "never_purchased", "immature", "active", "churned"}), {"asof_date"}, "state", "customers")',
        ),
    ),
    Table(
        "ChurnOutcomes",
        "v_customer_churn_outcomes",
        (
            c("As-of Date", "asof_date", "dateTime", fmt=MONTH),
            hidden("at_risk_population", "int64"),
            hidden("churned", "int64"),
            hidden("churned_population", "int64"),
            hidden("reactivated", "int64"),
        ),
        "FORWARD outcomes within 180 days of each mature as-of date (mart.v_customer_churn_outcomes).",
    ),
    Table(
        "ValueDeciles",
        "v_customer_value_contribution",
        (
            c("Decile", "decile", "int64"),
            hidden("customers", "int64"),
            hidden("nmv", "double"),
            hidden("cumulative_nmv_share", "double"),
        ),
        "Customers ranked by data-end NMV in deciles (mart.v_customer_value_contribution).",
    ),
    Table(
        "CohortRetention",
        "v_kpi_cohort_retention",
        (
            c("Cohort", "cohort_month", "dateTime", fmt=MONTH),
            c("Months Since First Order", "months_since_first_order", "int64"),
            hidden("cohort_size", "int64"),
            hidden("active_customers", "int64"),
            hidden("is_fully_observed", "boolean"),
            hidden("cohort_retention_rate", "double"),
        ),
        "Approved cohort retention (mart.v_kpi_cohort_retention). Not fully observed cells stay NULL.",
    ),
    Table(
        "RepeatPurchase",
        "v_kpi_repeat_purchase_90d",
        (
            c("First-Order Cohort", "cohort_month", "dateTime", fmt=MONTH),
            hidden("eligible_customers", "int64"),
            hidden("repeat_customers", "int64"),
        ),
        "Approved 90-day repeat purchase KPI by cohort (mart.v_kpi_repeat_purchase_90d).",
    ),
    Table(
        "CustomerNMV12m",
        "v_kpi_customer_nmv_12m",
        (
            c("First-Order Cohort", "cohort_month", "dateTime", fmt=MONTH),
            hidden("eligible_customers", "int64"),
            hidden("nmv_12m_total", "double"),
        ),
        "Approved 12-month customer NMV KPI by cohort (mart.v_kpi_customer_nmv_12m).",
    ),
    Table(
        "RepeatByRank",
        "v_repeat_by_occasion_rank",
        (
            c("Purchase Number", "occasion_rank", "int64"),
            hidden("eligible_occasions", "int64"),
            hidden("repeated_within_90d", "int64"),
        ),
        "Repeat within 90 days by purchase number (mart.v_repeat_by_occasion_rank; 10 = 10 or more).",
    ),
    Table(
        "KPIReference",
        "v_kpi_summary",
        (
            c("KPI", "kpi_id", "string"),
            c("Population", "population", "string"),
            c("SQL Numerator", "numerator", "double", fmt="#,0.######"),
            c("SQL Denominator", "denominator", "double", fmt="#,0.######"),
            c("SQL Value", "value", "double", fmt="#,0.############"),
        ),
        "Approved KPI values computed in PostgreSQL (mart.v_kpi_summary) for reconciliation.",
    ),
]

RELATIONSHIPS: list[Rel] = [
    Rel("OrderLines", "order_date", "Date", "Date"),
    Rel("OrderLines", "product_id", "Product", "product_id"),
    Rel("OrderLines", "seller_id", "Seller", "seller_id"),
    Rel("Orders", "order_date", "Date", "Date"),
    Rel("Shipments", "promised_delivery_date", "Date", "Date"),
    Rel("Shipments", "delivered_date", "Date", "Date", active=False),
    Rel("Shipments", "seller_id", "Seller", "seller_id"),
    Rel("Returns", "requested_date", "Date", "Date"),
    Rel("Returns", "seller_id", "Seller", "seller_id"),
    Rel("Returns", "product_id", "Product", "product_id"),
    Rel("Sessions", "session_date", "Date", "Date"),
    Rel("CustomerActivity", "month_start", "Date", "Date"),
    Rel("SellerRiskLatest", "seller_id", "Seller", "seller_id"),
    Rel("SellerRiskHistory", "seller_id", "Seller", "seller_id"),
    Rel("MLPredictions", "seller_id", "Seller", "seller_id"),
]

NOT_CANCELLED = "'OrderLines'[is_cancelled_order] = FALSE()"
SUFFICIENT = "'SellerRiskLatest'[Has Sufficient Data] = TRUE()"
# Latest-or-selected as-of date pattern for snapshot tables (no slicer = latest date)
ASOF = "VAR d = MAX('{t}'[As-of Date]) RETURN CALCULATE({e}, '{t}'[As-of Date] = d)"


def _m(name: str, folder: str, expr: str, fmt: str, desc: str) -> Measure:
    return Measure(name, folder, expr, fmt, desc)


MEASURES: list[Measure] = [
    # ---------------------------------------------------------------- Value (approved KPIs)
    _m(
        "GMV",
        "1 Value",
        "SUM('OrderLines'[gross_value])",
        MONEY,
        "KPI gmv: list price x quantity of all lines of all placed orders (all statuses).",
    ),
    _m(
        "NMV",
        "1 Value",
        "SUM('OrderLines'[nmv_amount])",
        MONEY,
        "KPI nmv: non-cancelled line totals net of completed refunds (refunds assigned to the order period).",
    ),
    _m(
        "Net Revenue",
        "1 Value",
        "SUM('OrderLines'[net_revenue_amount])",
        MONEY,
        "KPI net_revenue: platform commission on NMV.",
    ),
    _m(
        "Take Rate",
        "1 Value",
        "DIVIDE([Net Revenue], [NMV])",
        PCT2,
        "KPI take_rate: net revenue / NMV.",
    ),
    _m(
        "Orders",
        "1 Value",
        "DISTINCTCOUNT('OrderLines'[order_id])",
        INT,
        "KPI order_count: placed orders, all statuses (with a seller/category filter: orders containing such lines).",
    ),
    _m(
        "Merchandise",
        "1 Value",
        f"CALCULATE(SUM('OrderLines'[line_total]), {NOT_CANCELLED})",
        MONEY,
        "Line totals after discounts of non-cancelled orders, before refunds (AOV numerator).",
    ),
    _m(
        "Non-cancelled Orders",
        "1 Value",
        f"CALCULATE(DISTINCTCOUNT('OrderLines'[order_id]), {NOT_CANCELLED})",
        INT,
        "Non-cancelled orders (AOV denominator).",
    ),
    _m(
        "AOV",
        "1 Value",
        "DIVIDE([Merchandise], [Non-cancelled Orders])",
        MONEY2,
        "KPI aov: merchandise of non-cancelled orders / non-cancelled orders.",
    ),
    _m(
        "Gross Margin Rate",
        "1 Value",
        "DIVIDE(CALCULATE(SUMX('OrderLines', 'OrderLines'[line_total] - 'OrderLines'[cogs_amount]), "
        "'OrderLines'[is_kept_line] = TRUE()), CALCULATE(SUM('OrderLines'[line_total]), 'OrderLines'[is_kept_line] = TRUE()))",
        PCT,
        "KPI gross_margin_rate: margin / line totals over kept lines (non-cancelled, no completed return).",
    ),
    # ---------------------------------------------------------------- Funnel
    _m("Sessions", "2 Funnel", "SUM('Sessions'[sessions])", INT, "All sessions incl. bot traffic."),
    _m(
        "Eligible Sessions",
        "2 Funnel",
        "SUM('Sessions'[eligible_sessions])",
        INT,
        "Sessions eligible for attribution (bots excluded).",
    ),
    _m(
        "Cart Sessions",
        "2 Funnel",
        "SUM('Sessions'[cart_sessions])",
        INT,
        "Eligible sessions with an add-to-cart.",
    ),
    _m(
        "Converted Sessions",
        "2 Funnel",
        "SUM('Sessions'[converted_sessions])",
        INT,
        "Eligible sessions with >= 1 attributed order.",
    ),
    _m(
        "Abandoned Cart Sessions",
        "2 Funnel",
        "SUM('Sessions'[abandoned_cart_sessions])",
        INT,
        "Cart sessions without conversion.",
    ),
    _m(
        "Session Filter Not Applicable",
        "2 Funnel",
        "ISFILTERED('Product') || ISFILTERED('Seller')",
        "",
        "TRUE when a category/product or seller filter is active: sessions cannot be attributed to them.",
    ),
    _m(
        "Session Conversion Rate",
        "2 Funnel",
        "IF([Session Filter Not Applicable], BLANK(), DIVIDE([Converted Sessions], [Eligible Sessions]))",
        PCT2,
        "KPI session_conversion_rate: converted / eligible sessions. Lower bound (anonymous browsing linked only at "
        "checkout). BLANK under category/seller filters (not attributable).",
    ),
    _m(
        "Cart Abandonment Rate",
        "2 Funnel",
        "IF([Session Filter Not Applicable], BLANK(), DIVIDE([Abandoned Cart Sessions], [Cart Sessions]))",
        PCT,
        "KPI cart_abandonment_rate: abandoned / cart sessions. BLANK under category/seller filters.",
    ),
    _m(
        "Attributed Orders",
        "2 Funnel",
        "CALCULATE(COUNTROWS('Orders'), 'Orders'[is_attributed] = TRUE())",
        INT,
        "Orders attributed to a checkout session under the approved rules.",
    ),
    _m(
        "Unattributed Orders",
        "2 Funnel",
        "CALCULATE(COUNTROWS('Orders'), 'Orders'[is_attributed] = FALSE())",
        INT,
        "Orders without an attributable session (coverage metric).",
    ),
    _m(
        "Attribution Coverage",
        "2 Funnel",
        "DIVIDE([Attributed Orders], COUNTROWS('Orders'))",
        PCT,
        "Attributed share of placed orders.",
    ),
    _m(
        "Conversion Subtitle",
        "2 Funnel",
        'IF([Session Filter Not Applicable], "Not attributable to category or seller filters", '
        '"Eligible sessions · lower bound: anonymous browsing linked only at checkout")',
        "",
        "Card subtitle explaining BLANK conversion values.",
    ),
    # ---------------------------------------------------------------- Customers
    _m(
        "Buyers",
        "3 Customers",
        "COUNTROWS('CustomerProfile')",
        INT,
        "Customers with >= 1 non-cancelled purchase (data end).",
    ),
    _m(
        "Repeat Buyers",
        "3 Customers",
        "CALCULATE(COUNTROWS('CustomerProfile'), 'CustomerProfile'[occasions] >= 2)",
        INT,
        "Presentation measure: buyers with >= 2 purchase occasions at the data end.",
    ),
    _m(
        "Customer Segment Label",
        "3 Customers",
        "SELECTEDVALUE('CustomerProfile'[Segment], \"select one customer\")",
        "",
        "Segment at the data-end snapshot (drill-through).",
    ),
    _m(
        "Customer Churn State Label",
        "3 Customers",
        "SELECTEDVALUE('CustomerProfile'[Churn State])",
        "",
        "OBSERVED churn state at the data end (not a forward outcome).",
    ),
    _m(
        "Customer NMV",
        "3 Customers",
        "SUM('CustomerProfile'[nmv_total])",
        MONEY,
        "Historical customer NMV at the data end.",
    ),
    _m(
        "NMV per Buyer",
        "3 Customers",
        "DIVIDE([Customer NMV], [Buyers])",
        MONEY2,
        "Customer NMV / buyers.",
    ),
    _m(
        "Repeat Purchase Rate 90d",
        "3 Customers",
        "DIVIDE(SUM('RepeatPurchase'[repeat_customers]), SUM('RepeatPurchase'[eligible_customers]))",
        PCT,
        "KPI repeat_purchase_rate_90d (eligible = first order >= 90 days before the data end).",
    ),
    _m(
        "Customer NMV 12m",
        "3 Customers",
        "DIVIDE(SUM('CustomerNMV12m'[nmv_12m_total]), SUM('CustomerNMV12m'[eligible_customers]))",
        MONEY2,
        "KPI customer_nmv_12m (cohorts with >= 12 months of observation).",
    ),
    _m(
        "New Customers",
        "3 Customers",
        "SUM('CustomerActivity'[new_customers])",
        INT,
        "First purchase in the month (data-end restated).",
    ),
    _m(
        "Returning Customers",
        "3 Customers",
        "SUM('CustomerActivity'[returning_customers])",
        INT,
        "Active and not new (data-end restated).",
    ),
    _m(
        "Reactivated Customers",
        "3 Customers",
        "SUM('CustomerActivity'[reactivated_customers])",
        INT,
        "Purchase > 180 days after the previous one.",
    ),
    _m(
        "Newly Churned Customers",
        "3 Customers",
        "SUM('CustomerActivity'[newly_churned_customers])",
        INT,
        "Crossed 180 days without a purchase.",
    ),
    _m(
        "NMV New Customers",
        "3 Customers",
        "SUM('CustomerActivity'[nmv_new])",
        MONEY,
        "NMV of first-time buyers (data-end restated).",
    ),
    _m(
        "NMV Returning Customers",
        "3 Customers",
        "SUM('CustomerActivity'[nmv_returning])",
        MONEY,
        "NMV of returning buyers.",
    ),
    _m(
        "Segment Customers",
        "3 Customers",
        ASOF.format(t="SegmentSummary", e="SUM('SegmentSummary'[customers])"),
        INT,
        "Customers per RFM segment at the selected (default: latest) as-of date.",
    ),
    _m(
        "Segment Value Share",
        "3 Customers",
        ASOF.format(
            t="SegmentSummary",
            e="DIVIDE(SUM('SegmentSummary'[merchandise_value]), "
            "CALCULATE(SUM('SegmentSummary'[merchandise_value]), REMOVEFILTERS('SegmentSummary'[Segment])))",
        ),
        PCT,
        "Share of merchandise value (before refunds) per segment at the as-of date.",
    ),
    _m(
        "State Customers",
        "3 Customers",
        ASOF.format(t="CustomerStates", e="SUM('CustomerStates'[customers])"),
        INT,
        "Customers per observed state (never purchased / immature / active / churned) at the as-of date.",
    ),
    _m(
        "Forward Churn Rate",
        "3 Customers",
        "DIVIDE(SUM('ChurnOutcomes'[churned]), SUM('ChurnOutcomes'[at_risk_population]))",
        PCT,
        "FORWARD outcome: share of active/immature buyers with no purchase in the next 180 days (mature as-of dates only).",
    ),
    _m(
        "Reactivation Rate",
        "3 Customers",
        "DIVIDE(SUM('ChurnOutcomes'[reactivated]), SUM('ChurnOutcomes'[churned_population]))",
        PCT,
        "FORWARD outcome: share of churned buyers who purchase again within 180 days.",
    ),
    _m(
        "Top 10% NMV Share",
        "3 Customers",
        "CALCULATE(MAX('ValueDeciles'[cumulative_nmv_share]), 'ValueDeciles'[Decile] = 1)",
        PCT,
        "Share of data-end NMV held by the top 10% of customers.",
    ),
    _m(
        "Top 20% NMV Share",
        "3 Customers",
        "CALCULATE(MAX('ValueDeciles'[cumulative_nmv_share]), 'ValueDeciles'[Decile] = 2)",
        PCT,
        "Share of data-end NMV held by the top 20% of customers.",
    ),
    _m(
        "Decile NMV Share",
        "3 Customers",
        "DIVIDE(SUM('ValueDeciles'[nmv]), CALCULATE(SUM('ValueDeciles'[nmv]), REMOVEFILTERS('ValueDeciles')))",
        PCT,
        "Share of data-end NMV per customer decile.",
    ),
    _m(
        "Cohort Retention",
        "3 Customers",
        "VAR obs = CALCULATE(COUNTROWS('CohortRetention'), 'CohortRetention'[is_fully_observed] = TRUE()) "
        "RETURN IF(obs > 0, DIVIDE(CALCULATE(SUM('CohortRetention'[active_customers]), 'CohortRetention'[is_fully_observed] = TRUE()), "
        "CALCULATE(SUM('CohortRetention'[cohort_size]), 'CohortRetention'[is_fully_observed] = TRUE())))",
        PCT,
        "Approved cohort retention, pooled over fully observed cells only; censored cells stay BLANK (never 0).",
    ),
    _m(
        "Repeat Rate by Purchase Number",
        "3 Customers",
        "DIVIDE(SUM('RepeatByRank'[repeated_within_90d]), SUM('RepeatByRank'[eligible_occasions]))",
        PCT,
        "Share of purchases followed by another within 90 days.",
    ),
    # ---------------------------------------------------------------- Sellers & risk
    _m(
        "Total Sellers",
        "4 Sellers & Risk",
        "COUNTROWS('SellerRiskLatest')",
        INT,
        "Sellers evaluated at the data-end snapshot.",
    ),
    _m(
        "Sellers With Sufficient Data",
        "4 Sellers & Risk",
        f"CALCULATE(COUNTROWS('SellerRiskLatest'), {SUFFICIENT})",
        INT,
        ">= 20 lines in the approved rule window.",
    ),
    _m(
        "Sellers Insufficient Data",
        "4 Sellers & Risk",
        "[Total Sellers] - [Sellers With Sufficient Data]",
        INT,
        "Below the approved 20-line minimum: no rates, tier 'insufficient_data'.",
    ),
    _m(
        "Sellers in Tier",
        "4 Sellers & Risk",
        "COUNTROWS('SellerRiskLatest')",
        INT,
        "Seller count (use with Risk Tier).",
    ),
    _m(
        "High Risk Sellers",
        "4 Sellers & Risk",
        "CALCULATE(COUNTROWS('SellerRiskLatest'), 'SellerRiskLatest'[Risk Tier] = \"high\")",
        INT,
        "Approved rule tier 'high' at the data-end snapshot.",
    ),
    _m(
        "Seller Defect Rate (Rule)",
        "4 Sellers & Risk",
        f"DIVIDE(CALCULATE(SUM('SellerRiskLatest'[defect_lines]), {SUFFICIENT}), CALCULATE(SUM('SellerRiskLatest'[rule_window_lines]), {SUFFICIENT}))",
        PCT2,
        "KPI seller_defect_rate: pooled over sellers with sufficient data, approved trailing window at the data end.",
    ),
    _m(
        "Seller Cancellation Rate (Rule)",
        "4 Sellers & Risk",
        f"DIVIDE(CALCULATE(SUM('SellerRiskLatest'[seller_fault_cancel_lines]), {SUFFICIENT}), CALCULATE(SUM('SellerRiskLatest'[rule_window_lines]), {SUFFICIENT}))",
        PCT2,
        "Pooled attributed seller-fault cancellation rate (rule window).",
    ),
    _m(
        "Late Handling Rate (Rule)",
        "4 Sellers & Risk",
        f"DIVIDE(CALCULATE(SUM('SellerRiskLatest'[late_handling_lines]), {SUFFICIENT}), CALCULATE(SUM('SellerRiskLatest'[rule_window_lines]), {SUFFICIENT}))",
        PCT2,
        "Pooled late-handling rate (rule window, COD/prepaid clock).",
    ),
    _m(
        "Fault Return Rate (Rule)",
        "4 Sellers & Risk",
        f"DIVIDE(CALCULATE(SUM('SellerRiskLatest'[seller_fault_return_lines]), {SUFFICIENT}), CALCULATE(SUM('SellerRiskLatest'[rule_window_lines]), {SUFFICIENT}))",
        PCT2,
        "Pooled seller-fault return rate (observable rejections only, Phase 5B).",
    ),
    _m(
        "Avg Verified Rating (Rule)",
        "4 Sellers & Risk",
        f"DIVIDE(CALCULATE(SUMX('SellerRiskLatest', 'SellerRiskLatest'[Avg Verified Rating] * 'SellerRiskLatest'[verified_reviews]), {SUFFICIENT}), "
        f"CALCULATE(SUMX(FILTER('SellerRiskLatest', NOT ISBLANK('SellerRiskLatest'[Avg Verified Rating])), 'SellerRiskLatest'[verified_reviews]), {SUFFICIENT}))",
        "0.00",
        "Review-weighted mean verified rating (rule window).",
    ),
    _m(
        "Scored Sellers",
        "4 Sellers & Risk",
        "COUNT('SellerRiskLatest'[ML Probability])",
        INT,
        "Sellers in the model population (low/medium at T) with a probability.",
    ),
    _m(
        "ML Flagged Sellers",
        "4 Sellers & Risk",
        "CALCULATE(COUNTROWS('SellerRiskLatest'), 'SellerRiskLatest'[ML Flagged] = TRUE())",
        INT,
        "Scored sellers at or above the model's validation-chosen threshold.",
    ),
    _m(
        "Mean Estimated Risk",
        "4 Sellers & Risk",
        "AVERAGE('SellerRiskLatest'[ML Probability])",
        PCT,
        "Mean SYNTHETIC probability over scored sellers (risk estimate, not a guarantee).",
    ),
    _m(
        "Seller ML Probability",
        "4 Sellers & Risk",
        "MAX('SellerRiskLatest'[ML Probability])",
        PCT,
        "Probability for the seller in context; BLANK when not scored (see ML Status).",
    ),
    _m(
        "Model Version Label",
        "4 Sellers & Risk",
        '"Model " & SELECTEDVALUE(\'MLModel\'[Model Version], "none")',
        "",
        "Version of the model whose predictions are shown.",
    ),
    _m(
        "Seller Risk Tier",
        "4 Sellers & Risk",
        "SELECTEDVALUE('SellerRiskLatest'[Risk Tier], \"select one seller\")",
        "",
        "Rule tier of the seller in context (drill-through).",
    ),
    _m(
        "Seller ML Status",
        "4 Sellers & Risk",
        "SELECTEDVALUE('SellerRiskLatest'[ML Status])",
        "",
        "Scored, or why the seller is outside the model population.",
    ),
    _m(
        "Seller Prediction Snapshot",
        "4 Sellers & Risk",
        "FORMAT(MAX('SellerRiskLatest'[Risk Snapshot]), \"d mmm yyyy\")",
        "",
        "Snapshot date of the rule tier and prediction shown.",
    ),
    _m(
        "Seller Model Version",
        "4 Sellers & Risk",
        "SELECTEDVALUE('SellerRiskLatest'[Model Version], \"no model\")",
        "",
        "Model version that produced the probability.",
    ),
    _m(
        "Seller Probability Text",
        "4 Sellers & Risk",
        'IF(ISBLANK([Seller ML Probability]), "not scored", FORMAT([Seller ML Probability], "0.0%") & " estimated risk")',
        "",
        "Probability as text for the drill-through card (a risk estimate, not a guarantee).",
    ),
    _m(
        "Sellers by Snapshot Tier",
        "4 Sellers & Risk",
        "COUNTROWS('SellerRiskHistory')",
        INT,
        "Seller count per historical tier.",
    ),
    _m(
        "Mean Predicted Risk (History)",
        "4 Sellers & Risk",
        "AVERAGE('MLPredictions'[probability])",
        PCT,
        "Mean probability per snapshot.",
    ),
    _m(
        "Observed Entry Rate (History)",
        "4 Sellers & Risk",
        "AVERAGE('MLPredictions'[observed_label])",
        PCT,
        "Observed share entering high within the horizon (mature labels only).",
    ),
    # ---------------------------------------------------------------- Products
    _m(
        "Units Sold",
        "5 Products",
        f"CALCULATE(SUM('OrderLines'[quantity]), {NOT_CANCELLED})",
        INT,
        "Units of non-cancelled orders.",
    ),
    _m(
        "Avg Selling Price",
        "5 Products",
        "DIVIDE([Merchandise], [Units Sold])",
        MONEY2,
        "Presentation measure: merchandise (after discounts) / units, non-cancelled orders.",
    ),
    _m(
        "Discount Rate",
        "5 Products",
        f"DIVIDE(CALCULATE(SUM('OrderLines'[discount_amount]), {NOT_CANCELLED}), CALCULATE(SUM('OrderLines'[gross_value]), {NOT_CANCELLED}))",
        PCT,
        "Presentation measure: line discounts (incl. allocated order promotions) / list value, non-cancelled orders.",
    ),
    _m(
        "Cancelled Line Share",
        "5 Products",
        "DIVIDE(CALCULATE(COUNTROWS('OrderLines'), 'OrderLines'[is_cancelled_order] = TRUE()), COUNTROWS('OrderLines'))",
        PCT,
        "Presentation measure: share of lines on cancelled orders.",
    ),
    _m(
        "NMV Share of Total",
        "5 Products",
        "DIVIDE([NMV], CALCULATE([NMV], REMOVEFILTERS('Product')))",
        PCT,
        "NMV share within the current non-product filters.",
    ),
    # ---------------------------------------------------------------- Operations
    _m(
        "Due Shipments",
        "6 Operations",
        "CALCULATE(COUNTROWS('Shipments'), 'Shipments'[is_due] = TRUE())",
        INT,
        "Delivered, or promised date passed by the data end (period = promised date).",
    ),
    _m(
        "On-time Shipments",
        "6 Operations",
        "CALCULATE(COUNTROWS('Shipments'), 'Shipments'[is_on_time] = TRUE())",
        INT,
        "Delivered on/before the promised date.",
    ),
    _m(
        "On-time Delivery Rate",
        "6 Operations",
        "IF(ISFILTERED('Product'), BLANK(), DIVIDE([On-time Shipments], [Due Shipments]))",
        PCT,
        "KPI on_time_delivery_rate: on-time / due shipments by promised date. BLANK under a category/product "
        "filter (shipments can span categories).",
    ),
    _m(
        "On-time Subtitle",
        "6 Operations",
        'IF(ISFILTERED(\'Product\'), "Not attributable to category or product filters", "Due shipments by promised date")',
        "",
        "Card subtitle explaining BLANK on-time values.",
    ),
    _m(
        "Avg Delivery Days",
        "6 Operations",
        "IF(ISFILTERED('Product'), BLANK(), CALCULATE(DIVIDE(SUM('Shipments'[delivery_days]), COUNTROWS('Shipments')), "
        "'Shipments'[is_delivered] = TRUE(), USERELATIONSHIP('Date'[Date], 'Shipments'[delivered_date])))",
        "0.00",
        "KPI avg_delivery_days: (delivered - ordered) days, delivered shipments by delivery date.",
    ),
    _m(
        "Cancellation Rate",
        "6 Operations",
        "DIVIDE(CALCULATE(DISTINCTCOUNT('OrderLines'[order_id]), 'OrderLines'[is_cancelled_order] = TRUE()), [Orders])",
        PCT2,
        "KPI cancellation_rate: cancelled / placed orders (seller filter: orders containing the seller's lines).",
    ),
    _m(
        "Item Return Rate",
        "6 Operations",
        "DIVIDE(CALCULATE(COUNTROWS('OrderLines'), 'OrderLines'[is_return_mature] = TRUE(), 'OrderLines'[has_return_request] = TRUE()), "
        "CALCULATE(COUNTROWS('OrderLines'), 'OrderLines'[is_return_mature] = TRUE()))",
        PCT2,
        "KPI return_rate: mature delivered lines with a non-rejected return request.",
    ),
    _m(
        "Late Handling Share",
        "6 Operations",
        "DIVIDE(CALCULATE(COUNTROWS('OrderLines'), 'OrderLines'[is_late_handling] = TRUE()), COUNTROWS('OrderLines'))",
        PCT2,
        "DATA-END scorecard: lines handled late / lines (not point-in-time; see the risk page for the policy view).",
    ),
    _m(
        "Defect Line Share",
        "6 Operations",
        "DIVIDE(CALCULATE(COUNTROWS('OrderLines'), 'OrderLines'[is_defect] = TRUE()), COUNTROWS('OrderLines'))",
        PCT2,
        "DATA-END scorecard: lines with any defect (seller-fault cancellation, late handling, fault return, negative review).",
    ),
    _m(
        "Return Records",
        "6 Operations",
        "COUNTROWS('Returns')",
        INT,
        "All return records by request date (requests, not refunds).",
    ),
    _m(
        "Completed Refunds",
        "6 Operations",
        "CALCULATE(COUNTROWS('Returns'), 'Returns'[is_completed] = TRUE())",
        INT,
        "Returns in status 'refunded' (completed).",
    ),
    _m(
        "Refunded Amount",
        "6 Operations",
        "CALCULATE(SUM('Returns'[refund_amount]), 'Returns'[is_completed] = TRUE())",
        MONEY,
        "Completed refund amounts.",
    ),
    _m(
        "Rejected Returns",
        "6 Operations",
        "CALCULATE(COUNTROWS('Returns'), 'Returns'[is_rejected] = TRUE())",
        INT,
        "Rejected requests.",
    ),
    # ---------------------------------------------------------------- Labels
    _m(
        "Period Label",
        "9 Labels",
        'FORMAT(MIN(\'Date\'[Date]), "d mmm yyyy") & " – " & FORMAT(MAX(\'Date\'[Date]), "d mmm yyyy")',
        "",
        "Selected date range.",
    ),
    _m(
        "Value Trend Title",
        "9 Labels",
        '"GMV vs NMV · " & [Period Label]',
        "",
        "Dynamic chart title.",
    ),
    _m(
        "Synthetic Disclaimer",
        "9 Labels",
        '"SYNTHETIC DATA · generated from documented assumptions · not a real marketplace"',
        "",
        "Disclaimer.",
    ),
    # ---------------------------------------------------------------- Reconciliation
    _m(
        "Power BI Value",
        "8 Reconciliation",
        "VAR k = SELECTEDVALUE('KPIReference'[KPI]) RETURN CALCULATE(SWITCH(k, "
        '"gmv", [GMV], "nmv", [NMV], "net_revenue", [Net Revenue], "take_rate", [Take Rate], '
        '"order_count", [Orders], "aov", [AOV], "session_conversion_rate", [Session Conversion Rate], '
        '"cart_abandonment_rate", [Cart Abandonment Rate], "repeat_purchase_rate_90d", [Repeat Purchase Rate 90d], '
        "\"cohort_retention_rate\", CALCULATE([Cohort Retention], 'CohortRetention'[Months Since First Order] = 1), "
        '"customer_nmv_12m", [Customer NMV 12m], "gross_margin_rate", [Gross Margin Rate], '
        '"cancellation_rate", [Cancellation Rate], "return_rate", [Item Return Rate], '
        '"on_time_delivery_rate", [On-time Delivery Rate], "avg_delivery_days", [Avg Delivery Days], '
        '"seller_defect_rate", [Seller Defect Rate (Rule)]), REMOVEFILTERS())',
        "#,0.############",
        "The same KPI computed by the Power BI measures, with ALL report filters removed.",
    ),
    _m(
        "Reconciliation Difference",
        "8 Reconciliation",
        "[Power BI Value] - MAX('KPIReference'[SQL Value])",
        "0.############",
        "Power BI minus PostgreSQL.",
    ),
    _m(
        "Reconciliation Status",
        "8 Reconciliation",
        "VAR sql = MAX('KPIReference'[SQL Value]) VAR d = ABS([Reconciliation Difference]) "
        'RETURN IF(ISBLANK([Power BI Value]), "missing", IF(d <= 1E-6 * MAX(1, ABS(sql)), "match", "MISMATCH"))',
        "",
        "match = |difference| <= 1e-6 relative (Fixed Decimal/Double storage).",
    ),
]

MODEL = Model(TABLES, RELATIONSHIPS, MEASURES)
