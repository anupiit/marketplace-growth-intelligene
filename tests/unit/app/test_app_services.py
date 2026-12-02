"""Phase 7F services: display models and the backend facade (no Streamlit runtime, no DB, no LLM)."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from mgip.agent.errors import AgentError, ErrorCode
from mgip.agent.graph.workflow import DatasetWindow
from mgip.agent.llm.errors import LlmError
from mgip.agent.llm.fake import FakeGateway
from mgip.agent.llm.schemas import IntentProposal
from mgip.app.services import views
from mgip.app.services.backend import CACHE_SIZE, offline_gateway
from tests.unit.agent.analysis_fixtures import D, layer, result
from tests.unit.app.fakes import FakeRunner, failing_backend, fake_backend

DISC = "synthetic"


def total(tid: str, num: str, den: str | None, value: str | None, **p: str) -> object:
    return result(tid, [{"numerator": D(num), "denominator": None if den is None else D(den),
                         "value": None if value is None else D(value)}], p)  # fmt: skip


def test_years_cover_only_complete_calendar_years() -> None:
    years = views.full_years(DatasetWindow("2023-01-01", "2026-01-01", True))
    assert [y.label for y in years] == ["2023", "2024", "2025"]
    assert years[-1].params() == {"period_start": "2025-01-01", "period_end": "2025-12-31"}
    assert views.full_years(DatasetWindow("2023-03-01", "2024-06-01", True)) == []
    assert views.whole_window(DatasetWindow("2023-01-01", "2026-01-01", True)).end == date(
        2025, 12, 31
    )


def test_kpi_card_values_come_from_7d_evidence() -> None:
    card = views.kpi_card(total("gmv.total", "150.00", None, "150.00", period_start="2025-01-01"),
                          total("gmv.total", "100.00", None, "100.00", period_start="2024-01-01"), DISC)  # fmt: skip
    assert (card.value, card.change, card.change_pct) == ("$150.00", "+$50.00", "+50.0%")
    assert card.assessment == "improvement" and len(card.evidence_ids) == 4
    rate = views.kpi_card(total("cancellation_rate.total", "4", "100", "0.04"),
                          total("cancellation_rate.total", "5", "100", "0.05"), DISC)  # fmt: skip
    assert (rate.value, rate.change) == ("4.00%", "-1.00 pp") and rate.assessment == "improvement"
    alone = views.kpi_card(total("aov.total", "0", "0", None), None, DISC)
    assert alone.value == "not measurable" and alone.change is None


def test_frame_marks_suppressed_censored_and_null_rows_never_zero() -> None:
    rows = [
        {"dimension_value": "email", "numerator": 0, "denominator": 0, "value": None, "months_included": 0,
         "months_suppressed": 2},
        {"dimension_value": "direct", "numerator": 5, "denominator": 100, "value": Decimal("0.05"),
         "months_included": 2, "months_suppressed": 0},
    ]  # fmt: skip
    df = views.frame(
        result("session_conversion_rate.by_session_dimension", rows, {"dimension": "channel"})
    )
    assert list(df["status"]) == ["suppressed", "ok"]
    assert df["value"].isna().iloc[0] and df["value_text"].iloc[0] == "not measurable"
    assert df.attrs["unit"] == "ratio"
    cohort = [{"cohort_month": date(2025, 9, 1), "activity_month": date(2025, 12, 1), "numerator": None,
               "denominator": 100, "value": None, "is_fully_observed": False}]  # fmt: skip
    c = views.frame(
        result("cohort_retention_rate.by_cohort", cohort, {"months_since_first_order": 3})
    )
    assert c["status"].iloc[0] == "censored (not yet observable)"


def test_shares_use_the_7d_additivity_rule() -> None:
    reasons = [{"cancellation_reason": k, "numerator": n, "denominator": 100, "value": D(n) / 100,
                "includes_seller_fault": False} for k, n in (("a", 3), ("b", 1))]  # fmt: skip
    s = views.shares(result("cancellation_rate.by_cancellation_reason", reasons, {}), DISC)
    assert [(x.label, x.value_text, x.share_text) for x in s] == [
        ("a", "3.00%", "75.0%"),
        ("b", "1.00%", "25.0%"),
    ]
    cats = [
        {"top_category": k, "numerator": n, "denominator": 100, "value": D(n) / 100}
        for k, n in (("x", 6), ("y", 2))
    ]
    s = views.shares(result("return_rate.by_top_category", cats, {}), DISC)
    assert [x.value_text for x in s] == ["6", "2"]  # returned lines (pooled numerator), not rates


# ------------------------------------------------------------------ backend facade
def test_results_are_cached_by_template_and_validated_parameters() -> None:
    run = FakeRunner()
    b = fake_backend(run)
    for _ in range(3):
        b.run("gmv.total", {"period_start": "2025-01-01", "period_end": "2025-12-31"})
    b.run(
        "gmv.total", {"period_end": "2025-12-31", "period_start": "2025-01-01"}
    )  # same, reordered
    b.run("gmv.total", {})
    assert [c[0] for c in run.calls] == ["gmv.total", "gmv.total"]
    for i in range(CACHE_SIZE + 5):
        b.run(
            "seller_defect_rate.total", {"snapshot_date": f"20{25 - i % 2}-0{1 + i % 9}-01", "x": i}
        )
    assert len(b._cache) <= CACHE_SIZE


def test_guided_questions_run_the_full_verified_pipeline_offline() -> None:
    b = fake_backend()
    r = b.ask_guided(IntentProposal(intent="ranking", kpi="gmv", breakdown="top_category", n=2))
    assert r.outcome == "answered" and r.answer and r.answer.verification.ok
    assert (
        r.used_fallback and r.fallback_reason == "E_LLM_CONFIG"
    )  # deterministic wording, by design
    assert r.answer.direct_answer.startswith("Highest Gross Merchandise Value")
    refused = b.ask_guided(IntentProposal(intent="ranking", kpi="aov", breakdown="seller"))
    assert refused.outcome == "refused" and refused.answer is None


def test_offline_gateway_scripts_exactly_one_question() -> None:
    gw = offline_gateway(IntentProposal(intent="kpi_value", kpi="gmv"))
    assert isinstance(gw, FakeGateway)
    assert len(gw._script["intent"]) == 1 and len(gw._script["narrate"]) == 3


def test_free_text_needs_a_configured_model_and_reports_why() -> None:
    b = fake_backend()
    ok, why = b.llm_status()
    assert not ok and "ANTHROPIC_API_KEY" in why and "guided" in why
    with pytest.raises(LlmError) as info:
        b.ask("What was GMV in 2025?")
    assert info.value.code is ErrorCode.E_LLM_CONFIG
    live = FakeGateway({"intent": [{"intent": "kpi_value", "kpi": "gmv"}],
                        "narrate": [LlmError(ErrorCode.E_LLM_TIMEOUT)] * 3})  # fmt: skip
    b = fake_backend(live=live)
    assert b.llm_status()[0]
    r = b.ask("What was GMV?")
    assert r.outcome == "answered" and r.fallback_reason == "E_LLM_TIMEOUT"


def test_backend_errors_surface_as_agent_errors() -> None:
    b = failing_backend(AgentError(ErrorCode.E_DB_TIMEOUT, "statement timeout"))
    with pytest.raises(AgentError):
        b.run("gmv.total", {})
    r = b.ask_guided(IntentProposal(intent="kpi_value", kpi="gmv"))
    assert r.outcome == "error" and r.answer is None


def test_every_template_the_ui_can_request_is_approved() -> None:
    run = FakeRunner()
    b = fake_backend(run)
    for tid, t in layer().templates.items():
        b.run(tid, {"dimension": "channel"} if "dimension" in t.required else {})
    assert {c[0] for c in run.calls} == set(layer().templates)


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_plain_english_works_through_either_provider(provider: str) -> None:
    """The app's analyst through each real provider SDK (mock HTTP transport, dummy key)."""
    pytest.importorskip("google.genai")
    from mgip.config.settings import get_settings  # noqa: PLC0415
    from mgip.eval.config import load_config  # noqa: PLC0415
    from mgip.eval.dataset import load_dataset  # noqa: PLC0415
    from mgip.eval.rehearsal import MockModel, rehearsal_gateway  # noqa: PLC0415

    cfg = load_config()
    case = load_dataset(cfg.path(cfg.dataset)).by_id()["K01"]
    gw = rehearsal_gateway(provider, MockModel(provider, [case]), get_settings())
    b = fake_backend(live=gw)
    ok, status = b.llm_status()
    assert ok and status.startswith(f"Language model: {provider} ")
    r = b.ask(case.question)
    assert r.outcome == "answered" and r.answer is not None and r.answer.verification.ok
