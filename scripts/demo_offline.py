"""Offline AI-analyst demo (Phase 7G): no API key, no LLM call, no cost.

Each example feeds the 7E graph exactly what a language model would propose for a question (a
structured IntentProposal). Everything after that is the real pipeline: deterministic validation
against the 7C catalog, approved templates as mgip_agent through the 7B executor, 7D analysis,
evidence verification and the deterministic answer.

    python scripts/demo_offline.py            (after docker compose up -d and mgip transform)
"""

from __future__ import annotations

from mgip.agent.llm.schemas import IntentProposal
from mgip.app.services.backend import live_backend

Y25 = {"start": "2025-01-01", "end": "2025-12-31"}
Y24 = {"start": "2024-01-01", "end": "2024-12-31"}
EXAMPLES = [
    ("What was GMV in 2025?", IntentProposal(intent="kpi_value", kpi="gmv", period=Y25)),
    ("What was revenue last year?", IntentProposal(intent="kpi_value", kpi="revenue", period=Y25)),
    (
        "Which sellers have the highest AOV?",
        IntentProposal(intent="ranking", kpi="aov", breakdown="seller"),
    ),
    (
        "Where did on-time delivery change by carrier between 2024 and 2025?",
        IntentProposal(
            intent="explain_change",
            kpi="on_time_delivery_rate",
            breakdown="carrier",
            period=Y25,
            comparison_period=Y24,
        ),
    ),
]


def main() -> None:
    backend = live_backend()
    for question, proposal in EXAMPLES:
        r = backend.ask_guided(proposal, "concise")
        print(f"\nQ: {question}\n   outcome: {r.outcome}")
        if r.answer is None:
            print(f"   {r.message}")
            continue
        print(f"   {r.answer.direct_answer}")
        for finding in r.answer.key_findings:
            print(f"   - {finding}")
        ok, n = r.answer.verification.ok, len(r.answer.evidence_table)
        print(f"   verified: {ok}; evidence items: {n}")
    print(f"\n{backend.layer.catalog.synthetic_data_disclaimer}")


if __name__ == "__main__":
    main()
