"""Rendering of analyst responses (Phase 7F).

Only ``AgentResponse.answer`` is shown, which is the verified Phase 7D answer (the LLM's draft is
never displayed). Each outcome has its own clearly labelled presentation. Errors show only the
fixed user message, never technical details.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from mgip.agent.graph.workflow import AgentResponse
from mgip.app.components.common import disclaimer

FALLBACK_REASON = {
    "E_LLM_CONFIG": "offline guided mode: no language model is used",
    "verification_failed": "the language model's wording failed verification and was discarded",
    "E_LLM_TIMEOUT": "the language model timed out",
    "E_LLM_RATE": "the language model was rate limited",
    "E_LLM_UNAVAILABLE": "the language model was unavailable",
    "E_LLM_SCHEMA": "the language model returned an unusable draft",
    "E_LLM_AUTH": "the language model credentials were rejected",
    "E_LLM_REFUSAL": "the language model declined to word the answer",
}
OUTCOME_LABEL = {
    "answered": "Answer (verified against the evidence)",
    "clarification": "More detail needed",
    "refused": "Not supported",
    "no_data": "No matching data",
    "error": "No answer was produced",
}


def render_response(  # noqa: PLR0912 (one branch per outcome / section)
    resp: AgentResponse, synthetic_disclaimer: str
) -> None:
    label = OUTCOME_LABEL[resp.outcome]
    if resp.outcome == "clarification":
        st.info(f"**{label}.** {resp.message}")
    elif resp.outcome == "refused":
        st.warning(f"**{label}.** {resp.message}")
    elif resp.outcome == "no_data":
        st.info(f"**{label}.** {resp.message}")
    elif resp.outcome == "error":
        st.error(f"**{label}.** {resp.message}")
    if resp.outcome != "answered" or resp.answer is None:
        disclaimer(synthetic_disclaimer)
        return

    a = resp.answer
    st.caption(label)
    with st.container(border=True):
        st.markdown(f"#### {a.direct_answer}")
        for f in a.key_findings:
            st.markdown(f"- {f}")
    if resp.used_fallback:
        why = FALLBACK_REASON.get(resp.fallback_reason or "", "the language model was not used")
        st.caption(
            f"Wording: deterministic template ({why}). "
            "Every number is taken from the verified evidence."
        )
    if a.evidence_table:
        n = len(a.evidence_table)
        with st.expander(f"Evidence ({n} item{'s' if n != 1 else ''}) and calculation details"):
            df = pd.DataFrame(a.evidence_table)
            cols = [
                "id",
                "metric",
                "subject",
                "period",
                "operation",
                "value",
                "numerator",
                "denominator",
                "sources",
            ]
            st.dataframe(df[[c for c in cols if c in df.columns]], hide_index=True, width="stretch")
            st.caption(
                "Values are computed in exact decimal arithmetic from the approved templates "
                "listed under 'sources'."
            )
    if a.definitions:
        with st.expander("Metric definitions used"):
            for d in a.definitions:
                st.markdown(f"**{d['name']}**: {d['business_meaning']}")
                st.markdown(f"Formula: `{d['formula']}`")
                st.markdown(
                    f"Numerator: {d['numerator']}. "
                    f"Denominator: {d['denominator'] or 'none (a sum or count)'}."
                )
    if a.context:
        with st.expander("Period, filters and sources"):
            for c in a.context:
                st.markdown(f"- {c}")
    if a.limitations or a.caveats:
        with st.expander("Limitations and caveats", expanded=True):
            for line in a.limitations:
                st.markdown(f"- {line}")
            for cav in a.caveats:
                st.markdown(f"- {cav['text']}")
    cited = ", ".join(f"`{i}`" for i in a.verification.evidence_used)
    with st.expander("Verification"):
        st.markdown(
            f"Verified: **{'yes' if a.verification.ok else 'no'}**. Evidence cited: "
            f"{cited or 'none (definition from the catalog)'}."
        )
        st.caption(
            f"Request id `{resp.request_id}`. Audit logged: {'yes' if resp.audit_logged else 'no'}."
        )
    disclaimer(a.disclaimer)
