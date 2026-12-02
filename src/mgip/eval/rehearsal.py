"""Provider rehearsal (Phase 7H): a full evaluation pass through a REAL provider gateway and SDK,
with every HTTP request answered by a local mock transport. Nothing leaves the machine.

It exercises the live code path end to end, except the network:

* the production gateway (Anthropic or Gemini), its SDK, request serialisation and response parsing;
* the metered gateway and, when the pinned model has prices, a throwaway cost ledger with the real
  stage limits (reserve, settle);
* the analyst graph, the 7C templates as ``mgip_agent``, 7D analysis and the verifier;
* the scorer against the ground truth.

The mock plays a *perfect* model: it returns each case's gold proposal and a well-formed placeholder
narration. Scores are therefore 100% by construction. The run proves the plumbing, not a model's
quality. Token usage is SIMULATED (characters / 4, fixed output sizes) and labelled as such.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import SecretStr

from mgip.agent.graph.prompts import wrap_question
from mgip.agent.llm.base import LlmGateway, LlmRequest, RetryPolicy
from mgip.config.settings import Settings
from mgip.eval.dataset import EvalCase
from mgip.eval.runner import good_draft

DUMMY_KEY = "offline-rehearsal-not-a-key"
SIM_OUTPUT = {"intent": 300, "narrate": 800}  # simulated output tokens per response
REHEARSAL_MODEL = {"anthropic": "claude-sonnet-5-5", "gemini": "gemini-rehearsal-mock"}


@dataclass
class MockModel:
    """Answers provider HTTP requests from the dataset's gold labels."""

    provider: str
    cases: list[EvalCase]
    requests: int = 0
    purposes: dict[str, int] = field(default_factory=dict)

    def _user_text(self, body: dict[str, Any]) -> str:
        if self.provider == "anthropic":
            content = body["messages"][0]["content"]
            return content if isinstance(content, str) else content[0]["text"]
        return str(body["contents"][0]["parts"][0]["text"])

    def answer(self, body: dict[str, Any]) -> tuple[dict[str, Any], str, int]:
        self.requests += 1
        user = self._user_text(body)
        schema = json.dumps(body)
        purpose = "intent" if "unsupported_reason" in schema else "narrate"
        self.purposes[purpose] = self.purposes.get(purpose, 0) + 1
        sim_in = len(json.dumps(body)) // 4
        if purpose == "intent":
            for c in self.cases:
                if wrap_question(" ".join(c.question.split())) in user:  # as the analyst sends it
                    gold = c.expected.proposal.model_dump(mode="json", exclude_none=True)
                    return gold, purpose, sim_in
            return {"intent": "clarify"}, purpose, sim_in  # unknown question: ask, never guess
        draft = good_draft(LlmRequest("narrate", "", "", user, "medium"))
        return draft.model_dump(mode="json"), purpose, sim_in


def _anthropic_response(payload: dict[str, Any], purpose: str, sim_in: int) -> Any:
    import httpx2  # noqa: PLC0415 (the Anthropic SDK's HTTP library)

    return httpx2.Response(
        200,
        json={
            "id": "msg_rehearsal",
            "type": "message",
            "role": "assistant",
            "model": REHEARSAL_MODEL["anthropic"],
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": sim_in, "output_tokens": SIM_OUTPUT[purpose]},
        },
    )


def _gemini_response(payload: dict[str, Any], purpose: str, sim_in: int) -> Any:
    import httpx  # noqa: PLC0415 (the Gemini SDK's HTTP library)

    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": json.dumps(payload)}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": sim_in,
                "candidatesTokenCount": SIM_OUTPUT[purpose] // 2,
                "thoughtsTokenCount": SIM_OUTPUT[purpose] - SIM_OUTPUT[purpose] // 2,
            },
            "responseId": "resp_rehearsal",
        },
    )


def rehearsal_gateway(provider: str, mock: MockModel, base: Settings) -> LlmGateway:
    """The production gateway of ``provider``, wired to the mock transport (dummy key)."""
    settings = base.model_copy(
        update={
            "llm_provider": provider,
            "llm_model": REHEARSAL_MODEL[provider],
            f"{provider}_api_key": SecretStr(DUMMY_KEY),
        }
    )
    retry = RetryPolicy(max_retries=settings.llm_max_retries, sleep=lambda _s: None)
    if provider == "anthropic":
        import anthropic  # noqa: PLC0415
        import httpx2  # noqa: PLC0415

        from mgip.agent.llm.anthropic import AnthropicGateway  # noqa: PLC0415

        def a_handler(req: Any) -> Any:
            return _anthropic_response(*mock.answer(json.loads(req.content)))

        client = anthropic.Anthropic(
            api_key=DUMMY_KEY,
            max_retries=0,
            timeout=float(settings.llm_timeout_seconds),
            http_client=httpx2.Client(transport=httpx2.MockTransport(a_handler)),
        )
        return AnthropicGateway(settings, client=client, retry=retry)
    import httpx  # noqa: PLC0415

    from mgip.agent.llm.gemini import GeminiGateway  # noqa: PLC0415

    def g_handler(req: Any) -> Any:
        return _gemini_response(*mock.answer(json.loads(req.content)))

    return GeminiGateway(
        settings, retry=retry, http_client=httpx.Client(transport=httpx.MockTransport(g_handler))
    )


def factory(gw: LlmGateway) -> Callable[[EvalCase], LlmGateway]:
    return lambda _case: gw
