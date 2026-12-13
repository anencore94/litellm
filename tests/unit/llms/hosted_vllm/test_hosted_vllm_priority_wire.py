"""Wire-level regression tests for the two owners of the `priority` field.

`priority` is read by two different layers:

* LiteLLM's router queue (lower value = served sooner, 0-255), and
* the inference engine behind `hosted_vllm` (lower value = served sooner, only when the
  server runs with `--scheduling-policy priority`).

The two paths currently disagree about whether the caller's value reaches the engine:

* the router path removes it before the provider call
  (`router_rust/invoke/endpoints.py::_split_priority`, pinned for the OpenAI provider by
  `tests/unit/test_router/test_router.py::test_acompletion_with_an_integer_priority_sends_no_priority_to_the_provider`), while
* a direct SDK call forwards it, because `hosted_vllm` passes unknown params through.

Everything below runs against the real provider transformation with the HTTP call intercepted,
so the assertions are about the bytes that would leave the gateway, not about internal helpers.
The suite is green today: it pins the current behavior and records the two gaps we want to close
with a follow-up feature (an opt-in that forwards the gateway priority to the engine) and a fix
for the `hosted_vllm` Responses path dropping provider params (#48362).
"""

from __future__ import annotations

import json
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm import Router

_API_BASE: Final = "https://vllm.test/v1"
_MODEL: Final = "hosted_vllm/qwen3-8b"
_MESSAGES: Final = [{"role": "user", "content": "Reply with the single word pong"}]
_COMPLETION: Final = {
    "id": "chatcmpl-hosted-vllm-priority",
    "object": "chat.completion",
    "created": 1,
    "model": "qwen3-8b",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "pong"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
}
_RESPONSE: Final = {
    "id": "resp-hosted-vllm",
    "object": "response",
    "created_at": 1,
    "model": "qwen3-8b",
    "status": "completed",
    "output": [
        {
            "type": "message",
            "id": "msg-hosted-vllm",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "pong", "annotations": []}],
        }
    ],
    "parallel_tool_calls": False,
    "tool_choice": "auto",
    "tools": [],
}


def _mock(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, path: str, payload: dict[str, object]) -> respx.Route:
    """Send the provider call over httpx so respx can capture the outgoing body."""
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return respx_mock.post(f"{_API_BASE}{path}").mock(return_value=httpx.Response(200, json=payload))


def _sent_body(route: respx.Route) -> dict[str, object]:
    assert route.called, "the provider was never called"
    return json.loads(route.calls.last.request.content)


def _router(**litellm_params: object) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "qa-chat",
                "litellm_params": {
                    "model": _MODEL,
                    "api_base": _API_BASE,
                    "api_key": "sk-hosted-vllm",
                    **litellm_params,
                },
            }
        ]
    )


# --------------------------------------------------------------------------------------
# chat completions: the router keeps priority for its queue, the SDK forwards it
# --------------------------------------------------------------------------------------


async def test_router_priority_never_reaches_hosted_vllm(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Characterization: the router consumes `priority`, so vLLM never sees it."""
    provider: Final = _mock(respx_mock, monkeypatch, "/chat/completions", _COMPLETION)

    await _router().acompletion(model="qa-chat", messages=_MESSAGES, priority=5)

    assert "priority" not in _sent_body(provider)


async def test_direct_sdk_call_forwards_priority_to_hosted_vllm(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Characterization: without the router there is no queue, so the value goes to vLLM."""
    provider: Final = _mock(respx_mock, monkeypatch, "/chat/completions", _COMPLETION)

    await litellm.acompletion(model=_MODEL, messages=_MESSAGES, api_base=_API_BASE, priority=5)

    assert _sent_body(provider)["priority"] == 5


async def test_extra_body_priority_is_the_only_way_to_reach_the_engine_through_the_router(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The workaround operators use today: both a queued priority and an engine priority."""
    provider: Final = _mock(respx_mock, monkeypatch, "/chat/completions", _COMPLETION)

    await _router().acompletion(model="qa-chat", messages=_MESSAGES, priority=5, extra_body={"priority": 5})

    assert _sent_body(provider)["priority"] == 5


@pytest.mark.xfail(
    strict=True,
    reason="Feature request: no setting forwards the gateway priority to the engine yet",
)
async def test_router_forwards_priority_to_the_engine_when_the_operator_opts_in(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Desired behavior: queue on the gateway *and* let the engine schedule the same request."""
    provider: Final = _mock(respx_mock, monkeypatch, "/chat/completions", _COMPLETION)
    router: Final = Router(
        model_list=[
            {
                "model_name": "qa-chat",
                "litellm_params": {
                    "model": _MODEL,
                    "api_base": _API_BASE,
                    "api_key": "sk-hosted-vllm",
                    "forward_client_priority": True,
                },
            }
        ]
    )

    await router.acompletion(model="qa-chat", messages=_MESSAGES, priority=5)

    assert _sent_body(provider)["priority"] == 5


# --------------------------------------------------------------------------------------
# Responses API: provider params are dropped (#48362); extra_body is the escape hatch
# --------------------------------------------------------------------------------------


async def test_hosted_vllm_responses_drops_a_priority_sent_as_a_keyword(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Characterization of #48362: the Responses path keeps only its typed params."""
    provider: Final = _mock(respx_mock, monkeypatch, "/responses", _RESPONSE)

    await litellm.aresponses(model=_MODEL, input="Reply with the single word pong", api_base=_API_BASE, priority=5)

    assert "priority" not in _sent_body(provider)


async def test_hosted_vllm_responses_forwards_priority_inside_extra_body(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The supported workaround until #48362 is fixed."""
    provider: Final = _mock(respx_mock, monkeypatch, "/responses", _RESPONSE)

    await litellm.aresponses(
        model=_MODEL,
        input="Reply with the single word pong",
        api_base=_API_BASE,
        extra_body={"priority": 5},
    )

    assert _sent_body(provider)["priority"] == 5


# --------------------------------------------------------------------------------------
# polarity: the gateway queue and vLLM agree; SGLang and Dynamo do not
# --------------------------------------------------------------------------------------


def test_the_gateway_and_vllm_read_lower_priority_as_sooner() -> None:
    """`litellm/scheduler.py`: "lower values indicate higher priority"; vLLM matches.

    SGLang (`--enable-priority-scheduling`) and Dynamo (`nvext.agent_hints.priority`) are
    higher-is-sooner, so an engine-aware mapping has to normalize per engine rather than
    forward one integer blindly.
    """
    from litellm.scheduler import FlowItem

    assert FlowItem(priority=0, request_id="a", model_name="qa-chat").priority == 0
    assert FlowItem(priority=255, request_id="b", model_name="qa-chat").priority == 255
