"""Who owns the `priority` field: the gateway queue, or the inference engine.

The router consumes `priority` for its own queue and strips it before the provider call
(#47498 added that to stop an unknown param leaking upstream). A direct SDK call forwards
it, because `hosted_vllm` passes unknown params through. `passthrough_client_priority`
lets a deployment hand the field to the engine instead, while the gateway still queues.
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


def _mock(respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch) -> respx.Route:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    return respx_mock.post(f"{_API_BASE}/chat/completions").mock(return_value=httpx.Response(200, json=_COMPLETION))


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
                    "api_key": "<API_KEY>",
                    **litellm_params,
                },
            }
        ]
    )


async def test_router_priority_never_reaches_hosted_vllm(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)

    await _router().acompletion(model="qa-chat", messages=_MESSAGES, priority=5)

    assert "priority" not in _sent_body(provider)


async def test_direct_sdk_call_forwards_priority_to_hosted_vllm(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)

    await litellm.acompletion(model=_MODEL, messages=_MESSAGES, api_base=_API_BASE, priority=5)

    assert _sent_body(provider)["priority"] == 5


async def test_extra_body_priority_reaches_the_engine_through_the_router(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)

    await _router().acompletion(model="qa-chat", messages=_MESSAGES, priority=5, extra_body={"priority": 5})

    assert _sent_body(provider)["priority"] == 5


async def test_passthrough_hands_the_priority_to_the_engine_and_still_queues(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)

    response: Final = await _router(passthrough_client_priority=True).acompletion(
        model="qa-chat", messages=_MESSAGES, priority=5
    )

    assert _sent_body(provider)["priority"] == 5
    assert response._hidden_params["additional_headers"]["x-litellm-request-prioritization-used"] is True


async def test_passthrough_does_not_police_the_value_the_engine_reads(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)

    await _router(passthrough_client_priority=True).acompletion(model="qa-chat", messages=_MESSAGES, priority="batch")

    assert _sent_body(provider)["priority"] == "batch"


async def test_passthrough_queues_at_the_default_when_the_value_is_not_an_integer(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)
    router: Final = Router(
        model_list=[
            {
                "model_name": "qa-chat",
                "litellm_params": {
                    "model": _MODEL,
                    "api_base": _API_BASE,
                    "api_key": "<API_KEY>",
                    "passthrough_client_priority": True,
                },
            }
        ],
        default_priority=3,
    )

    response: Final = await router.acompletion(model="qa-chat", messages=_MESSAGES, priority="batch")

    assert _sent_body(provider)["priority"] == "batch"
    assert response._hidden_params["additional_headers"]["x-litellm-request-prioritization-used"] is True


async def test_passthrough_applies_from_default_litellm_params(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)
    router: Final = Router(
        model_list=[
            {
                "model_name": "qa-chat",
                "litellm_params": {"model": _MODEL, "api_base": _API_BASE, "api_key": "<API_KEY>"},
            }
        ],
        default_litellm_params={"passthrough_client_priority": True},
    )

    await router.acompletion(model="qa-chat", messages=_MESSAGES, priority=5)

    assert _sent_body(provider)["priority"] == 5


async def test_passthrough_leaves_a_request_without_a_priority_alone(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider: Final = _mock(respx_mock, monkeypatch)

    await _router(passthrough_client_priority=True).acompletion(model="qa-chat", messages=_MESSAGES)

    assert "priority" not in _sent_body(provider)
