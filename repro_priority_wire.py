"""Print the exact bytes each path sends to hosted_vllm, for the issue report.

Run with: .venv/bin/python repro_priority_wire.py
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import respx

import litellm
from litellm import Router

API_BASE = "https://vllm.test/v1"
MODEL = "hosted_vllm/qwen3-8b"
MESSAGES = [{"role": "user", "content": "pong"}]
COMPLETION = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "qwen3-8b",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "pong"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


def _router(**params: Any) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "qa",
                "litellm_params": {"model": MODEL, "api_base": API_BASE, "api_key": "sk-x", **params},
            }
        ]
    )


async def main() -> None:
    litellm.disable_aiohttp_transport = True

    cases = {
        "router  priority=5": lambda: _router().acompletion(model="qa", messages=MESSAGES, priority=5),
        "sdk     priority=5": lambda: litellm.acompletion(model=MODEL, messages=MESSAGES, api_base=API_BASE, priority=5),
        "router  priority=5 + extra_body.priority=5": lambda: _router().acompletion(
            model="qa", messages=MESSAGES, priority=5, extra_body={"priority": 5}
        ),
        "router  passthrough_client_priority + priority=5": lambda: _router(passthrough_client_priority=True).acompletion(
            model="qa", messages=MESSAGES, priority=5
        ),
        "router  passthrough_client_priority + priority='batch'": lambda: _router(
            passthrough_client_priority=True
        ).acompletion(model="qa", messages=MESSAGES, priority="batch"),
    }

    with respx.mock(assert_all_mocked=False) as mock:
        route = mock.post(f"{API_BASE}/chat/completions").mock(return_value=httpx.Response(200, json=COMPLETION))
        for label, call in cases.items():
            await call()
            body = json.loads(route.calls.last.request.content)
            print(f"{label:48s} -> priority in upstream body: {body.get('priority', '<absent>')!r}")

    print()
    print("vLLM reads `priority` only with --scheduling-policy priority (lower = sooner).")
    print("LiteLLM's scheduler reads the same field for its own queue, so on the router path")
    print("the engine never receives it. extra_body and `passthrough_client_priority` are the two ways through the router.")


if __name__ == "__main__":
    asyncio.run(main())
