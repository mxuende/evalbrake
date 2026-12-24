"""Behaviour tests for HTTP, command and Python targets."""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

import evalbrake.targets as targets
from evalbrake.models import Case
from evalbrake.targets import CommandTarget, OpenAITarget, PythonTarget, Reply, render


def _client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_render_is_single_pass_and_reads_fields() -> None:
    case = Case(
        "1",
        {"text": "hello {{meta.name}}"},
        meta={"name": "SHOULD_NOT_EXPAND"},
    )
    assert render("{{input.text}} / {{meta.name}}", case) == (
        "hello {{meta.name}} / SHOULD_NOT_EXPAND"
    )
    assert render("{{input}}", Case("2", "plain")) == "plain"
    with pytest.raises(KeyError, match="missing"):
        render("{{meta.missing}}", case)
    with pytest.raises(KeyError, match="not a dict"):
        render("{{input.field}}", Case("3", "text"))
    with pytest.raises(KeyError, match="unknown"):
        render("{{nope}}", case)


def test_openai_request_cost_and_empty_content() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("Authorization"),
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": ""}}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
            },
        )

    async def run() -> Reply:
        async with _client(handler) as client:
            target = OpenAITarget(
                model="m",
                base_url="http://example.test/v1/",
                prompt="Q: {{input}}",
                system="be brief",
                price_in=2.0,
                price_out=4.0,
                extra={"top_p": 0.5},
                client=client,
            )
            return await target(Case("1", "hi"))

    reply = asyncio.run(run())
    assert reply.text == ""
    assert reply.cost_usd == pytest.approx((1000 * 2.0 + 500 * 4.0) / 1_000_000)
    assert reply.latency_s >= 0
    request = seen[0]
    assert request["url"] == "http://example.test/v1/chat/completions"
    assert request["auth"] is None
    body = request["body"]
    assert body["model"] == "m"
    assert body["messages"] == [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "Q: hi"},
    ]
    assert body["top_p"] == 0.5


def test_openai_null_content_and_missing_choices() -> None:
    def null_content(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": None}}]})

    def no_choices(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    async def run(handler: Any) -> str:
        async with _client(handler) as client:
            target = OpenAITarget("m", "http://x", "{{input}}", client=client)
            return (await target(Case("1", "hi"))).text

    assert asyncio.run(run(null_content)) == ""
    with pytest.raises(RuntimeError, match="choices"):
        asyncio.run(run(no_choices))


def test_api_key_header_and_fingerprint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    headers: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        headers.append(request.headers.get("Authorization"))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def run() -> None:
        async with _client(handler) as client:
            target = OpenAITarget("m", "http://x", "{{input}}", client=client)
            await target(Case("1", "hi"))

    asyncio.run(run())
    assert headers == ["Bearer sk-secret-value"]
    target = OpenAITarget("m", "http://x", "{{input}}")
    assert "sk-secret-value" not in target.fingerprint
    monkeypatch.setenv("OPENAI_API_KEY", "other-secret")
    assert OpenAITarget("m", "http://x", "{{input}}").fingerprint == target.fingerprint
    assert OpenAITarget("other", "http://x", "{{input}}").fingerprint != target.fingerprint


def test_openai_retries_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(targets.asyncio, "sleep", fake_sleep)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls < 3:
            return httpx.Response(500, text="try again")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def run() -> str:
        async with _client(handler) as client:
            target = OpenAITarget("m", "http://x", "{{input}}", max_retries=3, client=client)
            return (await target(Case("1", "hi"))).text

    assert asyncio.run(run()) == "ok"
    assert calls == 3
    assert len(delays) == 2
    assert all(0 < d <= 60 for d in delays)
    assert delays[1] > delays[0]


def test_openai_honours_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(targets.asyncio, "sleep", fake_sleep)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "7"}, text="slow down")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def run() -> str:
        async with _client(handler) as client:
            target = OpenAITarget("m", "http://x", "{{input}}", client=client)
            return (await target(Case("1", "hi"))).text

    assert asyncio.run(run()) == "ok"
    assert delays == [7.0]


def test_openai_retries_transport_errors_and_fails_after_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(targets.asyncio, "sleep", fake_sleep)
    calls = 0

    def flaky(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def run_flaky() -> str:
        async with _client(flaky) as client:
            target = OpenAITarget("m", "http://x", "{{input}}", client=client)
            return (await target(Case("1", "hi"))).text

    assert asyncio.run(run_flaky()) == "ok"
    assert len(delays) == 1

    def always_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    async def run_fail() -> None:
        async with _client(always_fail) as client:
            target = OpenAITarget("m", "http://x", "{{input}}", max_retries=1, client=client)
            await target(Case("1", "hi"))

    with pytest.raises(RuntimeError, match="2 attempts"):
        asyncio.run(run_fail())


def test_openai_non_retryable_4xx_raises_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    delays: list[float] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(targets.asyncio, "sleep", fake_sleep)
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(400, text="bad request body")

    async def run() -> None:
        async with _client(handler) as client:
            target = OpenAITarget("m", "http://x", "{{input}}", client=client)
            await target(Case("1", "hi"))

    with pytest.raises(RuntimeError, match=r"400.*bad request"):
        asyncio.run(run())
    assert calls == 1
    assert delays == []


def test_command_target_stdin_excludes_expected_and_parses_json() -> None:
    code = (
        "import json, sys\n"
        "case = json.load(sys.stdin)\n"
        "assert 'expected' not in case\n"
        "print(json.dumps({'output': 'got ' + case['id'], 'cost_usd': 0.25}))\n"
    )
    target = CommandTarget([sys.executable, "-c", code])
    reply = asyncio.run(target(Case("7", "input", expected="SECRET", meta={"k": 1})))
    assert reply.text == "got 7"
    assert reply.cost_usd == 0.25


def test_command_target_plain_stdout_and_stderr_tail() -> None:
    plain = CommandTarget([sys.executable, "-c", "import sys; print('plain answer')"])
    assert asyncio.run(plain(Case("1", "x"))).text.strip() == "plain answer"
    failing = CommandTarget(
        [sys.executable, "-c", "import sys; sys.stderr.write('last words'); sys.exit(4)"]
    )
    with pytest.raises(RuntimeError, match=r"4.*last words"):
        asyncio.run(failing(Case("1", "x")))


def test_command_timeout_kills_process(tmp_path: Path) -> None:
    marker = tmp_path / "marker.txt"
    code = (
        "import time\n"
        "from pathlib import Path\n"
        f"time.sleep(0.8)\n"
        f"Path({str(marker)!r}).write_text('alive')\n"
    )
    target = CommandTarget([sys.executable, "-c", code], timeout_s=0.15)
    started = time.perf_counter()
    with pytest.raises(TimeoutError):
        asyncio.run(target(Case("1", "x")))
    assert time.perf_counter() - started < 1.0
    time.sleep(1.0)
    assert not marker.exists()


def test_python_target_sync_async_and_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = tmp_path / "my_target.py"
    module.write_text(
        "import asyncio\n"
        "from evalbrake.targets import Reply\n"
        "def sync_fn(case):\n"
        "    assert case.expected is None\n"
        "    return Reply('sync ' + str(case.input), cost_usd=0.1)\n"
        "async def async_fn(case):\n"
        "    await asyncio.sleep(0)\n"
        "    return 'async ' + str(case.input)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sync_target = PythonTarget("my_target:sync_fn")
    async_target = PythonTarget("my_target:async_fn")
    case = Case("1", "x", expected="hidden")
    sync_reply = asyncio.run(sync_target(case))
    assert sync_reply.text == "sync x"
    assert sync_reply.cost_usd == 0.1
    assert asyncio.run(async_target(case)).text == "async x"
    assert sync_target.fingerprint == PythonTarget("my_target:sync_fn").fingerprint
    module.write_text(
        "from evalbrake.targets import Reply\ndef sync_fn(case):\n    return Reply('changed')\n",
        encoding="utf-8",
    )
    assert PythonTarget("my_target:sync_fn").fingerprint != sync_target.fingerprint
