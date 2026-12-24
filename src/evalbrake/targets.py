"""Targets turn a Case into text: HTTP model APIs, subprocesses and Python callables."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import json
import math
import os
import random
import re
import time
from dataclasses import dataclass, replace
from typing import Any, Protocol

import httpx

from ._imports import load_callable
from .models import Case

_PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")


@dataclass(frozen=True)
class Reply:
    """One answer from a target, with what it cost and how long it took."""

    text: str
    cost_usd: float = 0.0
    latency_s: float = 0.0


class Target(Protocol):
    """A system under evaluation."""

    fingerprint: str

    async def __call__(self, case: Case) -> Reply: ...


def _fingerprint(**parts: Any) -> str:
    blob = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _stringify(value: Any) -> str:
    return "" if value is None else str(value)


def render(template: str, case: Case) -> str:
    """Fill placeholders from the case in one pass, never expanding case data."""

    def substitute(match: re.Match[str]) -> str:
        name = match.group(1).strip()
        if name == "input":
            return _stringify(case.input)
        if name.startswith("input."):
            field = name[len("input.") :]
            if not isinstance(case.input, dict):
                raise KeyError(
                    f"case {case.id!r}: prompt asks for {{{{input.{field}}}}} "
                    "but input is not a dict"
                )
            if field not in case.input:
                raise KeyError(f"case {case.id!r}: input has no field {field!r}")
            return _stringify(case.input[field])
        if name.startswith("meta."):
            field = name[len("meta.") :]
            if field not in case.meta:
                raise KeyError(f"case {case.id!r}: meta has no field {field!r}")
            return _stringify(case.meta[field])
        raise KeyError(f"case {case.id!r}: unknown prompt placeholder {{{{{name}}}}}")

    return _PLACEHOLDER.sub(substitute, template)


def _retryable(status: int) -> bool:
    return status in (408, 409, 429) or 500 <= status < 600


def _backoff(attempt: int) -> float:
    base = min(60.0, 0.5 * (2.0**attempt))
    return min(60.0, base * random.uniform(0.5, 1.0))


def _retry_after(response: httpx.Response) -> float | None:
    raw = response.headers.get("Retry-After")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        return None
    if not math.isfinite(seconds):
        return None
    return min(60.0, max(0.0, seconds))


class OpenAITarget:
    """Chat-completions target for any OpenAI-compatible HTTP endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str,
        prompt: str,
        api_key_env: str = "OPENAI_API_KEY",
        system: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 120,
        max_retries: int = 5,
        price_in: float = 0.0,
        price_out: float = 0.0,
        extra: dict[str, Any] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.prompt = prompt
        self.api_key_env = api_key_env
        self.system = system
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.price_in = price_in
        self.price_out = price_out
        self.extra = dict(extra or {})
        self._client = client
        self.fingerprint = _fingerprint(
            kind="openai",
            model=model,
            base_url=self.base_url,
            prompt=prompt,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            price_in=price_in,
            price_out=price_out,
            extra=self.extra,
        )

    async def __call__(self, case: Case) -> Reply:
        messages: list[dict[str, str]] = []
        if self.system is not None:
            messages.append({"role": "system", "content": self.system})
        messages.append({"role": "user", "content": render(self.prompt, case)})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        body.update(self.extra)
        headers = {"Content-Type": "application/json"}
        key = os.environ.get(self.api_key_env)
        if key:
            headers["Authorization"] = f"Bearer {key}"
        url = f"{self.base_url}/chat/completions"
        started = time.perf_counter()
        response = await self._post(url, body, headers)
        latency = time.perf_counter() - started
        try:
            payload = response.json()
        except ValueError as error:
            raise RuntimeError(f"response from {url} is not JSON: {response.text[:300]}") from error
        if not isinstance(payload, dict):
            raise RuntimeError(f"response from {url} is not a JSON object")
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"response from {url} has no choices: {response.text[:300]}")
        first = choices[0]
        message = first.get("message") if isinstance(first, dict) else None
        if not isinstance(message, dict):
            raise RuntimeError(f"response from {url} has a choice without a message")
        content = message.get("content")
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        else:
            raise RuntimeError(f"response from {url} has non-string content")
        cost = 0.0
        usage = payload.get("usage")
        if isinstance(usage, dict):
            prompt_tokens = _number(usage.get("prompt_tokens"))
            completion_tokens = _number(usage.get("completion_tokens"))
            cost = (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000
        return Reply(text=text, cost_usd=cost, latency_s=latency)

    async def _post(
        self, url: str, body: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        if self._client is None:  # created here because it binds to the running loop
            self._client = httpx.AsyncClient()
        attempt = 0
        while True:
            try:
                response = await self._client.post(
                    url, json=body, headers=headers, timeout=self.timeout_s
                )
            except httpx.TransportError as error:
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"request to {url} failed after {attempt + 1} attempts: {error}"
                    ) from error
                await asyncio.sleep(_backoff(attempt))
                attempt += 1
                continue
            status = response.status_code
            if 200 <= status < 300:
                return response
            if _retryable(status):
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"request to {url} failed with status {status} after "
                        f"{attempt + 1} attempts: {response.text[:300]}"
                    )
                delay = _retry_after(response)
                await asyncio.sleep(min(60.0, _backoff(attempt) if delay is None else delay))
                attempt += 1
                continue
            raise RuntimeError(
                f"request to {url} failed with status {status}: {response.text[:300]}"
            )


def _number(value: Any) -> float:
    ok = isinstance(value, int | float) and not isinstance(value, bool)
    return float(value) if ok else 0.0


class CommandTarget:
    """Run a command as a subprocess, exchanging one JSON case on stdin/stdout."""

    def __init__(self, argv: list[str], timeout_s: float = 300) -> None:
        if not argv:
            raise ValueError("argv must not be empty")
        self.argv = list(argv)
        self.timeout_s = timeout_s
        self.fingerprint = _fingerprint(kind="command", argv=self.argv, timeout_s=timeout_s)

    async def __call__(self, case: Case) -> Reply:
        payload = json.dumps(
            {"id": case.id, "input": case.input, "meta": case.meta}, ensure_ascii=False
        ).encode("utf-8")
        started = time.perf_counter()
        proc = await asyncio.create_subprocess_exec(
            *self.argv,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(proc.communicate(payload), timeout=self.timeout_s)
        except TimeoutError:
            await _terminate(proc)
            raise TimeoutError(
                f"command {self.argv[0]!r} timed out after {self.timeout_s}s"
            ) from None
        except asyncio.CancelledError:
            await _terminate(proc)
            raise
        latency = time.perf_counter() - started
        if proc.returncode != 0:
            tail = err.decode("utf-8", "replace")[-500:]
            raise RuntimeError(
                f"command {self.argv[0]!r} exited with code {proc.returncode}: {tail}"
            )
        text = out.decode("utf-8", "replace")
        cost = 0.0
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and "output" in parsed:
            output = parsed["output"]
            text = "" if output is None else str(output)
            raw_cost = parsed.get("cost_usd", 0.0)
            if isinstance(raw_cost, int | float) and not isinstance(raw_cost, bool):
                cost = float(raw_cost)
        return Reply(text=text, cost_usd=cost, latency_s=latency)


async def _terminate(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        proc.kill()
    with contextlib.suppress(asyncio.CancelledError):
        await proc.wait()


class PythonTarget:
    """Call a Python function with the case (without its expected answer)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fn, source = load_callable(path)
        self.fingerprint = _fingerprint(kind="python", path=path, source_sha256=source)

    async def __call__(self, case: Case) -> Reply:
        argument = replace(case, expected=None)
        started = time.perf_counter()
        if inspect.iscoroutinefunction(self._fn):
            result = await self._fn(argument)
        else:
            result = await asyncio.to_thread(self._fn, argument)
            if inspect.isawaitable(result):
                result = await result
        elapsed = time.perf_counter() - started
        if isinstance(result, Reply):
            return Reply(result.text, result.cost_usd, result.latency_s or elapsed)
        if isinstance(result, str):
            return Reply(result, latency_s=elapsed)
        raise TypeError(
            f"python target {self.path!r} returned {type(result).__name__}, expected str or Reply"
        )


__all__ = [
    "CommandTarget",
    "OpenAITarget",
    "PythonTarget",
    "Reply",
    "Target",
    "render",
]
