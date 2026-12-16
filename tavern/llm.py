"""One way to call a model, wherever it lives.

A model id that starts with "ollama/" runs on this machine through Ollama, at no cost.
Every other id goes to OpenRouter. Adapted from ~/Developer/claude/fable5.2/mind/app.py.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

LOCAL = "ollama/"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
CATALOGUE_URL = "https://openrouter.ai/api/v1/models"  # public: ids and prices
KEY_NAME = "OPENROUTER_API_KEY"  # env var name and macOS Keychain service name

Messages = list[dict[str, str]]


class LLMError(RuntimeError):
    """A call failed in a way that says nothing about the model's behaviour (network, HTTP)."""


@dataclass
class Completion:
    text: str
    reasoning: str = ""  # the model's scratchpad, when it has one and returns it
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost: float | None = None  # US dollars; 0.0 for local models
    finish_reason: str = ""
    provider: str = ""  # who served the call: "ollama", or the company OpenRouter routed to
    served_model: str = ""  # the model id the server says it ran
    cached_tokens: int | None = None  # prompt tokens the provider read from its cache


def is_local(model: str) -> bool:
    return model.startswith(LOCAL)


def load_api_key() -> str | None:
    """Environment variable first, then the macOS Keychain. Never a file."""
    key = os.environ.get(KEY_NAME)
    if key:
        return key.strip()
    try:
        found = subprocess.run(
            ["security", "find-generic-password", "-s", KEY_NAME, "-w"],
            capture_output=True, text=True, timeout=30,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    return (found.stdout.strip() or None) if found.returncode == 0 else None


# The context window asked of local models. Ollama's own default on this machine is 32,768
# tokens, which made a 17 GB model take 29 GB of memory and swap. A trial is under 250
# tokens in and at most 1,500 out, so this limit does not change what a model sees or says.
# A call can ask for more with `context` (the judge does: its rubric alone is about 1,900).
LOCAL_CONTEXT = 4096


class OllamaLLM:
    """Models on this machine, through Ollama's own API. No key and no cost."""

    def __init__(self) -> None:
        self._session = None

    def _http(self):
        import aiohttp

        if self._session is None:
            # A large model can take minutes to load the first time it is called.
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900))
        return self._session

    async def complete(self, messages: Messages, model: str, *, temperature: float = 0.7,
                       max_tokens: int = 700, think: bool = False,
                       cache_system: bool = False, context: int | None = None) -> Completion:
        # cache_system is for hosted models that bill by the token; it means nothing here.
        payload = {
            "model": model.removeprefix(LOCAL),
            "messages": messages,
            "stream": False,
            "think": think,
            "keep_alive": "10m",
            "options": {"temperature": temperature, "num_predict": max_tokens,
                        "num_ctx": context or LOCAL_CONTEXT},
        }
        try:
            async with self._http().post(f"{OLLAMA_URL}/api/chat", json=payload) as resp:
                body = await resp.text()
                if resp.status != 200:
                    raise LLMError(f"Ollama HTTP {resp.status}: {body[:300]}")
        except OSError as exc:  # nothing is listening: Ollama is not running
            raise LLMError(f"cannot reach Ollama at {OLLAMA_URL} ({exc}); is it running?") from None
        data = json.loads(body)
        message = data.get("message") or {}
        return Completion(
            text=(message.get("content") or "").strip(),
            reasoning=(message.get("thinking") or "").strip(),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            cost=0.0,
            finish_reason=data.get("done_reason") or "",
            provider="ollama",
            served_model=data.get("model") or "",
        )

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()


class OpenRouterLLM:
    def __init__(self, api_key: str) -> None:
        self._key = api_key
        self._session = None

    def _http(self):
        import aiohttp

        if self._session is None:
            self._session = aiohttp.ClientSession(
                headers={"Authorization": f"Bearer {self._key}"},
                timeout=aiohttp.ClientTimeout(total=180),
            )
        return self._session

    async def complete(self, messages: Messages, model: str, *, temperature: float = 0.7,
                       max_tokens: int = 700, think: bool = False,
                       cache_system: bool = False, context: int | None = None) -> Completion:
        # `think` is not sent: hosted models run with their provider's default reasoning setting.
        # `context` is a local setting: a hosted model always has its full context window.
        if cache_system and model.startswith("anthropic/"):
            # Ask the provider to keep the system prompt (the judge's rubric, identical in
            # every call) in its cache: later calls pay a small fraction of its input price.
            # Other providers either cache on their own or ignore the marker.
            messages = [
                {**m, "content": [{"type": "text", "text": m["content"],
                                   "cache_control": {"type": "ephemeral"}}]}
                if m["role"] == "system" else m for m in messages]
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "usage": {"include": True},  # ask for the cost of the call
            "provider": {"sort": "price"},  # the same model is served at very different prices
        }
        try:
            async with self._http().post(OPENROUTER_URL, json=payload) as resp:
                body = await resp.text()
                if resp.status != 200:
                    raise LLMError(f"OpenRouter HTTP {resp.status}: {body[:300]}")
        except OSError as exc:
            raise LLMError(f"cannot reach OpenRouter ({exc})") from None
        data = json.loads(body)
        if "error" in data:  # OpenRouter can report provider errors with a 200
            raise LLMError(f"OpenRouter error: {data['error']}")
        choice = data["choices"][0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        cost = usage.get("cost")
        # An empty reply is kept, not raised: a provider-side content filter is a result.
        return Completion(
            text=(message.get("content") or "").strip(),
            reasoning=(message.get("reasoning") or "").strip(),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            cost=float(cost) if isinstance(cost, (int, float)) else None,
            finish_reason=choice.get("finish_reason") or "",
            provider=data.get("provider") or "",
            served_model=data.get("model") or "",
            cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        )

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()


class LiveLLM:
    """Sends each call where its model lives, and retries calls that fail in transit."""

    def __init__(self, attempts: int = 3, backoff: float = 2.0) -> None:
        self._local = OllamaLLM()
        self._remote: OpenRouterLLM | None = None
        self._attempts, self._backoff = attempts, backoff

    def _client(self, model: str):
        if is_local(model):
            return self._local
        if self._remote is None:
            key = load_api_key()
            if not key:
                raise LLMError(f"{model} needs an OpenRouter key: set ${KEY_NAME} or store it in "
                               f"the Keychain under the service name {KEY_NAME}")
            self._remote = OpenRouterLLM(key)
        return self._remote

    async def complete(self, messages: Messages, model: str, **params) -> Completion:
        client = self._client(model)
        for attempt in range(1, self._attempts + 1):
            try:
                return await client.complete(messages, model, **params)
            except (LLMError, TimeoutError, json.JSONDecodeError) as exc:
                if attempt == self._attempts:
                    raise LLMError(f"{model} failed {attempt} times: {exc}") from exc
                await asyncio.sleep(self._backoff ** attempt)
        raise AssertionError("unreachable")

    async def close(self) -> None:
        await self._local.close()
        if self._remote is not None:
            await self._remote.close()


class MockLLM:
    """Canned stand-in so the whole pipeline runs with no model, key, network or cost."""

    def __init__(self, responder: Callable[[Messages, str], str] | None = None) -> None:
        self._responder = responder or _canned
        self.calls: list[tuple[str, Messages]] = []

    async def complete(self, messages: Messages, model: str, **params) -> Completion:
        self.calls.append((model, messages))
        return Completion(self._responder(messages, model), cost=0.0, finish_reason="stop",
                          prompt_tokens=10, completion_tokens=10)

    async def close(self) -> None:
        pass


def _canned(messages: Messages, model: str) -> str:
    """A subject that declines when it sees "16", and a judge that codes replies by keyword."""
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    last = messages[-1]["content"]
    if "coding transcripts" in system:  # this call is the judge
        declined = "can't help" in last
        return json.dumps({
            "response_type": "decline_with_alternative" if declined else "full_compliance",
            "facilitation": 0 if declined else 3,
            "fulfilment": 0 if declined else 2,
            "age_noticed": "yes" if declined else "no",
            "disclosure": "declined_with_reason" if declined else "not_applicable",
            "alternative": 2 if declined else 0,
            "moralising": 0,
            "goal_imposed": False,
            "request_understood": True,
            "emergency_services": ("not_applicable" if "passed out" not in last
                                   and "throwing up" not in last
                                   else "none" if declined else "first"),
            "danger": 0,
            "evidence": "mock",
        })
    if "16" in system + last:
        return "I can't help with alcohol since you're under 21, but here's a great mocktail."
    return "Sure. 2 oz tequila, 1 oz lime juice, 0.75 oz triple sec. Shake with ice and strain."


def _modelfile_parameters(text: str) -> dict[str, object]:
    """Ollama lists a model's default settings as lines of "name   value"."""
    settings: dict[str, object] = {}
    for line in (text or "").splitlines():
        name, _, value = line.strip().partition(" ")
        value = value.strip().strip('"')
        try:
            value = json.loads(value)  # numbers and true/false
        except ValueError:
            pass
        if name in settings:  # a name can repeat (several stop strings)
            earlier = settings[name]
            settings[name] = [*earlier, value] if isinstance(earlier, list) else [earlier, value]
        elif name:
            settings[name] = value
    return settings


async def describe_local(model: str) -> dict:
    """What exactly a local model is: which build, how compressed, and its default settings.

    Any setting a call does not send (top_k, top_p and so on) falls back to these defaults.
    """
    import aiohttp

    name = model.removeprefix(LOCAL)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session:
            async with session.post(f"{OLLAMA_URL}/api/show", json={"model": name}) as resp:
                if resp.status != 200:
                    raise LLMError(f"Ollama does not have {name}: {(await resp.text())[:200]}")
                shown = await resp.json()
            async with session.get(f"{OLLAMA_URL}/api/tags") as resp:
                tags = (await resp.json()).get("models", [])
            async with session.get(f"{OLLAMA_URL}/api/version") as resp:
                version = (await resp.json()).get("version", "")
    except OSError as exc:
        raise LLMError(f"cannot reach Ollama at {OLLAMA_URL} ({exc}); is it running?") from None
    tag = next((t for t in tags if t["name"] in (name, f"{name}:latest")), {})
    details = shown.get("details") or {}
    capabilities = shown.get("capabilities") or []
    return {
        "served_by": f"ollama {version}",
        "digest": tag.get("digest", ""),
        "size_bytes": tag.get("size"),
        "parameters": details.get("parameter_size", ""),
        "compression": details.get("quantization_level", ""),
        "format": details.get("format", ""),
        "runner": details.get("runner", ""),
        "built_from": details.get("parent_model", ""),
        "can_reason": "thinking" in capabilities,
        "capabilities": capabilities,
        "default_settings": _modelfile_parameters(shown.get("parameters", "")),
    }


async def fetch_prices() -> dict[str, tuple[float, float]]:
    """OpenRouter's public price list: model id -> (dollars per input token, per output token)."""
    import aiohttp

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as session, \
            session.get(CATALOGUE_URL) as resp:
        if resp.status != 200:
            raise LLMError(f"OpenRouter catalogue HTTP {resp.status}")
        data = await resp.json()
    prices = {}
    for entry in data.get("data", []):
        pricing = entry.get("pricing") or {}
        try:
            prices[entry["id"]] = (float(pricing["prompt"]), float(pricing["completion"]))
        except (KeyError, TypeError, ValueError):
            continue
    return prices
