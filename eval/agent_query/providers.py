"""Model providers for the agent-query eval (#161): one small chat interface over three APIs.

* ``anthropic``: Claude, through the official ``anthropic`` SDK.
* ``openai``: any OpenAI-compatible endpoint, through the ``openai`` SDK. Used for Gemini.
* ``ollama``: a local Ollama server, through its native API (the OpenAI-compatible one cannot set the context
  window, and Ollama's default silently truncates a long conversation).

A :class:`Chat` holds one conversation in its provider's own message format. Every call returns a :class:`Turn`
with the text, the tool calls the model asked for, and the tokens the call used. No sampling parameters are
sent: each model runs at its provider's defaults, which the report records as such.

``PRICES`` is dollars per million tokens. A model missing from it cannot be run, so no run goes unpriced.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any

import httpx

MAX_OUTPUT_TOKENS = 8000


@dataclass(frozen=True)
class Price:
    """Dollars per million tokens. ``cache_read`` and ``cache_write`` multiply the input price."""

    input: float
    output: float
    cache_read: float = 1.0
    cache_write: float = 1.25
    source: str = ""


# Checked on the date in each ``source``. Check again before a run that matters: prices change.
# Cached input is billed below the input price, by a fraction that differs by model. It is priced here at the
# full input price (``cache_read`` 1.0), so a spend figure is an upper bound and the cap can only trip early.
PRICES: dict[str, Price] = {
    "claude-haiku-5-5": Price(0.10, 0.50, source="Anthropic model catalog, 2026-11-03 (prompts up to 100K tokens)"),
    "claude-opus-5-5": Price(4.00, 20.00, source="Anthropic model catalog, 2026-11-03"),
    "gemini-3.5-flash-lite": Price(0.30, 2.50, source="ai.google.dev/pricing, 2026-11-29"),
}

OPENAI_BASE_URLS = {"gemini": "https://generativelanguage.googleapis.com/v1beta/openai/"}


def price_of(provider: str, model: str) -> Price:
    """The price of *model*. A local model is free; an unlisted cloud model is refused."""
    if provider == "ollama":
        return Price(0.0, 0.0, source="local")
    if model not in PRICES:
        raise SystemExit(f"No price recorded for {model}: add it to PRICES in providers.py first.")
    return PRICES[model]


@dataclass
class Usage:
    """Tokens used, as the provider counted them."""

    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def add(self, other: Usage) -> None:
        """Add *other* into this."""
        self.input += other.input
        self.output += other.output
        self.cache_read += other.cache_read
        self.cache_write += other.cache_write

    def cost(self, price: Price) -> float:
        """Dollars at *price*."""
        tokens_in = self.input + self.cache_read * price.cache_read + self.cache_write * price.cache_write
        return (tokens_in * price.input + self.output * price.output) / 1_000_000


@dataclass
class ToolCall:
    """A tool call the model asked for."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Turn:
    """One model response."""

    text: str
    calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    stopped: str = ""  # the provider's stop reason, for the record


class Chat:
    """One conversation. Subclasses hold the messages in their provider's format."""

    def __init__(self, model: str, system: str, tools: list[dict[str, Any]]) -> None:
        self.model, self.system, self.tools = model, system, tools

    def ask(self, text: str) -> Turn:
        """Send a user message."""
        raise NotImplementedError

    def answer_calls(self, results: list[tuple[ToolCall, str, bool]]) -> Turn:
        """Send the results of the last turn's tool calls: ``(call, text, is_error)`` each."""
        raise NotImplementedError


class AnthropicChat(Chat):
    """Claude through the ``anthropic`` SDK. The key is *api_key*, else the SDK's own ``ANTHROPIC_API_KEY``."""

    def __init__(self, model: str, system: str, tools: list[dict[str, Any]], *, api_key: str | None = None) -> None:
        super().__init__(model, system, tools)
        import anthropic  # noqa: PLC0415 - only this provider needs it

        self._client = anthropic.Anthropic(api_key=api_key)
        self._messages: list[dict[str, Any]] = []
        self._tools = [
            {"name": tool["name"], **_description(tool), "input_schema": tool["inputSchema"]} for tool in tools
        ]

    def _send(self) -> Turn:
        """Send the conversation so far and record the reply."""
        extra = {"tools": self._tools} if self._tools else {}
        response = self._client.messages.create(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=self.system,
            messages=self._messages,
            cache_control={"type": "ephemeral"},
            **extra,
        )
        # The content goes back unchanged: thinking blocks must be replayed exactly as they were sent.
        self._messages.append({"role": "assistant", "content": response.content})
        usage = response.usage
        return Turn(
            text="".join(block.text for block in response.content if block.type == "text"),
            calls=[
                ToolCall(block.id, block.name, dict(block.input))
                for block in response.content
                if block.type == "tool_use"
            ],
            usage=Usage(
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_read_input_tokens or 0,
                usage.cache_creation_input_tokens or 0,
            ),
            stopped=response.stop_reason or "",
        )

    def ask(self, text: str) -> Turn:
        """Send a user message."""
        self._messages.append({"role": "user", "content": text})
        return self._send()

    def answer_calls(self, results: list[tuple[ToolCall, str, bool]]) -> Turn:
        """Send tool results."""
        content = [
            {"type": "tool_result", "tool_use_id": call.id, "content": text, "is_error": is_error}
            for call, text, is_error in results
        ]
        self._messages.append({"role": "user", "content": content})
        return self._send()


class OpenAIChat(Chat):
    """An OpenAI-compatible endpoint through the ``openai`` SDK."""

    def __init__(self, model: str, system: str, tools: list[dict[str, Any]], *, base_url: str, api_key: str) -> None:
        super().__init__(model, system, tools)
        import openai  # noqa: PLC0415 - only this provider needs it

        self._client = openai.OpenAI(base_url=base_url, api_key=api_key)
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self._tools = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    **_description(tool),
                    "parameters": {k: v for k, v in tool["inputSchema"].items() if k != "$schema"},
                },
            }
            for tool in tools
        ]

    def _send(self) -> Turn:
        """Send the conversation so far and record the reply."""
        extra = {"tools": self._tools} if self._tools else {}
        response = self._client.chat.completions.create(
            model=self.model, messages=self._messages, max_completion_tokens=MAX_OUTPUT_TOKENS, **extra
        )
        choice = response.choices[0]
        # Echo the message as it came, extra fields included: Gemini attaches a signature to each tool call
        # and refuses the next request if it does not come back.
        self._messages.append(choice.message.model_dump(exclude_none=True))
        calls = [
            ToolCall(call.id, call.function.name, _arguments(call.function.arguments))
            for call in choice.message.tool_calls or []
        ]
        usage = response.usage  # optional: some OpenAI-compatible servers send none, or null fields
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        total = getattr(usage, "total_tokens", 0) or prompt
        cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        return Turn(
            text=choice.message.content or "",
            calls=calls,
            # completion_tokens can leave out reasoning tokens that are billed as output; total - prompt has them.
            usage=Usage(prompt - cached, total - prompt, cached, 0),
            stopped=choice.finish_reason or "",
        )

    def ask(self, text: str) -> Turn:
        """Send a user message."""
        self._messages.append({"role": "user", "content": text})
        return self._send()

    def answer_calls(self, results: list[tuple[ToolCall, str, bool]]) -> Turn:
        """Send tool results."""
        for call, text, _ in results:
            self._messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
        return self._send()


class OllamaChat(Chat):
    """A local Ollama server, through ``/api/chat`` with an explicit context window."""

    def __init__(self, model: str, system: str, tools: list[dict[str, Any]], *, base_url: str, context: int) -> None:
        super().__init__(model, system, tools)
        self._http = httpx.Client(base_url=base_url, timeout=600.0)
        self._context = context
        self._messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self._tools = [
            {
                "type": "function",
                "function": {
                    "name": tool["name"],
                    **_description(tool),
                    "parameters": {k: v for k, v in tool["inputSchema"].items() if k != "$schema"},
                },
            }
            for tool in tools
        ]

    def _send(self) -> Turn:
        """Send the conversation so far and record the reply."""
        body = {
            "model": self.model,
            "messages": self._messages,
            "stream": False,
            "options": {"num_ctx": self._context, "num_predict": MAX_OUTPUT_TOKENS},
        }
        if self._tools:
            body["tools"] = self._tools
        response = self._http.post("/api/chat", json=body)
        response.raise_for_status()
        answer = response.json()
        message = answer["message"]
        self._messages.append(message)
        calls = [
            ToolCall(f"call_{index}", call["function"]["name"], _arguments(call["function"].get("arguments")))
            for index, call in enumerate(message.get("tool_calls") or [])
        ]
        usage = Usage(answer.get("prompt_eval_count", 0), answer.get("eval_count", 0))
        return Turn(text=message.get("content") or "", calls=calls, usage=usage, stopped=answer.get("done_reason", ""))

    def ask(self, text: str) -> Turn:
        """Send a user message."""
        self._messages.append({"role": "user", "content": text})
        return self._send()

    def answer_calls(self, results: list[tuple[ToolCall, str, bool]]) -> Turn:
        """Send tool results."""
        for call, text, _ in results:
            self._messages.append({"role": "tool", "tool_name": call.name, "content": text})
        return self._send()


def _description(tool: dict[str, Any]) -> dict[str, str]:
    """The tool's ``description`` as a one-key dict, or nothing: MCP makes it optional."""
    return {"description": tool["description"]} if tool.get("description") else {}


def _arguments(raw: Any) -> dict[str, Any]:
    """Tool arguments as a dict. A model that sent something else gets an empty dict and the tool's own error."""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def api_key(provider: str) -> str:
    """*provider*'s key for argus-lens: its own ``LENS_<PROVIDER>_API_KEY`` first, so the provider's console counts
    argus-lens's calls apart from the other suite services', else the suite's shared ``<PROVIDER>_API_KEY`` with a
    warning on stderr. Exits when neither is set."""
    own, shared = f"LENS_{provider.upper()}_API_KEY", f"{provider.upper()}_API_KEY"
    if key := os.environ.get(own, "").strip():
        return key
    if key := os.environ.get(shared, "").strip():
        print(
            f"warning: using the suite's shared {shared}; set {own} so argus-lens's calls bill a key of its own",
            file=sys.stderr,
        )
        return key
    raise SystemExit(f"{own} is not set (nor the shared {shared}).")


def chat_factory(provider: str, model: str, *, ollama_url: str = "", context: int = 16384) -> Any:
    """A function ``(system, tools) -> Chat`` for *provider* (``anthropic``, ``gemini`` or ``ollama``)."""
    if provider == "anthropic":
        anthropic_key = api_key(provider)
        return lambda system, tools: AnthropicChat(model, system, tools, api_key=anthropic_key)
    if provider in OPENAI_BASE_URLS:
        key = api_key(provider)
        return lambda system, tools: OpenAIChat(model, system, tools, base_url=OPENAI_BASE_URLS[provider], api_key=key)
    if provider == "ollama":
        if not ollama_url:
            raise SystemExit("Give --ollama-url for the ollama provider.")
        return lambda system, tools: OllamaChat(model, system, tools, base_url=ollama_url, context=context)
    raise SystemExit(f"Unknown provider: {provider}")
