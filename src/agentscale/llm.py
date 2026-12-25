"""Chat model interface, the Ollama client and a scripted model for tests.

Every call returns token counts as reported by the server, because the study compares
topologies by tokens and calls rather than by wall-clock time on a shared machine.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

log = logging.getLogger(__name__)

OLLAMA_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int
    output_tokens: int
    error: str | None = None


class ChatModel(Protocol):
    name: str

    def complete(
        self, messages: Sequence[Message], *, temperature: float, seed: int, max_tokens: int
    ) -> Completion: ...


class OllamaModel:
    """Talks to a local Ollama server. Failures come back as a Completion with `error` set,
    so one bad call is recorded as a failed row instead of stopping a chunk."""

    def __init__(self, name: str, base_url: str = OLLAMA_URL, timeout_s: float = 180.0) -> None:
        self.name = name
        self._client = httpx.Client(base_url=base_url, timeout=timeout_s)

    def complete(
        self, messages: Sequence[Message], *, temperature: float, seed: int, max_tokens: int
    ) -> Completion:
        body = {
            "model": self.name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "keep_alive": "5m",
            "options": {
                "temperature": temperature,
                "seed": seed,
                "num_predict": max_tokens,
                "num_ctx": 4096,
            },
        }
        try:
            r = self._client.post("/api/chat", json=body)
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as exc:
            log.warning("ollama call failed: %s", exc)
            return Completion(text="", prompt_tokens=0, output_tokens=0, error=str(exc)[:300])
        return Completion(
            text=str(data.get("message", {}).get("content", "")),
            prompt_tokens=int(data.get("prompt_eval_count", 0)),
            output_tokens=int(data.get("eval_count", 0)),
        )


Responder = Callable[[Sequence[Message], float, int], str]


class ScriptedModel:
    """A rule-based stand-in used by tests and the dry run. Token counts are word counts,
    which is enough to check the accounting but says nothing about a real model."""

    def __init__(self, responder: Responder, name: str = "scripted") -> None:
        self.name = name
        self._responder = responder
        self.calls: list[list[Message]] = []

    def complete(
        self, messages: Sequence[Message], *, temperature: float, seed: int, max_tokens: int
    ) -> Completion:
        self.calls.append(list(messages))
        text = self._responder(messages, temperature, seed)
        words = text.split()[:max_tokens]
        prompt_words = sum(len(m.content.split()) for m in messages)
        return Completion(
            text=" ".join(words), prompt_tokens=prompt_words, output_tokens=len(words)
        )
