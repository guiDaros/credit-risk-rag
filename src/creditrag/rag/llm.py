"""Language model clients."""

from typing import Protocol, assert_never

import anthropic
import httpx
from pydantic import BaseModel, SecretStr

from creditrag.config import Settings

ANTHROPIC_MAX_TOKENS = 16000


class LLMError(Exception):
    """The language model could not be called or did not give a usable reply."""


class LLMClient(Protocol):
    def complete(self, system: str, prompt: str) -> str: ...


class _OllamaMessage(BaseModel):
    content: str


class _OllamaReply(BaseModel):
    message: _OllamaMessage
    done_reason: str


class OllamaClient:
    """A model served by Ollama, called through its /api/chat endpoint."""

    def __init__(
        self,
        url: str,
        model: str,
        timeout: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = url
        self._model = model
        self._timeout = timeout
        self._transport = transport

    def complete(self, system: str, prompt: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            # Reasoning models would otherwise spend time on a trace that is not shown.
            "think": False,
            "options": {"temperature": 0},
        }
        try:
            # trust_env=False: no proxy from the environment sits between us and the server.
            with httpx.Client(
                base_url=self._url,
                timeout=self._timeout,
                transport=self._transport,
                trust_env=False,
            ) as client:
                response = client.post("/api/chat", json=payload)
                response.raise_for_status()
            reply = _OllamaReply.model_validate_json(response.content)
        except httpx.TimeoutException as exc:
            raise LLMError(f"Ollama did not reply within {self._timeout:g} seconds") from exc
        except httpx.HTTPStatusError as exc:
            # The body says what is wrong, for example that the model has not been pulled.
            raise LLMError(
                f"Ollama returned HTTP {exc.response.status_code}: {exc.response.text.strip()}"
            ) from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise LLMError(f"could not reach Ollama at {self._url}: {exc}") from exc
        except ValueError as exc:
            raise LLMError(f"unexpected reply from Ollama: {exc}") from exc
        if reply.done_reason != "stop":
            raise LLMError(f"incomplete reply from the model (done reason: {reply.done_reason})")
        return reply.message.content


class AnthropicClient:
    """Claude through the Anthropic API.

    The key comes only from CREDITRAG_ANTHROPIC_API_KEY (read by `Settings`). It is checked here
    so that the SDK does not silently fall back to other credentials on the machine.
    """

    def __init__(self, api_key: SecretStr | None, model: str) -> None:
        if api_key is None or not api_key.get_secret_value():
            raise LLMError("CREDITRAG_ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic(api_key=api_key.get_secret_value())
        self._model = model

    def complete(self, system: str, prompt: str) -> str:
        try:
            response = self._client.beta.messages.create(
                model=self._model,
                max_tokens=ANTHROPIC_MAX_TOKENS,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                # If a safety classifier declines the request, the API retries it on another model.
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
        except anthropic.APIError as exc:
            raise LLMError(f"Anthropic API request failed: {exc}") from exc
        if response.stop_reason != "end_turn":
            raise LLMError(f"incomplete reply from the model (stop reason: {response.stop_reason})")
        return "".join(block.text for block in response.content if block.type == "text")


class FakeLLM:
    """A canned reply, for tests. Records the prompts it was given."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, prompt: str) -> str:
        self.calls.append((system, prompt))
        return self.reply


def create_llm(settings: Settings) -> LLMClient:
    """Build the client for the configured provider."""
    match settings.llm_provider:
        case "ollama":
            return OllamaClient(settings.ollama_url, settings.ollama_model, settings.ollama_timeout)
        case "anthropic":
            return AnthropicClient(settings.anthropic_api_key, settings.anthropic_model)
        case _:
            assert_never(settings.llm_provider)
