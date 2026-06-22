from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class LlmConfig:
    enabled: bool
    model: str
    api_key_env: str
    api_base: str
    timeout_seconds: int
    max_output_tokens: int
    retrieval_top_k: int
    rerank_top_n: int
    rerank_enabled: bool


def load_llm_config(raw: dict[str, Any]) -> LlmConfig:
    return LlmConfig(
        enabled=bool(raw.get("enabled", False)),
        model=str(raw.get("model", "gpt-4.1-mini")),
        api_key_env=str(raw.get("api_key_env", "OPENAI_API_KEY")),
        api_base=str(raw.get("api_base", "https://api.openai.com/v1/responses")),
        timeout_seconds=int(raw.get("timeout_seconds", 45)),
        max_output_tokens=int(raw.get("max_output_tokens", 800)),
        retrieval_top_k=int(raw.get("retrieval_top_k", 5)),
        rerank_top_n=int(raw.get("rerank_top_n", 8)),
        rerank_enabled=bool(raw.get("rerank_enabled", True)),
    )


class LlmClient:
    def __init__(self, config: LlmConfig, request_fn: Callable[[urllib.request.Request, int], dict[str, Any]] | None = None):
        self.config = config
        self._request_fn = request_fn or _default_request
        load_dotenv()

    @property
    def is_available(self) -> bool:
        return self.config.enabled and bool(os.getenv(self.config.api_key_env))

    def generate_text(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.2, max_output_tokens: int | None = None) -> str:
        if not self.is_available:
            raise RuntimeError(f"LLM is not available. Set {self.config.api_key_env} and enable llm in config.")
        api_key = os.getenv(self.config.api_key_env, "")
        payload = {
            "model": self.config.model,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": system_prompt}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": user_prompt}],
                },
            ],
            "text": {"format": {"type": "text"}},
            "temperature": temperature,
            "max_output_tokens": max_output_tokens or self.config.max_output_tokens,
            "tool_choice": "none",
        }
        request = urllib.request.Request(
            self.config.api_base,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        body = self._request_fn(request, self.config.timeout_seconds)
        output_text = body.get("output_text")
        if isinstance(output_text, str) and output_text.strip():
            return output_text.strip()
        for item in body.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") == "output_text" and content.get("text"):
                    return str(content["text"]).strip()
        raise RuntimeError("LLM response did not contain output_text.")

    def generate_json(self, system_prompt: str, user_prompt: str, *, temperature: float = 0.0, max_output_tokens: int | None = None) -> dict[str, Any] | list[Any]:
        text = self.generate_text(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"LLM did not return valid JSON: {text[:200]}") from exc


def _default_request(request: urllib.request.Request, timeout_seconds: int) -> dict[str, Any]:
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM request failed: {exc.code} {detail}") from exc
    except urllib.error.URLError as exc:  # pragma: no cover - network dependent
        raise RuntimeError(f"LLM request failed: {exc.reason}") from exc
    return json.loads(raw)


def load_dotenv(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.is_absolute():
        env_path = Path.cwd() / env_path
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

