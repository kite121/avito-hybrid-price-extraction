import json
import os
import ssl
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import certifi


DEFAULT_BASE_URL = "https://routerai.ru/api/v1"


class LLMClient:
    """Call an OpenAI-compatible endpoint and track request usage."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str | None = None,
        temperature: float | None = None,
        timeout: float = 120,
        json_mode: bool = True,
        reasoning_enabled: bool | None = None,
        max_tokens: int | None = None,
        retry: bool = True,
    ) -> None:
        """Configure the endpoint, model, and generation options."""
        self.model = model
        self.url = f"{base_url.rstrip('/')}/chat/completions"
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self.json_mode = json_mode
        self.reasoning_enabled = reasoning_enabled
        self.max_tokens = max_tokens
        self.retry = retry
        self.last_usage_available = False
        self._ssl_context = ssl.create_default_context()
        self._ssl_context.load_verify_locations(cafile=certifi.where())
        self.last_usage = {}
        self.last_response_id = None
        self.stats = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_seconds": 0.0,
        }

    @classmethod
    def from_env(
        cls, path: str | Path | None = None, *, model: str | None = None
    ) -> "LLMClient":
        """Load settings from .env with process environment overrides."""
        env_path = (
            Path(path)
            if path is not None
            else Path(__file__).resolve().parents[1] / ".env"
        )
        settings = {}
        if env_path.is_file():
            for line in env_path.read_text(encoding="utf-8-sig").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    key, value = line.split("=", 1)
                    value = value.strip()
                    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                        value = value[1:-1]
                    settings[key.strip()] = value
        settings.update(os.environ)

        model = model or settings.get("LLM_MODEL")
        if not model:
            raise ValueError("Укажи LLM_MODEL в .env или переменных окружения.")

        temperature = settings.get("LLM_TEMPERATURE", "")
        reasoning = settings.get("LLM_REASONING_ENABLED", "")
        max_tokens = settings.get("LLM_MAX_TOKENS", "")
        boolean = {"true": True, "false": False}
        return cls(
            model=model,
            base_url=settings.get("LLM_BASE_URL", DEFAULT_BASE_URL),
            api_key=settings.get("LLM_API_KEY"),
            temperature=float(temperature) if temperature else None,
            timeout=float(settings.get("LLM_TIMEOUT", "120")),
            json_mode=boolean[settings.get("LLM_JSON_MODE", "true").lower()],
            reasoning_enabled=boolean[reasoning.lower()] if reasoning else None,
            max_tokens=int(max_tokens) if max_tokens else None,
            retry=boolean[settings.get("LLM_RETRY", "true").lower()],
        )

    def __call__(self, messages: list[dict[str, str]]) -> str:
        """Send the messages and return the model's response text."""
        self.last_usage_available = False
        payload = {"model": self.model, "messages": messages}
        if self.reasoning_enabled is not None:
            payload["reasoning"] = {"enabled": self.reasoning_enabled}
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}

        request = Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        if self.api_key:
            request.add_unredirected_header("Authorization", f"Bearer {self.api_key}")

        started = monotonic()
        try:
            response = (
                self._send_with_retry(request) if self.retry else self._send(request)
            )
        finally:
            self.stats["elapsed_seconds"] += monotonic() - started

        usage = response.get("usage") or {}
        self.last_usage = usage
        self.last_response_id = response.get("id")
        self.last_usage_available = all(
            usage.get(key) is not None for key in ("prompt_tokens", "completion_tokens")
        )
        self.stats["prompt_tokens"] += usage.get("prompt_tokens") or 0
        self.stats["completion_tokens"] += usage.get("completion_tokens") or 0
        return response["choices"][0]["message"]["content"] or ""

    def _send_with_retry(self, request: Request) -> dict:
        """Retry once after a transient HTTP or connection error."""
        delay = 1
        try:
            return self._send(request)
        except HTTPError as error:
            if error.code not in (408, 429) and not 500 <= error.code < 600:
                raise
            retry_after = error.headers.get("Retry-After", "").strip()
            if retry_after.isdecimal():
                delay = int(retry_after)
            error.close()
        except (URLError, TimeoutError, ConnectionError):
            pass

        sleep(delay)
        return self._send(request)

    def _send(self, request: Request) -> dict:
        """Send one HTTP request and decode its JSON response."""
        self.stats["requests"] += 1
        with urlopen(
            request, timeout=self.timeout, context=self._ssl_context
        ) as response:
            return json.load(response)
