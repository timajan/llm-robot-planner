"""One interface for local (Ollama) and cloud (Gemini API, Google AI Studio) models."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass


@dataclass
class LLMReply:
    text: str
    data: dict | None          # parsed JSON, or None when the reply is not valid JSON
    latency: float             # seconds
    tokens_in: int
    tokens_out: int
    served_by: str
    error: str | None = None   # transport / refusal errors (not counted as agent errors)


def _parse(text: str) -> dict | None:
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else None
    except (json.JSONDecodeError, TypeError):
        return None


class LLMClient:
    name: str

    def complete(self, system: str, user: str, schema: dict, max_tokens: int) -> LLMReply:
        raise NotImplementedError


class OllamaClient(LLMClient):
    """Local model through Ollama, deterministic decoding (temperature 0)."""

    def __init__(self, model: str, think: bool | None = None, num_ctx: int = 8192,
                 host: str | None = None):
        import ollama
        self.name = model
        self.think = think
        self.num_ctx = num_ctx
        self.client = ollama.Client(host=host) if host else ollama.Client()

    def warmup(self) -> None:
        """Load the model into GPU memory so that loading time is not measured as latency."""
        self.client.chat(model=self.name, messages=[{"role": "user", "content": "hi"}],
                         think=self.think, options={"num_ctx": self.num_ctx, "num_predict": 1},
                         keep_alive="30m")

    def complete(self, system, user, schema, max_tokens):
        t0 = time.perf_counter()
        resp = self.client.chat(
            model=self.name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            format=schema,
            think=self.think,
            options={"temperature": 0, "seed": 0, "num_ctx": self.num_ctx, "num_predict": max_tokens},
            keep_alive="30m",
        )
        text = resp.message.content or ""
        return LLMReply(text, _parse(text), time.perf_counter() - t0,
                        resp.prompt_eval_count or 0, resp.eval_count or 0, self.name)


class QuotaExhausted(RuntimeError):
    """The daily request quota of the cloud API is used up: stop the run, resume tomorrow."""


class ServiceUnavailable(RuntimeError):
    """The cloud model stayed overloaded or unreachable for too long: stop the run, resume later."""


class GeminiClient(LLMClient):
    """Gemini model from Google AI Studio through the Gemini API (REST, standard library only).

    The reply is constrained by the same JSON schema as for the local models.
    Google recommends keeping the default temperature for current Gemini models,
    so sampling parameters are not set and the experiment repeats each episode.
    The API key is read from GEMINI_API_KEY (or GOOGLE_API_KEY).
    """

    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, model: str, thinking_level: str | None = "low", max_retries: int | None = None,
                 max_wait: float = 3600.0,
                 min_interval: float = 0.0, api_key: str | None = None,
                 json_mode: str = "schema", system_in_user: bool = False,
                 temperature: float | None = None, seed: int | None = None):
        import os
        self.name = model
        self.thinking_level = thinking_level
        # Open models served by the same API (Gemma) may not support every feature:
        # json_mode "schema" = JSON constrained by the schema, "mime" = JSON without a
        # schema, "none" = plain text (the reply is still parsed and validated);
        # system_in_user puts the system instruction at the start of the user turn.
        self.json_mode = json_mode
        self.system_in_user = system_in_user
        self.temperature = temperature   # None = model default (recommended for Gemini)
        self.seed = seed
        self.max_retries = max_retries   # None: retry until max_wait seconds have passed
        self.max_wait = max_wait
        self.min_interval = min_interval   # seconds between requests (free-tier RPM limit)
        self._last = 0.0
        self.key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.key:
            raise RuntimeError("set GEMINI_API_KEY with a key from Google AI Studio")

    def request_body(self, system: str, user: str, schema: dict, max_tokens: int) -> dict:
        gen = {"maxOutputTokens": max_tokens}
        if self.temperature is not None:
            gen["temperature"] = self.temperature
        if self.seed is not None:
            gen["seed"] = self.seed
        if self.json_mode in ("schema", "mime"):
            gen["responseMimeType"] = "application/json"
        if self.json_mode == "schema":
            gen["responseJsonSchema"] = schema
        if self.thinking_level:
            gen["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        if self.system_in_user:
            return {"contents": [{"role": "user", "parts": [{"text": system + "\n\n" + user}]}],
                    "generationConfig": gen}
        return {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": gen}

    def _post(self, body: dict) -> dict:
        """POST with retries. Rate limits (429) and overloads (5xx, network errors) are
        waited out with backoff; after max_wait seconds of failures ServiceUnavailable
        stops the run instead of skipping episodes one after another."""
        import sys
        import urllib.error
        import urllib.request
        data = json.dumps(body).encode("utf-8")
        waited, attempt = 0.0, 0
        while True:
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            req = urllib.request.Request(self.URL.format(model=self.name), data=data, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "x-goog-api-key": self.key})
            self._last = time.monotonic()
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    out = json.loads(r.read().decode("utf-8"))
                self.last_latency = time.perf_counter() - t0   # successful attempt only
                self.last_retries = attempt
                return out
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")
                if e.code == 429 and "PerDay" in detail:
                    raise QuotaExhausted(f"daily quota of {self.name} is used up") from None
                if e.code not in (429, 500, 502, 503, 504):
                    raise RuntimeError(f"Gemini API HTTP {e.code}: {detail[:500]}") from None
                reason = f"HTTP {e.code}"
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                detail, reason = "", type(e).__name__
            attempt += 1
            delay = _retry_delay(detail, attempt - 1)
            if (self.max_retries is not None and attempt > self.max_retries) or waited + delay > self.max_wait:
                raise ServiceUnavailable(f"{self.name}: {reason} for {waited / 60:.0f} min") from None
            print(f"    [{self.name}] {reason}, retry {attempt} in {delay:.0f} s", file=sys.stderr, flush=True)
            time.sleep(delay)
            waited += delay
    def complete(self, system, user, schema, max_tokens):
        body = self.request_body(system, user, schema, max_tokens)
        resp = self._post(body)
        # latency of the successful request; waiting on rate-limit retries is excluded
        return self.parse_response(resp, self.last_latency)

    def parse_response(self, resp: dict, latency: float) -> LLMReply:
        u = resp.get("usageMetadata", {})
        tin = u.get("promptTokenCount", 0)
        tout = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
        served = resp.get("modelVersion", self.name)
        cands = resp.get("candidates") or []
        if not cands:
            reason = resp.get("promptFeedback", {}).get("blockReason", "no_candidates")
            return LLMReply("", None, latency, tin, tout, served, error=f"blocked: {reason}")
        cand = cands[0]
        parts = cand.get("content", {}).get("parts", [])
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        finish = cand.get("finishReason", "STOP")
        error = None if finish == "STOP" else f"finish_reason: {finish}"
        data = _parse(_strip_fence(text))
        if data is not None and finish == "MAX_TOKENS":
            error = None   # complete JSON despite hitting the limit
        return LLMReply(text, data, latency, tin, tout, served, error=error if data is None else None)


def _strip_fence(text: str) -> str:
    """Without constrained decoding a model may wrap JSON in a ```json fence."""
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else ""
        s = s.rsplit("```", 1)[0]
    return s.strip()


def _retry_delay(detail: str, attempt: int) -> float:
    """Server-suggested delay (RetryInfo "retryDelay": "17s") or exponential backoff."""
    import re
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', detail)
    return float(m.group(1)) + 1.0 if m else min(2.0 ** attempt * 2, 120.0)


class ScriptedClient(LLMClient):
    """Replays prepared replies; used in tests and dry runs."""

    def __init__(self, replies: list[dict], name: str = "scripted"):
        self.name = name
        self.replies = list(replies)

    def complete(self, system, user, schema, max_tokens):
        data = self.replies.pop(0) if self.replies else {"thought": "", "action": "done", "args": []}
        text = json.dumps(data, ensure_ascii=False)
        return LLMReply(text, data, 0.0, len(system + user) // 4, len(text) // 4, self.name)


# Models used in the experiments. Ollama tags are 4-bit quantized by default.
MODELS = {
    "gemma3:4b": {"provider": "ollama"},
    "qwen3:8b": {"provider": "ollama", "think": False},
    "llama3.1:8b": {"provider": "ollama"},
    # cloud models from Google AI Studio (free tier); the exact list is checked
    # with check_gemini.py, because the set of free models changes over time
    "gemini-4-hydrogen": {"provider": "gemini"},
    "gemini-3.8-flash": {"provider": "gemini"},
    # The cloud model of the experiment (free tier: 15 RPM, 250K TPM, 500 RPD).
    # "minimal" is its default thinking level; the temperature is left at the
    # default, as Google recommends for Gemini 3+ models; requests are spaced
    # 4.5 s apart so that the per-minute limit is never hit.
    "gemini-3.5-flash-lite": {"provider": "gemini", "thinking_level": "minimal", "min_interval": 4.5},
    # Gemma 4 open model hosted by Google AI Studio: largest free daily quota
    # (30 RPM, 16K TPM, 14.4K RPD), but in Nov-Dec 2026 the free tier answered
    # 503 (overloaded) for days; 35 OL episodes were collected in results/cloud
    "gemma-4-31b-it": {"provider": "gemini", "thinking_level": None, "temperature": 0, "seed": 0},
}


def make_client(model: str) -> LLMClient:
    cfg = MODELS.get(model, {"provider": "ollama"})
    if cfg["provider"] == "gemini" or model.startswith(("gemini", "gemma-4")):
        return GeminiClient(model, thinking_level=cfg.get("thinking_level", "low"),
                            min_interval=float(cfg.get("min_interval", 0.0)),
                            json_mode=cfg.get("json_mode", "schema"),
                            system_in_user=cfg.get("system_in_user", False),
                            temperature=cfg.get("temperature"), seed=cfg.get("seed"))
    return OllamaClient(model, think=cfg.get("think"))
