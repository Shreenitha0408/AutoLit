"""Minimal OpenAI-compatible chat client with JSON output, retries and a disk cache.

Works with Groq (default), OpenAI, Together, a local vLLM/Ollama server, etc.
Every response is cached on disk keyed by (model, messages, params), so re-running
an experiment is free and gives identical results.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path

import requests

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GEN_MODEL = "openai/gpt-oss-120b"
DEFAULT_JUDGE_MODEL = "qwen/qwen3.8-27b"


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, cache_dir: str | Path = ".cache/llm",
                 timeout: int = 120, max_retries: int = 8):
        self.model = model or os.environ.get("AUTOLIT_GEN_MODEL", DEFAULT_GEN_MODEL)
        self.base_url = (base_url or os.environ.get("AUTOLIT_LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        # In some sandboxes a proxy injects the real key, so a placeholder is fine.
        self.api_key = (api_key or os.environ.get("AUTOLIT_LLM_API_KEY")
                        or os.environ.get("GROQ_API_KEY") or "missing-key")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self.calls = 0
        self.cache_hits = 0

    @classmethod
    def judge(cls, **kw) -> "LLM":
        return cls(model=os.environ.get("AUTOLIT_JUDGE_MODEL", DEFAULT_JUDGE_MODEL), **kw)

    def _key(self, payload: dict) -> Path:
        h = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:32]
        return self.cache_dir / f"{h}.json"

    def chat(self, messages: list[dict], *, json_mode: bool = False,
             temperature: float = 0.0, max_tokens: int = 2048) -> str:
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        path = self._key(payload)
        if path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())["content"]

        delay = 5.0
        for attempt in range(self.max_retries):
            try:
                r = requests.post(f"{self.base_url}/chat/completions", json=payload,
                                  headers={"Authorization": f"Bearer {self.api_key}"},
                                  timeout=self.timeout)
            except requests.RequestException as e:
                time.sleep(delay); delay = min(delay * 2, 60); continue
            if r.status_code == 429 or r.status_code >= 500:
                wait = _retry_after(r) or delay
                time.sleep(wait); delay = min(delay * 2, 60); continue
            if r.status_code == 400 and json_mode and "json_validate_failed" in r.text:
                # Model produced invalid JSON; retry once more at a slightly higher temperature.
                payload["temperature"] = min(0.3, payload["temperature"] + 0.1)
                continue
            if r.status_code != 200:
                raise LLMError(f"{r.status_code}: {r.text[:500]}")
            content = r.json()["choices"][0]["message"]["content"] or ""
            self.calls += 1
            path.write_text(json.dumps({"content": content, "model": self.model}))
            return content
        raise LLMError(f"gave up after {self.max_retries} retries")

    def chat_json(self, messages: list[dict], **kw) -> dict:
        text = self.chat(messages, json_mode=True, **kw)
        return parse_json(text)


def _retry_after(r: requests.Response) -> float | None:
    v = r.headers.get("retry-after")
    if v:
        try:
            return float(v) + 0.5
        except ValueError:
            pass
    m = re.search(r"try again in ([\d.]+)(ms|s)", r.text)
    if m:
        t = float(m.group(1))
        return (t / 1000 if m.group(2) == "ms" else t) + 0.5
    return None


def parse_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise
