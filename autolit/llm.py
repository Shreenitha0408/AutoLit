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
import sys
import time
from pathlib import Path

import requests

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GEN_MODEL = "openai/gpt-oss-120b"       # summarising + writing
DEFAULT_JUDGE_MODEL = "qwen/qwen3.8-27b"         # verification (different family on purpose)
DEFAULT_RETRIEVAL_MODEL = "openai/gpt-oss-20b"   # query expansion + relevance rating (cheap tasks)


class LLMError(RuntimeError):
    pass


class DailyLimitError(LLMError):
    """The provider's daily token quota is used up; waiting minutes will not help."""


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
        self.tokens = 0

    @classmethod
    def judge(cls, **kw) -> "LLM":
        return cls(model=os.environ.get("AUTOLIT_JUDGE_MODEL", DEFAULT_JUDGE_MODEL), **kw)

    @classmethod
    def retrieval(cls, **kw) -> "LLM":
        return cls(model=os.environ.get("AUTOLIT_RETRIEVAL_MODEL", DEFAULT_RETRIEVAL_MODEL), **kw)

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
            try:
                content = json.loads(path.read_text(encoding="utf-8"))["content"]
                self.cache_hits += 1
                return content
            except (ValueError, KeyError):
                path.unlink(missing_ok=True)          # corrupt cache entry: ask again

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
                if "per day" in r.text and wait > 180:
                    raise DailyLimitError(f"{self.model}: daily token quota exhausted "
                                          f"(retry in ~{wait / 60:.0f} min). {r.text[:200]}")
                print(f"  [llm] {self.model}: HTTP {r.status_code}, waiting {wait:.0f}s",
                      file=sys.stderr)
                time.sleep(min(wait, 300)); delay = min(delay * 2, 60); continue
            if r.status_code == 400 and json_mode and "json_validate_failed" in r.text:
                # Model produced invalid JSON; retry once more at a slightly higher temperature.
                payload["temperature"] = min(0.3, payload["temperature"] + 0.1)
                continue
            if r.status_code == 401:
                raise LLMError(
                    "401 Invalid API key. Put your key in a file named .env (not .env.txt) in the "
                    "folder you run autolit from, as AUTOLIT_LLM_API_KEY=<key> with no quotes or "
                    "spaces, or set the environment variable. Provider said: " + r.text[:200])
            if r.status_code != 200:
                raise LLMError(f"{r.status_code}: {r.text[:500]}")
            body = r.json()
            content = body["choices"][0]["message"]["content"] or ""
            self.calls += 1
            self.tokens += int((body.get("usage") or {}).get("total_tokens", 0))
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"content": content, "model": self.model}), encoding="utf-8")
            tmp.replace(path)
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
    m = re.search(r"try again in ((?:\d+h)?(?:\d+m)?[\d.]*)(ms|s)", r.text)
    if m:
        return _duration(m.group(1) + m.group(2)) + 0.5
    return None


def _duration(text: str) -> float:
    """'40.1s' -> 40.1, '12m3.5s' -> 723.5, '1h2m' -> 3720, '577ms' -> 0.577"""
    if text.endswith("ms") and not re.search(r"[hm]\d", text):
        return float(text[:-2] or 0) / 1000
    total = 0.0
    for val, unit in re.findall(r"([\d.]+)([hms])", text):
        total += float(val) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


def parse_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            return json.loads(m.group(0))
        raise
