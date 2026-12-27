#!/usr/bin/env python3
"""Apex-Forge True 15-Agent Multi-Provider Orchestrator — Production v4.4 (Forensic Fixed).

Verified fixes:
  - Filters Gemini `thought: True` parts & Cohere `thinking` blocks so JSON/Python stays clean.
  - Validates JSON inside `_call_single()` when `expect_json=True`, auto hot-swapping bad responders.
  - Filters Google `*-image`, `*-live`, `*-tts` models and Groq `allam` models cleanly.
  - Raised Cohere max_tokens to 8192 (prevents coder truncation) & added Gemini 3 cap support.
  - Hardened NVIDIA NIM discovery (handles dict/list responses + safe non-bad fallback + raw count logging).
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

USER_AGENT = "ApexForge-15Agent/4.4"

SLOT_BLUEPRINT: list[tuple[str, str, str, bool]] = [
    ("A01", "Squad-1-Vision", "Silhouette & Proportion Vision Scanner", True),
    ("A02", "Squad-1-Vision", "Zebra Class-A & Material Vision Scanner", True),
    ("A03", "Squad-1-Vision", "Cutaway & Clearance Vision Scanner", True),
    ("A04", "Squad-2-Coders", "Spoke & Rim Sculpting Coder", False),
    ("A05", "Squad-2-Coders", "Tire Sidewall & Profile Coder", False),
    ("A06", "Squad-2-Coders", "Brake Rotor & Caliper Coder", False),
    ("A07", "Squad-3-Auditors", "Blender 4.2 API Compliance Auditor", False),
    ("A08", "Squad-3-Auditors", "ETRTO Multi-Size Math Auditor", False),
    ("A09", "Squad-3-Auditors", "Clearance & Collision Risk Auditor", False),
    ("A10", "Squad-3-Auditors", "Topology & Face-Loop UV Auditor", False),
    ("A11", "Squad-3-Auditors", "Junk-Part & 4-Object Contract Auditor", False),
    ("A12", "Squad-3-Auditors", "Crash & Performance Guard Auditor", False),
    ("A13", "Squad-4-Tribunal", "Harsh Marketplace Buyer Advocate", False),
    ("A14", "Squad-4-Tribunal", "Regression Memory Rule Writer", False),
    ("A15", "Squad-4-Tribunal", "Chief Release Quality Judge", False),
]


@dataclass
class AgentSlot:
    slot_id: str
    squad: str
    role: str
    needs_vision: bool
    provider: str = "UNASSIGNED"
    model: str = "UNASSIGNED"
    calls_ok: int = 0
    calls_err: int = 0
    swaps: int = 0
    total_latency_s: float = 0.0
    last_error: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def active(self) -> bool:
        return self.provider != "UNASSIGNED" and self.model != "UNASSIGNED"

    def record_ok(self, dt: float) -> None:
        with self._lock:
            self.calls_ok += 1
            self.total_latency_s += dt

    def record_err(self, err: str) -> None:
        with self._lock:
            self.calls_err += 1
            self.last_error = err[:160]


def strip_think_blocks(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()


def extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = strip_think_blocks(raw)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid JSON object found in agent response")


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 110,
    retries: int = 2,
) -> Any:
    hdrs = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data else "GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="ignore")[:220]
            except Exception:
                pass
            last_exc = RuntimeError(f"HTTP {exc.code}: {body or exc.reason}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            raise last_exc
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"HTTP failed: {last_exc}")


class MultiProviderCouncil:
    def __init__(self) -> None:
        self.keys: dict[str, str] = {
            "google": (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip(),
            "groq": (os.environ.get("GROQ_API_KEY") or "").strip(),
            "openrouter": (os.environ.get("OPENROUTER_API_KEY") or "").strip(),
            "nvidia": (os.environ.get("NVIDIA_API_KEY") or "").strip(),
            "cohere": (os.environ.get("COHERE_API_KEY") or "").strip(),
        }
        self.vision_pool: list[tuple[str, str]] = []
        self.text_pool: list[tuple[str, str]] = []
        self.used_models: set[tuple[str, str]] = set()
        self.dead_models: set[tuple[str, str]] = set()
        self._pool_lock = threading.Lock()
        self.roster: list[AgentSlot] = []
        self.discovery_notes: dict[str, str] = {}

    def _discover_google(self, key: str) -> tuple[list[str], list[str], str]:
        data = http_json(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}", timeout=25, retries=1)
        valid: list[str] = []
        bad = (
            "embedding", "aqa", "imagen", "veo", "tts", "audio", "robotics",
            "thinking-exp", "image", "computer-use", "deep-research", "learnlm", "live", "transcribe",
        )
        for m in (data.get("models") or []):
            methods = m.get("supportedGenerationMethods") or []
            short = str(m.get("name") or "").replace("models/", "")
            if "generateContent" in methods and "gemini" in short.lower():
                if not any(b in short.lower() for b in bad):
                    valid.append(short)
        prefs = (
            "gemini-2.5-flash", "gemini-3-flash", "gemini-2.5-pro", "gemini-3-pro",
            "gemini-2.0-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash-lite", "gemini-1.5-flash",
        )
        ordered: list[str] = []
        for p in prefs:
            for v in valid:
                if (v == p or v.startswith(p)) and v not in ordered:
                    if "lite" in v and "lite" not in p:
                        continue
                    ordered.append(v)
        for v in valid:
            if v not in ordered:
                ordered.append(v)
        return ordered[:6], ordered[:8], f"OK (vision={len(ordered[:6])}, text={len(ordered[:8])})"

    def _discover_groq(self, key: str) -> tuple[list[str], list[str], str]:
        data = http_json("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=25, retries=1)
        vis, txt = [], []
        bad = ("whisper", "tts", "guard", "safeguard", "orpheus", "playai", "distil-whisper", "embed", "allam", "compound")
        for m in (data.get("data") or []):
            mid = str(m.get("id") or "")
            low = mid.lower()
            if not mid or any(b in low for b in bad):
                continue
            if any(v in low for v in ("vision", "llama-4-scout", "llama-4-maverick")):
                vis.append(mid)
            txt.append(mid)
        prefs = ("llama-3.3-70b", "qwen", "gpt-oss-120b", "gpt-oss", "deepseek", "llama-4", "llama-3.1")
        txt.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        return vis[:4], txt[:8], f"OK (vision={len(vis[:4])}, text={len(txt[:8])})"

    def _discover_openrouter(self, key: str) -> tuple[list[str], list[str], str]:
        data = http_json(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {key}", "HTTP-Referer": "https://github.com/apex-forge", "X-Title": "ApexForge"},
            timeout=30,
            retries=1,
        )
        vis, txt = [], []
        for m in (data.get("data") or []):
            mid = str(m.get("id") or "")
            if not mid.endswith(":free"):
                continue
            arch = m.get("architecture") or {}
            in_mods = arch.get("input_modalities") or []
            low = mid.lower()
            if "image" in in_mods or "vl" in low or "vision" in low or "gemini" in low:
                vis.append(mid)
            txt.append(mid)
        prefs = ("qwen", "deepseek", "llama", "gemini", "gemma", "mistral")
        vis.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        txt.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        return vis[:8], txt[:14], f"OK (vision={len(vis[:8])}, text={len(txt[:14])})"

    def _discover_nvidia(self, key: str) -> tuple[list[str], list[str], str]:
        data = http_json("https://integrate.api.nvidia.com/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=30, retries=1)
        if isinstance(data, list):
            raw_items = data
        elif isinstance(data, dict):
            raw_items = data.get("data") or data.get("models") or []
        else:
            raw_items = []

        vis, txt, fallback_txt = [], [], []
        bad = (
            "embed", "rerank", "bge", "clip", "sdxl", "flux", "audio", "parakeet", "canary",
            "parse", "reward", "guard", "shield", "cosmos", "deplot", "paligemma", "ocr",
            "whisper", "tts",
