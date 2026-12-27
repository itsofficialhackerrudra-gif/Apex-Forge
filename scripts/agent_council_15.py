#!/usr/bin/env python3
"""Apex-Forge True 15-Agent Multi-Provider Orchestrator — Production v4.1 (Final Audited).

Hardened guarantees:
  1. Live model discovery across all 5 providers (Google, Groq, OpenRouter :free, NVIDIA, Cohere).
  2. Strict uniqueness: each of the 15 agent slots gets a DISTINCT (provider, model). ZERO cloning.
  3. Thread-safe Unique Reserve Hot-Swap: if an assigned model returns a hard HTTP error (400/403/404/422/429),
     the slot atomically swaps to an unused unique reserve model and retries cleanly.
  4. Reasoning-model safe: strips `<think>...</think>` blocks before JSON/code extraction.
  5. Per-model token caps respected (e.g., Gemini 2.0/1.5 capped at 8192; 2.5 up to 16384).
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

USER_AGENT = "ApexForge-15Agent/4.1"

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
    """Remove `<think>...</think>` reasoning traces from DeepSeek-R1 / QwQ models safely."""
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
) -> dict[str, Any]:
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

    def _discover_google(self, key: str) -> tuple[list[str], list[str]]:
        data = http_json(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}", timeout=25, retries=1)
        valid: list[str] = []
        for m in data.get("models") or []:
            methods = m.get("supportedGenerationMethods") or []
            short = str(m.get("name") or "").replace("models/", "")
            if "generateContent" in methods and "gemini" in short.lower():
                if not any(b in short.lower() for b in ("embedding", "aqa", "imagen", "veo", "tts", "audio", "robotics", "thinking-exp")):
                    valid.append(short)
        prefs = ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.5-pro", "gemini-2.5-flash-lite", "gemini-2.0-flash-lite", "gemini-1.5-flash")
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
        return ordered[:6], ordered[:8]

    def _discover_groq(self, key: str) -> tuple[list[str], list[str]]:
        data = http_json("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=25, retries=1)
        vis, txt = [], []
        bad = ("whisper", "tts", "guard", "safeguard", "orpheus", "playai", "distil-whisper", "embed")
        for m in data.get("data") or []:
            mid = str(m.get("id") or "")
            low = mid.lower()
            if not mid or any(b in low for b in bad):
                continue
            if any(v in low for v in ("vision", "llama-4-scout", "llama-4-maverick")):
                vis.append(mid)
            txt.append(mid)
        prefs = ("llama-3.3-70b", "qwen", "gpt-oss", "deepseek", "llama-4", "llama-3.1")
        txt.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        return vis[:4], txt[:8]

    def _discover_openrouter(self, key: str) -> tuple[list[str], list[str]]:
        data = http_json(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {key}", "HTTP-Referer": "https://github.com/apex-forge", "X-Title": "ApexForge"},
            timeout=30,
            retries=1,
        )
        vis, txt = [], []
        for m in data.get("data") or []:
            mid = str(m.get("id") or "")
            if not mid.endswith(":free"):
                continue
            arch = m.get("architecture") or {}
            in_mods = arch.get("input_modalities") or []
            low = mid.lower()
            if "image" in in_mods or "vl" in low or "vision" in low or "gemini" in low:
                vis.append(mid)
            txt.append(mid)
        prefs = ("qwen", "deepseek", "llama", "gemini", "mistral", "gemma")
        vis.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        txt.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        return vis[:8], txt[:14]

    def _discover_nvidia(self, key: str) -> tuple[list[str], list[str]]:
        data = http_json("https://integrate.api.nvidia.com/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=30, retries=1)
        vis, txt = [], []
        bad = ("embed", "rerank", "bge", "clip", "sdxl", "flux", "audio", "parakeet", "canary", "parse", "reward", "guard", "shield", "cosmos", "deplot", "paligemma", "ocr")
        good_txt = ("qwen", "deepseek", "llama-3.3", "llama-3.1", "nemotron", "mistral", "codestral", "phi-4", "gemma-2")
        good_vis = ("llama-4", "llama-3.2-90b-vision", "llama-3.2-11b-vision", "qwen2.5-vl", "qwen2-vl", "pixtral", "phi-3.5-vision")
        for m in data.get("data") or []:
            mid = str(m.get("id") or "")
            low = mid.lower()
            if not mid or any(b in low for b in bad):
                continue
            if any(v in low for v in good_vis):
                vis.append(mid)
            if (any(g in low for g in good_txt) and "instruct" in low) or any(k in low for k in ("deepseek-r1", "deepseek-v3", "qwen2.5-coder", "codestral")):
                txt.append(mid)
        return vis[:6], txt[:12]

    def _discover_cohere(self, key: str) -> tuple[list[str], list[str]]:
        data = http_json("https://api.cohere.com/v1/models?endpoint=chat", headers={"Authorization": f"Bearer {key}"}, timeout=25, retries=1)
        txt = []
        for m in data.get("models") or []:
            mid = str(m.get("name") or "")
            low = mid.lower()
            if mid and ("command" in low or "c4ai" in low) and "nightly" not in low:
                txt.append(mid)
        prefs = ("command-a", "command-r-plus", "command-r7b", "command-r")
        txt.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        return [], txt[:5]

    def discover_and_assign_15_agents(self) -> list[AgentSlot]:
        disc_funcs = {
            "google": self._discover_google,
            "groq": self._discover_groq,
            "openrouter": self._discover_openrouter,
            "nvidia": self._discover_nvidia,
            "cohere": self._discover_cohere,
        }
        per_prov_vis: dict[str, list[str]] = {p: [] for p in disc_funcs}
        per_prov_txt: dict[str, list[str]] = {p: [] for p in disc_funcs}

        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = {}
            for prov, fn in disc_funcs.items():
                if not self.keys[prov]:
                    self.discovery_notes[prov] = "NO_KEY"
                    continue
                futs[ex.submit(fn, self.keys[prov])] = prov
            for fut in as_completed(futs):
                prov = futs[fut]
                try:
                    v_list, t_list = fut.result()
                    per_prov_vis[prov] = v_list
                    per_prov_txt[prov] = t_list
                    self.discovery_notes[prov] = f"OK (vision={len(v_list)}, text={len(t_list)})"
                except Exception as exc:
                    self.discovery_notes[prov] = f"ERR: {str(exc)[:80]}"

        def interleave(d: dict[str, list[str]], order: list[str]) -> list[tuple[str, str]]:
            out: list[tuple[str, str]] = []
            max_len = max((len(v) for v in d.values()), default=0)
            for i in range(max_len):
                for p in order:
                    if i < len(d[p]):
                        pair = (p, d[p][i])
                        if pair not in out:
                            out.append(pair)
            return out

        self.vision_pool = interleave(per_prov_vis, ["google", "groq", "openrouter", "nvidia"])
        self.text_pool = interleave(per_prov_txt, ["google", "groq", "nvidia", "openrouter", "cohere"])
        self.used_models.clear()
        self.dead_models.clear()
        self.roster = []

        for slot_id, squad, role, needs_vis in SLOT_BLUEPRINT:
            slot = AgentSlot(slot_id=slot_id, squad=squad, role=role, needs_vision=needs_vis)
            pool = self.vision_pool if needs_vis else self.text_pool
            for prov, mod in pool:
                if (prov, mod) not in self.used_models:
                    slot.provider, slot.model = prov, mod
                    self.used_models.add((prov, mod))
                    break
            self.roster.append(slot)

        return self.roster

    def _hot_swap_slot(self, slot: AgentSlot) -> bool:
        """Atomically swap a failing slot to an UNUSED unique model from the reserve pool (0% cloning)."""
        with self._pool_lock:
            old_pair = (slot.provider, slot.model)
            self.dead_models.add(old_pair)
            pool = self.vision_pool if slot.needs_vision else self.text_pool
            for prov, mod in pool:
                pair = (prov, mod)
                if pair not in self.used_models and pair not in self.dead_models:
                    self.used_models.add(pair)
                    slot.provider, slot.model = prov, mod
                    slot.swaps += 1
                    print(f"  [HOT-SWAP {slot.slot_id}] {old_pair[0]}/{old_pair[1]} -> {prov}/{mod}", flush=True)
                    return True
            return False

    def squad(self, squad_name: str) -> list[AgentSlot]:
        return [s for s in self.roster if s.squad == squad_name and s.active]

    def _call_provider_once(self, prov: str, mod: str, prompt: str, images: list[Path] | None, expect_json: bool, max_tokens: int) -> str:
        key = self.keys[prov]
        if prov == "google":
            parts: list[dict[str, Any]] = [{"text": prompt}]
            for ip in (images or []):
                if ip.is_file():
                    parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(ip.read_bytes()).decode("ascii")}})
            eff_max = max_tokens if "2.5" in mod else min(max_tokens, 8192)
            gen_cfg: dict[str, Any] = {"temperature": 0.25, "maxOutputTokens": eff_max}
            if expect_json:
                gen_cfg["responseMimeType"] = "application/json"
            resp = http_json(
                f"https://generativelanguage.googleapis.com/v1beta/models/{mod}:generateContent?key={key}",
                payload={"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg},
                timeout=150,
                retries=2,
            )
            cands = resp.get("candidates") or []
            if not cands:
                raise RuntimeError(f"Empty Gemini response: {str(resp)[:200]}")
            return "\n".join(p.get("text", "") for p in (cands[0].get("content", {}).get("parts") or []) if "text" in p).strip()

        if prov in ("groq", "openrouter", "nvidia"):
            url_map = {
                "groq": "https://api.groq.com/openai/v1/chat/completions",
                "openrouter": "https://openrouter.ai/api/v1/chat/completions",
                "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
            }
            hdrs = {"Authorization": f"Bearer {key}"}
            if prov == "openrouter":
                hdrs["HTTP-Referer"] = "https://github.com/apex-forge"
                hdrs["X-Title"] = "ApexForge"
            if images:
                chosen = [images[0]]
                content: Any = [{"type": "text", "text": prompt}]
                for ip in chosen:
                    if ip.is_file():
                        b64 = base64.b64encode(ip.read_bytes()).decode("ascii")
                        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
            else:
                content = prompt
            payload: dict[str, Any] = {
                "model": mod,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.25,
                "max_tokens": min(max_tokens, 8192),
            }
            resp = http_json(url_map[prov], payload=payload, headers=hdrs, timeout=150, retries=1)
            msg = resp["choices"][0]["message"]["content"]
            return msg.strip() if isinstance(msg, str) else json.dumps(msg)

        if prov == "cohere":
            resp = http_json(
                "https://api.cohere.com/v2/chat",
                payload={
                    "model": mod,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": min(max_tokens, 4096),
                },
                headers={"Authorization": f"Bearer {key}"},
                timeout=120,
                retries=1,
            )
            blocks = (resp.get("message") or {}).get("content") or []
            if isinstance(blocks, list):
                return "\n".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict)).strip()
            return str(blocks).strip()

        raise RuntimeError(f"Unknown provider: {prov}")

    def _call_single(
        self,
        slot: AgentSlot,
        prompt: str,
        images_by_provider: dict[str, list[Path]] | None = None,
        expect_json: bool = False,
        max_tokens: int = 4096,
    ) -> str:
        last_exc: Exception | None = None
        for attempt in range(3):
            t0 = time.time()
            imgs = None
            if slot.needs_vision and images_by_provider:
                imgs = images_by_provider.get(slot.provider) or images_by_provider.get("default")
            try:
                text = self._call_provider_once(slot.provider, slot.model, prompt, imgs, expect_json, max_tokens)
                if not text:
                    raise RuntimeError("Empty text response")
                slot.record_ok(time.time() - t0)
                return text
            except Exception as exc:
                last_exc = exc
                slot.record_err(str(exc))
                if attempt < 2 and self._hot_swap_slot(slot):
                    continue
                raise
        raise RuntimeError(f"Slot {slot.slot_id} exhausted retries: {last_exc}")

    def run_squad_parallel(
        self,
        squad_name: str,
        prompt_builder: Any,
        images_by_provider: dict[str, list[Path]] | None = None,
        expect_json: bool = False,
        max_tokens: int = 4096,
    ) -> list[tuple[AgentSlot, str | None, str | None]]:
        agents = self.squad(squad_name)
        if not agents:
            return []
        results: list[tuple[AgentSlot, str | None, str | None]] = []
        with ThreadPoolExecutor(max_workers=len(agents)) as ex:
            futs = {
                ex.submit(self._call_single, ag, prompt_builder(ag), images_by_provider, expect_json, max_tokens): ag
                for ag in agents
            }
            for fut in as_completed(futs):
                ag = futs[fut]
                try:
                    results.append((ag, fut.result(), None))
                except Exception as exc:
                    results.append((ag, None, str(exc)))
        results.sort(key=lambda item: item[0].slot_id)
        return results

    def attendance_markdown(self) -> list[str]:
        active_cnt = sum(1 for a in self.roster if a.active)
        responded_cnt = sum(1 for a in self.roster if a.calls_ok > 0)
        lines = [
            f"### 15-Agent Live Attendance (`Assigned: {active_cnt}/15` | `Responded Live: {responded_cnt}/15`)",
            "",
            f"- **Provider Discovery:** `{json.dumps(self.discovery_notes)}`",
            "",
            "| Slot | Squad | Role | Provider | Model | OK/Err (Swaps) | Avg Latency | Status |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for a in self.roster:
            avg_t = f"{(a.total_latency_s / a.calls_ok):.1f}s" if a.calls_ok else "-"
            status = "LIVE_OK" if a.calls_ok > 0 else ("ERROR" if a.calls_err > 0 else ("ASSIGNED_IDLE" if a.active else "UNASSIGNED"))
            lines.append(
                f"| `{a.slot_id}` | `{a.squad}` | {a.role} | `{a.provider}` | `{a.model}` | `{a.calls_ok}/{a.calls_err} ({a.swaps})` | {avg_t} | `{status}` |"
            )
        return lines
