#!/usr/bin/env python3
"""Apex-Forge True 15-Agent Multi-Provider Orchestrator — Production v4.9 (429-Resilient + Reserve-Safe).

Upgrades from live attendance audit:
  - Separates HTTP 429 rate-limits (threshold=8) from hard transport/network errors (threshold=4)
    so one rate-limited OpenRouter free vision model never disables healthy OpenRouter text models.
  - Deprioritizes 429-prone `pro-preview` Google models behind fast Flash models; filters 404 aliases.
  - Caps Squad-2 coder swaps to 1 per call so Squad-3 & Squad-4 retain reserve models.
  - Records explicit errors on exhausted slots instead of hiding them as `ASSIGNED_IDLE`.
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

USER_AGENT = "ApexForge-15Agent/4.9"

SLOT_BLUEPRINT: list[tuple[str, str, str, bool]] = [
    ("A01", "Squad-1-Vision", "Silhouette & Proportion Vision Scanner", True),
    ("A02", "Squad-1-Vision", "Hub-Spoke Joint & Tire Vision Scanner", True),
    ("A03", "Squad-1-Vision", "Inboard Brake & Cutaway Vision Scanner", True),
    ("A04", "Squad-2-Coders", "Spoke & Proportions Parametric Tuner", False),
    ("A05", "Squad-2-Coders", "Material, Tread & Caliper Parametric Tuner", False),
    ("A06", "Squad-2-Coders", "Surgical Single-Function CAD Architect", False),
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
            self.last_error = err.replace("\n", " ").replace("|", "/")[:140]


def strip_think_blocks(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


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


def _mime_for(path: Path) -> str:
    return "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"


def _pick_compact_images(images: list[Path] | None) -> list[Path]:
    if not images:
        return []
    for p in images:
        if p.is_file() and "vlm" in p.name.lower() and p.suffix.lower() in (".jpg", ".jpeg"):
            return [p]
    cand = images[0].parent / "00_contact_sheet_vlm.jpg"
    if cand.is_file():
        return [cand]
    return [p for p in images[:1] if p.is_file()]


class TransportError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 50,
    retries: int = 1,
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
            last_exc = TransportError(f"HTTP {exc.code}: {body or exc.reason}", status_code=exc.code)
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise last_exc
        except Exception as exc:
            last_exc = TransportError(str(exc), status_code=None)
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
                continue
            raise last_exc
    raise TransportError(f"HTTP failed: {last_exc}")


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
        self.dead_providers: set[str] = set()
        self._prov_stats: dict[str, dict[str, int]] = {
            p: {"ok": 0, "consec_hard_err": 0, "consec_429": 0} for p in self.keys
        }
        self._pool_lock = threading.Lock()
        self.roster: list[AgentSlot] = []
        self.discovery_notes: dict[str, str] = {}

    def _discover_google(self, key: str) -> tuple[list[str], list[str], str]:
        data = http_json(f"https://generativelanguage.googleapis.com/v1beta/models?key={key}", timeout=25, retries=1)
        valid: list[str] = []
        bad = (
            "embedding", "aqa", "imagen", "veo", "tts", "audio", "robotics", "customtools",
            "thinking-exp", "image", "computer-use", "deep-research", "learnlm", "live", "transcribe",
            "gemini-2.5-flash-lite", "pro-preview",
        )
        for m in (data.get("models") or []):
            methods = m.get("supportedGenerationMethods") or []
            short = str(m.get("name") or "").replace("models/", "")
            if "generateContent" in methods and "gemini" in short.lower():
                if not any(b in short.lower() for b in bad):
                    valid.append(short)
        prefs = (
            "gemini-flash-lite-latest", "gemini-2.5-flash", "gemini-3-flash",
            "gemini-flash-latest", "gemini-2.0-flash", "gemini-2.5-pro",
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
        prefs = ("llama-3.3-70b", "gpt-oss-120b", "qwen", "llama-4", "gpt-oss-20b", "llama-3.1")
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
        bad = (
            "embed", "audio", "tts", "whisper", "guard", "safeguard", "flux", "sdxl",
            "rerank", "moderation", "image-gen", "prime-intellect", "recursive/flint", "particle-1",
        )
        for m in (data.get("data") or []):
            mid = str(m.get("id") or "")
            low = mid.lower()
            if not mid.endswith(":free") or any(b in low for b in bad):
                continue
            arch = m.get("architecture") or {}
            in_mods = arch.get("input_modalities") or []
            out_mods = arch.get("output_modalities") or []
            if out_mods and "text" not in out_mods:
                continue
            if "image" in in_mods or "vl" in low or "vision" in low or "gemini" in low or "gemma-4" in low:
                vis.append(mid)
            txt.append(mid)
        prefs_vis = ("nemotron-3.5-super-vl", "gemma", "qwen", "llama", "mistral")
        prefs_txt = ("nemotron-3-ultra", "nemotron-3.5-super", "gemma", "qwen", "llama", "mistral")
        vis.sort(key=lambda x: (1 if ("reasoning" in x.lower() or "omni" in x.lower()) else 0, next((i for i, p in enumerate(prefs_vis) if p in x.lower()), 99)))
        txt.sort(key=lambda x: (1 if ("reasoning" in x.lower() or "omni" in x.lower()) else 0, next((i for i, p in enumerate(prefs_txt) if p in x.lower()), 99)))
        return vis[:8], txt[:14], f"OK (vision={len(vis[:8])}, text={len(txt[:14])})"

    def _discover_nvidia(self, key: str) -> tuple[list[str], list[str], str]:
        data = http_json("https://integrate.api.nvidia.com/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=30, retries=1)
        raw_items = data if isinstance(data, list) else (data.get("data") or data.get("models") or [] if isinstance(data, dict) else [])
        vis, txt, fallback_txt = [], [], []
        bad = (
            "embed", "rerank", "bge", "clip", "sdxl", "flux", "audio", "parakeet", "canary",
            "parse", "reward", "guard", "shield", "cosmos", "deplot", "paligemma", "ocr",
            "whisper", "tts", "speech", "diffusion", "safety", "translate", "retriever",
            "video", "image", "nvclip", "e5-", "arctic-embed", "stable-", "edify",
        )
        good_txt = ("qwen", "deepseek", "llama", "nemotron", "mistral", "codestral", "phi-", "gemma", "mixtral", "glm", "kimi", "gpt-oss")
        good_vis = ("llama-4", "vision", "-vl", "pixtral", "neva", "vila", "kosmos")
        for m in raw_items:
            mid = str(m.get("id") or m.get("name") or "") if isinstance(m, dict) else str(m)
            low = mid.lower()
            if not mid or any(b in low for b in bad):
                continue
            if any(v in low for v in good_vis):
                vis.append(mid)
            if any(g in low for g in good_txt):
                txt.append(mid)
            else:
                fallback_txt.append(mid)
        if not txt and fallback_txt:
            txt = fallback_txt
        prefs = ("llama-3.3", "qwen2.5-coder", "deepseek-v3", "mistral", "qwen", "nemotron", "llama-4", "llama-3.1")
        txt.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        vis.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        return vis[:6], txt[:12], f"OK (raw={len(raw_items)}, vision={len(vis[:6])}, text={len(txt[:12])})"

    def _discover_cohere(self, key: str) -> tuple[list[str], list[str], str]:
        data = http_json("https://api.cohere.com/v1/models?endpoint=chat", headers={"Authorization": f"Bearer {key}"}, timeout=25, retries=1)
        vis, txt = [], []
        for m in (data.get("models") or []):
            mid = str(m.get("name") or "")
            low = mid.lower()
            if not mid or "nightly" in low or "translate" in low:
                continue
            if "command" in low or "c4ai" in low:
                if "vision" in low:
                    vis.append(mid)
                else:
                    txt.append(mid)
        prefs = ("command-a-03", "command-r-plus", "command-r", "command-a-reasoning", "command-a-plus")
        txt.sort(key=lambda x: next((i for i, p in enumerate(prefs) if p in x.lower()), 99))
        vis.sort(key=lambda x: 0 if "command-a-vision" in x.lower() else 1)
        return vis[:3], txt[:6], f"OK (vision={len(vis[:3])}, text={len(txt[:6])})"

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
                    v_list, t_list, note = fut.result()
                    per_prov_vis[prov] = v_list
                    per_prov_txt[prov] = t_list
                    self.discovery_notes[prov] = note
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

        self.vision_pool = interleave(per_prov_vis, ["cohere", "google", "openrouter", "nvidia", "groq"])
        self.text_pool = interleave(per_prov_txt, ["cohere", "groq", "google", "openrouter", "nvidia"])
        self.used_models.clear()
        self.dead_models.clear()
        self.dead_providers.clear()
        self._prov_stats = {p: {"ok": 0, "consec_hard_err": 0, "consec_429": 0} for p in self.keys}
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

    def _record_provider_ok(self, prov: str) -> None:
        with self._pool_lock:
            st = self._prov_stats.setdefault(prov, {"ok": 0, "consec_hard_err": 0, "consec_429": 0})
            st["ok"] += 1
            st["consec_hard_err"] = 0
            st["consec_429"] = 0

    def _record_provider_fail(self, prov: str, is_transport: bool, fatal_http: bool, status_code: int | None) -> bool:
        with self._pool_lock:
            st = self._prov_stats.setdefault(prov, {"ok": 0, "consec_hard_err": 0, "consec_429": 0})
            if fatal_http:
                if prov not in self.dead_providers:
                    self.dead_providers.add(prov)
                    print(f"  [CIRCUIT-BREAKER] Provider '{prov}' disabled (HTTP {status_code})", flush=True)
                return True
            if is_transport and status_code == 429:
                st["consec_429"] += 1
                if st["ok"] == 0 and st["consec_429"] >= 8:
                    if prov not in self.dead_providers:
                        self.dead_providers.add(prov)
                        print(f"  [CIRCUIT-BREAKER] Provider '{prov}' disabled (8 consecutive 429s, 0 successes)", flush=True)
                    return True
                return False
            if is_transport and status_code != 404:
                st["consec_hard_err"] += 1
                if st["ok"] == 0 and st["consec_hard_err"] >= 4:
                    if prov not in self.dead_providers:
                        self.dead_providers.add(prov)
                        print(f"  [CIRCUIT-BREAKER] Provider '{prov}' disabled (4 consecutive hard failures, 0 successes)", flush=True)
                    return True
            return False

    def _hot_swap_slot(self, slot: AgentSlot) -> bool:
        with self._pool_lock:
            old_pair = (slot.provider, slot.model)
            self.dead_models.add(old_pair)
            pool = self.vision_pool if slot.needs_vision else self.text_pool
            for prefer_other in (True, False):
                for prov, mod in pool:
                    if prov in self.dead_providers:
                        continue
                    if prefer_other and prov == old_pair[0]:
                        continue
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

    def _call_provider_once(
        self,
        prov: str,
        mod: str,
        prompt: str,
        images: list[Path] | None,
        expect_json: bool,
        max_tokens: int,
        timeout_s: int,
    ) -> str:
        key = self.keys[prov]
        compact_imgs = _pick_compact_images(images)

        if prov == "google":
            parts: list[dict[str, Any]] = [{"text": prompt}]
            for ip in compact_imgs:
                parts.append({
                    "inline_data": {
                        "mime_type": _mime_for(ip),
                        "data": base64.b64encode(ip.read_bytes()).decode("ascii"),
                    }
                })
            eff_max = max_tokens if ("2.5" in mod or "gemini-3" in mod or "latest" in mod) else min(max_tokens, 8192)
            gen_cfg: dict[str, Any] = {"temperature": 0.25, "maxOutputTokens": eff_max}
            if expect_json:
                gen_cfg["responseMimeType"] = "application/json"
            resp = http_json(
                f"https://generativelanguage.googleapis.com/v1beta/models/{mod}:generateContent?key={key}",
                payload={"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg},
                timeout=timeout_s,
                retries=1,
            )
            cands = resp.get("candidates") or []
            if not cands:
                raise RuntimeError(f"Empty Gemini response: {str(resp)[:200]}")
            resp_parts = cands[0].get("content", {}).get("parts") or []
            clean_texts = [p.get("text", "") for p in resp_parts if "text" in p and not p.get("thought", False)]
            if not clean_texts:
                clean_texts = [p.get("text", "") for p in resp_parts if "text" in p]
            return "\n".join(clean_texts).strip()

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
            if compact_imgs:
                content: Any = [{"type": "text", "text": prompt}]
                for ip in compact_imgs:
                    b64 = base64.b64encode(ip.read_bytes()).decode("ascii")
                    content.append({"type": "image_url", "image_url": {"url": f"data:{_mime_for(ip)};base64,{b64}"}})
            else:
                content = prompt
            if prov == "groq":
                eff_max = min(max_tokens, 8192) if "llama-3.1-8b" in mod.lower() else min(max_tokens, 16384)
            else:
                eff_max = min(max_tokens, 8192)
            payload: dict[str, Any] = {
                "model": mod,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.25,
                "max_tokens": eff_max,
            }
            resp = http_json(url_map[prov], payload=payload, headers=hdrs, timeout=timeout_s, retries=1)
            choices = resp.get("choices") or []
            if not choices:
                raise RuntimeError(f"Empty choices in {prov} response")
            msg = (choices[0].get("message") or {}).get("content")
            if msg is None:
                raise RuntimeError("Model returned null content (exhausted tokens in reasoning)")
            if isinstance(msg, list):
                return "\n".join(
                    str(b.get("text", ""))
                    for b in msg
                    if isinstance(b, dict) and b.get("type") != "thinking" and "text" in b
                ).strip()
            return str(msg).strip()

        if prov == "cohere":
            if compact_imgs:
                cohere_content: Any = [{"type": "text", "text": prompt}]
                for ip in compact_imgs:
                    b64 = base64.b64encode(ip.read_bytes()).decode("ascii")
                    cohere_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{_mime_for(ip)};base64,{b64}"},
                    })
            else:
                cohere_content = prompt
            resp = http_json(
                "https://api.cohere.com/v2/chat",
                payload={
                    "model": mod,
                    "messages": [{"role": "user", "content": cohere_content}],
                    "temperature": 0.2,
                    "max_tokens": min(max_tokens, 8192),
                },
                headers={"Authorization": f"Bearer {key}"},
                timeout=timeout_s,
                retries=1,
            )
            blocks = (resp.get("message") or {}).get("content") or []
            if isinstance(blocks, list):
                clean_blocks = [
                    str(b.get("text", ""))
                    for b in blocks
                    if isinstance(b, dict) and b.get("type") != "thinking" and "text" in b
                ]
                return "\n".join(clean_blocks).strip()
            return str(blocks).strip()

        raise RuntimeError(f"Unknown provider: {prov}")

    def _call_single(
        self,
        slot: AgentSlot,
        prompt: str,
        images_by_provider: dict[str, list[Path]] | None = None,
        expect_json: bool = False,
        max_tokens: int = 4096,
        stagger_s: float = 0.0,
    ) -> str:
        if stagger_s > 0.0:
            time.sleep(stagger_s)

        is_surgical_coder = slot.slot_id == "A06"
        timeout_s = 110 if (is_surgical_coder or max_tokens > 4096) else 50
        max_fail_swaps = 1 if slot.squad == "Squad-2-Coders" else 2
        fail_swaps = 0
        last_exc: Exception | None = None

        while True:
            if slot.provider in self.dead_providers:
                if not self._hot_swap_slot(slot):
                    msg = f"Provider '{slot.provider}' circuit-broken & reserve exhausted"
                    slot.record_err(msg)
                    raise RuntimeError(msg)

            prov, mod = slot.provider, slot.model
            t0 = time.time()
            imgs = None
            if slot.needs_vision and images_by_provider:
                imgs = images_by_provider.get(prov) or images_by_provider.get("default")

            try:
                text = self._call_provider_once(prov, mod, prompt, imgs, expect_json, max_tokens, timeout_s)
                if not text or not strip_think_blocks(text):
                    raise RuntimeError("Empty answer after stripping reasoning trace")
                if expect_json:
                    extract_json_object(text)
                self._record_provider_ok(prov)
                slot.record_ok(time.time() - t0)
                return text
            except Exception as exc:
                last_exc = exc
                is_transport = isinstance(exc, TransportError)
                sc = exc.status_code if isinstance(exc, TransportError) else None
                fatal_http = sc in (401, 402, 403)
                self._record_provider_fail(prov, is_transport=is_transport, fatal_http=fatal_http, status_code=sc)
                slot.record_err(str(exc))
                if fail_swaps < max_fail_swaps and self._hot_swap_slot(slot):
                    fail_swaps += 1
                    continue
                raise RuntimeError(f"Slot {slot.slot_id} ({prov}/{mod}) failed: {last_exc}") from last_exc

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
                ex.submit(
                    self._call_single,
                    ag,
                    prompt_builder(ag),
                    images_by_provider,
                    expect_json,
                    max_tokens,
                    idx * 0.6,
                ): ag
                for idx, ag in enumerate(agents)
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
            f"- **Disabled Providers (Circuit Breaker):** `{sorted(self.dead_providers)}`",
            "",
            "| Slot | Squad | Provider | Model | OK/Err (Swaps) | Latency | Status | Last Error |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for a in self.roster:
            avg_t = f"{(a.total_latency_s / a.calls_ok):.1f}s" if a.calls_ok else "-"
            status = "LIVE_OK" if a.calls_ok > 0 else ("ERROR" if a.calls_err > 0 else ("ASSIGNED_IDLE" if a.active else "UNASSIGNED"))
            err_col = a.last_error[:70] if (a.calls_ok == 0 and a.last_error) else "-"
            lines.append(
                f"| `{a.slot_id}` | `{a.squad}` | `{a.provider}` | `{a.model}` | `{a.calls_ok}/{a.calls_err} ({a.swaps})` | {avg_t} | `{status}` | {err_col} |"
            )
        return lines
