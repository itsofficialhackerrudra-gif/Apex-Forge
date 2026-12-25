#!/usr/bin/env python3
"""Smart multi-provider router for Apex-Forge 3D Asset Factory.

Stdlib only (Python 3.9+). Reads config/agents.json, handles retries,
automatic fallback chains, commercial-safe filtering, FLUX generation,
and vision inspection.
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

USER_AGENT = "apex-forge-router/1.1"
NON_COMMERCIAL_IDS = {9, 10, 14}
VISION_CAPABLE_IDS = {2, 7, 9, 13}
SECRET_VARS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "CLOUDFLARE_API_TOKEN",
    "NVIDIA_API_KEY",
    "OPENROUTER_API_KEY",
    "COHERE_API_KEY",
    "KAGGLE_API_TOKEN",
    "KAGGLE_API_KEY",
    "KAGGLE_KEY",
    "HF_TOKEN",
)


class RouterError(Exception):
    """Raised when an agent call or full fallback chain fails."""


def scrub(text: str) -> str:
    for name in SECRET_VARS:
        secret = os.environ.get(name, "").strip()
        if len(secret) >= 8:
            text = text.replace(secret, "***")
    return text


def get_env(name: str) -> str:
    val = os.environ.get(name, "").strip()
    if not val and name == "GOOGLE_API_KEY":
        val = os.environ.get("GEMINI_API_KEY", "").strip()
    if not val:
        raise RouterError(f"missing environment variable: {name}")
    return val


def detect_image_format(data: bytes) -> tuple[str, str]:
    """Return (extension, mime_type) from image magic bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png", "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return ".jpg", "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp", "image/webp"
    return ".png", "image/png"


def parse_json_response(text: str) -> Any:
    """Extract JSON cleanly even if wrapped in markdown fences or <think> tags."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                return obj
            except json.JSONDecodeError:
                continue
    raise RouterError(f"model did not return valid JSON: {cleaned[:240]}")


class AgentRouter:
    def __init__(
        self,
        config_path: Path | None = None,
        commercial_safe: bool = True,
        timeout: int = 120,
    ) -> None:
        self.config_path = self._resolve_config(config_path)
        self.commercial_safe = commercial_safe
        self.timeout = timeout
        raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.agents: dict[int, dict[str, Any]] = {int(a["id"]): a for a in raw["agents"]}

    @staticmethod
    def _resolve_config(explicit: Path | None) -> Path:
        if explicit is not None:
            return explicit
        here = Path(__file__).resolve().parent
        for cand in (
            here.parent / "config" / "agents.json",
            Path.cwd() / "config" / "agents.json",
        ):
            if cand.is_file():
                return cand
        raise RouterError("config/agents.json not found")

    def _http_raw(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None,
    ) -> tuple[int, dict[str, str], bytes]:
        req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **headers}
        for attempt in (1, 2, 3):
            req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status = resp.status
                    rheaders = {k.lower(): v for k, v in resp.headers.items()}
                    raw = resp.read()
                    if status != 200:
                        raise RouterError(f"HTTP {status}")
                    return status, rheaders, raw
            except urllib.error.HTTPError as exc:
                if attempt < 3 and (exc.code >= 500 or exc.code == 429):
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    wait_s = min(3.0 * attempt, 12.0)
                    if retry_after:
                        try:
                            wait_s = min(max(float(retry_after), 1.0), 15.0)
                        except ValueError:
                            pass
                    time.sleep(wait_s)
                    continue
                detail = exc.read().decode("utf-8", "replace")
                raise RouterError(scrub(f"HTTP {exc.code}: {' '.join(detail.split())[:220]}")) from None
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                if attempt < 3:
                    time.sleep(2.5 * attempt)
                    continue
                raise RouterError(scrub(f"network error: {exc}")) from None
        raise RouterError("request failed after retries")

    def _post_json(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        merged = {**headers, "Content-Type": "application/json"}
        _, _, raw = self._http_raw("POST", url, merged, json.dumps(payload).encode("utf-8"))
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RouterError("invalid JSON from provider") from None

    def _build_chain(self, start_id: int, extra_fallbacks: list[int]) -> list[int]:
        chain: list[int] = []
        queue = [start_id]
        while queue:
            aid = queue.pop(0)
            if aid in chain or aid not in self.agents:
                continue
            chain.append(aid)
            for fb in self.agents[aid].get("fallback", []):
                if int(fb) not in chain:
                    queue.append(int(fb))
        for fb in extra_fallbacks:
            if fb not in chain and fb in self.agents:
                chain.append(fb)
        if self.commercial_safe:
            chain = [aid for aid in chain if aid not in NON_COMMERCIAL_IDS]
        return chain

    def _invoke_text_single(
        self,
        agent: dict[str, Any],
        system_prompt: str,
        user_prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        provider = agent["provider"]
        model = agent["model"]

        if provider == "google":
            url = agent["endpoint"].replace("{model}", model)
            combined = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
            payload = {
                "contents": [{"parts": [{"text": combined}]}],
                "generationConfig": {
                    "maxOutputTokens": max_tokens,
                    "temperature": temperature,
                },
            }
            data = self._post_json(url, {"x-goog-api-key": get_env("GOOGLE_API_KEY")}, payload)
            cands = data.get("candidates") or []
            if not cands:
                raise RouterError("google returned no candidates")
            parts = (cands[0].get("content") or {}).get("parts") or []
            non_thought = [
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and p.get("text") and not p.get("thought")
            ]
            texts = non_thought or [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
            out = "\n".join(texts).strip()
            if not out:
                raise RouterError("google returned empty text")
            return out

        if provider in ("groq", "nvidia", "openrouter"):
            key_map = {
                "groq": "GROQ_API_KEY",
                "nvidia": "NVIDIA_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
            }
            token_field = "max_completion_tokens" if provider == "groq" else "max_tokens"
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            payload = {
                "model": model,
                "messages": messages,
                token_field: max_tokens,
                "temperature": temperature,
                "stream": False,
                **agent.get("extra_body", {}),
            }
            headers = {"Authorization": f"Bearer {get_env(key_map[provider])}"}
            if provider == "openrouter":
                headers["HTTP-Referer"] = "https://github.com/itsofficialhackerrudra-gif/Apex-Forge"
                headers["X-Title"] = "Apex-Forge 3D Asset Factory"
            data = self._post_json(agent["endpoint"], headers, payload)
            if data.get("error"):
                raise RouterError(scrub(f"API error: {json.dumps(data['error'])[:200]}"))
            choices = data.get("choices") or []
            if not choices:
                raise RouterError("no choices returned")
            content = ((choices[0].get("message") or {}).get("content") or "").strip()
            if not content:
                raise RouterError("empty content returned")
            return content

        if provider == "cohere":
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            payload = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            data = self._post_json(
                agent["endpoint"],
                {"Authorization": f"Bearer {get_env('COHERE_API_KEY')}"},
                payload,
            )
            content_items = (data.get("message") or {}).get("content") or []
            texts = [c.get("text", "") for c in content_items if isinstance(c, dict) and c.get("text")]
            out = "\n".join(texts).strip()
            if not out:
                raise RouterError("cohere returned empty message")
            return out

        raise RouterError(f"unsupported text provider: {provider}")

    def call_text(
        self,
        agent_id: int,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1500,
        temperature: float = 0.4,
    ) -> tuple[str, dict[str, Any]]:
        chain = self._build_chain(agent_id, extra_fallbacks=[2, 5, 3, 11])
        errors: list[str] = []
        for aid in chain:
            agent = self.agents[aid]
            if agent["kind"] not in ("google_generate", "openai_chat", "cohere_chat"):
                continue
            try:
                text = self._invoke_text_single(agent, system_prompt, user_prompt, max_tokens, temperature)
                return text, {"agent_id": aid, "name": agent["name"], "model": agent["model"]}
            except RouterError as exc:
                errors.append(f"#{aid}({agent['model']}): {exc}")
                time.sleep(1.0)
        raise RouterError("all text agents failed: " + " | ".join(errors))

    def call_json(
        self,
        agent_id: int,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.25,
    ) -> tuple[Any, dict[str, Any]]:
        strict_sys = (
            system_prompt.strip()
            + "\nReturn ONLY valid JSON. Do not include markdown fences, comments, or extra prose."
        )
        chain = self._build_chain(agent_id, extra_fallbacks=[2, 5, 3, 11])
        errors: list[str] = []
        for aid in chain:
            agent = self.agents[aid]
            if agent["kind"] not in ("google_generate", "openai_chat", "cohere_chat"):
                continue
            try:
                text = self._invoke_text_single(agent, strict_sys, user_prompt, max_tokens, temperature)
                parsed = parse_json_response(text)
                return parsed, {"agent_id": aid, "name": agent["name"], "model": agent["model"]}
            except RouterError as exc:
                errors.append(f"#{aid}({agent['model']}): {exc}")
                time.sleep(1.0)
        raise RouterError("all JSON agents failed: " + " | ".join(errors))

    def call_vision_json(
        self,
        agent_id: int,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        max_tokens: int = 800,
    ) -> tuple[Any, dict[str, Any]]:
        b64 = base64.b64encode(image_bytes).decode("ascii")
        strict_prompt = (
            prompt.strip()
            + "\nReturn ONLY valid JSON with no markdown fences or extra text."
        )
        raw_chain = self._build_chain(agent_id, extra_fallbacks=[7, 13, 2])
        chain = [aid for aid in raw_chain if aid in VISION_CAPABLE_IDS]
        errors: list[str] = []
        for aid in chain:
            agent = self.agents[aid]
            provider = agent["provider"]
            model = agent["model"]
            try:
                if provider == "google":
                    url = agent["endpoint"].replace("{model}", model)
                    payload = {
                        "contents": [
                            {
                                "parts": [
                                    {"text": strict_prompt},
                                    {"inline_data": {"mime_type": mime_type, "data": b64}},
                                ]
                            }
                        ],
                        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": 0.1},
                    }
                    data = self._post_json(url, {"x-goog-api-key": get_env("GOOGLE_API_KEY")}, payload)
                    cands = data.get("candidates") or []
                    if not cands:
                        raise RouterError("no vision candidates")
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    non_thought = [
                        p.get("text", "")
                        for p in parts
                        if isinstance(p, dict) and p.get("text") and not p.get("thought")
                    ]
                    texts = non_thought or [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("text")]
                    text = "\n".join(texts).strip()
                    if not text:
                        raise RouterError("empty google vision text")
                elif provider in ("openrouter", "nvidia"):
                    key_name = "OPENROUTER_API_KEY" if provider == "openrouter" else "NVIDIA_API_KEY"
                    payload = {
                        "model": model,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": strict_prompt},
                                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                                ],
                            }
                        ],
                        "max_tokens": max_tokens,
                        "temperature": 0.1,
                        "stream": False,
                    }
                    headers = {"Authorization": f"Bearer {get_env(key_name)}"}
                    if provider == "openrouter":
                        headers["HTTP-Referer"] = "https://github.com/itsofficialhackerrudra-gif/Apex-Forge"
                        headers["X-Title"] = "Apex-Forge Vision Gate"
                    data = self._post_json(agent["endpoint"], headers, payload)
                    if data.get("error"):
                        raise RouterError(scrub(json.dumps(data["error"])[:200]))
                    choices = data.get("choices") or []
                    if not choices:
                        raise RouterError("no vision choices")
                    text = ((choices[0].get("message") or {}).get("content") or "").strip()
                    if not text:
                        raise RouterError("empty vision content")
                else:
                    continue

                parsed = parse_json_response(text)
                return parsed, {"agent_id": aid, "name": agent["name"], "model": model}
            except RouterError as exc:
                errors.append(f"#{aid}({model}): {exc}")
                time.sleep(1.0)
        raise RouterError("all vision agents failed: " + " | ".join(errors))

    def call_flux(
        self,
        prompt: str,
        width: int = 1024,
        height: int = 1024,
        agent_id: int = 6,
    ) -> tuple[bytes, str, str, dict[str, Any]]:
        agent = self.agents[agent_id]
        url = (
            agent["endpoint"]
            .replace("{account_id}", get_env("CLOUDFLARE_ACCOUNT_ID"))
            .replace("{model}", agent["model"])
        )
        boundary = f"----apexforge{uuid.uuid4().hex}"
        fields = {
            "prompt": prompt,
            "width": str(width),
            "height": str(height),
        }
        body = (
            "".join(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
                for k, v in fields.items()
            )
            + f"--{boundary}--\r\n"
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {get_env('CLOUDFLARE_API_TOKEN')}",
            "Accept": "*/*",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        }
        _, rheaders, raw = self._http_raw("POST", url, headers, body)
        ctype = rheaders.get("content-type", "").lower()

        if ctype.startswith("image/"):
            img_bytes = raw
        else:
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise RouterError(f"unexpected FLUX content-type: {ctype}") from None
            if not data.get("success", False):
                raise RouterError(scrub(f"Cloudflare FLUX error: {json.dumps(data.get('errors'))[:220]}"))
            b64_img = (data.get("result") or {}).get("image")
            if not b64_img:
                raise RouterError("FLUX returned no image data")
            img_bytes = base64.b64decode(b64_img)

        if len(img_bytes) < 1000:
            raise RouterError(f"FLUX image suspiciously small ({len(img_bytes)} bytes)")
        ext, mime = detect_image_format(img_bytes)
        return img_bytes, ext, mime, {"agent_id": agent_id, "name": agent["name"], "model": agent["model"]}
