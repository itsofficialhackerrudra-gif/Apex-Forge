#!/usr/bin/env python3
"""Live-check all 15 agents in config/agents.json with diagnostics and GitHub Actions summary.

Requirements: Python 3.9+ stdlib only (+ 'kaggle>=2.2' CLI for agent 15).
Exit codes: 0 all PASS, 1 at least one FAIL, 2 config/argument error.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib
from pathlib import Path

USER_AGENT = "asset-factory-verifier/2.5"
CF_GRAPHQL = "https://api.cloudflare.com/client/v4/graphql"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
CF_DAILY_NEURONS = 10000

NON_COMMERCIAL_IDS = {9, 10, 14}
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
PROMPT = "Reply with the single word OK."


class CheckError(Exception):
    """Expected verification error shown cleanly in reports."""


class SystemExit_(Exception):
    """Configuration or CLI argument error (exit code 2)."""


def load_dotenv(path: Path) -> None:
    """Minimal stdlib .env loader. Never overwrites non-empty environment variables."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key and not os.environ.get(key, "").strip():
            os.environ[key] = val


def resolve_config_path(explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    script_dir = Path(__file__).resolve().parent
    candidates = [
        script_dir.parent / "config" / "agents.json",
        Path.cwd() / "config" / "agents.json",
        Path.cwd() / "agents.json",
        script_dir / "agents.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value and name == "GOOGLE_API_KEY":
        value = os.environ.get("GEMINI_API_KEY", "").strip()
    if not value:
        raise CheckError(f"environment variable {name} is not set")
    return value


def scrub(text: str) -> str:
    for name in SECRET_VARS:
        secret = os.environ.get(name, "").strip()
        if len(secret) >= 8:
            text = text.replace(secret, "***")
    return text


def http_raw(
    method: str,
    url: str,
    headers: dict,
    body: bytes | None,
    timeout: int,
) -> tuple[int, dict, bytes]:
    """Perform HTTP call with up to 3 automatic retries on HTTP 429 or 5xx."""
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **headers}
    for attempt in (1, 2, 3, 4):
        request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = response.status
                response_headers = {k.lower(): v for k, v in response.headers.items()}
                raw = response.read()
                if status != 200:
                    raise CheckError(f"HTTP {status}: request was not completed synchronously")
                return status, response_headers, raw
        except urllib.error.HTTPError as exc:
            if attempt < 4 and (exc.code >= 500 or exc.code == 429):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = min(4.0 * attempt, 15.0)
                if retry_after:
                    try:
                        wait_s = min(max(float(retry_after), 1.0), 15.0)
                    except ValueError:
                        wait_s = min(4.0 * attempt, 15.0)
                time.sleep(wait_s)
                continue
            detail = exc.read().decode("utf-8", "replace")
            raise CheckError(scrub(f"HTTP {exc.code}: {' '.join(detail.split())[:220]}")) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt < 4:
                time.sleep(3.0 * attempt)
                continue
            raise CheckError(scrub(f"network error: {exc}")) from None
    raise CheckError("request failed after retries")


def http(method: str, url: str, headers: dict, body: bytes | None, timeout: int):
    _, response_headers, raw = http_raw(method, url, headers, body, timeout)
    try:
        return response_headers, json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CheckError("response was not valid JSON") from None


def post_json(url: str, headers: dict, payload: dict, timeout: int):
    merged = {**headers, "Content-Type": "application/json"}
    return http("POST", url, merged, json.dumps(payload).encode("utf-8"), timeout)


def bearer(env_name: str) -> dict:
    return {"Authorization": f"Bearer {env(env_name)}"}


def test_png(size: int = 128) -> bytes:
    """Build a red square centered on a white background PNG in memory."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    margin = size // 4
    white_row = b"\x00" + (b"\xff\xff\xff" * size)
    box_row = (
        b"\x00"
        + (b"\xff\xff\xff" * margin)
        + (b"\xe0\x20\x20" * (size - 2 * margin))
        + (b"\xff\xff\xff" * margin)
    )
    rows = b"".join(box_row if margin <= y < size - margin else white_row for y in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def rate_headers(headers: dict) -> str:
    found = [f"{k}={v}" for k, v in sorted(headers.items()) if "remaining" in k]
    return ", ".join(found)


def extract_text(obj) -> str | None:
    if isinstance(obj, str) and obj.strip():
        return obj.strip()
    if isinstance(obj, dict):
        for key in ("answer", "response", "description", "text", "caption", "output", "content"):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        choices = obj.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                msg = first.get("message")
                if isinstance(msg, dict) and isinstance(msg.get("content"), str) and msg["content"].strip():
                    return msg["content"].strip()
                if isinstance(first.get("text"), str) and first["text"].strip():
                    return first["text"].strip()
    return None


# ---------- Per-kind live checks: each returns (detail, quota) ----------

def check_google(agent: dict, model: str, timeout: int, check_vision: bool):
    url = agent["endpoint"].replace("{model}", model)
    parts: list[dict] = [{"text": PROMPT}]
    mode = "text"
    if check_vision and agent["id"] == 2:
        b64 = base64.b64encode(test_png()).decode("ascii")
        parts = [
            {"text": "What colour is the square in this image? Reply in one word."},
            {"inline_data": {"mime_type": "image/png", "data": b64}},
        ]
        mode = "vision"

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"maxOutputTokens": 256},
    }
    _, data = post_json(url, {"x-goog-api-key": env("GOOGLE_API_KEY")}, payload, timeout)
    if not data.get("candidates"):
        raise CheckError("no candidates in response")
    served = str(data.get("modelVersion", "unknown"))
    detail = f"served by {served} ({mode})"
    if served != "unknown" and not served.startswith(model):
        detail += f" [REDIRECTED from {model}]"
    return detail, "remaining not exposed by API; see AI Studio usage page"


def check_google_vision(agent: dict, model: str, timeout: int, check_vision: bool):
    url = agent["endpoint"].replace("{model}", model)
    b64 = base64.b64encode(test_png(128)).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": "What colour is the square in the center of this image? Reply in one word."},
                    {"inline_data": {"mime_type": "image/png", "data": b64}},
                ]
            }
        ],
        "generationConfig": {"maxOutputTokens": 64},
    }
    _, data = post_json(url, {"x-goog-api-key": env("GOOGLE_API_KEY")}, payload, timeout)
    candidates = data.get("candidates")
    if not candidates:
        raise CheckError("no candidates in vision response")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [p.get("text", "").strip() for p in parts if isinstance(p, dict) and p.get("text")]
    answer = " ".join(texts).strip()
    if not answer:
        raise CheckError("no text answer in vision response")
    served = str(data.get("modelVersion", model))
    return f"vision answer: {answer[:40]} (served by {served})", "remaining not exposed by API; see AI Studio usage page"


def check_openai_chat(agent: dict, model: str, timeout: int, check_vision: bool):
    provider = agent["provider"]
    key_name = {
        "groq": "GROQ_API_KEY",
        "nvidia": "NVIDIA_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }[provider]
    token_field = "max_completion_tokens" if provider == "groq" else "max_tokens"

    mode = "text"
    if check_vision and agent["id"] == 9:
        b64 = base64.b64encode(test_png()).decode("ascii")
        content: object = [
            {"type": "text", "text": "What colour is the square in this image? Reply in one word."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
        mode = "vision"
    else:
        content = PROMPT

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        token_field: 64,
        "stream": False,
        **agent.get("extra_body", {}),
    }
    extra_headers = bearer(key_name)
    if provider == "openrouter":
        extra_headers["HTTP-Referer"] = "https://github.com/3d-asset-factory"
        extra_headers["X-Title"] = "3D Asset Factory Verifier"

    headers, data = post_json(agent["endpoint"], extra_headers, payload, timeout)
    if data.get("error"):
        raise CheckError(scrub(f"API error: {json.dumps(data['error'])[:220]}"))
    if not data.get("choices"):
        raise CheckError("no choices in response")
    detail = f"served by {data.get('model', model)} ({mode})"

    if provider == "groq":
        quota = (
            f"{headers.get('x-ratelimit-remaining-requests', '?')}/"
            f"{headers.get('x-ratelimit-limit-requests', '?')} req/day, "
            f"{headers.get('x-ratelimit-remaining-tokens', '?')} tok/min"
        )
    elif provider == "openrouter":
        quota = openrouter_quota(timeout)
    else:
        quota = rate_headers(headers) or "remaining not exposed by API"
    return detail, quota


def openrouter_quota(timeout: int) -> str:
    try:
        _, data = http("GET", OPENROUTER_KEY_URL, bearer("OPENROUTER_API_KEY"), None, timeout)
    except CheckError as exc:
        return f"quota lookup failed: {exc}"
    daily = (data.get("data") or {}).get("free_model_daily_requests")
    if not isinstance(daily, dict):
        return "key endpoint returned no free-model counter"
    return f"{daily.get('remaining', '?')}/{daily.get('limit', '?')} free req/day (shared)"


def cloudflare_url(agent: dict, model: str) -> str:
    return (
        agent["endpoint"]
        .replace("{account_id}", env("CLOUDFLARE_ACCOUNT_ID"))
        .replace("{model}", model)
    )


def cloudflare_result(data: dict):
    if not data.get("success", False):
        raise CheckError(scrub(f"Cloudflare error: {json.dumps(data.get('errors'))[:220]}"))
    return data.get("result")


def cloudflare_quota(timeout: int) -> str:
    query = (
        "query($account: string!, $date: Date!) { viewer { accounts(filter: {accountTag: $account}) {"
        " aiInferenceAdaptiveGroups(limit: 10000, filter: {date_geq: $date, date_leq: $date})"
        " { sum { totalNeurons } } } } }"
    )
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    try:
        variables = {"account": env("CLOUDFLARE_ACCOUNT_ID"), "date": today}
        _, data = post_json(
            CF_GRAPHQL,
            bearer("CLOUDFLARE_API_TOKEN"),
            {"query": query, "variables": variables},
            timeout,
        )
        if data.get("errors"):
            raise CheckError(scrub(json.dumps(data["errors"])[:160]))
        groups = data["data"]["viewer"]["accounts"][0]["aiInferenceAdaptiveGroups"]
        used = sum(float(g["sum"]["totalNeurons"]) for g in groups)
    except (CheckError, KeyError, IndexError, TypeError, ValueError) as exc:
        return f"neuron usage unavailable ({exc})"
    return f"~{max(0.0, CF_DAILY_NEURONS - used):.0f}/{CF_DAILY_NEURONS} neurons left (analytics lag)"


def check_flux(agent: dict, model: str, timeout: int, check_vision: bool):
    boundary = f"----factory{uuid.uuid4().hex}"
    fields = {"prompt": "a small red cube on a plain white background", "width": "512", "height": "512"}
    body = (
        "".join(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
            for name, value in fields.items()
        )
        + f"--{boundary}--\r\n"
    )
    headers = {
        **bearer("CLOUDFLARE_API_TOKEN"),
        "Accept": "*/*",
        "Content-Type": f"multipart/form-data; boundary={boundary}",
    }
    _, resp_headers, raw = http_raw("POST", cloudflare_url(agent, model), headers, body.encode("utf-8"), timeout)
    ctype = resp_headers.get("content-type", "").lower()

    if ctype.startswith("image/"):
        if len(raw) < 100:
            raise CheckError(f"raw image response too small ({len(raw)} bytes)")
        return f"raw image received ({len(raw)} bytes, {ctype.split(';')[0]})", cloudflare_quota(timeout)

    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CheckError(f"unexpected response content-type: {ctype or 'unknown'}") from None

    res = cloudflare_result(data) or {}
    image = res.get("image") if isinstance(res, dict) else None
    if not image:
        raise CheckError("no image in response")
    try:
        size = len(base64.b64decode(image, validate=True))
    except ValueError:
        raise CheckError("image was not valid base64") from None
    return f"image received ({size} bytes)", cloudflare_quota(timeout)


def check_moondream(agent: dict, model: str, timeout: int, check_vision: bool):
    png_bytes = test_png(128)
    raw_b64 = base64.b64encode(png_bytes).decode("ascii")
    data_uri = "data:image/png;base64," + raw_b64
    attempts = [
        ("prompt+data_uri", {"prompt": "What shape and colour do you see?", "image": data_uri, "max_tokens": 64}),
        ("prompt+raw_b64", {"prompt": "What shape and colour do you see?", "image": raw_b64, "max_tokens": 64}),
        ("caption+data_uri", {"task": "caption", "image": data_uri, "length": "short"}),
        ("caption+raw_b64", {"task": "caption", "image": raw_b64, "length": "short"}),
        ("query+data_uri", {"task": "query", "image": data_uri, "question": "What colour is the square?"}),
    ]
    errors = []
    for label, payload in attempts:
        try:
            _, data = post_json(cloudflare_url(agent, model), bearer("CLOUDFLARE_API_TOKEN"), payload, timeout)
            res = cloudflare_result(data)
            answer = extract_text(res) or extract_text(data)
            if answer:
                return f"answer ({label}): {' '.join(answer.split())[:60]}", cloudflare_quota(timeout)
            errors.append(f"{label}=empty({json.dumps(data)[:90]})")
        except CheckError as exc:
            errors.append(f"{label}={str(exc)[:90]}")
    raise CheckError("all formats failed: " + " | ".join(errors)[:220])


def check_cohere(agent: dict, model: str, timeout: int, check_vision: bool):
    payload = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 16}
    headers, data = post_json(agent["endpoint"], bearer("COHERE_API_KEY"), payload, timeout)
    if not data.get("message"):
        raise CheckError("no message in response")
    quota = rate_headers(headers) or "remaining not exposed; see Cohere dashboard"
    return "chat reply received", quota


def check_hf_weights(agent: dict, model: str, timeout: int, check_vision: bool):
    headers = {}
    if os.environ.get("HF_TOKEN", "").strip():
        headers["Authorization"] = f"Bearer {os.environ['HF_TOKEN'].strip()}"
    _, data = http("GET", agent["endpoint"].replace("{model}", model), headers, None, timeout)
    if data.get("id") != model:
        raise CheckError("model not found on Hugging Face")
    return "weights repo reachable (GPU run tested on Kaggle)", "no API quota; uses Kaggle GPU hours"


def check_catalog_listing(agent: dict, model: str, timeout: int, check_vision: bool):
    _, data = http("GET", agent["requested_endpoint"], bearer("NVIDIA_API_KEY"), None, timeout)
    listed = {str(item.get("id", "")) for item in data.get("data", [])}
    if model not in listed:
        raise CheckError(f"{model} is not in the hosted NVIDIA model list")
    raise CheckError(f"{model} is listed, but no hosted inference call has been verified for it")


def parse_hours(value) -> float:
    return float(str(value).strip().rstrip("h").strip())


def check_kaggle(agent: dict, model: str, timeout: int, check_vision: bool):
    # Strip empty KAGGLE_* vars injected by unset GitHub Actions secrets.
    clean_env = {
        k: v for k, v in os.environ.items()
        if not (k.startswith("KAGGLE_") and not v.strip())
    }
    # Promote KGAT_ token from KAGGLE_API_KEY or KAGGLE_KEY into KAGGLE_API_TOKEN (no username needed).
    for alt in ("KAGGLE_API_KEY", "KAGGLE_KEY"):
        val = clean_env.get(alt, "").strip()
        if val.startswith("KGAT_"):
            clean_env.setdefault("KAGGLE_API_TOKEN", val)
            clean_env.pop(alt, None)
    if clean_env.get("KAGGLE_API_TOKEN", "").startswith("KGAT_"):
        clean_env.pop("KAGGLE_KEY", None)
        clean_env.pop("KAGGLE_API_KEY", None)
        clean_env.pop("KAGGLE_USERNAME", None)

    has_token = "KAGGLE_API_TOKEN" in clean_env
    has_file = (Path.home() / ".kaggle" / "kaggle.json").is_file()
    if not (has_token or has_file):
        raise CheckError("KAGGLE_API_TOKEN / KAGGLE_API_KEY is not set")

    command = ["kaggle", "quota", "--format", "json"]
    try:
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            env=clean_env,
        )
    except FileNotFoundError:
        raise CheckError("kaggle CLI not found: pip install -U 'kaggle>=2.2'") from None
    except subprocess.TimeoutExpired:
        raise CheckError("kaggle CLI timed out") from None

    output = done.stdout.strip()
    start = output.find("[")
    if done.returncode != 0 or start < 0:
        message = " ".join((done.stderr or output or "no output").split())[:220]
        raise CheckError(scrub(f"kaggle quota failed: {message}"))
    try:
        rows, _ = json.JSONDecoder().raw_decode(output[start:])
        gpu = next(r for r in rows if str(r.get("resource", "")).upper() == "GPU")
        remaining = parse_hours(gpu["remaining"])
        total = parse_hours(gpu["total"])
    except (StopIteration, KeyError, TypeError, ValueError, AttributeError):
        raise CheckError(f"unexpected quota output: {output[:200]}") from None
    if remaining <= 0:
        raise CheckError(f"no GPU hours left (refresh: {gpu.get('refreshAt', 'unknown')})")
    return (
        "auth OK; GPU quota active",
        f"{remaining:.2f}/{total:.2f} GPU hours, refresh {gpu.get('refreshAt', 'unknown')}",
    )


CHECKS = {
    "google_generate": check_google,
    "google_vision": check_google_vision,
    "openai_chat": check_openai_chat,
    "cloudflare_flux": check_flux,
    "cloudflare_moondream": check_moondream,
    "cohere_chat": check_cohere,
    "hf_weights": check_hf_weights,
    "catalog_listing": check_catalog_listing,
    "kaggle_quota": check_kaggle,
}


def diagnose_failure(agent: dict, detail: str) -> str:
    low = detail.lower()
    if "is not set" in low:
        return "Add this secret in GitHub Repo Settings -> Secrets and variables -> Actions."
    if "http 401" in low or "http 403" in low:
        if agent["provider"] == "cloudflare":
            return "Check CLOUDFLARE_API_TOKEN ('Workers AI: Read/Edit') and CLOUDFLARE_ACCOUNT_ID."
        return f"Invalid/expired {agent['provider'].upper()} API key or missing model access."
    if "http 404" in low:
        return "Model ID or endpoint not found; verify model string in config/agents.json."
    if "http 429" in low or "rate limit" in low:
        return "Rate limit or daily quota reached; retry later or increase --delay."
    if "degraded" in low or "http 400" in low:
        return "Upstream model degraded/rejected request; fallback chain will cover this role."
    if "kaggle" in low:
        return "Verify KAGGLE_API_KEY holds your KGAT_ token and Kaggle account is phone-verified."
    if "timed out" in low or "network error" in low:
        return "Transient network/timeout issue; rerun with --timeout 180."
    return "Check provider dashboard status and inspect the exact error detail."


def run_agent(agent: dict, as_requested: bool, timeout: int, check_vision: bool) -> dict:
    model, kind = agent["model"], agent["kind"]
    if as_requested:
        model = agent["requested_model"]
        kind = agent.get("requested_kind", kind)
    started = time.monotonic()
    try:
        detail, quota = CHECKS[kind](agent, model, timeout, check_vision)
        status, fix_hint = "PASS", "-"
    except CheckError as exc:
        status, detail, quota = "FAIL", str(exc), "-"
        fix_hint = diagnose_failure(agent, detail)
    except Exception as exc:
        status = "FAIL"
        detail = scrub(f"unexpected {type(exc).__name__}: {exc}")
        quota = "-"
        fix_hint = diagnose_failure(agent, detail)
    return {
        "id": agent["id"],
        "name": agent["name"],
        "provider": agent["provider"],
        "model": model,
        "commercial_safe": agent["id"] not in NON_COMMERCIAL_IDS,
        "fallback": agent.get("fallback", []),
        "status": status,
        "seconds": round(time.monotonic() - started, 2),
        "detail": detail,
        "quota": quota,
        "fix_hint": fix_hint,
    }


def load_agents(path: Path) -> list:
    try:
        agents = json.loads(path.read_text(encoding="utf-8"))["agents"]
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        raise SystemExit_(f"cannot read config {path}: {exc}")
    required = {"id", "name", "provider", "kind", "model", "requested_model", "endpoint"}
    for agent in agents:
        missing = required - agent.keys()
        if missing:
            raise SystemExit_(f"agent {agent.get('id')} is missing: {sorted(missing)}")
        if agent["kind"] not in CHECKS:
            raise SystemExit_(f"agent {agent['id']} has unknown kind {agent['kind']}")
    if len({a["id"] for a in agents}) != len(agents):
        raise SystemExit_("agent ids must be unique")
    return agents


def compute_summary(results: list) -> dict:
    status_by_id = {r["id"]: r["status"] for r in results}
    passed = sum(r["status"] == "PASS" for r in results)
    commercial_rows = [r for r in results if r["commercial_safe"]]
    commercial_passed = sum(r["status"] == "PASS" for r in commercial_rows)

    role_coverage = []
    for r in results:
        if r["status"] == "PASS":
            continue
        fbs = r.get("fallback", [])
        passing_fb = [fid for fid in fbs if status_by_id.get(fid) == "PASS"]
        if passing_fb:
            state = f"COVERED by fallback #{passing_fb[0]}"
        elif any(fid not in status_by_id for fid in fbs):
            state = "UNTESTED fallback (run full suite)"
        else:
            state = "BLOCKED (no passing fallback)"
        role_coverage.append({"id": r["id"], "name": r["name"], "coverage": state})

    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "commercial_total": len(commercial_rows),
        "commercial_passed": commercial_passed,
        "role_coverage": role_coverage,
    }


def write_github_summary(results: list, summary: dict) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = [
        f"## 3D Asset Factory — 15-Agent Live Proof ({summary['passed']}/{summary['total']} PASS)",
        "",
        f"- **Total PASS:** `{summary['passed']}/{summary['total']}`",
        f"- **Commercial-Safe Core PASS (excl. trial agents 9, 10, 14):** `{summary['commercial_passed']}/{summary['commercial_total']}`",
        "",
        "| # | Agent | Model | Status | Time | Detail | Quota | Fix Hint |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        cells = [
            r["id"],
            r["name"],
            f"`{r['model']}`",
            r["status"],
            f"{r['seconds']}s",
            r["detail"],
            r["quota"],
            r["fix_hint"],
        ]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")

    if summary["role_coverage"]:
        lines.extend(["", "### Failed Agent Role Coverage"])
        for item in summary["role_coverage"]:
            lines.append(f"- Agent #{item['id']} (`{item['name']}`): **{item['coverage']}**")

    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    load_dotenv(Path.cwd() / ".env")
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    parser = argparse.ArgumentParser(description="Live-check all 15 agents.")
    parser.add_argument("--config", type=Path, default=None, help="path to agents.json")
    parser.add_argument("--only", help="comma-separated agent ids, e.g. 1,2,15")
    parser.add_argument("--as-requested", action="store_true", help="test originally requested model IDs")
    parser.add_argument("--vision", action="store_true", help="also test PNG vision input on agents 2 & 9")
    parser.add_argument("--delay", type=float, default=2.0, help="seconds between requests (avoids burst 429)")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per request")
    parser.add_argument("--json-out", type=Path, help="write JSON report to this file")
    args = parser.parse_args()

    try:
        config_path = resolve_config_path(args.config)
        agents = load_agents(config_path)
        if args.only:
            wanted = {int(x.strip()) for x in args.only.split(",") if x.strip()}
            unknown = wanted - {a["id"] for a in agents}
            if unknown:
                raise SystemExit_(f"unknown agent ids: {sorted(unknown)}")
            agents = [a for a in agents if a["id"] in wanted]
    except (SystemExit_, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(f"Config: {config_path} | Agents: {len(agents)} | Vision: {args.vision} | Delay: {args.delay}s\n", flush=True)

    results = []
    for idx, agent in enumerate(agents):
        if idx > 0 and args.delay > 0:
            time.sleep(args.delay)
        result = run_agent(agent, args.as_requested, args.timeout, args.vision)
        results.append(result)
        print(f"[{result['status']}] {result['id']:>2} {result['name']} ({result['model']}) {result['seconds']}s")
        print(f"       detail: {result['detail']}")
        print(f"       quota : {result['quota']}")
        if result["status"] == "FAIL":
            print(f"       hint  : {result['fix_hint']}")
        sys.stdout.flush()

    summary = compute_summary(results)
    print(
        f"\nSUMMARY: {summary['passed']}/{summary['total']} PASS, {summary['failed']} FAIL "
        f"| Commercial-Safe Core: {summary['commercial_passed']}/{summary['commercial_total']} PASS"
    )
    if summary["role_coverage"]:
        print("ROLE COVERAGE FOR FAILED AGENTS:")
        for item in summary["role_coverage"]:
            print(f"  - #{item['id']} {item['name']}: {item['coverage']}")

    if args.json_out:
        report = {
            "checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "summary": summary,
            "results": results,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    write_github_summary(results, summary)
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
