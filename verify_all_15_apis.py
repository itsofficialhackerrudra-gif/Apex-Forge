#!/usr/bin/env python3
"""Live-check all 15 agents in config/agents.json and print PASS/FAIL plus quota.

Needs Python 3.9+. No pip packages, except the 'kaggle' CLI (2.2+) for agent 15.
Note: every run spends a little quota (one request per agent).

Usage:
  python scripts/verify_all_15_apis.py
  python scripts/verify_all_15_apis.py --only 6,7,15
  python scripts/verify_all_15_apis.py --as-requested   # test the original model IDs
  python scripts/verify_all_15_apis.py --json-out report.json

Exit code: 0 all PASS, 1 at least one FAIL, 2 bad config or arguments.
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

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "agents.json"
# Some API gateways reject urllib's default User-Agent with HTTP 403.
USER_AGENT = "asset-factory-verifier/1.0"
CF_GRAPHQL = "https://api.cloudflare.com/client/v4/graphql"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
CF_DAILY_NEURONS = 10000
SECRET_VARS = (
    "GOOGLE_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "CLOUDFLARE_API_TOKEN",
    "NVIDIA_API_KEY", "OPENROUTER_API_KEY", "COHERE_API_KEY",
    "KAGGLE_API_TOKEN", "KAGGLE_KEY",
)
PROMPT = "Reply with the single word OK."


class CheckError(Exception):
    """A check failed for a reason that should be shown to the user."""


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


def http(method: str, url: str, headers: dict, body: bytes | None, timeout: int):
    """Return (lower-cased headers, parsed JSON). Retries once on a 5xx error."""
    request_headers = {"User-Agent": USER_AGENT, "Accept": "application/json", **headers}
    for attempt in (1, 2):
        request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = response.status
                response_headers = {k.lower(): v for k, v in response.headers.items()}
                raw = response.read()
        except urllib.error.HTTPError as exc:
            if exc.code >= 500 and attempt == 1:
                time.sleep(5)
                continue
            detail = exc.read().decode("utf-8", "replace")
            raise CheckError(scrub(f"HTTP {exc.code}: {' '.join(detail.split())[:220]}")) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise CheckError(scrub(f"network error: {exc}")) from None
        if status != 200:
            raise CheckError(f"HTTP {status}: request was not completed synchronously")
        try:
            return response_headers, json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise CheckError("response was not valid JSON") from None
    raise CheckError("request failed after retry")


def post_json(url: str, headers: dict, payload: dict, timeout: int):
    merged = {**headers, "Content-Type": "application/json"}
    return http("POST", url, merged, json.dumps(payload).encode("utf-8"), timeout)


def bearer(env_name: str) -> dict:
    return {"Authorization": f"Bearer {env(env_name)}"}


def test_png(size: int = 64) -> bytes:
    """Build a solid red PNG so the vision check needs no external file."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\x00" + b"\xff\x00\x00" * size for _ in range(size))
    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def rate_headers(headers: dict) -> str:
    found = [f"{k}={v}" for k, v in sorted(headers.items()) if "remaining" in k]
    return ", ".join(found)


# ---------- per-kind checks: each returns (detail, quota) ----------

def check_google(agent, model, timeout):
    url = agent["endpoint"].replace("{model}", model)
    payload = {
        "contents": [{"parts": [{"text": PROMPT}]}],
        "generationConfig": {"maxOutputTokens": 256},
    }
    _, data = post_json(url, {"x-goog-api-key": env("GOOGLE_API_KEY")}, payload, timeout)
    if not data.get("candidates"):
        raise CheckError("no candidates in response")
    served = str(data.get("modelVersion", "unknown"))
    detail = f"served by {served}"
    if served != "unknown" and not served.startswith(model):
        detail += f" (REDIRECTED from {model})"
    return detail, "remaining not exposed by API; see AI Studio usage page"


def check_openai_chat(agent, model, timeout):
    provider = agent["provider"]
    key_name = {"groq": "GROQ_API_KEY", "nvidia": "NVIDIA_API_KEY",
                "openrouter": "OPENROUTER_API_KEY"}[provider]
    token_field = "max_completion_tokens" if provider == "groq" else "max_tokens"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        token_field: 64,
        "stream": False,
        **agent.get("extra_body", {}),
    }
    headers, data = post_json(agent["endpoint"], bearer(key_name), payload, timeout)
    if data.get("error"):
        raise CheckError(scrub(f"API error: {json.dumps(data['error'])[:220]}"))
    if not data.get("choices"):
        raise CheckError("no choices in response")
    detail = f"served by {data.get('model', model)}"
    if provider == "groq":
        # Groq: *-requests headers are per DAY, *-tokens headers are per MINUTE.
        quota = (f"{headers.get('x-ratelimit-remaining-requests', '?')}/"
                 f"{headers.get('x-ratelimit-limit-requests', '?')} requests today, "
                 f"{headers.get('x-ratelimit-remaining-tokens', '?')} tokens this minute")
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
    return f"{daily.get('remaining', '?')}/{daily.get('limit', '?')} free requests today (shared)"


def cloudflare_url(agent, model) -> str:
    return (agent["endpoint"]
            .replace("{account_id}", env("CLOUDFLARE_ACCOUNT_ID"))
            .replace("{model}", model))


def cloudflare_result(data: dict) -> dict:
    if not data.get("success", False):
        raise CheckError(scrub(f"Cloudflare error: {json.dumps(data.get('errors'))[:220]}"))
    return data.get("result") or {}


def cloudflare_quota(timeout: int) -> str:
    """Read today's neuron use. The token also needs 'Account Analytics: Read'."""
    query = (
        "query($account: string!, $date: Date!) { viewer { accounts(filter: {accountTag: $account}) {"
        " aiInferenceAdaptiveGroups(limit: 10000, filter: {date_geq: $date, date_leq: $date})"
        " { sum { totalNeurons } } } } }"
    )
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    try:
        variables = {"account": env("CLOUDFLARE_ACCOUNT_ID"), "date": today}
        _, data = post_json(CF_GRAPHQL, bearer("CLOUDFLARE_API_TOKEN"),
                            {"query": query, "variables": variables}, timeout)
        if data.get("errors"):
            raise CheckError(scrub(json.dumps(data["errors"])[:160]))
        groups = data["data"]["viewer"]["accounts"][0]["aiInferenceAdaptiveGroups"]
        used = sum(float(g["sum"]["totalNeurons"]) for g in groups)
    except (CheckError, KeyError, IndexError, TypeError, ValueError) as exc:
        return f"neuron usage unavailable ({exc})"
    return f"about {max(0.0, CF_DAILY_NEURONS - used):.0f}/{CF_DAILY_NEURONS} neurons left (analytics can lag)"


def check_flux(agent, model, timeout):
    boundary = f"----factory{uuid.uuid4().hex}"
    fields = {"prompt": "a small red cube on a plain white background", "width": "512", "height": "512"}
    body = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields.items()
    ) + f"--{boundary}--\r\n"
    headers = {**bearer("CLOUDFLARE_API_TOKEN"),
               "Content-Type": f"multipart/form-data; boundary={boundary}"}
    _, data = http("POST", cloudflare_url(agent, model), headers, body.encode("utf-8"), timeout)
    image = cloudflare_result(data).get("image")
    if not image:
        raise CheckError("no image in response")
    try:
        size = len(base64.b64decode(image, validate=True))
    except ValueError:
        raise CheckError("image was not valid base64") from None
    return f"image received ({size} bytes)", cloudflare_quota(timeout)


def check_moondream(agent, model, timeout):
    image = "data:image/png;base64," + base64.b64encode(test_png()).decode("ascii")
    payload = {"task": "query", "image": image, "question": "What colour is this image?",
               "reasoning": False, "max_tokens": 32}
    _, data = post_json(cloudflare_url(agent, model), bearer("CLOUDFLARE_API_TOKEN"), payload, timeout)
    answer = cloudflare_result(data).get("answer")
    if not answer:
        raise CheckError("no answer in response")
    return f"answer: {' '.join(str(answer).split())[:60]}", cloudflare_quota(timeout)


def check_cohere(agent, model, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 16}
    headers, data = post_json(agent["endpoint"], bearer("COHERE_API_KEY"), payload, timeout)
    if not data.get("message"):
        raise CheckError("no message in response")
    quota = rate_headers(headers) or "remaining not exposed; see Cohere dashboard"
    return "chat reply received", quota


def check_hf_weights(agent, model, timeout):
    _, data = http("GET", agent["endpoint"].replace("{model}", model), {}, None, timeout)
    if data.get("id") != model:
        raise CheckError("model not found on Hugging Face")
    return "weights repo reachable (GPU run NOT tested)", "no API quota; uses Kaggle GPU hours"


def check_catalog_listing(agent, model, timeout):
    _, data = http("GET", agent["requested_endpoint"], bearer("NVIDIA_API_KEY"), None, timeout)
    listed = {str(item.get("id", "")) for item in data.get("data", [])}
    if model not in listed:
        raise CheckError(f"{model} is not in the hosted NVIDIA model list")
    raise CheckError(f"{model} is listed, but no hosted inference call has been verified for it")


def parse_hours(value) -> float:
    return float(str(value).strip().rstrip("h").strip())


def check_kaggle(agent, model, timeout):
    command = ["kaggle", "quota", "--format", "json"]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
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
    return ("auth OK; T4 boot itself not tested",
            f"{remaining:.2f}/{total:.2f} GPU hours, refresh {gpu.get('refreshAt', 'unknown')}")


CHECKS = {
    "google_generate": check_google,
    "openai_chat": check_openai_chat,
    "cloudflare_flux": check_flux,
    "cloudflare_moondream": check_moondream,
    "cohere_chat": check_cohere,
    "hf_weights": check_hf_weights,
    "catalog_listing": check_catalog_listing,
    "kaggle_quota": check_kaggle,
}


def run_agent(agent: dict, as_requested: bool, timeout: int) -> dict:
    model, kind = agent["model"], agent["kind"]
    if as_requested:
        model = agent["requested_model"]
        kind = agent.get("requested_kind", kind)
    started = time.monotonic()
    try:
        detail, quota = CHECKS[kind](agent, model, timeout)
        status = "PASS"
    except CheckError as exc:
        status, detail, quota = "FAIL", str(exc), "-"
    except Exception as exc:  # one malformed response must not stop the other checks
        status, detail, quota = "FAIL", scrub(f"unexpected {type(exc).__name__}: {exc}"), "-"
    return {"id": agent["id"], "name": agent["name"], "model": model, "status": status,
            "seconds": round(time.monotonic() - started, 2), "detail": detail, "quota": quota}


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


class SystemExit_(Exception):
    """Configuration or argument error (exit code 2)."""


def write_github_summary(results: list) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = ["| # | Agent | Model | Status | Detail | Quota |", "|---|---|---|---|---|---|"]
    for r in results:
        cells = [r["id"], r["name"], r["model"], r["status"], r["detail"], r["quota"]]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live-check all 15 agents.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--only", help="comma-separated agent ids, e.g. 1,2,15")
    parser.add_argument("--as-requested", action="store_true", help="test the originally requested model IDs")
    parser.add_argument("--timeout", type=int, default=120, help="seconds per request")
    parser.add_argument("--json-out", type=Path, help="write results to this JSON file")
    args = parser.parse_args()

    try:
        agents = load_agents(args.config)
        if args.only:
            wanted = {int(x) for x in args.only.split(",")}
            unknown = wanted - {a["id"] for a in agents}
            if unknown:
                raise SystemExit_(f"unknown agent ids: {sorted(unknown)}")
            agents = [a for a in agents if a["id"] in wanted]
    except (SystemExit_, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    results = []
    for agent in agents:
        result = run_agent(agent, args.as_requested, args.timeout)
        results.append(result)
        print(f"[{result['status']}] {result['id']:>2} {result['name']} ({result['model']}) {result['seconds']}s")
        print(f"       detail: {result['detail']}")
        print(f"       quota : {result['quota']}", flush=True)

    passed = sum(r["status"] == "PASS" for r in results)
    print(f"\nSUMMARY: {passed}/{len(results)} PASS, {len(results) - passed} FAIL")

    if args.json_out:
        report = {"checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "results": results}
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_github_summary(results)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
