#!/usr/bin/env python3
"""Apex-Forge Autonomous Self-Evolving Wheel Controller (Zero-Regression Ratchet) — Audited v3.

Hardened guarantees:
  - Strict WHITELIST AST security guard (blocks ctypes/importlib/getattr/bpy.ops.wm/script).
  - Strict vision_valid gate: never promotes an inferior candidate over an unscored baseline.
  - Gemini Flash priority + flash-lite high-quota fallback + free OpenRouter Vision fallback.
  - Lexicographic Ratchet: Math Score (0-100) strictly outranks Blind Vision Score (0-100).
"""

from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ALLOWED_IMPORTS = {"__future__", "math", "typing", "bmesh", "bpy", "mathutils"}
FORBIDDEN_CALLS = {
    "exec",
    "eval",
    "compile",
    "__import__",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
    "input",
}
FORBIDDEN_ATTRS = {"use_auto_smooth"}
FORBIDDEN_OPS_SUBMODS = {"wm", "script", "preferences", "console"}
FORBIDDEN_SHADER_CONSTS = {
    "TEX_NOISE",
    "TEX_VORONOI",
    "TEX_WAVE",
    "TEX_MUSGRAVE",
    "ShaderNodeTexNoise",
    "ShaderNodeTexVoronoi",
    "ShaderNodeTexWave",
    "ShaderNodeBump",
}

PAST_DEFECT_MEMORY = [
    "DEF-001: Tire must be perfectly circular (<0.5mm delta) with smooth sidewall bulge and centered tread grooves, never egg-shaped.",
    "DEF-002: Rim spokes must never collide with Brake_Caliper (>=4mm clearance), and Brake_Caliper must never clip Brake_Rotor.",
    "DEF-003: Strictly 4 manifold meshes (Tire_Rubber, Rim_Alloy, Brake_Rotor, Brake_Caliper) with zero unregistered extra objects.",
    "DEF-004: Zero procedural shader nodes on Principled BSDF; rely strictly on engine['materials'] packed PBR textures.",
]


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 120,
    retries: int = 2,
) -> dict[str, Any]:
    hdrs = {"Content-Type": "application/json"}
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
            last_exc = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                time.sleep(5 * (attempt + 1))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(3 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"HTTP request failed: {last_exc}")


def discover_gemini_models(api_key: str) -> list[str]:
    """Discover live Gemini Vision+Code models; keep flash-lite as high-quota fallback."""
    try:
        data = http_json(f"https://generativelanguage.googleapis.com/v1beta/models?key={api_key}", timeout=30, retries=1)
        models = data.get("models") or []
        valid: list[str] = []
        for m in models:
            name = str(m.get("name") or "")
            methods = m.get("supportedGenerationMethods") or []
            if "generateContent" in methods and "gemini" in name.lower():
                short = name.replace("models/", "")
                if not any(bad in short.lower() for bad in ("embedding", "aqa", "imagen", "veo", "tts", "audio", "robotics")):
                    valid.append(short)
        prefs = (
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-2.5-pro",
            "gemini-1.5-flash",
            "gemini-2.5-flash-lite",
            "gemini-2.0-flash-lite",
        )
        ordered: list[str] = []
        for pref in prefs:
            for v in valid:
                if (v == pref or v.startswith(pref)) and v not in ordered:
                    # Keep non-lite before lite when matching prefix
                    if "lite" in v and "lite" not in pref:
                        continue
                    ordered.append(v)
        for v in valid:
            if v not in ordered:
                ordered.append(v)
        return ordered[:5]
    except Exception as exc:
        print(f"[AI] Gemini model discovery failed: {exc}", flush=True)
        return []


def discover_openrouter_free_vision_model(api_key: str) -> str | None:
    """Find a live `:free` vision-capable model on OpenRouter so free accounts never hit 402."""
    try:
        data = http_json(
            "https://openrouter.ai/api/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=30,
            retries=1,
        )
        cands: list[str] = []
        for m in (data.get("data") or []):
            mid = str(m.get("id") or "")
            arch = m.get("architecture") or {}
            in_mods = arch.get("input_modalities") or []
            if mid.endswith(":free") and ("image" in in_mods or "vision" in mid.lower() or "gemini" in mid.lower()):
                cands.append(mid)
        for pref in ("gemini", "qwen", "llama"):
            for c in cands:
                if pref in c.lower():
                    return c
        return cands[0] if cands else None
    except Exception as exc:
        print(f"[AI] OpenRouter discovery failed: {exc}", flush=True)
        return None


def call_gemini(api_key: str, model: str, prompt: str, image_paths: list[Path] | None = None, expect_json: bool = False) -> str:
    parts: list[dict[str, Any]] = [{"text": prompt}]
    for ip in (image_paths or []):
        if ip.is_file():
            b64 = base64.b64encode(ip.read_bytes()).decode("ascii")
            parts.append({"inline_data": {"mime_type": "image/png", "data": b64}})
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    gen_cfg: dict[str, Any] = {"temperature": 0.25, "maxOutputTokens": 16384}
    if expect_json:
        gen_cfg["responseMimeType"] = "application/json"
    payload = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}
    resp = http_json(url, payload=payload, timeout=180, retries=2)
    cands = resp.get("candidates") or []
    if not cands:
        raise RuntimeError(f"Empty Gemini response: {str(resp)[:300]}")
    texts = [p.get("text", "") for p in (cands[0].get("content", {}).get("parts") or []) if "text" in p]
    return "\n".join(texts).strip()


def call_openrouter(api_key: str, model: str, prompt: str, image_paths: list[Path] | None = None) -> str:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for ip in (image_paths or []):
        if ip.is_file():
            b64 = base64.b64encode(ip.read_bytes()).decode("ascii")
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.25,
        "max_tokens": 8192,
    }
    resp = http_json(
        "https://openrouter.ai/api/v1/chat/completions",
        payload=payload,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=180,
        retries=1,
    )
    return str(resp["choices"][0]["message"]["content"]).strip()


def call_ai(
    prompt: str,
    image_paths: list[Path] | None,
    gemini_key: str,
    gemini_models: list[str],
    openrouter_key: str,
    openrouter_model: str | None,
    expect_json: bool = False,
) -> str:
    errors: list[str] = []
    if gemini_key:
        for gm in gemini_models:
            try:
                return call_gemini(gemini_key, gm, prompt, image_paths, expect_json=expect_json)
            except Exception as exc:
                errors.append(f"Gemini({gm}): {exc}")
    if openrouter_key and openrouter_model:
        try:
            return call_openrouter(openrouter_key, openrouter_model, prompt, image_paths)
        except Exception as exc:
            errors.append(f"OpenRouter({openrouter_model}): {exc}")
    raise RuntimeError("No AI provider succeeded: " + " | ".join(errors))


def extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE | re.DOTALL)
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid JSON object found in AI output")


def ast_safety_check(code: str) -> tuple[bool, str]:
    """Strict WHITELIST AST guard (ignores comments; blocks unauthorized imports, builtins & Blender ops)."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError at line {exc.lineno}: {exc.msg}"

    has_entry = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "build_wheel_assembly":
            has_entry = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod not in ALLOWED_IMPORTS:
                    return False, f"Unauthorized import: {root_mod}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module:
                return False, "Relative imports are forbidden"
            root_mod = node.module.split(".")[0]
            if root_mod not in ALLOWED_IMPORTS:
                return False, f"Unauthorized import-from: {root_mod}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden builtin call: {node.func.id}()"
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                return False, f"Removed Blender 4.2 attribute used: .{node.attr}"
            if isinstance(node.value, ast.Attribute) and node.value.attr == "ops" and node.attr in FORBIDDEN_OPS_SUBMODS:
                return False, f"Forbidden Blender op namespace: bpy.ops.{node.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_SHADER_CONSTS:
                return False, f"Forbidden procedural shader node constant: {node.value}"

    if not has_entry:
        return False, "Missing required function build_wheel_assembly(spec, engine)"
    return True, "OK"


def run_blender_build(engine_path: Path, design_path: Path, out_dir: Path, tex_size: int, render_res: int, samples: int) -> tuple[bool, dict[str, Any], str]:
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        blender_bin,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(engine_path),
        "--",
        "--design",
        str(design_path),
        "--out-dir",
        str(out_dir),
        "--tex-size",
        str(tex_size),
        "--render-res",
        str(render_res),
        "--render-samples",
        str(samples),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    audit_file = out_dir / "wheel_audit.json"
    if proc.returncode != 0 or not audit_file.is_file():
        err_tail = (proc.stderr or proc.stdout or "Unknown Blender crash")[-1200:]
        return False, {}, err_tail
    return True, json.loads(audit_file.read_text(encoding="utf-8")), ""


def blind_vision_evaluate(
    render_paths: list[Path],
    math_audit: dict[str, Any],
    gemini_key: str,
    gemini_models: list[str],
    openrouter_key: str,
    openrouter_model: str | None,
) -> dict[str, Any]:
    prompt = (
        "You are a harsh, skeptical AAA automotive 3D artist inspecting 4 diagnostic renders of a sports wheel + brake assembly:\n"
        "  1) 01_hero_3q.png (studio 3/4 view)\n"
        "  2) 02_macro_caliper_zoom.png (close-up on spokes, rim lip, caliper clearance)\n"
        "  3) 03_zebra_reflection.png (Class-A horizontal zebra reflection smoothness pass)\n"
        "  4) 04_cutaway_section.png (50% cross-section showing tire bead, rim barrel, rotor, caliper)\n\n"
        f"Deterministic math audit from Blender:\n{json.dumps(math_audit, indent=2)}\n\n"
        "Historical defects to inspect without leniency:\n"
        + "\n".join(f"- {d}" for d in PAST_DEFECT_MEMORY)
        + "\n\nRespond ONLY with valid JSON matching this schema:\n"
        '{"vision_score": <int 0-100>, "strengths": ["..."], "defects": [{"severity": "high|med|low", "part": "tire|rim|rotor|caliper", "issue": "...", "exact_geometry_fix": "..."}]}'
    )
    raw = call_ai(prompt, render_paths, gemini_key, gemini_models, openrouter_key, openrouter_model, expect_json=True)
    parsed = extract_json_object(raw)
    if "vision_score" not in parsed:
        raise ValueError("Missing vision_score in JSON response")
    parsed["vision_score"] = max(0, min(100, int(parsed["vision_score"])))
    return parsed


def propose_improved_design(
    current_code: str,
    math_audit: dict[str, Any],
    vision_eval: dict[str, Any],
    failed_attempts: list[str],
    gemini_key: str,
    gemini_models: list[str],
    openrouter_key: str,
    openrouter_model: str | None,
) -> str:
    prompt = (
        "You are a senior Blender 4.2.0 LTS Python CAD engineer improving `parts/wheel_design.py`.\n"
        "Improve spoke sculpting, tire sidewall profile, rim lip bevels, rotor/caliper aesthetics, and zero-collision tolerances.\n\n"
        "HARD RULES (VIOLATION = INSTANT REJECT):\n"
        "1. Keep exact signature `build_wheel_assembly(spec, engine)` and `DESIGN_PARAMS` dict.\n"
        "2. Create STRICTLY 4 mesh objects: `Tire_Rubber`, `Rim_Alloy`, `Brake_Rotor`, `Brake_Caliper` (NO extra objects!).\n"
        "3. Allowed imports ONLY: `__future__`, `math`, `typing`, `bmesh`, `bpy`, `mathutils`.\n"
        "4. NO `use_auto_smooth`, NO boolean modifiers, NO custom procedural shader nodes (use ONLY `engine['materials'][name]`).\n"
        "5. Keep `Tire_Rubber` profile symmetric starting at inner cavity `(0.0, r_bead + 0.012)` so tread stays at `v = 0.50`.\n"
        "6. Keep revolved rim barrel analytical UVs intact (skip barrel_faces when applying box UVs).\n"
        "7. Keep ETRTO 245/40 R19 OD (0.6786 m), width (0.2450 m), rim flange OD (0.5172 m), >= 4 mm caliper-to-rim & caliper-to-rotor clearance.\n"
        "8. Output ONLY the full Python file inside a single ```python ... ``` code fence.\n\n"
        f"CURRENT MATH AUDIT:\n{json.dumps(math_audit, indent=2)}\n\n"
        f"AAA ARTIST DEFECTS TO FIX:\n{json.dumps(vision_eval, indent=2)}\n\n"
        f"RECENT REJECTED ATTEMPTS (DO NOT REPEAT):\n{json.dumps(failed_attempts[-5:], indent=2)}\n\n"
        f"CURRENT CHAMPION CODE (`parts/wheel_design.py`):\n```python\n{current_code}\n```"
    )
    raw = call_ai(prompt, None, gemini_key, gemini_models, openrouter_key, openrouter_model, expect_json=False)
    m = re.search(r"```python\s*(.*?)```", raw, re.DOTALL)
    if m:
        return m.group(1).strip() + "\n"
    return raw.strip() + "\n"


def is_strictly_better(cand_math: int, cand_vis: int, champ_math: int, champ_vis: int, min_vis_gain: int = 3) -> tuple[bool, str]:
    if cand_math < champ_math:
        return False, f"REJECTED: Math regressed ({cand_math} < {champ_math})"
    if cand_math > champ_math:
        return True, f"PROMOTED: Math improved ({champ_math} -> {cand_math})"
    if cand_vis >= champ_vis + min_vis_gain:
        return True, f"PROMOTED: Math locked at {cand_math}, Vision improved ({champ_vis} -> {cand_vis})"
    return False, f"REJECTED: No meaningful gain (Math {cand_math}=={champ_math}, Vision {cand_vis} vs {champ_vis})"


def write_summary(history: list[dict[str, Any]], champion: dict[str, Any], out_dir: Path) -> None:
    vis_disp = f"{champion['vision_score']}/100" if champion["vision_valid"] else "UNSCORED"
    lines = [
        "## Apex-Forge Autonomous Wheel Evolution Report (Zero-Regression Ratchet v3)",
        "",
        f"- **Final Champion Iteration:** `#{champion['iteration']}` (`promoted={champion['iteration'] > 0}`)",
        f"- **Final Math Score (Tier 1):** `{champion['math_score']}/100` (`hard_pass={champion['hard_pass']}`)",
        f"- **Final Artist Vision Score (Tier 2):** `{vis_disp}`",
        f"- **Total Triangles:** `{champion['total_tris']}`",
        "",
        "| Iter | Status | Math (0-100) | Vision (0-100) | Tris | Decision / Reason |",
        "|---|---|---|---|---|---|",
    ]
    for h in history:
        reason_clean = str(h.get("reason", "")).replace("\n", " ").replace("|", "/")[:130]
        lines.append(
            f"| `#{h['iteration']}` | `{h['status']}` | {h.get('math_score', '-')} | {h.get('vision_score', '-')} | {h.get('total_tris', '-')} | {reason_clean} |"
        )
    text = "\n".join(lines) + "\n"
    (out_dir / "evolution_summary.md").write_text(text, encoding="utf-8")
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_env:
        with open(summary_env, "a", encoding="utf-8") as fh:
            fh.write(text)


def main() -> int:
    p = argparse.ArgumentParser(description="Autonomous zero-regression wheel evolution loop.")
    p.add_argument("--engine", type=Path, default=Path("parts/wheel_engine.py"))
    p.add_argument("--design", type=Path, default=Path("parts/wheel_design.py"))
    p.add_argument("--out-dir", type=Path, default=Path("output_champion"))
    p.add_argument("--max-iterations", type=int, default=5)
    p.add_argument("--max-minutes", type=int, default=65)
    p.add_argument("--tex-size", type=int, default=2048)
    p.add_argument("--render-res", type=int, default=768)
    p.add_argument("--render-samples", type=int, default=24)
    p.add_argument("--target-vision", type=int, default=92)
    args = p.parse_args()

    max_iters = max(0, min(15, args.max_iterations))
    gemini_key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
    openrouter_key = (os.environ.get("OPENROUTER_API_KEY") or "").strip()
    gemini_models = discover_gemini_models(gemini_key) if gemini_key else []
    openrouter_model = discover_openrouter_free_vision_model(openrouter_key) if openrouter_key else None
    ai_enabled = bool((gemini_key and gemini_models) or (openrouter_key and openrouter_model))
    print(f"[EVOLVE] AI Enabled={ai_enabled} | GeminiModels={gemini_models} | OpenRouterFreeVision={openrouter_model}", flush=True)

    work_root = Path(tempfile.mkdtemp(prefix="apex_evolve_"))
    started = time.time()
    history: list[dict[str, Any]] = []
    failed_attempts: list[str] = []

    try:
        base_code = args.design.read_text(encoding="utf-8")
        iter0_dir = work_root / "iter_0"
        ok, report0, err0 = run_blender_build(args.engine, args.design, iter0_dir, args.tex_size, args.render_res, args.render_samples)
        if not ok:
            raise RuntimeError(f"Baseline wheel_design.py failed to build:\n{err0}")

        math0 = int(report0["audit"]["math_score"])
        vis0_obj: dict[str, Any] = {"vision_score": 0, "defects": [], "strengths": []}
        base_vision_valid = False
        if ai_enabled:
            try:
                vis0_obj = blind_vision_evaluate(
                    [Path(r) for r in report0["renders"]],
                    report0["audit"],
                    gemini_key,
                    gemini_models,
                    openrouter_key,
                    openrouter_model,
                )
                base_vision_valid = True
            except Exception as exc:
                print(f"[EVOLVE] Baseline vision eval failed ({exc}); halting AI edits to protect baseline.", flush=True)
                ai_enabled = False

        champion = {
            "iteration": 0,
            "code": base_code,
            "dir": iter0_dir,
            "report": report0,
            "math_score": math0,
            "hard_pass": bool(report0["audit"]["hard_pass"]),
            "vision_score": int(vis0_obj.get("vision_score", 0)),
            "vision_valid": base_vision_valid,
            "vision_eval": vis0_obj,
            "total_tris": report0["audit"]["checks"].get("total_tris", 0),
        }
        history.append({
            "iteration": 0,
            "status": "CHAMPION_BASE",
            "math_score": champion["math_score"],
            "vision_score": champion["vision_score"] if base_vision_valid else "UNSCORED",
            "total_tris": champion["total_tris"],
            "reason": f"Baseline locked | penalties={len(report0['audit']['penalties'])}",
        })
        print(f"[ITER 0] BASELINE -> Math={champion['math_score']} Vision={champion['vision_score']} (valid={base_vision_valid})", flush=True)

        for it in range(1, max_iters + 1):
            if not ai_enabled:
                break
            if (time.time() - started) / 60.0 >= args.max_minutes:
                print(f"[EVOLVE] Soft time cap ({args.max_minutes}m) reached; locking Champion.", flush=True)
                break
            if champion["hard_pass"] and champion["vision_valid"] and champion["vision_score"] >= args.target_vision:
                print(f"[EVOLVE] Target perfection reached (Math=100, Vision={champion['vision_score']})!", flush=True)
                break

            print(f"\n[ITER {it}] Requesting surgical code upgrade from AI...", flush=True)
            try:
                cand_code = propose_improved_design(
                    champion["code"],
                    champion["report"]["audit"],
                    champion["vision_eval"],
                    failed_attempts,
                    gemini_key,
                    gemini_models,
                    openrouter_key,
                    openrouter_model,
                )
            except Exception as exc:
                msg = f"AI proposal error: {exc}"
                failed_attempts.append(msg)
                history.append({"iteration": it, "status": "AI_ERROR", "reason": msg})
                continue

            safe, safe_msg = ast_safety_check(cand_code)
            if not safe:
                msg = f"AST Guard Blocked: {safe_msg}"
                print(f"[ITER {it}] {msg}", flush=True)
                failed_attempts.append(msg)
                history.append({"iteration": it, "status": "AST_REJECTED", "reason": msg})
                continue

            iter_dir = work_root / f"iter_{it}"
            cand_file = work_root / f"wheel_design_cand_{it}.py"
            cand_file.write_text(cand_code, encoding="utf-8")

            ok, cand_rep, cand_err = run_blender_build(args.engine, cand_file, iter_dir, args.tex_size, args.render_res, args.render_samples)
            if not ok:
                msg = f"Blender Sandbox Crash: {cand_err[-300:]}"
                print(f"[ITER {it}] {msg}", flush=True)
                failed_attempts.append(msg)
                history.append({"iteration": it, "status": "CRASH_ROLLBACK", "reason": msg})
                continue

            cand_math = int(cand_rep["audit"]["math_score"])
            cand_tris = cand_rep["audit"]["checks"].get("total_tris", 0)
            if cand_math < champion["math_score"]:
                reason = f"REJECTED: Math regressed ({cand_math} < {champion['math_score']}); penalties={cand_rep['audit']['penalties']}"
                print(f"[ITER {it}] {reason}", flush=True)
                failed_attempts.append(reason[:280])
                history.append({"iteration": it, "status": "MATH_ROLLBACK", "math_score": cand_math, "vision_score": "-", "total_tris": cand_tris, "reason": reason})
                continue

            try:
                cand_vis_obj = blind_vision_evaluate(
                    [Path(r) for r in cand_rep["renders"]],
                    cand_rep["audit"],
                    gemini_key,
                    gemini_models,
                    openrouter_key,
                    openrouter_model,
                )
                cand_vis = int(cand_vis_obj["vision_score"])
            except Exception as exc:
                msg = f"Vision eval error (rolled back safely): {exc}"
                print(f"[ITER {it}] {msg}", flush=True)
                history.append({"iteration": it, "status": "VISION_ERROR", "math_score": cand_math, "vision_score": "ERR", "total_tris": cand_tris, "reason": msg})
                continue

            better, reason = is_strictly_better(cand_math, cand_vis, champion["math_score"], champion["vision_score"])
            print(f"[ITER {it}] {reason}", flush=True)

            if better:
                champion = {
                    "iteration": it,
                    "code": cand_code,
                    "dir": iter_dir,
                    "report": cand_rep,
                    "math_score": cand_math,
                    "hard_pass": bool(cand_rep["audit"]["hard_pass"]),
                    "vision_score": cand_vis,
                    "vision_valid": True,
                    "vision_eval": cand_vis_obj,
                    "total_tris": cand_tris,
                }
                history.append({"iteration": it, "status": "NEW_CHAMPION", "math_score": cand_math, "vision_score": cand_vis, "total_tris": cand_tris, "reason": reason})
            else:
                failed_attempts.append(f"Iter {it}: {reason} | defects={cand_vis_obj.get('defects', [])[:2]}")
                history.append({"iteration": it, "status": "ROLLBACK", "math_score": cand_math, "vision_score": cand_vis, "total_tris": cand_tris, "reason": reason})

        if args.out_dir.exists():
            shutil.rmtree(args.out_dir)
        shutil.copytree(champion["dir"], args.out_dir)
        (args.out_dir / "champion_wheel_design.py").write_text(champion["code"], encoding="utf-8")
        (args.out_dir / "evolution_history.json").write_text(
            json.dumps(
                {
                    "champion_iteration": champion["iteration"],
                    "promoted": champion["iteration"] > 0,
                    "history": history,
                    "vision_eval": champion["vision_eval"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        if champion["iteration"] > 0:
            (args.out_dir / "promoted.flag").write_text("promoted\n", encoding="utf-8")
        write_summary(history, champion, args.out_dir)
        print(f"\n[DONE] Saved Champion #{champion['iteration']} to {args.out_dir}", flush=True)
        return 0
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
