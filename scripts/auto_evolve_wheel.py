#!/usr/bin/env python3
"""Apex-Forge 15-Agent Autonomous Self-Evolving Wheel Controller — Production v6.1 (v6.1 SubD + Dedup Guard).

Upgrades:
  - Added SHA-256 candidate deduplication (`seen_hashes`) so identical proposals across coders or
    iterations are skipped in 0.001s instead of wasting 3+ minutes re-rendering the same wheel.
  - Synced `PARAM_BOUNDS`, `ALLOWED_SURGICAL_FUNCS`, 65,000 tri cap, and Blind Vision Rubric with
    v6.1 Hybrid SubD Cast Rim + 3-Material Brake Kit + Sleek Sports Tire.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import pprint
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent_council_15 import AgentSlot, MultiProviderCouncil, extract_json_object, strip_think_blocks

ALLOWED_IMPORTS = {"__future__", "math", "typing", "bmesh", "bpy", "mathutils"}
FORBIDDEN_CALLS = {
    "exec", "eval", "compile", "__import__", "open",
    "getattr", "setattr", "delattr", "globals", "locals", "vars", "breakpoint", "input",
}
FORBIDDEN_ATTRS = {"use_auto_smooth"}
FORBIDDEN_OPS_SUBMODS = {"wm", "script", "preferences", "console"}
FORBIDDEN_SHADER_CONSTS = {
    "TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE",
    "ShaderNodeTexNoise", "ShaderNodeTexVoronoi", "ShaderNodeTexWave", "ShaderNodeBump",
}

ALLOWED_SURGICAL_FUNCS = (
    "_build_tire",
    "_sector_angles_for_ring",
    "_build_rim",
    "_build_brake_rotor",
    "_build_brake_caliper",
)

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "spoke_width_hub_m": (0.016, 0.023),
    "spoke_width_mid_m": (0.013, 0.019),
    "spoke_width_rim_m": (0.018, 0.026),
    "spoke_thickness_hub_m": (0.016, 0.021),
    "spoke_thickness_rim_m": (0.012, 0.017),
    "spoke_concavity_m": (0.024, 0.036),
    "tread_groove_depth_m": (0.0045, 0.0065),
    "caliper_arc_deg": (60.0, 74.0),
    "rim_roughness": (0.14, 0.34),
    "rim_metallic": (0.85, 0.96),
}


def load_defect_memory(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append(obj)
        except json.JSONDecodeError:
            continue
    return out


def save_defect_memory(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for e in entries:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")


def extract_function_source(source_code: str, func_name: str) -> str | None:
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return None
    lines = source_code.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return "".join(lines[node.lineno - 1 : node.end_lineno])
    return None


def apply_design_params_patch(source_code: str, patch: dict[str, Any]) -> tuple[bool, str, str, str]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, source_code, f"Baseline parse error: {exc}", ""

    target_node: ast.AST | None = None
    current_params: dict[str, Any] | None = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "DESIGN_PARAMS":
            target_node = node
            current_params = ast.literal_eval(node.value)
            break
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "DESIGN_PARAMS":
                    target_node = node
                    current_params = ast.literal_eval(node.value)
                    break
            if target_node is not None:
                break

    if target_node is None or not isinstance(current_params, dict):
        return False, source_code, "DESIGN_PARAMS dict not found in wheel_design.py", ""

    updated = dict(current_params)
    changed: dict[str, Any] = {}

    for k, v in patch.items():
        if k not in current_params:
            continue
        if k in PARAM_BOUNDS and isinstance(v, (int, float)):
            lo, hi = PARAM_BOUNDS[k]
            clamped = round(max(lo, min(hi, float(v))), 5)
            if abs(clamped - float(current_params[k])) > 1e-6:
                updated[k] = clamped
                changed[k] = {"old": current_params[k], "new": clamped}
        elif k in ("rim_color_rgb", "caliper_color_rgb") and isinstance(v, list) and len(v) == 3:
            try:
                rgb = [round(max(0.015, min(0.90, float(c))), 4) for c in v]
                if rgb != current_params[k]:
                    updated[k] = rgb
                    changed[k] = {"old": current_params[k], "new": rgb}
            except (TypeError, ValueError):
                continue

    if not changed:
        return False, source_code, "No valid bounded DESIGN_PARAMS deltas proposed", ""

    lines = source_code.splitlines(keepends=True)
    start_idx = target_node.lineno - 1
    end_idx = target_node.end_lineno or target_node.lineno
    formatted_dict = pprint.pformat(updated, sort_dicts=False, width=96)
    replacement = f"DESIGN_PARAMS: dict[str, Any] = {formatted_dict}\n"
    new_code = "".join(lines[:start_idx]) + replacement + "".join(lines[end_idx:])
    summary = f"DESIGN_PARAMS {list(changed.keys())}"
    diff_text = f"# Surgical DESIGN_PARAMS Diff\n{json.dumps(changed, indent=2)}\n\n# Updated DESIGN_PARAMS\n{replacement}"
    return True, new_code, summary, diff_text


def apply_function_patch(source_code: str, func_name: str, raw_func_code: str) -> tuple[bool, str, str, str]:
    if func_name not in ALLOWED_SURGICAL_FUNCS:
        return False, source_code, f"Function '{func_name}' not in surgical whitelist", ""

    cleaned = strip_think_blocks(raw_func_code)
    fence = re.findall(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    func_code = (fence[0].strip() if fence else cleaned.strip()) + "\n"

    try:
        orig_tree = ast.parse(source_code)
        new_tree = ast.parse(func_code)
    except SyntaxError as exc:
        return False, source_code, f"Function syntax error at line {exc.lineno}: {exc.msg}", ""

    if len(new_tree.body) != 1 or not isinstance(new_tree.body[0], ast.FunctionDef):
        return False, source_code, "Surgical patch must define exactly one top-level function", ""

    new_fn = new_tree.body[0]
    if new_fn.name != func_name:
        return False, source_code, f"Function name mismatch: expected '{func_name}', got '{new_fn.name}'", ""

    orig_fn: ast.FunctionDef | None = None
    for node in orig_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            orig_fn = node
            break
    if orig_fn is None:
        return False, source_code, f"Original function '{func_name}' not found", ""

    orig_args = [a.arg for a in orig_fn.args.args]
    new_args = [a.arg for a in new_fn.args.args]
    if orig_args != new_args:
        return False, source_code, f"Signature mismatch on {func_name}: expected {orig_args}, got {new_args}", ""

    lines = source_code.splitlines(keepends=True)
    new_code = "".join(lines[: orig_fn.lineno - 1]) + func_code + "\n" + "".join(lines[orig_fn.end_lineno :])
    if new_code.strip() == source_code.strip():
        return False, source_code, f"No code delta inside {func_name}", ""

    summary = f"Surgical function upgrade: {func_name}()"
    return True, new_code, summary, func_code


def ast_safety_check(code: str) -> tuple[bool, str]:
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
                if alias.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return False, f"Unauthorized import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0 or not node.module or node.module.split(".")[0] not in ALLOWED_IMPORTS:
                return False, f"Unauthorized import-from: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                return False, f"Forbidden builtin call: {node.func.id}()"
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                return False, f"Removed Blender 4.2 attribute: .{node.attr}"
            if isinstance(node.value, ast.Attribute) and node.value.attr == "ops" and node.attr in FORBIDDEN_OPS_SUBMODS:
                return False, f"Forbidden Blender op: bpy.ops.{node.attr}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if node.value in FORBIDDEN_SHADER_CONSTS:
                return False, f"Forbidden procedural shader node: {node.value}"

    if not has_entry:
        return False, "Missing build_wheel_assembly(spec, engine)"
    return True, "OK"


def run_blender_build(engine_path: Path, design_path: Path, out_dir: Path, tex_size: int, render_res: int, samples: int) -> tuple[bool, dict[str, Any], str]:
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found in PATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        blender_bin, "-b", "--factory-startup", "--python-exit-code", "1",
        "--python", str(engine_path), "--",
        "--design", str(design_path),
        "--out-dir", str(out_dir),
        "--hero-size", "19",
        "--fuzz-all-sizes",
        "--tex-size", str(tex_size),
        "--render-res", str(render_res),
        "--render-samples", str(samples),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360, check=False)
    except subprocess.TimeoutExpired:
        return False, {}, "Blender sandbox timed out (>360s) — candidate auto-rolled back"
    audit_file = out_dir / "wheel_audit.json"
    if proc.returncode != 0 or not audit_file.is_file():
        return False, {}, (proc.stderr or proc.stdout or "Unknown Blender crash")[-1200:]
    return True, json.loads(audit_file.read_text(encoding="utf-8")), ""


def run_blind_vision_quorum(
    council: MultiProviderCouncil,
    report: dict[str, Any],
    memory: list[dict[str, Any]],
) -> tuple[bool, int, list[dict[str, Any]]]:
    """Squad 1 (3 unique Vision models): 100% BLIND commercial showroom evaluation."""
    views = [Path(p) for p in (report.get("renders") or []) if Path(p).is_file()]
    sheet = Path(report.get("contact_sheet") or "")
    imgs_by_prov = {
        "google": [sheet] if sheet.is_file() else views[:1],
        "default": [sheet] if sheet.is_file() else views[:1],
    }
    mem_text = "\n".join(f"- [{d.get('id')}] {d.get('rule')}" for d in memory[-10:])

    def build_prompt(ag: AgentSlot) -> str:
        return (
            f"You are {ag.role} ({ag.slot_id}), a ruthless Senior Automotive 3D Reviewer for CGTrader / Fab / Forza.\n"
            "Inspect ONLY this bright-studio 2x2 contact sheet (NO math scores are given):\n"
            "  - Top-Left: Hero 3/4 Front (sleek low-profile sports tire, embossed OUTSIDE text, smooth SubD twin-V cast alloy rim, caliper)\n"
            "  - Top-Right: EXTREME MACRO on Hub, CNC Hex Lugs & Spoke-to-Hub Joints (must have organic smooth cast U-fillets, ZERO Lego seams!)\n"
            "  - Bottom-Left: Inboard Back 3/4 View (embossed INSIDE text, 2-piece rotor + bobbins + cooling vanes, red cast caliper, GUNMETAL steel backing plates & pipes/hose, DARK SINTERED brake pads!)\n"
            "  - Bottom-Right: 50% Cross-Section Cutaway (tire bead seating, rim barrel, vented rotor vanes, brake pad & caliper clearance)\n\n"
            "SCORE HARSHLY LIKE A PAYING 3D BUYER (0-100 = sum of 5 pillars, 0-20 each):\n"
            "  1. Sleek Sports Tire & Sidewall (0-20): Smooth circular low-profile silhouette (NO spiky tractor bumps), readable charcoal rubber, swept directional V-tread, crisp OUTSIDE (front) & INSIDE (back) embossed markings.\n"
            "  2. Organic SubD Cast Alloy Rim (0-20): Seamless 1-piece rounded cast U-fillets at hub & barrel joints, crisp CNC hex lugs & center cap, liquid satin gunmetal (NO horizontal scanlines, NO blocky seams).\n"
            "  3. Multi-Material Brake Kit (0-20): Smooth rounded red Brembo caliper WITH clearly distinct gunmetal steel backing plates, guide pins, crossover pipe, banjo + braided hose, AND dark sintered brake pads (NOT painted red!).\n"
            "  4. 2-Piece Vented Rotor (0-20): Dark anodized center hat, front/back bobbins, smooth anti-aliased cross-drilled holes + J-hook slots, 3D cooling vanes.\n"
            "  5. Commercial Showroom Polish (0-20): Clean cutaway fitment, realistic material contrast, zero floating or clipping parts.\n\n"
            "HARD PENALTY CAPS:\n"
            "  - If brake pads or brake pipes are red instead of dark sintered / gunmetal -> vision_score MUST be <= 55.\n"
            "  - If spoke joints look blocky/stair-stepped instead of smooth cast fillets -> vision_score MUST be <= 60.\n"
            "  - If tire is pitch-black, shiny chrome, or spiky tractor-shaped -> vision_score MUST be <= 55.\n"
            "  - Reserve 90+ ONLY for genuinely sellable CGTrader/Forza quality.\n\n"
            f"Historical defect rules:\n{mem_text}\n\n"
            "Respond ONLY with valid JSON:\n"
            '{"vision_score": <int 0-100>, "defects": [{"severity": "high|med|low", "part": "tire|rim|rotor|caliper", "issue": "...", "fix": "..."}]}'
        )

    raw_results = council.run_squad_parallel("Squad-1-Vision", build_prompt, images_by_provider=imgs_by_prov, expect_json=True, max_tokens=4096)
    scores: list[int] = []
    merged_defects: list[dict[str, Any]] = []
    for ag, txt, err in raw_results:
        if err or not txt:
            print(f"  [VISION {ag.slot_id} {ag.provider}/{ag.model}] ERR: {err}", flush=True)
            continue
        try:
            obj = extract_json_object(txt)
            if "vision_score" in obj:
                sc = max(0, min(100, int(obj["vision_score"])))
                scores.append(sc)
                for d in (obj.get("defects") or [])[:4]:
                    if isinstance(d, dict):
                        merged_defects.append({"by": ag.slot_id, **d})
                print(f"  [VISION {ag.slot_id} {ag.provider}/{ag.model}] score={sc}", flush=True)
        except Exception as exc:
            print(f"  [VISION {ag.slot_id}] JSON parse err: {exc}", flush=True)

    if not scores:
        return False, 0, []
    return True, int(round(statistics.median(scores))), merged_defects


def run_prerun_code_audit(
    council: MultiProviderCouncil,
    audit_snippet: str,
    patch_note: str,
    memory: list[dict[str, Any]],
) -> tuple[bool, str]:
    auditors = council.squad("Squad-3-Auditors")
    if not auditors:
        return True, "No live auditors; AST + Layer-0 Blender gate active"
    mem_text = "\n".join(f"- [{d.get('id')}] {d.get('rule')}" for d in memory[-8:])

    def build_prompt(ag: AgentSlot) -> str:
        return (
            f"You are {ag.role} ({ag.slot_id}). Audit this SURGICAL PATCH to Blender 4.2.0 LTS `parts/wheel_design.py`.\n"
            f"Patch Scope: {patch_note}\n"
            "Note: The rest of `wheel_design.py` is unchanged and AST-verified. Reject ONLY for real bugs inside this patch "
            "(crashes, Blender 4.2 incompatibilities, hardcoded 19-inch sizes breaking 17/21-inch fuzzing, extra mesh objects, or collisions).\n"
            f"Regression rules:\n{mem_text}\n\n"
            f"UNTRUNCATED PATCH:\n```python\n{audit_snippet}\n```\n\n"
            'Respond ONLY with JSON: {"approve": true|false, "reason": "short concrete finding"}'
        )

    res = council.run_squad_parallel("Squad-3-Auditors", build_prompt, expect_json=True, max_tokens=4096)
    approvals, rejects = 0, 0
    reject_reasons: list[str] = []
    for ag, txt, err in res:
        if err or not txt:
            continue
        try:
            obj = extract_json_object(txt)
            if bool(obj.get("approve", False)):
                approvals += 1
            else:
                rejects += 1
                reject_reasons.append(f"{ag.slot_id}: {str(obj.get('reason', ''))[:80]}")
        except Exception:
            continue
    voted = approvals + rejects
    if voted == 0:
        return True, "0/6 auditors returned JSON; falling back to AST + Layer-0 Math Veto"
    needed = math.ceil(voted / 2)
    passed = approvals >= needed
    return passed, f"Quorum {approvals}/{voted} approved" + (f" | rejections={reject_reasons[:2]}" if not passed else "")


def _pick_target_function(vision_defects: list[dict[str, Any]], iteration: int) -> str:
    part_map = {
        "rim": "_sector_angles_for_ring",
        "spoke": "_sector_angles_for_ring",
        "tire": "_build_tire",
        "rotor": "_build_brake_rotor",
        "caliper": "_build_brake_caliper",
        "brake": "_build_brake_caliper",
    }
    for d in vision_defects:
        p_str = str(d.get("part", "")).lower()
        for key, fn in part_map.items():
            if key in p_str:
                return fn
    cycle = ("_sector_angles_for_ring", "_build_brake_caliper", "_build_tire", "_build_brake_rotor")
    return cycle[(iteration - 1) % len(cycle)]


def run_competitive_coders(
    council: MultiProviderCouncil,
    champion_code: str,
    design_params: dict[str, Any],
    math_audit: dict[str, Any],
    vision_defects: list[dict[str, Any]],
    failed_attempts: list[str],
    memory: list[dict[str, Any]],
    iteration: int,
) -> list[tuple[AgentSlot, str, str, str]]:
    agents = council.squad("Squad-2-Coders")
    if not agents:
        return []
    mem_text = "\n".join(f"- [{d.get('id')}] {d.get('rule')}" for d in memory[-8:])
    checks = math_audit.get("checks") or {}
    cur_tris = int(checks.get("total_tris", 52000))
    rem_tris = max(0, 65000 - cur_tris)
    cal_clear = checks.get("caliper_to_rim_min_clearance_mm", "N/A")

    def call_coder(idx: int, ag: AgentSlot) -> tuple[AgentSlot, str | None, str, str, str | None]:
        if ag.slot_id in ("A04", "A05"):
            focus = (
                "Focus on SubD twin-V spoke width taper, concavity, and caliper sweep proportions."
                if ag.slot_id == "A04"
                else "Focus on liquid satin gunmetal rim color & roughness, Brembo caliper red tone, and tread groove depth."
            )
            prompt = (
                f"You are {ag.role} ({ag.slot_id}), a Forza/GT7 Automotive CAD Parameter Specialist.\n"
                f"{focus}\n"
                "Propose a surgical `DESIGN_PARAMS` JSON update to elevate visual realism WITHOUT breaking 100/100 Math.\n\n"
                f"CURRENT DESIGN_PARAMS:\n{json.dumps(design_params, indent=2)}\n\n"
                f"ALLOWED BOUNDS:\n{json.dumps(PARAM_BOUNDS, indent=2)}\n"
                "Also allowed: `rim_color_rgb` [r,g,b], `caliper_color_rgb` [r,g,b].\n\n"
                f"VISION DEFECTS:\n{json.dumps(vision_defects[:8], indent=2)}\n\n"
                f"AVOID PAST FAILURES:\n{json.dumps(failed_attempts[-4:], indent=2)}\n\n"
                'Respond ONLY with JSON: {"params": {<only keys to update>}, "rationale": "short reason"}'
            )
            try:
                raw = council._call_single(ag, prompt, None, expect_json=True, max_tokens=2048, stagger_s=idx * 0.6)
                obj = extract_json_object(raw)
                patch = obj.get("params") if isinstance(obj.get("params"), dict) else obj
                ok_p, new_code, summary, diff_text = apply_design_params_patch(champion_code, patch)
                if not ok_p:
                    return ag, None, "", "", summary
                return ag, new_code, summary, diff_text, None
            except Exception as exc:
                return ag, None, "", "", str(exc)
        else:
            target_fn = _pick_target_function(vision_defects, iteration)
            current_fn_src = extract_function_source(champion_code, target_fn)
            if not current_fn_src:
                return ag, None, "", "", f"Could not extract {target_fn}()"
            prompt = (
                f"You are {ag.role} ({ag.slot_id}), a Forza/GT7 Senior Blender 4.2.0 LTS Python CAD Engineer.\n"
                f"Upgrade ONLY the single function `{target_fn}` to fix the Vision Reviewer's defects while preserving "
                "all existing features, exact function signature, 3-size ETRTO scaling (17/19/21\"), zero collisions, and 3-material caliper slots.\n\n"
                f"LIVE TELEMETRY: current_tris={cur_tris} (remaining budget <= {rem_tris} tris under 65,000 cap) | "
                f"caliper_to_rim_clearance={cal_clear} mm (must stay >= 4.0 mm).\n\n"
                "HARD CONTRACT:\n"
                f"1. Keep the EXACT signature of `def {target_fn}(...)`.\n"
                "2. Preserve all 3 material slots on `Brake_Caliper` (append BEFORE `bm.to_mesh()`), SubD cast rim fillets, CNC hex lugs, cooling vanes, brake pads, and pipes.\n"
                "3. Allowed existing helpers: `_assign_mat`, `_eval_subd_to_bmesh`, `_add_closed_cylinder`, `_add_cnc_hex_lug`, "
                "`_add_curved_arc_slab`, `_add_curved_pipe`, `_add_radial_valve_stem`, `_add_clean_box_uv`, `_sector_angles_for_ring`, `DESIGN_PARAMS`, `math`, `bmesh`, `bpy`, `Vector`.\n"
                "4. NO `use_auto_smooth`, NO boolean modifiers, NO extra mesh objects.\n\n"
                f"REGRESSION RULES:\n{mem_text}\n\n"
                f"VISION DEFECTS:\n{json.dumps(vision_defects[:8], indent=2)}\n\n"
                f"DO NOT REPEAT:\n{json.dumps(failed_attempts[-4:], indent=2)}\n\n"
                f"CURRENT `{target_fn}` IMPLEMENTATION:\n```python\n{current_fn_src}\n```\n\n"
                'Respond ONLY with valid JSON: {"function_name": "' + target_fn + '", "code": "<full updated def ... function source>"}'
            )
            try:
                raw = council._call_single(ag, prompt, None, expect_json=True, max_tokens=8192, stagger_s=idx * 0.6)
                obj = extract_json_object(raw)
                fn_name = str(obj.get("function_name") or target_fn)
                fn_code = str(obj.get("code") or "")
                ok_f, new_code, summary, diff_text = apply_function_patch(champion_code, fn_name, fn_code)
                if not ok_f:
                    return ag, None, "", "", summary
                return ag, new_code, summary, diff_text, None
            except Exception as exc:
                return ag, None, "", "", str(exc)

    candidates: list[tuple[AgentSlot, str, str, str]] = []
    with ThreadPoolExecutor(max_workers=len(agents)) as ex:
        futs = [ex.submit(call_coder, i, ag) for i, ag in enumerate(agents)]
        for fut in as_completed(futs):
            ag, code, summary, diff_text, err = fut.result()
            if err or not code:
                print(f"  [CODER {ag.slot_id} {ag.provider}/{ag.model}] SKIP/ERR: {err}", flush=True)
            else:
                candidates.append((ag, code, summary, diff_text))
    candidates.sort(key=lambda item: item[0].slot_id)
    return candidates


def run_tribunal_and_memory_update(
    council: MultiProviderCouncil,
    champion: dict[str, Any],
    history: list[dict[str, Any]],
    memory: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    def build_prompt(ag: AgentSlot) -> str:
        return (
            f"You are {ag.role} ({ag.slot_id}) on the Apex-Forge Release Tribunal.\n"
            f"Final Champion: Iteration #{champion['iteration']} | Math={champion['math_score']}/100 (sizes={champion['report']['audit'].get('size_scores')}) | Blind Vision={champion['vision_score']}/100.\n"
            f"Evolution History:\n{json.dumps(history, indent=2)}\n"
            f"Existing Defect Memory IDs: {[d.get('id') for d in memory]}\n\n"
            'Respond ONLY with JSON: {"verdict": "SHIP|ITERATE", "summary": "1-sentence buyer verdict", "new_memory_rule": null or {"part": "tire|rim|rotor|caliper", "symptom": "...", "root_cause": "...", "rule": "..."}}'
        )

    res = council.run_squad_parallel("Squad-4-Tribunal", build_prompt, expect_json=True, max_tokens=4096)
    verdicts: list[str] = []
    existing_rules = {str(d.get("rule", "")).lower().strip() for d in memory}
    next_id = len(memory) + 1

    for ag, txt, err in res:
        if err or not txt:
            continue
        try:
            obj = extract_json_object(txt)
            verdicts.append(f"**{ag.slot_id} ({ag.role}):** `{obj.get('verdict', 'INFO')}` — {obj.get('summary', '')}")
            nr = obj.get("new_memory_rule")
            if isinstance(nr, dict) and nr.get("rule") and str(nr["rule"]).lower().strip() not in existing_rules:
                entry = {
                    "id": f"DEF-{next_id:03d}",
                    "part": str(nr.get("part", "wheel")),
                    "symptom": str(nr.get("symptom", ""))[:140],
                    "root_cause": str(nr.get("root_cause", ""))[:140],
                    "rule": str(nr.get("rule", ""))[:220],
                }
                memory.append(entry)
                existing_rules.add(entry["rule"].lower().strip())
                next_id += 1
        except Exception:
            continue
    return memory, verdicts


def upload_to_hf_vault(out_dir: Path, part_code: str, vault_name: str, champion: dict[str, Any]) -> str:
    token = (os.environ.get("HF_TOKEN") or "").strip()
    if not token or not vault_name:
        return "SKIPPED (HF_TOKEN or vault name not set)"
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return "SKIPPED (huggingface_hub not installed)"

    try:
        api = HfApi(token=token)
        who = api.whoami()
        username = who.get("name") or who.get("user")
        repo_id = vault_name if "/" in vault_name else f"{username}/{vault_name}"
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)

        meta = {
            "part_code": part_code,
            "category": "wheel_brake_kit",
            "spec": champion["report"].get("spec"),
            "design_params": champion["report"].get("design_params"),
            "math_score": champion["math_score"],
            "size_scores": champion["report"]["audit"].get("size_scores"),
            "vision_score": champion["vision_score"] if champion["vision_valid"] else None,
            "total_tris": champion["total_tris"],
            "files": {
                "blend": f"parts/wheels/{part_code}/champion_wheel.blend",
                "fbx": f"parts/wheels/{part_code}/champion_wheel.fbx",
                "glb": f"parts/wheels/{part_code}/champion_wheel.glb",
                "webp_glb": f"parts/wheels/{part_code}/champion_wheel_webp.glb",
                "design_py": f"parts/wheels/{part_code}/champion_wheel_design.py",
                "contact_sheet": f"parts/wheels/{part_code}/renders/00_contact_sheet_2x2.png",
                "marketplace_hero": f"parts/wheels/{part_code}/renders/05_marketplace_hero_clean.png",
            },
            "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (out_dir / "part_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(out_dir),
            path_in_repo=f"parts/wheels/{part_code}",
            ignore_patterns=["*.flag"],
            commit_message=f"vault({part_code}): Math={champion['math_score']} Vision={champion['vision_score']}",
        )
        return f"UPLOADED -> https://huggingface.co/datasets/{repo_id}/tree/main/parts/wheels/{part_code}"
    except Exception as exc:
        return f"UPLOAD_FAILED (build preserved): {str(exc)[:180]}"


def is_strictly_better(cand_math: int, cand_vis: int, champ_math: int, champ_vis: int, min_vis_gain: int = 2) -> tuple[bool, str]:
    if cand_math < champ_math:
        return False, f"REJECTED: Math regressed ({cand_math} < {champ_math})"
    if cand_math > champ_math:
        return True, f"PROMOTED: Math improved ({champ_math} -> {cand_math})"
    if cand_vis >= champ_vis + min_vis_gain:
        return True, f"PROMOTED: Math locked at {cand_math}, Blind Vision improved ({champ_vis} -> {cand_vis})"
    return False, f"REJECTED: No meaningful gain (Math {cand_math}=={champ_math}, Vision {cand_vis} vs {champ_vis})"


def write_summary(
    council: MultiProviderCouncil,
    history: list[dict[str, Any]],
    champion: dict[str, Any],
    verdicts: list[str],
    vault_status: str,
    part_code: str,
    out_dir: Path,
) -> None:
    vis_disp = f"{champion['vision_score']}/100 (median)" if champion["vision_valid"] else "UNSCORED"
    lines = [
        f"## Apex-Forge 15-Agent Autonomous Wheel Evolution (`{part_code}`)",
        "",
        f"- **Winning Champion:** `Iteration #{champion['iteration']}` (`promoted={champion['iteration'] > 0}`)",
        f"- **Tier-1 Math Score (3-Size Min):** `{champion['math_score']}/100` | **Per-Size Fuzz (`17\"/19\"/21\"`):** `{champion['report']['audit'].get('size_scores')}`",
        f"- **Tier-2 True Blind Vision Quorum:** `{vis_disp}` | **Total Tris (19\"):** `{champion['total_tris']}`",
        f"- **Hugging Face Vault:** `{vault_status}`",
        "",
        "### Evolution Ratchet History",
        "| Iter | Coder | Status | Math (17/19/21 Min) | Blind Vision | Tris | Decision / Reason |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in history:
        reason = str(h.get("reason", "")).replace("\n", " ").replace("|", "/")[:130]
        lines.append(
            f"| `#{h['iteration']}` | `{h.get('coder', '-')}` | `{h['status']}` | {h.get('math_score', '-')} | {h.get('vision_score', '-')} | {h.get('total_tris', '-')} | {reason} |"
        )
    if verdicts:
        lines.extend(["", "### Squad-4 Release Tribunal Verdicts"])
        for v in verdicts:
            lines.append(f"- {v}")
    lines.append("")
    lines.extend(council.attendance_markdown())

    text = "\n".join(lines) + "\n"
    (out_dir / "evolution_summary.md").write_text(text, encoding="utf-8")
    summary_env = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_env:
        with open(summary_env, "a", encoding="utf-8") as fh:
            fh.write(text)


def main() -> int:
    p = argparse.ArgumentParser(description="15-Agent Zero-Regression Wheel Evolution Controller.")
    p.add_argument("--engine", type=Path, default=Path("parts/wheel_engine.py"))
    p.add_argument("--design", type=Path, default=Path("parts/wheel_design.py"))
    p.add_argument("--memory", type=Path, default=Path("memory/defect_registry.jsonl"))
    p.add_argument("--out-dir", type=Path, default=Path("output_champion"))
    p.add_argument("--part-code", default="WHL-001")
    p.add_argument("--hf-vault-name", default="")
    p.add_argument("--max-iterations", type=int, default=0)
    p.add_argument("--max-minutes", type=int, default=70)
    p.add_argument("--tex-size", type=int, default=2048)
    p.add_argument("--render-res", type=int, default=768)
    p.add_argument("--render-samples", type=int, default=28)
    p.add_argument("--target-vision", type=int, default=97)
    args = p.parse_args()

    max_iters = max(0, min(12, args.max_iterations))
    memory = load_defect_memory(args.memory)
    initial_mem_len = len(memory)

    council = MultiProviderCouncil()
    council.discover_and_assign_15_agents()
    print(f"[COUNCIL] Discovery: {council.discovery_notes}", flush=True)
    for a in council.roster:
        print(f"  {a.slot_id} [{a.squad}] -> {a.provider}/{a.model}", flush=True)

    work_root = Path(tempfile.mkdtemp(prefix="apex_15agent_"))
    started = time.time()
    history: list[dict[str, Any]] = []
    failed_attempts: list[str] = []

    try:
        base_code = args.design.read_text(encoding="utf-8")
        seen_hashes: set[str] = {hashlib.sha256(base_code.encode("utf-8")).hexdigest()}
        iter0_dir = work_root / "iter_0"
        ok, rep0, err0 = run_blender_build(args.engine, args.design, iter0_dir, args.tex_size, args.render_res, args.render_samples)
        if not ok:
            raise RuntimeError(f"Baseline wheel_design.py failed to build:\n{err0}")

        math0 = int(rep0["audit"]["math_score"])
        vis_ok0, vis0, defects0 = run_blind_vision_quorum(council, rep0, memory)
        ai_can_evolve = vis_ok0 and bool(council.squad("Squad-2-Coders"))
        if not vis_ok0:
            print("[EVOLVE] Baseline vision quorum failed; halting AI edits to protect verified Baseline.", flush=True)

        champion = {
            "iteration": 0,
            "code": base_code,
            "dir": iter0_dir,
            "report": rep0,
            "math_score": math0,
            "hard_pass": bool(rep0["audit"]["hard_pass"]),
            "vision_score": vis0,
            "vision_valid": vis_ok0,
            "vision_defects": defects0,
            "total_tris": rep0["audit"]["checks"].get("total_tris", 0),
        }
        history.append({
            "iteration": 0,
            "coder": "BASELINE",
            "status": "CHAMPION_BASE",
            "math_score": champion["math_score"],
            "vision_score": vis0 if vis_ok0 else "UNSCORED",
            "total_tris": champion["total_tris"],
            "reason": f"Sizes={rep0['audit'].get('size_scores')} | penalties={len(rep0['audit']['penalties'])}",
        })

        for it in range(1, max_iters + 1):
            if not ai_can_evolve:
                break
            if (time.time() - started) / 60.0 >= args.max_minutes:
                print(f"[EVOLVE] Soft time cap ({args.max_minutes}m) reached.", flush=True)
                break
            if champion["hard_pass"] and champion["vision_valid"] and champion["vision_score"] >= args.target_vision:
                print(f"[EVOLVE] Target perfection reached (Math=100, Blind Vision={champion['vision_score']})!", flush=True)
                break

            print(f"\n=== ITERATION {it}/{max_iters}: Squad-2 Surgical Coders ===", flush=True)
            proposals = run_competitive_coders(
                council,
                champion["code"],
                champion["report"].get("design_params") or {},
                champion["report"]["audit"],
                champion["vision_defects"],
                failed_attempts,
                memory,
                it,
            )
            if not proposals:
                history.append({"iteration": it, "coder": "SQUAD-2", "status": "NO_PROPOSALS", "reason": "All coders returned error or no delta"})
                continue

            round_winners: list[dict[str, Any]] = []
            for idx_c, (coder_ag, cand_code, patch_note, audit_snippet) in enumerate(proposals):
                tag = f"{coder_ag.slot_id}:{coder_ag.provider}"
                safe, safe_msg = ast_safety_check(cand_code)
                if not safe:
                    failed_attempts.append(f"{tag} AST blocked: {safe_msg}")
                    history.append({"iteration": it, "coder": tag, "status": "AST_REJECTED", "reason": safe_msg})
                    continue

                cand_hash = hashlib.sha256(cand_code.encode("utf-8")).hexdigest()
                if cand_hash in seen_hashes:
                    msg = f"Duplicate candidate skipped ({patch_note})"
                    history.append({"iteration": it, "coder": tag, "status": "DUP_SKIPPED", "reason": msg})
                    continue
                seen_hashes.add(cand_hash)

                audit_ok, audit_msg = run_prerun_code_audit(council, audit_snippet, patch_note, memory)
                if not audit_ok:
                    failed_attempts.append(f"{tag} Squad-3 blocked: {audit_msg}")
                    history.append({"iteration": it, "coder": tag, "status": "AUDIT_REJECTED", "reason": audit_msg})
                    continue

                cand_dir = work_root / f"iter_{it}_c{idx_c}"
                cand_py = work_root / f"wheel_cand_{it}_{idx_c}.py"
                cand_py.write_text(cand_code, encoding="utf-8")

                ok, cand_rep, cand_err = run_blender_build(args.engine, cand_py, cand_dir, args.tex_size, args.render_res, args.render_samples)
                if not ok:
                    msg = f"Blender crash: {cand_err[-240:]}"
                    failed_attempts.append(f"{tag} {msg}")
                    history.append({"iteration": it, "coder": tag, "status": "CRASH_ROLLBACK", "reason": msg})
                    continue

                c_math = int(cand_rep["audit"]["math_score"])
                c_tris = cand_rep["audit"]["checks"].get("total_tris", 0)
                if c_math < champion["math_score"]:
                    reason = f"Math regressed ({c_math} < {champion['math_score']}) sizes={cand_rep['audit'].get('size_scores')}"
                    failed_attempts.append(f"{tag} {reason}")
                    history.append({"iteration": it, "coder": tag, "status": "MATH_ROLLBACK", "math_score": c_math, "vision_score": "-", "total_tris": c_tris, "reason": reason})
                    continue

                v_ok, c_vis, c_defs = run_blind_vision_quorum(council, cand_rep, memory)
                if not v_ok:
                    history.append({"iteration": it, "coder": tag, "status": "VISION_ERR", "math_score": c_math, "vision_score": "ERR", "total_tris": c_tris, "reason": "Vision quorum failed"})
                    continue

                better, reason = is_strictly_better(c_math, c_vis, champion["math_score"], champion["vision_score"])
                full_reason = f"{reason} ({patch_note})"
                if better:
                    round_winners.append({
                        "iteration": it,
                        "coder": tag,
                        "code": cand_code,
                        "dir": cand_dir,
                        "report": cand_rep,
                        "math_score": c_math,
                        "hard_pass": bool(cand_rep["audit"]["hard_pass"]),
                        "vision_score": c_vis,
                        "vision_valid": True,
                        "vision_defects": c_defs,
                        "total_tris": c_tris,
                        "reason": full_reason,
                    })
                else:
                    failed_attempts.append(f"{tag} {full_reason}")
                    history.append({"iteration": it, "coder": tag, "status": "ROLLBACK", "math_score": c_math, "vision_score": c_vis, "total_tris": c_tris, "reason": full_reason})

            if round_winners:
                round_winners.sort(key=lambda c: (c["math_score"], c["vision_score"]), reverse=True)
                best = round_winners[0]
                champion = best
                for idx_w, w in enumerate(round_winners):
                    history.append({
                        "iteration": it,
                        "coder": w["coder"],
                        "status": "NEW_CHAMPION" if idx_w == 0 else "RUNNER_UP",
                        "math_score": w["math_score"],
                        "vision_score": w["vision_score"],
                        "total_tris": w["total_tris"],
                        "reason": w["reason"],
                    })
                print(f"[ITER {it}] NEW CHAMPION by {best['coder']} -> Math={champion['math_score']} Blind Vision={champion['vision_score']}", flush=True)

        memory, verdicts = run_tribunal_and_memory_update(council, champion, history, memory)

        if args.out_dir.exists():
            shutil.rmtree(args.out_dir)
        shutil.copytree(champion["dir"], args.out_dir)
        (args.out_dir / "champion_wheel_design.py").write_text(champion["code"], encoding="utf-8")
        save_defect_memory(args.out_dir / "defect_registry.jsonl", memory)
        (args.out_dir / "evolution_history.json").write_text(
            json.dumps({"part_code": args.part_code, "champion_iteration": champion["iteration"], "history": history, "verdicts": verdicts}, indent=2),
            encoding="utf-8",
        )
        if champion["iteration"] > 0:
            (args.out_dir / "promoted.flag").write_text("promoted\n", encoding="utf-8")
        if len(memory) > initial_mem_len:
            (args.out_dir / "memory_updated.flag").write_text("updated\n", encoding="utf-8")

        vault_status = upload_to_hf_vault(args.out_dir, args.part_code, args.hf_vault_name, champion)
        write_summary(council, history, champion, verdicts, vault_status, args.part_code, args.out_dir)
        print(f"\n[DONE] Champion #{champion['iteration']} saved | Vault: {vault_status}", flush=True)
        return 0
    finally:
        shutil.rmtree(work_root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
