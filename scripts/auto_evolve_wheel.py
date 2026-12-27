#!/usr/bin/env python3
"""Apex-Forge 15-Agent Autonomous Self-Evolving Wheel Controller — Production v5.0 (True Blind Vision).

Upgrades from live run audit:
  - 100% TRUE BLIND Vision Quorum: NEVER leaks `math_score` or `penalties` into Squad-1 Vision,
    preventing sycophantic 98/100 scores on low-detail meshes.
  - Enforces a strict 5-pillar Forza/GT7 Automotive Realism Rubric (auto-caps <= 45 if tire looks
    glossy/chrome/bald or spokes look like thin sticks).
  - Raises default `--target-vision` to 97 and lowers `min_vis_gain` to 2 so all 15 agents actively
    evolve the wheel past baseline toward showroom quality.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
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


def extract_python_source(raw: str) -> str:
    cleaned = strip_think_blocks(raw)
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        with_entry = [b.strip() for b in blocks if "build_wheel_assembly" in b]
        chosen = max(with_entry, key=len) if with_entry else max(blocks, key=len).strip()
        return chosen + "\n"
    return cleaned.strip() + "\n"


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
    """Squad 1 (3 unique Vision models): 100% BLIND harsh Forza/GT7 visual evaluation (NO math score leak!)."""
    views = [Path(p) for p in (report.get("renders") or []) if Path(p).is_file()]
    sheet = Path(report.get("contact_sheet") or "")
    imgs_by_prov = {
        "google": [sheet] if sheet.is_file() else views[:1],
        "default": [sheet] if sheet.is_file() else views[:1],
    }
    mem_text = "\n".join(f"- [{d.get('id')}] {d.get('rule')}" for d in memory[-10:])

    def build_prompt(ag: AgentSlot) -> str:
        return (
            f"You are {ag.role} ({ag.slot_id}), a brutal Lead Vehicle Artist from Forza Motorsport / Gran Turismo.\n"
            "Inspect ONLY the 2x2 diagnostic contact sheet of a sports wheel + brake kit:\n"
            "  Top-Left: Hero 3/4 | Top-Right: Macro Caliper & Tread Zoom | Bottom-Left: Horizontal Zebra Class-A | Bottom-Right: 50% Cutaway.\n\n"
            "SCORE STRICTLY AGAINST REAL-WORLD AUTOMOTIVE STANDARDS (0-100 total = sum of 5 pillars, 0-20 each):\n"
            "  1. Tire Realism (0-20): Must be matte dark charcoal rubber with deep visible 3D circumferential grooves, sculpted shoulder tread blocks, and smooth rounded sidewall. ZERO chrome/mirror reflection, ZERO polygon facets.\n"
            "  2. Forged Alloy Rim (0-20): Muscular concave sculpted Y-spokes (not thin sticks), stepped outer lip, solid center cap, recessed hex lug bolts, and valve stem.\n"
            "  3. 2-Piece Brake Rotor (0-20): Distinct dark center hat with mounting bobbins, brushed iron friction ring, sharp cross-drilled holes/slots, and vented outer edge.\n"
            "  4. 6-Piston Brake Caliper (0-20): Bold sculpted crimson/red monoblock body with piston domes & bridge ribs, clearly visible behind spokes with clean clearance.\n"
            "  5. Showroom Polish & Zebra Continuity (0-20): Smooth Class-A zebra stripes on rim/sidewall, crisp material contrast, zero floating or clipping parts.\n\n"
            "HARD PENALTY CAPS:\n"
            "  - If the tire looks glossy/chrome/plastic OR completely bald without 3D tread -> total vision_score MUST be <= 45.\n"
            "  - If the rim spokes look like plain thin flat sticks without sculpting -> total vision_score MUST be <= 60.\n"
            "  - Reserve 90+ ONLY for genuine AAA Forza-grade photorealistic geometry and materials.\n\n"
            f"Historical defect rules to watch for:\n{mem_text}\n\n"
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


def run_prerun_code_audit(council: MultiProviderCouncil, cand_code: str, memory: list[dict[str, Any]]) -> tuple[bool, str]:
    auditors = council.squad("Squad-3-Auditors")
    if not auditors:
        return True, "No live auditors; AST + Layer-0 Blender gate active"
    mem_text = "\n".join(f"- [{d.get('id')}] {d.get('rule')}" for d in memory[-8:])

    def build_prompt(ag: AgentSlot) -> str:
        return (
            f"You are {ag.role} ({ag.slot_id}). Audit this Blender 4.2.0 LTS Python file `parts/wheel_design.py`.\n"
            "Reject ONLY for real crashes, Blender 4.2 incompatibilities, hardcoded sizes breaking 17/19/21-inch fuzzing, extra mesh objects beyond the 4 required, or collisions.\n"
            f"Regression rules:\n{mem_text}\n\n"
            f"CODE:\n```python\n{cand_code[:14000]}\n```\n\n"
            'Respond ONLY with JSON: {"approve": true|false, "reason": "short concrete finding"}'
        )

    res = council.run_squad_parallel("Squad-3-Auditors", build_prompt, expect_json=True, max_tokens=2048)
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


def run_competitive_coders(
    council: MultiProviderCouncil,
    champion_code: str,
    math_audit: dict[str, Any],
    vision_defects: list[dict[str, Any]],
    failed_attempts: list[str],
    memory: list[dict[str, Any]],
) -> list[tuple[AgentSlot, str]]:
    mem_text = "\n".join(f"- [{d.get('id')}] {d.get('rule')}" for d in memory[-10:])

    def build_prompt(ag: AgentSlot) -> str:
        return (
            f"You are {ag.role} ({ag.slot_id}), a Forza/GT7 Senior Blender 4.2.0 LTS Python CAD Engineer.\n"
            "Upgrade `parts/wheel_design.py` to fix the Vision Artist defects and elevate photoreal automotive detail "
            "(3D tire tread blocks & grooves, sculpted concave forged Y-spokes, stepped barrel lip, 2-piece vented rotor, "
            "6-piston caliper domes/ribs) while keeping 100/100 Math across 17\", 19\", and 21\" ETRTO fuzz sizes and <= 32,000 tris.\n\n"
            "HARD CONTRACT:\n"
            "1. Keep `DESIGN_PARAMS` and `build_wheel_assembly(spec, engine)`.\n"
            "2. Strictly 4 manifold mesh objects: `Tire_Rubber`, `Rim_Alloy`, `Brake_Rotor`, `Brake_Caliper`.\n"
            "3. Derive ALL rotor/barrel/hub/caliper coordinates from `spec` (NEVER hardcode 19-inch radii!).\n"
            "4. Allowed imports ONLY: `__future__`, `math`, `typing`, `bmesh`, `bpy`, `mathutils`.\n"
            "5. NO `use_auto_smooth`, NO boolean modifiers, NO custom shader nodes (use ONLY `engine['materials'][name]`).\n"
            "6. Keep symmetric Tire profile starting at `(0.0, r_bead + 0.014)` and preserve `barrel_faces` cylindrical UVs.\n"
            "7. Output ONLY the full Python file inside a single ```python ... ``` fence.\n\n"
            f"REGRESSION RULES:\n{mem_text}\n\n"
            f"CURRENT MATH AUDIT:\n{json.dumps(math_audit, indent=2)}\n\n"
            f"LEAD ARTIST VISION DEFECTS TO FIX:\n{json.dumps(vision_defects[:10], indent=2)}\n\n"
            f"DO NOT REPEAT THESE FAILURES:\n{json.dumps(failed_attempts[-5:], indent=2)}\n\n"
            f"CURRENT CHAMPION CODE:\n```python\n{champion_code}\n```"
        )

    raw_res = council.run_squad_parallel("Squad-2-Coders", build_prompt, expect_json=False, max_tokens=16384)
    candidates: list[tuple[AgentSlot, str]] = []
    for ag, txt, err in raw_res:
        if err or not txt:
            print(f"  [CODER {ag.slot_id} {ag.provider}/{ag.model}] ERR: {err}", flush=True)
            continue
        candidates.append((ag, extract_python_source(txt)))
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

    res = council.run_squad_parallel("Squad-4-Tribunal", build_prompt, expect_json=True, max_tokens=2048)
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
    p.add_argument("--max-iterations", type=int, default=3)
    p.add_argument("--max-minutes", type=int, default=70)
    p.add_argument("--tex-size", type=int, default=2048)
    p.add_argument("--render-res", type=int, default=640)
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

            print(f"\n=== ITERATION {it}/{max_iters}: Squad-2 Competitive Coders ===", flush=True)
            proposals = run_competitive_coders(
                council,
                champion["code"],
                champion["report"]["audit"],
                champion["vision_defects"],
                failed_attempts,
                memory,
            )
            if not proposals:
                history.append({"iteration": it, "coder": "SQUAD-2", "status": "NO_PROPOSALS", "reason": "All coders returned error"})
                continue

            round_winners: list[dict[str, Any]] = []
            for idx_c, (coder_ag, cand_code) in enumerate(proposals):
                tag = f"{coder_ag.slot_id}:{coder_ag.provider}"
                safe, safe_msg = ast_safety_check(cand_code)
                if not safe:
                    failed_attempts.append(f"{tag} AST blocked: {safe_msg}")
                    history.append({"iteration": it, "coder": tag, "status": "AST_REJECTED", "reason": safe_msg})
                    continue

                audit_ok, audit_msg = run_prerun_code_audit(council, cand_code, memory)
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
                        "reason": reason,
                    })
                else:
                    failed_attempts.append(f"{tag} {reason}")
                    history.append({"iteration": it, "coder": tag, "status": "ROLLBACK", "math_score": c_math, "vision_score": c_vis, "total_tris": c_tris, "reason": reason})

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
