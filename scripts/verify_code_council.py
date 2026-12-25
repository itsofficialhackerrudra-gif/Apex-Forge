#!/usr/bin/env python3
"""5-Layer Multi-AI Code Verification Council + Real Machine Dry-Run Gate.

Layers:
  1. Static AST & Rule Guard (syntax check + hard ban on Voxel Remesh / unguarded Blender 3/4 traps).
  2. Blind 3-Agent Review Panel (#1 Math/Geometry, #5 Blender API, #13 Edge-Case/Crash).
  3. Minority Veto Cross-Examination (if any single agent dissents, opposing reviewers must audit that exact bug and CONCEDE or REBUT with proof).
  4. Real Machine Truth-Test (runs actual Headless Blender --dry-run testing decimation, 4.55m scale, underbody, low-poly UCX_, 4 exports, and 5 renders).
  5. Leader Final Verdict (#3 gpt-oss-120b) synthesizes Layers 1-4 into APPROVE or REJECT.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_router import AgentRouter, RouterError


def layer1_static_guard(script_path: Path) -> dict[str, Any]:
    code = script_path.read_text(encoding="utf-8")
    issues: list[str] = []

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"pass": False, "issues": [f"Python SyntaxError at line {exc.lineno}: {exc.msg}"]}

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value.upper()
            if val in ("REMESH", "VOXEL"):
                issues.append(f"Forbidden Voxel/Remesh constant '{node.value}' found at line {node.lineno}")

    if "use_auto_smooth" in code and "hasattr" not in code:
        issues.append("Unguarded mesh.use_auto_smooth breaks Blender 4.1+")

    return {
        "pass": len(issues) == 0,
        "lines": len(code.splitlines()),
        "issues": issues,
    }


def layer2_blind_panel(router: AgentRouter, code: str) -> list[dict[str, Any]]:
    panel = [
        (
            1,
            "Geometry & Math Auditor",
            "Audit glTF parent-transform preservation, bounding-box scaling, bottom-center pivot, measured floor-Z underbody kit, low-poly UCX hull, and decimation math.",
        ),
        (
            5,
            "Blender 3.x/4.x API Auditor",
            "Audit bpy/bmesh API calls for compatibility across Blender 3.6, 4.0, and 4.2 headless mode (no GUI/OpenGL crashes, safe FBX/GLB/WebP/Draco fallback).",
        ),
        (
            13,
            "Crash & Edge-Case Auditor",
            "Find hidden runtime crashes: empty meshes, hidden glTF nodes, missing materials, Cycles CPU headless failures, or file-path bugs.",
        ),
    ]

    reviews: list[dict[str, Any]] = []
    for agent_id, role_title, focus in panel:
        sys_prompt = (
            f"You are the {role_title} on an independent code-review council. "
            "Do NOT guess or invent fake bugs. Report ONLY real, verifiable code bugs."
        )
        user_prompt = f"""
Review this Blender Python script.
Focus: {focus}

Return JSON with this exact schema:
{{
  "verdict": "PASS" or "FAIL",
  "confidence": 0.95,
  "blocking_issues": [
    {{"line_hint": "function or line", "reason": "exact proven bug"}}
  ],
  "notes": "short 1-sentence assessment"
}}

Script:
{code}
"""
        try:
            res, meta = router.call_json(agent_id, sys_prompt, user_prompt, max_tokens=2400, temperature=0.1)
            verdict = str(res.get("verdict", "PASS")).upper()
            blocking = res.get("blocking_issues") or []
            reviews.append(
                {
                    "agent_id": agent_id,
                    "role": role_title,
                    "agent": meta,
                    "verdict": "FAIL" if (verdict == "FAIL" or blocking) else "PASS",
                    "blocking_issues": blocking,
                    "notes": str(res.get("notes", ""))[:240],
                }
            )
        except RouterError as exc:
            reviews.append(
                {
                    "agent_id": agent_id,
                    "role": role_title,
                    "agent": {"agent_id": agent_id, "model": "error"},
                    "verdict": "WARN",
                    "blocking_issues": [],
                    "notes": f"reviewer unavailable: {exc}",
                }
            )
        time.sleep(2.0)
    return reviews


def layer3_dissent_crossexam(
    router: AgentRouter,
    code: str,
    reviews: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """If ANY reviewer voted FAIL while others voted PASS, force opposing reviewers to verify the dissenter's exact claims."""
    dissenters = [r for r in reviews if r["verdict"] == "FAIL"]
    passers = [r for r in reviews if r["verdict"] == "PASS"]
    if not dissenters or not passers:
        return []

    claims = [
        {"raised_by": d["role"], "blocking_issues": d["blocking_issues"], "notes": d["notes"]}
        for d in dissenters
    ]
    debate: list[dict[str, Any]] = []
    for p in passers:
        sys_prompt = (
            "You previously passed this script, but a dissenting peer raised specific bug claims. "
            "Re-inspect those exact lines objectively. If the dissenter is right, CONCEDE; if they misread the code, REBUT with exact proof."
        )
        user_prompt = f"""
Dissenting Claims to Audit:
{json.dumps(claims, indent=2)}

Return JSON:
{{
  "stance": "CONCEDE" or "REBUT",
  "proof": "2-sentence technical verification citing the exact function/behavior"
}}

Script:
{code}
"""
        try:
            res, meta = router.call_json(p["agent_id"], sys_prompt, user_prompt, max_tokens=1800, temperature=0.1)
            debate.append(
                {
                    "reviewer": p["role"],
                    "agent": meta,
                    "stance": str(res.get("stance", "REBUT")).upper(),
                    "proof": str(res.get("proof", ""))[:260],
                }
            )
        except RouterError as exc:
            debate.append(
                {
                    "reviewer": p["role"],
                    "agent": {"agent_id": p["agent_id"], "model": "error"},
                    "stance": "WARN",
                    "proof": f"cross-exam error: {exc}",
                }
            )
        time.sleep(2.0)
    return debate


def layer4_real_blender_dryrun(script_path: Path) -> dict[str, Any]:
    blender_bin = shutil.which("blender")
    if not blender_bin:
        return {"pass": False, "error": "blender binary not installed on runner", "stats": {}}

    tmp_dir = Path(tempfile.mkdtemp(prefix="apex_dryrun_"))
    cmd = [
        blender_bin,
        "-b",
        "--factory-startup",
        "--python",
        str(script_path),
        "--",
        "--dry-run",
        "--out-dir",
        str(tmp_dir),
        "--part-id",
        "dryrun_car",
        "--target-tris",
        "450",
        "--target-size",
        "4.55",
    ]
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    except subprocess.TimeoutExpired:
        return {"pass": False, "error": "Blender dry-run timed out (>180s)", "stats": {}}

    elapsed = round(time.monotonic() - started, 2)
    stats_path = tmp_dir / "dryrun_car_stats.json"
    if proc.returncode != 0 or not stats_path.is_file():
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {
            "pass": False,
            "elapsed_s": elapsed,
            "error": f"Blender exit={proc.returncode}: {tail[:600]}",
            "stats": {},
        }

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    failures: list[str] = []

    for fmt in ("blend", "fbx", "glb", "webp_glb"):
        if fmt not in stats.get("exports", {}) or stats["exports"][fmt]["bytes"] < 100:
            failures.append(f"missing_or_empty_{fmt}")

    if stats.get("hero_tris", 999999) >= stats.get("raw_tris", 0):
        failures.append(f"decimation_did_not_reduce ({stats.get('raw_tris')} -> {stats.get('hero_tris')})")

    dims = stats.get("dimensions_m") or {}
    max_xy = max(float(dims.get("x", 0)), float(dims.get("y", 0)))
    if not (4.45 <= max_xy <= 4.65):
        failures.append(f"scale_out_of_tolerance ({max_xy}m != 4.55m)")

    if stats.get("underbody_tris", 0) <= 0:
        failures.append("underbody_geometry_missing")

    ucx_tris = int(stats.get("ucx_tris", 0))
    if not (4 <= ucx_tris <= 350):
        failures.append(f"ucx_tris_out_of_bounds ({ucx_tris})")

    underbody_render = tmp_dir / "renders" / "dryrun_car_underbody.png"
    if not underbody_render.is_file() or underbody_render.stat().st_size < 500:
        failures.append("underbody_render_png_missing")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {
        "pass": len(failures) == 0,
        "elapsed_s": elapsed,
        "failures": failures,
        "stats": stats,
    }


def layer5_leader_decision(
    router: AgentRouter,
    l1: dict[str, Any],
    reviews: list[dict[str, Any]],
    debate: list[dict[str, Any]],
    l4: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    dissenters = [r for r in reviews if r["verdict"] == "FAIL"]
    conceded = any(d["stance"] == "CONCEDE" for d in debate)

    if not l1["pass"] or not l4["pass"]:
        return {
            "decision": "REJECT",
            "minority_veto_triggered": bool(dissenters),
            "reason": "Failed deterministic Layer 1 static guard or Layer 4 real Headless Blender dry-run.",
        }, {"agent_id": 0, "name": "deterministic_gate", "model": "machine_truth"}

    if conceded:
        return {
            "decision": "REJECT",
            "minority_veto_triggered": True,
            "reason": "Minority veto upheld: peer reviewer CONCEDED a real bug during Layer 3 cross-examination.",
        }, {"agent_id": 0, "name": "minority_veto_gate", "model": "council_consensus"}

    sys_prompt = (
        "You are Agent #3, the Final Verification Leader. "
        "Synthesize all 3 blind reviews, Layer 3 dissent cross-examination, and Layer 4 REAL Headless Blender dry-run proof "
        "to decide APPROVE or REJECT before Kaggle GPU execution."
    )
    user_prompt = f"""
Layer 1 Static Guard (AST + No-Voxel):
{json.dumps(l1, indent=2)}

Layer 2 Blind Panel Reviews (Minority Veto count: {len(dissenters)}):
{json.dumps(reviews, indent=2)}

Layer 3 Dissent Cross-Examination:
{json.dumps(debate, indent=2)}

Layer 4 REAL Headless Blender Machine Dry-Run Proof (decimation, scale, underbody, UCX, 4 exports, 5 renders):
{json.dumps(l4, indent=2)}

Rules:
- If a dissenter proved a genuine bug in a code path Layer 4 did NOT test (e.g. real glTF import), REJECT.
- If Layer 4 real execution + Layer 3 rebuttal disproved a false alarm, APPROVE.

Return JSON:
{{
  "decision": "APPROVE" or "REJECT",
  "minority_veto_triggered": true or false,
  "reason": "clear 2-sentence engineering justification"
}}
"""
    try:
        verdict, meta = router.call_json(3, sys_prompt, user_prompt, max_tokens=1800, temperature=0.1)
        decision = str(verdict.get("decision", "APPROVE")).upper()
        verdict["decision"] = "APPROVE" if decision == "APPROVE" else "REJECT"
        return verdict, meta
    except RouterError as exc:
        return {
            "decision": "REJECT" if dissenters else "APPROVE",
            "minority_veto_triggered": bool(dissenters),
            "reason": f"Leader fallback ({exc}); Layer 4 real Blender dry-run passed.",
        }, {"agent_id": 0, "name": "leader_fallback", "model": "deterministic"}


def write_github_summary(report: dict[str, Any]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    leader = report["layer5_leader"]
    l4 = report["layer4_dryrun"]
    st = l4.get("stats") or {}
    lines = [
        f"## 5-Layer Code Verification Council — **{leader['decision']}**",
        "",
        f"- **Layer 1 (Static AST & No-Voxel Guard):** `{'PASS' if report['layer1_static']['pass'] else 'FAIL'}`",
        f"- **Layer 4 (Real Headless Blender Dry-Run):** `{'PASS' if l4['pass'] else 'FAIL'}` ({l4.get('elapsed_s', '?')}s, Blender `{st.get('blender_version', 'n/a')}`, decimation `{st.get('raw_tris', '?')}->{st.get('hero_tris', '?')}`, webp mode `{st.get('webp_export_mode', 'n/a')}`)",
        f"- **Layer 5 Leader (#{report['leader_agent']['agent_id']} `{report['leader_agent']['model']}`):** **{leader['decision']}** — {leader['reason']}",
        "",
        "| Reviewer Role | Agent | Verdict | Notes |",
        "|---|---|---|---|",
    ]
    for r in report["layer2_reviews"]:
        lines.append(
            f"| {r['role']} | #{r['agent']['agent_id']} `{r['agent']['model']}` | **{r['verdict']}** | {str(r['notes']).replace('|', '/')} |"
        )
    if report.get("layer3_debate"):
        lines.extend(["", "### Layer 3 Dissent Cross-Examination"])
        for d in report["layer3_debate"]:
            lines.append(f"- **{d['reviewer']}** (`{d['stance']}`): {d['proof']}")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 5-Layer Multi-AI Code Verification Council.")
    parser.add_argument("--target", type=Path, default=Path("scripts/blender_process.py"))
    parser.add_argument("--report-out", type=Path, default=Path("council_report.json"))
    args = parser.parse_args()

    router = AgentRouter(commercial_safe=True)
    code = args.target.read_text(encoding="utf-8")

    print("=== Layer 1: Static AST & No-Voxel Guard ===", flush=True)
    l1 = layer1_static_guard(args.target)
    print(json.dumps(l1, indent=2), flush=True)

    print("\n=== Layer 2: Blind 3-Agent Review Panel ===", flush=True)
    reviews = layer2_blind_panel(router, code)
    for r in reviews:
        print(f"  - {r['role']} (#{r['agent']['agent_id']}): {r['verdict']} | {r['notes']}", flush=True)

    print("\n=== Layer 3: Minority Veto Cross-Examination ===", flush=True)
    debate = layer3_dissent_crossexam(router, code, reviews)
    if not debate:
        print("  - Unanimous panel (no dissent cross-examination needed).", flush=True)
    else:
        for d in debate:
            print(f"  - {d['reviewer']}: {d['stance']} | {d['proof']}", flush=True)

    print("\n=== Layer 4: Real Headless Blender Machine Dry-Run ===", flush=True)
    l4 = layer4_real_blender_dryrun(args.target)
    print(f"  - Dry-run PASS={l4['pass']} ({l4.get('elapsed_s', '?')}s)", flush=True)
    if not l4["pass"]:
        print(f"  - Error/Failures: {l4.get('error') or l4.get('failures')}", flush=True)

    print("\n=== Layer 5: Leader Final Decision ===", flush=True)
    leader, leader_agent = layer5_leader_decision(router, l1, reviews, debate, l4)
    print(f"  - DECISION: {leader['decision']} | {leader['reason']}", flush=True)

    report = {
        "target": str(args.target),
        "layer1_static": l1,
        "layer2_reviews": reviews,
        "layer3_debate": debate,
        "layer4_dryrun": l4,
        "layer5_leader": leader,
        "leader_agent": leader_agent,
    }
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_github_summary(report)
    return 0 if leader["decision"] == "APPROVE" else 1


if __name__ == "__main__":
    sys.exit(main())
