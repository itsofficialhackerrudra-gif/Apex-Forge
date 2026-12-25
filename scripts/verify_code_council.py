#!/usr/bin/env python3
"""5-Layer Multi-AI Code Verification Council + Real Machine Dry-Run Gate.

Layers:
  1. Static AST & Rule Guard (syntax check + hard ban on Voxel Remesh / unguarded Blender 3/4 traps).
  2. Blind 3-Agent Review Panel (#1 Math/Geometry, #5 Blender API, #13 Edge-Case/Crash).
  3. Minority Veto Collector (any single dissenting agent forces leader audit with evidence).
  4. Real Machine Truth-Test (runs actual Headless Blender --dry-run and verifies all 4 exports + renders).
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
            "Audit bounding-box scaling, bottom-center pivot, length-axis detection for underbody kit, and triangle decimation math.",
        ),
        (
            5,
            "Blender 3.x/4.x API Auditor",
            "Audit bpy/bmesh API calls for compatibility across Blender 3.6, 4.0, and 4.2 headless mode (no GUI/OpenGL crashes, valid FBX/GLB/WebP kwargs).",
        ),
        (
            13,
            "Crash & Edge-Case Auditor",
            "Find hidden runtime crashes: empty meshes, missing materials, Cycles CPU headless failures, file-path or export bugs.",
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
            res, meta = router.call_json(agent_id, sys_prompt, user_prompt, max_tokens=1600, temperature=0.1)
            verdict = str(res.get("verdict", "PASS")).upper()
            blocking = res.get("blocking_issues") or []
            reviews.append(
                {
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
                    "role": role_title,
                    "agent": {"agent_id": agent_id, "model": "error"},
                    "verdict": "WARN",
                    "blocking_issues": [],
                    "notes": f"reviewer unavailable: {exc}",
                }
            )
        time.sleep(2.0)
    return reviews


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
        "42000",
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
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-20:])
        return {
            "pass": False,
            "elapsed_s": elapsed,
            "error": f"Blender exit={proc.returncode}: {tail[:500]}",
            "stats": {},
        }

    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    required_exports = ("blend", "fbx", "glb", "webp_glb")
    missing = [k for k in required_exports if k not in stats.get("exports", {}) or stats["exports"][k]["bytes"] < 100]
    underbody_render = tmp_dir / "renders" / "dryrun_car_underbody.png"
    if not underbody_render.is_file() or underbody_render.stat().st_size < 500:
        missing.append("underbody_render_png")
    if stats.get("underbody_tris", 0) <= 0:
        missing.append("underbody_geometry")

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return {
        "pass": len(missing) == 0,
        "elapsed_s": elapsed,
        "missing": missing,
        "stats": stats,
    }


def layer5_leader_decision(
    router: AgentRouter,
    l1: dict[str, Any],
    reviews: list[dict[str, Any]],
    l4: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    dissenters = [r for r in reviews if r["verdict"] == "FAIL"]
    if not l1["pass"] or not l4["pass"]:
        return {
            "decision": "REJECT",
            "minority_veto_triggered": bool(dissenters),
            "reason": "Failed deterministic Layer 1 static guard or Layer 4 real Headless Blender dry-run.",
        }, {"agent_id": 0, "name": "deterministic_gate", "model": "machine_truth"}

    sys_prompt = (
        "You are Agent #3, the Final Verification Leader. "
        "Synthesize all 3 blind reviews, evaluate any minority veto objectively against the REAL Headless Blender dry-run proof, "
        "and decide APPROVE or REJECT before Kaggle GPU execution."
    )
    user_prompt = f"""
Layer 1 Static Guard (no Voxel Remesh, valid AST):
{json.dumps(l1, indent=2)}

Layer 2 & 3 Blind Panel Reviews (Minority Veto count: {len(dissenters)}):
{json.dumps(reviews, indent=2)}

Layer 4 REAL Headless Blender Machine Dry-Run Proof (actual execution):
{json.dumps(l4, indent=2)}

Rules:
- If a dissenting reviewer raised a real bug that Layer 4 dry-run did NOT exercise (e.g. real GLB import path bug or scale bug), REJECT and explain why.
- If Layer 4 real machine execution disproves a false alarm from a reviewer, explain why and APPROVE.

Return JSON with this exact schema:
{{
  "decision": "APPROVE" or "REJECT",
  "minority_veto_triggered": true or false,
  "reason": "clear 2-sentence engineering justification"
}}
"""
    try:
        verdict, meta = router.call_json(3, sys_prompt, user_prompt, max_tokens=1200, temperature=0.1)
        decision = str(verdict.get("decision", "APPROVE")).upper()
        verdict["decision"] = "APPROVE" if decision == "APPROVE" else "REJECT"
        return verdict, meta
    except RouterError as exc:
        # Machine truth passed; only fail if a minority reviewer flagged a concrete issue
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
    lines = [
        f"## 5-Layer Code Verification Council — **{leader['decision']}**",
        "",
        f"- **Layer 1 (Static & No-Voxel Guard):** `{'PASS' if report['layer1_static']['pass'] else 'FAIL'}`",
        f"- **Layer 4 (Real Headless Blender Dry-Run):** `{'PASS' if l4['pass'] else 'FAIL'}` ({l4.get('elapsed_s', '?')}s, Blender `{l4.get('stats', {}).get('blender_version', 'n/a')}`)",
        f"- **Layer 5 Leader (#{report['leader_agent']['agent_id']} `{report['leader_agent']['model']}`):** **{leader['decision']}** — {leader['reason']}",
        "",
        "| Reviewer Role | Agent | Verdict | Notes |",
        "|---|---|---|---|",
    ]
    for r in report["layer2_reviews"]:
        lines.append(
            f"| {r['role']} | #{r['agent']['agent_id']} `{r['agent']['model']}` | **{r['verdict']}** | {str(r['notes']).replace('|', '/')} |"
        )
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

    print("\n=== Layer 2 & 3: Blind 3-Agent Review Panel ===", flush=True)
    reviews = layer2_blind_panel(router, code)
    for r in reviews:
        print(f"  - {r['role']} (#{r['agent']['agent_id']}): {r['verdict']} | {r['notes']}", flush=True)

    print("\n=== Layer 4: Real Headless Blender Machine Dry-Run ===", flush=True)
    l4 = layer4_real_blender_dryrun(args.target)
    print(f"  - Dry-run PASS={l4['pass']} ({l4.get('elapsed_s', '?')}s)", flush=True)
    if not l4["pass"]:
        print(f"  - Error/Missing: {l4.get('error') or l4.get('missing')}", flush=True)

    print("\n=== Layer 5: Leader Final Decision ===", flush=True)
    leader, leader_agent = layer5_leader_decision(router, l1, reviews, l4)
    print(f"  - DECISION: {leader['decision']} | {leader['reason']}", flush=True)

    report = {
        "target": str(args.target),
        "layer1_static": l1,
        "layer2_reviews": reviews,
        "layer4_dryrun": l4,
        "layer5_leader": leader,
        "leader_agent": leader_agent,
    }
    args.report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_github_summary(report)
    return 0 if leader["decision"] == "APPROVE" else 1


if __name__ == "__main__":
    sys.exit(main())
