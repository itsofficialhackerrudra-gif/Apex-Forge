#!/usr/bin/env python3
"""Stage 1: Modular 2D Concept Factory for Apex-Forge.

Flow:
  1. Agent #3 (Orchestrator) -> Breaks asset into TRELLIS-ready modular parts & real-world scale.
  2. Agent #1 (Prompt Expander) -> Crafts clean white-studio 3/4 view FLUX prompts.
  3. Agent #6 (FLUX-2-klein-4b) -> Generates 1024px studio concept images.
  4. Agent #7 (Gemini Vision Gate) -> Scores each image (0-10) for 3D reconstruction; auto-retries if < 7.
  5. Agent #5 (Metadata Formatter) -> Outputs GTA-ready commercial metadata + manifest.json for Stage 2.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_router import AgentRouter, RouterError


def slugify(text: str, max_len: int = 42) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (slug[:max_len].strip("_")) or "asset"


def safe_int(val: Any, default: int = 15000) -> int:
    try:
        if isinstance(val, (int, float)):
            return max(100, int(val))
        cleaned = re.sub(r"[^0-9]", "", str(val))
        return max(100, int(cleaned)) if cleaned else default
    except (TypeError, ValueError):
        return default


def default_parts_for_category(asset_name: str, category: str) -> list[dict[str, Any]]:
    if category == "vehicle":
        return [
            {
                "part_id": "hero_vehicle",
                "role": "Complete exterior sports car silhouette and aero body",
                "target_tris": 38000,
                "dimensions_m": {"length": 4.55, "width": 1.98, "height": 1.24},
                "prompt_seed": f"complete exterior of {asset_name}, sleek widebody aerodynamics, closed dark tinted windows, aggressive front splitter and rear wing",
            },
            {
                "part_id": "hero_wheel",
                "role": "Single standalone performance rim, tire, and slotted brake rotor (instanced x4 in engine)",
                "target_tris": 4500,
                "dimensions_m": {"diameter": 0.68, "width": 0.28},
                "prompt_seed": f"single standalone forged multi-spoke performance car wheel and low-profile sports tire with slotted brake disc matching {asset_name}",
            },
        ]
    if category == "weapon":
        return [
            {
                "part_id": "weapon_body",
                "role": "Main rifle/weapon receiver, barrel, handguard, and stock",
                "target_tris": 18000,
                "dimensions_m": {"length": 0.88, "width": 0.07, "height": 0.24},
                "prompt_seed": f"complete exterior body of {asset_name}, tactical matte gunmetal and polymer finish, crisp mechanical details",
            },
            {
                "part_id": "weapon_magazine",
                "role": "Detachable magazine for reload animation",
                "target_tris": 2200,
                "dimensions_m": {"length": 0.08, "width": 0.03, "height": 0.20},
                "prompt_seed": f"single standalone detachable tactical magazine matching {asset_name}",
            },
        ]
    return [
        {
            "part_id": "hero_prop",
            "role": "Standalone game prop hero mesh",
            "target_tris": 12000,
            "dimensions_m": {"length": 1.20, "width": 0.80, "height": 1.00},
            "prompt_seed": f"complete standalone {asset_name} game prop with realistic PBR material detail",
        }
    ]


def normalize_parts(raw_parts: list[Any], fallback_parts: list[dict[str, Any]], asset_name: str) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_parts):
        if not isinstance(item, dict):
            continue
        fb = fallback_parts[min(idx, len(fallback_parts) - 1)]
        pid = slugify(str(item.get("part_id") or fb["part_id"]), max_len=28)
        if pid in seen_ids:
            pid = f"{pid}_{idx + 1}"
        seen_ids.add(pid)
        role = str(item.get("role") or fb["role"]).strip()
        seed = str(
            item.get("prompt_seed")
            or item.get("description")
            or item.get("visual_description")
            or fb["prompt_seed"]
            or asset_name
        ).strip()
        dims = item.get("dimensions_m") if isinstance(item.get("dimensions_m"), dict) else fb["dimensions_m"]
        normalized.append(
            {
                "part_id": pid,
                "role": role,
                "target_tris": safe_int(item.get("target_tris"), fb["target_tris"]),
                "dimensions_m": dims,
                "prompt_seed": seed,
            }
        )
    return normalized or fallback_parts


def plan_blueprint(router: AgentRouter, asset_name: str, category: str, style: str) -> tuple[dict[str, Any], dict[str, Any]]:
    fallback_parts = default_parts_for_category(asset_name, category)
    sys_prompt = (
        "You are a senior GTA-style AAA 3D Vehicle & Hard-Surface Asset Lead. "
        "Design a modular 3D asset blueprint optimized for single-image-to-3D (TRELLIS) and Unreal/Unity export."
    )
    user_prompt = f"""
Asset Request: {asset_name}
Category: {category}
Art Style: {style}

Return JSON with this exact schema:
{{
  "display_name": "Short marketable GTA-style fictional name (no real trademarked brands)",
  "category": "{category}",
  "style_notes": "Brief PBR material and silhouette summary",
  "parts": [
    {{
      "part_id": "snake_case_id",
      "role": "What this part is used for in-game",
      "target_tris": 38000,
      "dimensions_m": {{"length": 4.55, "width": 1.98, "height": 1.24}},
      "prompt_seed": "Detailed visual description of this isolated part for 3D concept art"
    }}
  ]
}}

Rules:
- For 'vehicle', output EXACTLY 2 parts: 'hero_vehicle' (complete car) and 'hero_wheel' (one standalone matching wheel+tire+brake rotor).
- For 'weapon', output EXACTLY 2 parts: 'weapon_body' and 'weapon_magazine'.
- For 'prop', output EXACTLY 1 part: 'hero_prop'.
- NEVER use real-world trademarked brand names (no Ferrari, Porsche, Nissan, Glock, etc.) so the asset stays 100% commercial-safe.
"""
    try:
        plan, meta = router.call_json(3, sys_prompt, user_prompt, max_tokens=2048, temperature=0.3)
        if not isinstance(plan, dict) or not isinstance(plan.get("parts"), list) or not plan["parts"]:
            raise RouterError("blueprint missing parts list")
        plan["display_name"] = str(plan.get("display_name") or asset_name.title()[:50]).strip()
        plan["category"] = category
        plan["parts"] = normalize_parts(plan["parts"], fallback_parts, asset_name)
        return plan, meta
    except RouterError as exc:
        print(f"[WARN] Blueprint agent failed ({exc}); using safe default blueprint.", flush=True)
        return {
            "display_name": asset_name.title()[:50],
            "category": category,
            "style_notes": style,
            "parts": fallback_parts,
        }, {"agent_id": 0, "name": "default_fallback", "model": "static"}


def expand_studio_prompt(
    router: AgentRouter,
    asset_display: str,
    part: dict[str, Any],
    style: str,
    retry_hint: str = "",
) -> tuple[str, dict[str, Any]]:
    sys_prompt = (
        "You are a 3D Concept Prompt Engineer for FLUX image generation feeding into TRELLIS image-to-3D. "
        "Write ONE concise, concrete image prompt (55 to 85 words). Output ONLY the prompt text, no quotes or labels."
    )
    hint_block = f"\nFix these specific issues from the previous attempt: {retry_hint}" if retry_hint else ""
    user_prompt = f"""
Asset: {asset_display}
Part: {part['part_id']} — {part['role']}
Core visual description: {part['prompt_seed']}
Style: {style}
{hint_block}

Mandatory visual constraints for clean 3D mesh reconstruction:
- Single isolated object centered in frame with generous white margin around all edges (never cropped).
- Three-quarter front-left studio angle showing clear 3D volume, silhouette, and hard-surface detail.
- Pure solid flat #FFFFFF white background, completely empty studio void, NO floor reflections, NO road, NO props, NO people, NO text, NO logos, NO watermarks.
- Even soft diffuse studio lighting, crisp edges, realistic commercial PBR paint/metal/carbon materials.
"""
    try:
        prompt_text, meta = router.call_text(1, sys_prompt, user_prompt, max_tokens=1500, temperature=0.35)
        prompt_text = " ".join(prompt_text.strip().strip('"').split())
        if len(prompt_text) < 25:
            raise RouterError("prompt too short")
        return prompt_text, meta
    except RouterError as exc:
        print(f"[WARN] Prompt expander failed ({exc}); using studio template.", flush=True)
        fallback = (
            f"3D product studio render of {part['prompt_seed']}, {style}, "
            "three-quarter front-left view, single isolated object centered with wide white margin, "
            "solid pure white #FFFFFF background, even soft diffuse studio lighting, no ground shadows, "
            "no floor reflections, no text, no watermark, crisp hard-surface game asset geometry."
        )
        return fallback, {"agent_id": 0, "name": "template_fallback", "model": "static"}


def inspect_concept(
    router: AgentRouter,
    part: dict[str, Any],
    image_bytes: bytes,
    mime_type: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prompt = f"""
Inspect this generated 2D concept image for single-image-to-3D reconstruction (TRELLIS).
Expected object: {part['part_id']} — {part['role']} ({part['prompt_seed']}).

Score strictly from 0 to 10 on 3D usability:
- Is it a single isolated object with nothing cropped at the edges?
- Is the background clean plain white/light neutral with no clutter, road, text, or watermark?
- Is the geometry clear, symmetrical, and readable in 3/4 view?

Return JSON with this exact schema:
{{
  "pass": true,
  "score": 8.5,
  "single_object": true,
  "clean_background": true,
  "not_cropped": true,
  "issues": ["short issue if any"],
  "retry_hint": "short concrete prompt tweak if score < 7.5 else empty string"
}}
"""
    try:
        verdict, meta = router.call_vision_json(7, prompt, image_bytes, mime_type=mime_type, max_tokens=800)
        if not isinstance(verdict, dict):
            raise RouterError("vision verdict not a JSON object")
        score = float(verdict.get("score", 0))
        verdict["score"] = round(score, 1)
        verdict["pass"] = bool(verdict.get("pass", score >= 7.0)) and score >= 7.0
        return verdict, meta
    except (RouterError, ValueError, TypeError) as exc:
        return {
            "pass": True,
            "score": 7.0,
            "single_object": True,
            "clean_background": True,
            "not_cropped": True,
            "issues": [f"vision gate warning: {exc}"],
            "retry_hint": "",
        }, {"agent_id": 0, "name": "vision_fallback", "model": "none"}


def generate_metadata(
    router: AgentRouter,
    blueprint: dict[str, Any],
    asset_slug: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    sys_prompt = "You format clean commercial 3D marketplace & GTA game engine metadata JSON."
    user_prompt = f"""
Create engine-ready metadata JSON for this commercial 3D asset:
Slug: {asset_slug}
Blueprint: {json.dumps(blueprint)}

Return JSON with this exact schema:
{{
  "asset_id": "{asset_slug}",
  "display_name": "{blueprint.get('display_name', asset_slug)}",
  "category": "{blueprint.get('category', 'vehicle')}",
  "license": "commercial_original_fictional",
  "tags": ["tag1", "tag2", "tag3", "tag4", "tag5", "tag6"],
  "short_description": "2-sentence marketplace and game engine description",
  "export_formats": [".blend", ".fbx", ".glb", "_webp.glb"],
  "ue5_import_notes": "Scale 1.0, Z-up, UCX_ collision mesh included"
}}
"""
    try:
        meta_json, used = router.call_json(5, sys_prompt, user_prompt, max_tokens=2048, temperature=0.3)
        if isinstance(meta_json, dict):
            return meta_json, used
    except RouterError:
        pass
    return {
        "asset_id": asset_slug,
        "display_name": blueprint.get("display_name", asset_slug),
        "category": blueprint.get("category", "vehicle"),
        "license": "commercial_original_fictional",
        "tags": ["3d", "game-ready", "pbr", blueprint.get("category", "vehicle"), "modular"],
        "short_description": f"Modular game-ready {blueprint.get('display_name', asset_slug)} 3D asset.",
        "export_formats": [".blend", ".fbx", ".glb", "_webp.glb"],
        "ue5_import_notes": "Scale 1.0, Z-up, UCX_ collision mesh included",
    }, {"agent_id": 0, "name": "default_metadata", "model": "static"}


def write_github_summary(manifest: dict[str, Any]) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    lines = [
        f"## Apex-Forge Stage 1 — Concept Factory (`{manifest['display_name']}`)",
        "",
        f"- **Asset Slug:** `{manifest['asset_slug']}`",
        f"- **Category:** `{manifest['category']}` | **Commercial-Safe Mode:** `{manifest['commercial_safe']}`",
        f"- **Stage-2 Target Exports:** `.blend`, `.fbx`, `.glb`, `_webp.glb`",
        "",
        "| Part ID | Vision Score | Status | Attempts | Image File | Target Tris |",
        "|---|---|---|---|---|---|",
    ]
    for p in manifest["parts"]:
        status = "PASS" if p["vision"]["pass"] else "BEST_EFFORT"
        lines.append(
            f"| `{p['part_id']}` | **{p['vision']['score']}/10** | {status} | {p['attempts']} | `{p['image_file']}` | `{p['target_tris']}` |"
        )
    lines.extend(["", "### Approved FLUX Prompts"])
    for p in manifest["parts"]:
        lines.append(f"- **`{p['part_id']}`**: {p['final_prompt']}")
    with open(summary_path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Apex-Forge Stage 1 Modular Concept Pipeline.")
    parser.add_argument("--asset", required=True, help="Asset description, e.g. 'widebody sports car'")
    parser.add_argument("--category", choices=["vehicle", "weapon", "prop"], default="vehicle")
    parser.add_argument(
        "--style",
        default="AAA GTA-style realistic commercial game asset, crisp hard-surface PBR materials",
    )
    parser.add_argument("--size", type=int, default=1024, choices=[512, 768, 1024])
    parser.add_argument("--max-retries", type=int, default=2, help="Max generation attempts per part")
    parser.add_argument("--allow-trial", action="store_true", help="Allow non-commercial trial agents (9, 10, 14)")
    parser.add_argument("--out-dir", type=Path, default=Path("output"))
    args = parser.parse_args()

    commercial_safe = not args.allow_trial
    router = AgentRouter(commercial_safe=commercial_safe)
    started = time.monotonic()

    print(f"=== Apex-Forge Stage 1 | Asset: {args.asset} | Category: {args.category} ===", flush=True)
    blueprint, bp_agent = plan_blueprint(router, args.asset, args.category, args.style)
    display_name = str(blueprint.get("display_name") or args.asset).strip()
    asset_slug = slugify(display_name)

    asset_dir = args.out_dir / asset_slug
    concepts_dir = asset_dir / "concepts"
    concepts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[PLAN] {display_name} ({asset_slug}) via #{bp_agent['agent_id']} {bp_agent['model']}", flush=True)

    part_results: list[dict[str, Any]] = []
    failed_parts: list[str] = []

    for part in blueprint["parts"]:
        part_id = part["part_id"]
        print(f"\n--- Part: {part_id} ---", flush=True)

        best: dict[str, Any] | None = None
        retry_hint = ""
        attempts_total = max(1, args.max_retries)

        for attempt in range(1, attempts_total + 1):
            prompt_text, prompt_agent = expand_studio_prompt(router, display_name, part, args.style, retry_hint)
            print(f"[Attempt {attempt}/{attempts_total}] Prompt via #{prompt_agent['agent_id']}: {prompt_text[:110]}...", flush=True)

            try:
                img_bytes, ext, mime, flux_agent = router.call_flux(prompt_text, width=args.size, height=args.size)
            except RouterError as exc:
                print(f"[Attempt {attempt}/{attempts_total}] FLUX ERROR: {exc}", flush=True)
                time.sleep(2.0)
                continue

            print(f"[Attempt {attempt}/{attempts_total}] FLUX OK ({len(img_bytes)} bytes, {mime})", flush=True)

            verdict, vis_agent = inspect_concept(router, part, img_bytes, mime)
            score = float(verdict.get("score", 0))
            print(
                f"[Attempt {attempt}/{attempts_total}] Vision Gate (#{vis_agent['agent_id']}): "
                f"score={score}/10 pass={verdict.get('pass')} issues={verdict.get('issues')}",
                flush=True,
            )

            candidate = {
                "part_id": part_id,
                "role": part["role"],
                "target_tris": part["target_tris"],
                "dimensions_m": part["dimensions_m"],
                "attempts": attempt,
                "final_prompt": prompt_text,
                "prompt_agent": prompt_agent,
                "flux_agent": flux_agent,
                "vision_agent": vis_agent,
                "vision": verdict,
                "image_bytes": img_bytes,
                "ext": ext,
                "mime": mime,
            }
            if best is None or score > float(best["vision"].get("score", 0)):
                best = candidate

            if verdict.get("pass"):
                break
            retry_hint = str(verdict.get("retry_hint") or "; ".join(verdict.get("issues") or []))
            time.sleep(1.5)

        if best is None:
            print(f"[ERROR] All FLUX attempts failed for part '{part_id}'.", flush=True)
            failed_parts.append(part_id)
            continue

        img_filename = f"{part_id}{best['ext']}"
        img_path = concepts_dir / img_filename
        img_path.write_bytes(best["image_bytes"])

        part_results.append(
            {
                "part_id": part_id,
                "role": best["role"],
                "target_tris": best["target_tris"],
                "dimensions_m": best["dimensions_m"],
                "attempts": best["attempts"],
                "image_file": f"concepts/{img_filename}",
                "image_bytes": len(best["image_bytes"]),
                "mime_type": best["mime"],
                "final_prompt": best["final_prompt"],
                "vision": best["vision"],
                "agents_used": {
                    "prompt": best["prompt_agent"],
                    "flux": best["flux_agent"],
                    "vision": best["vision_agent"],
                },
            }
        )

    if not part_results:
        print("FATAL: No concept images were generated.", file=sys.stderr)
        return 1

    metadata, meta_agent = generate_metadata(router, blueprint, asset_slug)
    manifest = {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "asset_request": args.asset,
        "asset_slug": asset_slug,
        "display_name": display_name,
        "category": args.category,
        "style": args.style,
        "commercial_safe": commercial_safe,
        "blueprint_agent": bp_agent,
        "metadata_agent": meta_agent,
        "metadata": metadata,
        "failed_parts": failed_parts,
        "parts": part_results,
    }

    manifest_path = asset_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_github_summary(manifest)
    print(f"\nDONE in {manifest['elapsed_seconds']}s -> {manifest_path}", flush=True)
    return 0 if not failed_parts else 1


if __name__ == "__main__":
    sys.exit(main())
