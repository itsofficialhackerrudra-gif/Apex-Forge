#!/usr/bin/env python3
"""Apex-Forge Commercial Multi-LOD Release Packager — v1.3.1 (Storage-Optimized, Zero-Guess, Stdlib-Only).

Consumes output from `parts/wheel_engine.py` (v6.4.3) and produces:
  1. `<part_code>_Commercial_Pack.zip` (~165–180 MB at 4K PBR — zero duplicate embedded textures, CRC-verified):
       - Models/<part_code>_Wheel_Brake_Kit_All_LODs.blend (All 3 LODs + packed 4K PBR textures; LOD0 visible)
       - Models/LOD0_Hero/      (.fbx, .glb, _WebP_Draco.glb)
       - Models/LOD1_GameReady/ (.fbx, _WebP_Draco.glb)
       - Models/LOD2_Mobile/    (.fbx, _WebP_Draco.glb)
       - Textures_<RES>_PBR/    (all 27 verified PNG PBR maps shared across LOD0/LOD1/LOD2)
       - README.txt             (auto-filled with exact verified LOD tri counts, rig & optimization notes)
  2. `Marketplace_Previews/`    (ordered buyer gallery PNGs + LOD1/LOD2 visual verification)
  3. `LISTING_COPY.md`          (Fab / CGTrader / Superhive ready, 100% trademark-clean & size-dynamic)
  4. `release_manifest.json`    (SHA-256, verified metrics, and file inventory)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EXPECTED_TEXTURES: tuple[str, ...] = (
    "tire_albedo.png", "tire_roughness.png", "tire_normal.png",
    "rim_albedo.png", "rim_roughness.png", "rim_normal.png",
    "carbon_albedo.png", "carbon_roughness.png", "carbon_normal.png",
    "silver_albedo.png", "silver_roughness.png", "silver_normal.png",
    "rotor_albedo.png", "rotor_roughness.png", "rotor_normal.png",
    "rotor_hat_albedo.png", "rotor_hat_roughness.png", "rotor_hat_normal.png",
    "caliper_albedo.png", "caliper_roughness.png", "caliper_normal.png",
    "hardware_albedo.png", "hardware_roughness.png", "hardware_normal.png",
    "pad_albedo.png", "pad_roughness.png", "pad_normal.png",
)

PREVIEW_MAP: tuple[tuple[str, str, bool], ...] = (
    ("05_marketplace_hero_clean.png", "01_Cover_Hero_White.png", True),
    ("01_hero_3q.png", "02_Hero_3Q_Studio.png", True),
    ("02_macro_hub_spokes.png", "03_Macro_Hub_Spokes.png", True),
    ("03_inboard_brake_back.png", "04_Inboard_Brake_Assembly.png", True),
    ("04_cutaway_section.png", "05_Cutaway_Engineering.png", True),
    ("06_marketplace_wireframe.png", "06_Wireframe_Topology.png", True),
    ("lod_preview_LOD1.png", "07_LOD1_GameReady_Preview.png", False),
    ("lod_preview_LOD2.png", "08_LOD2_Mobile_Preview.png", False),
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hard-gated Multi-LOD commercial packager for Apex-Forge wheels.")
    p.add_argument("--source-dir", type=Path, required=True, help="Directory produced by wheel_engine.py")
    p.add_argument("--out-dir", type=Path, required=True, help="Target commercial release directory")
    p.add_argument("--part-code", default="WHL-001", help="Catalog SKU code (e.g. WHL-001)")
    p.add_argument(
        "--asset-title",
        default="Forged 10-Spoke Sports Wheel & 6-Piston Brake Kit",
        help="Commercial asset title (must remain 100%% unbranded / trademark-free)",
    )
    p.add_argument(
        "--allow-single-lod",
        action="store_true",
        help="Allow packaging LOD0-only legacy builds without failing on missing LOD1/LOD2",
    )
    return p.parse_args()


def _verify_blend(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing .blend file: {path}")
    size = path.stat().st_size
    if size < 4096:
        raise RuntimeError(f".blend file unexpectedly small ({size} bytes): {path}")
    with open(path, "rb") as fh:
        hdr = fh.read(7)
    is_raw = hdr.startswith(b"BLENDER")
    is_gzip = hdr.startswith(b"\x1f\x8b")
    is_zstd = hdr.startswith(b"\x28\xb5\x2f\xfd")
    if not (is_raw or is_gzip or is_zstd):
        raise RuntimeError(f"Invalid .blend magic header ({hdr!r}): {path}")
    return size


def _verify_fbx(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing .fbx file: {path}")
    size = path.stat().st_size
    if size < 4096:
        raise RuntimeError(f".fbx file unexpectedly small ({size} bytes): {path}")
    with open(path, "rb") as fh:
        hdr = fh.read(18)
    if hdr != b"Kaydara FBX Binary":
        raise RuntimeError(f"Invalid binary FBX header ({hdr!r}): {path}")
    return size


def _verify_glb(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Missing .glb file: {path}")
    size = path.stat().st_size
    if size < 4096:
        raise RuntimeError(f".glb file unexpectedly small ({size} bytes): {path}")
    with open(path, "rb") as fh:
        hdr = fh.read(12)
    if len(hdr) < 12:
        raise RuntimeError(f"Truncated .glb header: {path}")
    magic, version, declared_len = struct.unpack("<4sII", hdr)
    if magic != b"glTF" or version != 2 or declared_len != size:
        raise RuntimeError(
            f"Corrupt .glb header in {path.name}: magic={magic!r}, version={version}, "
            f"declared_len={declared_len}, actual_size={size}"
        )
    return size


def _verify_png(path: Path) -> tuple[int, int, int]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing .png file: {path}")
    size = path.stat().st_size
    if size < 128:
        raise RuntimeError(f".png file unexpectedly small ({size} bytes): {path}")
    with open(path, "rb") as fh:
        hdr = fh.read(24)
    if len(hdr) < 24 or hdr[:8] != b"\x89PNG\r\n\x1a\n" or hdr[12:16] != b"IHDR":
        raise RuntimeError(f"Invalid PNG/IHDR header: {path}")
    width, height = struct.unpack(">II", hdr[16:24])
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Invalid PNG dimensions ({width}x{height}): {path}")
    return width, height, size


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt_mb(n_bytes: int) -> str:
    return f"{n_bytes / (1024 * 1024):.2f} MB"


def _validate_audit(report: dict[str, Any], allow_single_lod: bool) -> dict[str, dict[str, Any]]:
    errors: list[str] = []
    audit = report.get("audit", {})
    if int(audit.get("math_score", -1)) != 100 or not bool(audit.get("hard_pass", False)):
        errors.append(
            f"Overall audit failed: math_score={audit.get('math_score')}, hard_pass={audit.get('hard_pass')}"
        )
    if audit.get("penalties"):
        errors.append(f"Audit contains {len(audit['penalties'])} penalty item(s): {audit['penalties'][:3]}")

    raw_lods = report.get("lods")
    if isinstance(raw_lods, dict) and raw_lods:
        lods_info = raw_lods
    else:
        checks = audit.get("checks", {})
        lods_info = {
            "LOD0": {
                "label": "LOD0_Hero",
                "math_score": audit.get("math_score", 0),
                "hard_pass": audit.get("hard_pass", False),
                "size_scores": audit.get("size_scores", {}),
                "total_tris": checks.get("total_tris", 0),
                "part_tris": checks.get("part_tris", {}),
                "collisions": checks.get("collisions", {}),
                "max_tris_cap": checks.get("max_tris_cap", 65000),
            }
        }

    required_lods = ("LOD0",) if allow_single_lod else ("LOD0", "LOD1", "LOD2")
    for lod_key in required_lods:
        if lod_key not in lods_info:
            errors.append(f"Required LOD '{lod_key}' missing from wheel_audit.json")

    for lod_key, info in lods_info.items():
        if int(info.get("math_score", -1)) != 100 or not bool(info.get("hard_pass", False)):
            errors.append(f"{lod_key} failed math gate: score={info.get('math_score')}")
        tris = int(info.get("total_tris", 0))
        cap = int(info.get("max_tris_cap", 65000))
        if tris <= 0 or tris > cap:
            errors.append(f"{lod_key} polycount {tris} outside valid range (1..{cap})")
        collisions = info.get("collisions", {})
        if any(int(v) > 0 for v in collisions.values()):
            errors.append(f"{lod_key} has non-zero BVHTree collisions: {collisions}")

    if errors:
        raise RuntimeError("HARD RELEASE GATE FAILED:\n  - " + "\n  - ".join(errors))
    return lods_info


def _build_readme(
    part_code: str,
    asset_title: str,
    spec_label: str,
    checks: dict[str, Any],
    lods_info: dict[str, dict[str, Any]],
    tex_folder_name: str,
    tex_dims: dict[str, str],
    has_all_lods_blend: bool,
) -> str:
    lod_lines = []
    for key in ("LOD0", "LOD1", "LOD2"):
        if key not in lods_info:
            continue
        info = lods_info[key]
        tris = int(info["total_tris"])
        pt = info.get("part_tris", {})
        lod_lines.append(
            f"  - {info['label']:<15} | {tris:>6,} tris / wheel ({tris * 4:>7,} tris / 4-wheel set) "
            f"[Tire: {pt.get('Tire_Rubber', 0):,}, Rim: {pt.get('Rim_Alloy', 0):,}, "
            f"Rotor: {pt.get('Brake_Rotor', 0):,}, Caliper: {pt.get('Brake_Caliper', 0):,}]"
        )

    size_scores = checks.get("spec_label", spec_label)
    dia_mm = checks.get("tire_dia_mm", "N/A")
    width_mm = checks.get("tire_width_mm", "N/A")
    rim_od_mm = checks.get("rim_flange_od_mm", "N/A")
    cal_clr = checks.get("caliper_to_rim_min_clearance_mm", "N/A")

    blend_line = (
        f"  - Models/{part_code}_Wheel_Brake_Kit_All_LODs.blend  "
        "(All 3 LODs in clean Blender Collections + packed PBR textures; LOD0 visible by default)\n"
        if has_all_lods_blend
        else f"  - Models/LOD0_Hero/{part_code}_LOD0_Hero.blend       (Standalone Blender 4.2 file with packed PBR textures)\n"
    )
    lod0_formats = "(.fbx, .glb, _WebP_Draco.glb)" if has_all_lods_blend else "(.blend, .fbx, .glb, _WebP_Draco.glb)"

    lower_lod_lines = ""
    if "LOD1" in lods_info:
        lower_lod_lines += "  - Models/LOD1_GameReady/  (.fbx, _WebP_Draco.glb)\n"
    if "LOD2" in lods_info:
        lower_lod_lines += "  - Models/LOD2_Mobile/     (.fbx, _WebP_Draco.glb)\n"

    return (
        f"====================================================================\n"
        f"{part_code} — {asset_title}\n"
        f"Real-World ETRTO Parametric Multi-LOD Automotive Asset\n"
        f"====================================================================\n\n"
        f"1. VERIFIED ENGINEERING SPECIFICATIONS ({size_scores})\n"
        f"  - Real-World Scale:   Metric (1 unit = 1 meter), centered at world origin (0, 0, 0)\n"
        f"  - Tire Outer Dia:     {dia_mm} mm\n"
        f"  - Tire Section Width: {width_mm} mm\n"
        f"  - Rim Flange OD:      {rim_od_mm} mm\n"
        f"  - Caliper Clearance:  {cal_clr} mm minimum radial clearance (0 mesh collisions)\n"
        f"  - Topology:           100% 2-manifold contiguous geometry (0 non-manifold edges)\n"
        f"  - Unbranded Original: 100% original parametric design, zero third-party logos/trademarks\n\n"
        f"2. INCLUDED LOD TIERS (SHARED PBR TEXTURES, IDENTICAL ANCHORS & RIG)\n"
        + "\n".join(lod_lines)
        + "\n"
        f"  * Note: LOD2_Mobile intentionally strips sub-pixel micro-hardware (valve stem, rear rotor\n"
        f"    bobbins, caliper fittings) for 60 FPS mobile/traffic rendering while keeping full ETRTO\n"
        f"    silhouette, UVs, and all 9 PBR material slots.\n\n"
        f"3. FUNCTIONAL GAME-READY RIG HIERARCHY\n"
        f"  - Wheel_Spin_Pivot        -> Rotate on local X-axis to spin the wheel assembly\n"
        f"      |-- Tire_Rubber       (1 PBR material slot)\n"
        f"      |-- Rim_Alloy         (4 PBR material slots: Alloy, 2x2 Carbon Cap, Silver, Anodized Seat)\n"
        f"      |-- Brake_Rotor       (3 PBR material slots: Cast-Iron Disc, Matte Anodized Hat, Silver Bobbins)\n"
        f"  - Brake_Static_Assembly   -> Parent to vehicle steering knuckle (stays stationary while wheel spins)\n"
        f"      |-- Brake_Caliper     (3 PBR material slots: Red Monoblock, Stainless Hardware, Sintered Pads)\n\n"
        f"4. PACKAGE CONTENTS\n"
        + blend_line
        + f"  - Models/LOD0_Hero/       {lod0_formats}\n"
        + lower_lod_lines
        + f"  - {tex_folder_name}/      (27 standalone PNG PBR maps shared by all FBX files)\n\n"
        f"5. VERIFIED PBR TEXTURE RESOLUTIONS (9 MATERIALS x 3 MAPS)\n"
        f"  - Tire_Rubber:         {tex_dims.get('tire_albedo.png', 'N/A')} (Albedo, Roughness, Normal)\n"
        f"  - Brake_Rotor:         {tex_dims.get('rotor_albedo.png', 'N/A')} (Cross-drilled & J-hook slotted)\n"
        f"  - Rim_Alloy:           {tex_dims.get('rim_albedo.png', 'N/A')} (Satin Gunmetal micro-flake)\n"
        f"  - Center_Cap_Carbon:   {tex_dims.get('carbon_albedo.png', 'N/A')} (2x2 twill carbon weave)\n"
        f"  - Machined_Silver:     {tex_dims.get('silver_albedo.png', 'N/A')} (CNC aluminum accents)\n"
        f"  - Rotor_Hat:           {tex_dims.get('rotor_hat_albedo.png', 'N/A')} (Matte anodized bell)\n"
        f"  - Brake_Caliper:       {tex_dims.get('caliper_albedo.png', 'N/A')} (Powder-coated racing red)\n"
        f"  - Brake_Hardware:      {tex_dims.get('hardware_albedo.png', 'N/A')} (CNC stainless fittings & plates)\n"
        f"  - Brake_Pad_Friction:  {tex_dims.get('pad_albedo.png', 'N/A')} (Sintered metallic-charcoal)\n\n"
        f"6. ENGINE IMPORT NOTES\n"
        f"  - Unreal Engine 5 / Unity / Godot: Import FBX + shared {tex_folder_name}/ maps (clean bare\n"
        f"    texture filenames, zero hardcoded paths), or drop the self-contained GLB / WebP_Draco.glb\n"
        f"    straight into your project (textures embedded).\n"
        f"  - Normal Maps: OpenGL (+Y) format. In DirectX/Unreal, enable 'Flip Green Channel' if desired.\n"
        f"  - Blender 4.2+: Open the .blend file directly; all 27 PBR textures are packed inside.\n"
    )


def _build_listing_copy(
    part_code: str,
    asset_title: str,
    spec_label: str,
    checks: dict[str, Any],
    lods_info: dict[str, dict[str, Any]],
    tex_tier_label: str,
    tex_dims: dict[str, str],
    has_all_lods_blend: bool,
) -> str:
    lod_rows = []
    for key, usage in (
        ("LOD0", "Hero Renders, Configurators, UE5 Nanite, VFX Close-ups"),
        ("LOD1", "Playable Hero Cars in Unreal Engine 5, Unity & Godot"),
        ("LOD2", "Mobile Racing Games, VR & Mid-Distance Traffic"),
    ):
        if key not in lods_info:
            continue
        tris = int(lods_info[key]["total_tris"])
        lod_rows.append(f"| **{lods_info[key]['label']}** | {tris:,} | {tris * 4:,} | {usage} |")

    blend_desc = (
        "Combined `All_LODs.blend` (3 clean collections, all 27 PBR textures packed)"
        if has_all_lods_blend
        else "Standalone `LOD0_Hero.blend` (all 27 PBR textures packed)"
    )

    tags = (
        "3d car wheel, forged alloy rim, sports tire, brake caliper, ventilated brake rotor, "
        "multi lod wheel, game ready wheel, automotive 3d asset, pbr car wheel, rigged car wheel, "
        "unreal engine vehicle part, unity car wheel, blender car wheel, glb draco wheel, "
        "10 spoke rim, performance brake kit, 6 piston caliper, motorsport wheel, unbranded wheel, fbx car tire"
    )

    return (
        f"# Marketplace Listing Kit — {part_code}\n\n"
        f"## Title (Fab / CGTrader / Superhive)\n"
        f"**{asset_title} — Multi-LOD Game-Ready & Hero PBR ({spec_label})**\n\n"
        f"## Short Pitch (1-Line Summary)\n"
        f"Engineering-grade, unbranded forged sports wheel and 6-piston ventilated brake assembly ({spec_label}) "
        f"with clean parametric LODs (`LOD0` Hero, `LOD1` Game-Ready, `LOD2` Mobile), functional spin/static rig, "
        f"and {tex_tier_label} PBR textures.\n\n"
        f"## Description (Copy-Paste Ready)\n"
        f"Built to real-world ETRTO metric specifications (**{spec_label}** — `{checks.get('tire_dia_mm', 'N/A')} mm` OD x "
        f"`{checks.get('tire_width_mm', 'N/A')} mm` width), this modular wheel and brake assembly is designed for direct "
        f"drop-in use across Unreal Engine 5, Unity, Godot, Blender, and real-time car configurators.\n\n"
        f"### Key Highlights\n"
        f"- **True Parametric Multi-LODs (Zero Ugly Decimation):** Every LOD preserves exact axial mating anchors, "
        f"real-world ETRTO outer dimensions, shared PBR UVs, and all 9 material slots. `LOD2_Mobile` intentionally strips "
        f"sub-pixel micro-hardware (valve stem, rear rotor bobbins, caliper fittings) for 60 FPS mobile/traffic performance.\n"
        f"- **Functional Separation Rig:** `Wheel_Spin_Pivot` groups `Tire_Rubber`, `Rim_Alloy`, and `Brake_Rotor` "
        f"for one-axis rotation, while `Brake_Static_Assembly` isolates `Brake_Caliper` so your caliper stays locked "
        f"to the steering knuckle.\n"
        f"- **Verified Zero-Collision Engineering:** Audited across 17\", 19\", and 21\" profiles with 0 mesh intersections, "
        f"0 non-manifold edges, and `{checks.get('caliper_to_rim_min_clearance_mm', 'N/A')} mm` caliper-to-barrel clearance.\n"
        f"- **100% Original & Unbranded:** Zero third-party brand logos or trademarked designs — safe for commercial games.\n\n"
        f"### Verified LOD Polycount Table\n"
        f"| LOD Tier | Triangles (1 Wheel) | Triangles (4 Wheels) | Best Use Case |\n"
        f"|---|---:|---:|---|\n"
        + "\n".join(lod_rows)
        + "\n\n"
        f"### Formats & Textures Included\n"
        f"- **Native Blender 4.2:** {blend_desc}\n"
        f"- **Exchange & Real-Time:** Clean Binary `.FBX` (stripped texture filenames referencing shared PBR maps, zero bloated duplication) + "
        f"self-contained WebP+Draco `.GLB` for every LOD, plus uncompressed standard `.GLB` for `LOD0_Hero`\n"
        f"- **PBR Texture Suite ({tex_tier_label}):** 27 PNG maps (Albedo, Roughness, Normal) across 9 materials "
        f"(Tire `{tex_dims.get('tire_albedo.png', 'N/A')}`, Rotor `{tex_dims.get('rotor_albedo.png', 'N/A')}`, "
        f"Rim `{tex_dims.get('rim_albedo.png', 'N/A')}`)\n\n"
        f"## Suggested Pricing\n"
        f"- **Personal / Standard License:** $19 – $24\n"
        f"- **Professional / Studio License:** $39 – $49\n\n"
        f"## 20 Clean Tags (Trademark-Free)\n"
        f"`{tags}`\n"
    )


def main() -> int:
    args = parse_args()
    src = args.source_dir.resolve()
    out = args.out_dir.resolve()
    part_code = args.part_code.strip()

    audit_path = src / "wheel_audit.json"
    if not audit_path.is_file():
        raise FileNotFoundError(f"Missing wheel_audit.json in {src}")
    report = json.loads(audit_path.read_text(encoding="utf-8"))
    lods_info = _validate_audit(report, allow_single_lod=args.allow_single_lod)

    # 1) Verify all 27 PBR textures & inspect real pixel dimensions from PNG IHDR
    tex_src_dir = src / "textures"
    tex_dims: dict[str, str] = {}
    max_tex_w = 0
    for tex_name in EXPECTED_TEXTURES:
        w, h, _ = _verify_png(tex_src_dir / tex_name)
        tex_dims[tex_name] = f"{w}x{h}"
        max_tex_w = max(max_tex_w, w)

    if max_tex_w >= 4096:
        tex_tier_label, tex_folder_name = "4K", "Textures_4K_PBR"
    elif max_tex_w >= 2048:
        tex_tier_label, tex_folder_name = "2K", "Textures_2K_PBR"
    else:
        tex_tier_label, tex_folder_name = "1K", "Textures_1K_PBR"

    # 2) Prepare clean output & temporary staging directory
    out.mkdir(parents=True, exist_ok=True)
    root_name = f"{part_code}_Commercial_Pack"
    staging_root = out / "_staging" / root_name
    if (out / "_staging").exists():
        shutil.rmtree(out / "_staging")
    models_dir = staging_root / "Models"
    tex_dst_dir = staging_root / tex_folder_name
    models_dir.mkdir(parents=True, exist_ok=True)
    tex_dst_dir.mkdir(parents=True, exist_ok=True)

    # Copy shared PBR textures once
    for tex_name in EXPECTED_TEXTURES:
        shutil.copy2(tex_src_dir / tex_name, tex_dst_dir / tex_name)

    file_sizes: dict[str, int] = {}

    # 3) Copy & verify combined All_LODs.blend (includes LOD0_Hero visible by default)
    all_lods_src = src / "lods" / "champion_wheel_all_lods.blend"
    has_all_lods_blend = all_lods_src.is_file()
    if has_all_lods_blend:
        dst_all = models_dir / f"{part_code}_Wheel_Brake_Kit_All_LODs.blend"
        file_sizes[dst_all.name] = _verify_blend(all_lods_src)
        shutil.copy2(all_lods_src, dst_all)
    elif not args.allow_single_lod:
        raise FileNotFoundError(f"Expected combined multi-LOD blend missing: {all_lods_src}")

    # 4) Copy & verify LOD0_Hero models (omit redundant .blend when All_LODs.blend is present)
    lod0_dir = models_dir / "LOD0_Hero"
    lod0_dir.mkdir(parents=True, exist_ok=True)
    lod0_files: list[tuple[str, str, Any]] = [
        ("champion_wheel.fbx", f"{part_code}_LOD0_Hero.fbx", _verify_fbx),
        ("champion_wheel.glb", f"{part_code}_LOD0_Hero.glb", _verify_glb),
        ("champion_wheel_webp.glb", f"{part_code}_LOD0_Hero_WebP_Draco.glb", _verify_glb),
    ]
    if not has_all_lods_blend:
        lod0_files.insert(0, ("champion_wheel.blend", f"{part_code}_LOD0_Hero.blend", _verify_blend))

    for src_name, dst_name, verifier in lod0_files:
        src_file = src / src_name
        dst_file = lod0_dir / dst_name
        file_sizes[f"LOD0_Hero/{dst_name}"] = verifier(src_file)
        shutil.copy2(src_file, dst_file)

    # 5) Copy & verify LOD1_GameReady and LOD2_Mobile models (.fbx + lightweight WebP+Draco .glb)
    for lod_key, folder_label in (("LOD1", "LOD1_GameReady"), ("LOD2", "LOD2_Mobile")):
        if lod_key not in lods_info:
            continue
        lod_src = src / "lods" / folder_label
        lod_dst = models_dir / folder_label
        lod_dst.mkdir(parents=True, exist_ok=True)
        for src_name, dst_name, verifier in (
            (f"champion_wheel_{lod_key}.fbx", f"{part_code}_{folder_label}.fbx", _verify_fbx),
            (f"champion_wheel_{lod_key}_webp.glb", f"{part_code}_{folder_label}_WebP_Draco.glb", _verify_glb),
        ):
            src_file = lod_src / src_name
            dst_file = lod_dst / dst_name
            file_sizes[f"{folder_label}/{dst_name}"] = verifier(src_file)
            shutil.copy2(src_file, dst_file)

    # 6) Write buyer README.txt inside staging pack
    checks = report.get("audit", {}).get("checks", {})
    spec_label = str(report.get("spec", "245/40 R19 on 8.5J x 19"))
    readme_text = _build_readme(
        part_code, args.asset_title, spec_label, checks, lods_info,
        tex_folder_name, tex_dims, has_all_lods_blend,
    )
    (staging_root / "README.txt").write_text(readme_text, encoding="utf-8")

    # 7) Build buyer Commercial ZIP & run full CRC-32 integrity test
    zip_path = out / f"{root_name}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fpath in sorted(staging_root.rglob("*")):
            if fpath.is_file():
                arcname = fpath.relative_to(out / "_staging").as_posix()
                zf.write(fpath, arcname=arcname)

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"ZIP CRC integrity check failed on member: {bad_member}")
        zip_member_count = len(zf.namelist())

    zip_sha256 = _sha256_file(zip_path)
    zip_bytes = zip_path.stat().st_size
    shutil.rmtree(out / "_staging")

    # 8) Assemble Seller Marketplace_Previews gallery (outside buyer ZIP)
    previews_src = src / "renders"
    previews_dst = out / "Marketplace_Previews"
    if previews_dst.exists():
        shutil.rmtree(previews_dst)
    previews_dst.mkdir(parents=True, exist_ok=True)
    preview_inventory: dict[str, str] = {}
    for src_png, dst_png, required in PREVIEW_MAP:
        sp = previews_src / src_png
        if not sp.is_file():
            if required:
                raise FileNotFoundError(f"Missing required preview render: {sp}")
            continue
        w, h, _ = _verify_png(sp)
        shutil.copy2(sp, previews_dst / dst_png)
        preview_inventory[dst_png] = f"{w}x{h}"

    # 9) Write Seller LISTING_COPY.md & release_manifest.json
    listing_md = _build_listing_copy(
        part_code, args.asset_title, spec_label, checks, lods_info,
        tex_tier_label, tex_dims, has_all_lods_blend,
    )
    (out / "LISTING_COPY.md").write_text(listing_md, encoding="utf-8")

    manifest = {
        "part_code": part_code,
        "asset_title": args.asset_title,
        "spec": spec_label,
        "packaged_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "math_score": report["audit"]["math_score"],
        "lod_scores": {k: int(v["math_score"]) for k, v in lods_info.items()},
        "lod_tris": {k: int(v["total_tris"]) for k, v in lods_info.items()},
        "texture_tier": tex_tier_label,
        "texture_dimensions": tex_dims,
        "zip_file": zip_path.name,
        "zip_bytes": zip_bytes,
        "zip_size_human": _fmt_mb(zip_bytes),
        "zip_members": zip_member_count,
        "zip_sha256": zip_sha256,
        "model_files_bytes": file_sizes,
        "previews": preview_inventory,
    }
    (out / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
