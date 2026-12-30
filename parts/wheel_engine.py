#!/usr/bin/env python3
"""Apex-Forge Locked Wheel Engine (Blender 4.2.0 LTS) — Production v6.4.3 Multi-LOD Storage-Optimized Edition.

Upgrades from v6.4.1:
  - FBX export uses `path_mode="STRIP"` and `embed_textures=False`: writes clean bare texture
    filenames (`tire_albedo.png`, etc.) with zero CI runner path leaks and eliminates ~132 MB of
    duplicate embedded PNGs across LOD0/LOD1/LOD2.
  - `.blend` files save with `compress=True` (Blender 4.2 ZSTD compression) for smaller downloads.
  - `export_wheel_formats()` adds `save_uncompressed_glb` flag: LOD0 exports full `.blend`, `.fbx`,
    standard `.glb`, and `_webp.glb` (100% backward-compatible with `auto_evolve_wheel.py`), while
    LOD1/LOD2 export lightweight `.fbx` + `_webp.glb` (WebP+Draco) without duplicate PNG GLBs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def _make_etrto_spec(
    label: str,
    sidewall_code: str,
    width_m: float,
    aspect: float,
    rim_in: float,
    rim_w_in: float,
) -> dict[str, Any]:
    rim_bead_dia = round(rim_in * 0.0254, 4)          # DATASHEET
    rim_width = round(rim_w_in * 0.0254, 4)           # DATASHEET
    flange_h = 0.0173                                 # DATASHEET: ETRTO J-contour flange height
    sidewall_h = round(width_m * aspect, 5)           # FORMULA
    tire_od = round(rim_bead_dia + 2.0 * sidewall_h, 5)
    rim_bead_r = round(rim_bead_dia * 0.5, 5)
    rim_barrel_in_r = round(rim_bead_r - 0.016, 5)    # FORMULA
    rotor_outer_r = round(rim_barrel_in_r - 0.044, 5) # FORMULA
    return {
        "label": label,
        "sidewall_code": sidewall_code,
        "tire_width_m": width_m,
        "aspect_ratio": aspect,
        "rim_bead_dia_m": rim_bead_dia,
        "rim_width_m": rim_width,
        "rim_flange_height_m": flange_h,
        "sidewall_height_m": sidewall_h,
        "tire_outer_dia_m": tire_od,
        "tire_outer_radius_m": round(tire_od * 0.5, 5),
        "rim_bead_radius_m": rim_bead_r,
        "rim_flange_outer_r_m": round(rim_bead_r + flange_h, 5),
        "rim_barrel_in_r_m": rim_barrel_in_r,
        "rotor_outer_r_m": rotor_outer_r,
        "min_caliper_clearance_m": 0.0040,
    }


ETRTO_PROFILES: dict[str, dict[str, Any]] = {
    "17": _make_etrto_spec("215/45 R17 on 7.5J x 17", "215/45 ZR17 91Y", 0.2150, 0.45, 17.0, 7.5),
    "19": _make_etrto_spec("245/40 R19 on 8.5J x 19", "245/40 ZR19 98Y", 0.2450, 0.40, 19.0, 8.5),
    "21": _make_etrto_spec("285/30 R21 on 10.0J x 21", "285/30 ZR21 100Y", 0.2850, 0.30, 21.0, 10.0),
}

REQUIRED_PARTS = ("Tire_Rubber", "Rim_Alloy", "Brake_Rotor", "Brake_Caliper")
RIG_EMPTIES = ("Wheel_Spin_Pivot", "Brake_Static_Assembly")
FORBIDDEN_COLLISION_PAIRS = (
    ("Rim_Alloy", "Brake_Caliper"),
    ("Rim_Alloy", "Brake_Rotor"),
    ("Brake_Caliper", "Brake_Rotor"),
    ("Tire_Rubber", "Brake_Caliper"),
    ("Tire_Rubber", "Brake_Rotor"),
)

FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ">": ("10000", "01000", "00100", "00010", "00100", "01000", "10000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _render_sidewall_text_mask(w: int, h: int, outboard_text: str, inboard_text: str) -> np.ndarray:
    """Stamp crisp embossed markings: OUTSIDE on outboard (v=0.256) & INSIDE on inboard (v=0.744)."""
    mask = np.zeros((h, w), dtype=np.float32)
    sx = max(1, round(w / 1024))
    sy = max(2, round((h / 1024) * 3))
    char_w = 5 * sx
    char_h = 7 * sy
    step_x = char_w + max(2, sx + 1)

    def _build_strip(txt: str) -> np.ndarray:
        upper = txt.upper()
        strip_w = len(upper) * step_x
        strip = np.zeros((char_h, strip_w), dtype=np.float32)
        for idx, ch in enumerate(upper):
            glyph = FONT_5X7.get(ch, FONT_5X7[" "])
            x0 = idx * step_x
            for r_idx, row_bits in enumerate(glyph):
                y0 = (6 - r_idx) * sy
                for c_idx, bit in enumerate(row_bits):
                    if bit == "1":
                        strip[y0 : y0 + sy, x0 + c_idx * sx : x0 + (c_idx + 1) * sx] = 1.0
        smooth_strip = (
            strip * 0.52
            + (np.roll(strip, 1, axis=0) + np.roll(strip, -1, axis=0) + np.roll(strip, 1, axis=1) + np.roll(strip, -1, axis=1)) * 0.12
        )
        return np.clip(smooth_strip, 0.0, 1.0)

    def _stamp_band(txt: str, v_center: float, flip_180: bool) -> None:
        pat = _build_strip(txt)
        if flip_180:
            pat = pat[::-1, ::-1]
        strip_w = pat.shape[1]
        r_start = max(0, min(h - char_h, int(round(v_center * h)) - char_h // 2))
        for copy_idx in range(2):
            c_start = (copy_idx * (w // 2) + (w // 2 - strip_w) // 2) % w
            cols = (np.arange(strip_w) + c_start) % w
            mask[r_start : r_start + char_h, cols] = np.maximum(mask[r_start : r_start + char_h, cols], pat)

    _stamp_band(outboard_text, 0.256, flip_180=False)
    _stamp_band(inboard_text, 0.744, flip_180=True)
    return mask


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Build, multi-size fuzz, multi-LOD audit, render, and export parametric wheel.")
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--hero-size", default="19", choices=("17", "19", "21"))
    p.add_argument("--fuzz-all-sizes", action="store_true")
    p.add_argument("--tex-size", type=int, default=2048, choices=(1024, 2048, 4096))
    p.add_argument("--render-res", type=int, default=768)
    p.add_argument("--render-samples", type=int, default=28)
    p.add_argument("--skip-renders", action="store_true")
    p.add_argument(
        "--lods",
        default="LOD0,LOD1,LOD2",
        help="Comma-separated LODs to generate & audit (e.g. 'LOD0,LOD1,LOD2' or 'LOD0').",
    )
    return p.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def _move_object_to_collection(obj: bpy.types.Object, target_col: bpy.types.Collection) -> None:
    if target_col not in obj.users_collection:
        target_col.objects.link(obj)
    for col in list(obj.users_collection):
        if col != target_col:
            col.objects.unlink(obj)


def attach_functional_rig(
    target_col: bpy.types.Collection | None = None,
    name_suffix: str = "",
) -> tuple[bpy.types.Object, bpy.types.Object]:
    spin_pivot = bpy.data.objects.new(f"Wheel_Spin_Pivot{name_suffix}", None)
    spin_pivot.empty_display_type = "ARROWS"
    spin_pivot.empty_display_size = 0.12
    bpy.context.scene.collection.objects.link(spin_pivot)

    brake_static = bpy.data.objects.new(f"Brake_Static_Assembly{name_suffix}", None)
    brake_static.empty_display_type = "PLAIN_AXES"
    brake_static.empty_display_size = 0.10
    bpy.context.scene.collection.objects.link(brake_static)

    for pname in ("Tire_Rubber", "Rim_Alloy", "Brake_Rotor"):
        obj = bpy.data.objects.get(f"{pname}{name_suffix}")
        if obj:
            obj.parent = spin_pivot
            if target_col is not None:
                _move_object_to_collection(obj, target_col)

    cal = bpy.data.objects.get(f"Brake_Caliper{name_suffix}")
    if cal:
        cal.parent = brake_static
        if target_col is not None:
            _move_object_to_collection(cal, target_col)

    if target_col is not None:
        _move_object_to_collection(spin_pivot, target_col)
        _move_object_to_collection(brake_static, target_col)

    return spin_pivot, brake_static


def build_revolved_mesh(
    name: str,
    profile_xr: list[tuple[float, float]],
    radial_segments: int = 96,
    closed_profile: bool = True,
    u_tiles: float = 1.0,
    sharp_angle_deg: float = 42.0,
    v_coords_override: list[float] | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    pts = list(profile_xr)
    if closed_profile and (abs(pts[0][0] - pts[-1][0]) > 1e-6 or abs(pts[0][1] - pts[-1][1]) > 1e-6):
        pts.append(pts[0])

    if v_coords_override is not None:
        if len(v_coords_override) != len(pts):
            raise ValueError(
                f"v_coords_override length ({len(v_coords_override)}) != profile length ({len(pts)}) for '{name}'"
            )
        v_coords = list(v_coords_override)
    else:
        arc = [0.0]
        for j in range(1, len(pts)):
            arc.append(arc[-1] + math.hypot(pts[j][0] - pts[j - 1][0], pts[j][1] - pts[j - 1][1]))
        total_arc = max(arc[-1], 1e-6)
        v_coords = [a / total_arc for a in arc]

    m_unique = len(pts) - 1 if closed_profile else len(pts)
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(radial_segments):
        theta = (2.0 * math.pi * i) / radial_segments
        ct, st = math.cos(theta), math.sin(theta)
        rings.append([bm.verts.new((x, r * ct, r * st)) for x, r in pts[:m_unique]])

    bm.verts.index_update()
    uv_layer = bm.loops.layers.uv.verify()
    seg_count = m_unique if closed_profile else m_unique - 1

    for i in range(radial_segments):
        i_next = (i + 1) % radial_segments
        u0 = (i / radial_segments) * u_tiles
        u1 = ((i + 1) / radial_segments) * u_tiles
        for j in range(seg_count):
            j_next = (j + 1) % m_unique if closed_profile else j + 1
            quad = (rings[i][j], rings[i_next][j], rings[i_next][j_next], rings[i][j_next])
            if len(set(quad)) < 4:
                continue
            try:
                face = bm.faces.new(quad)
                face.smooth = True
                for loop, uv in zip(face.loops, ((u0, v_coords[j]), (u1, v_coords[j]), (u1, v_coords[j + 1]), (u0, v_coords[j + 1]))):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    sharp_rad = math.radians(sharp_angle_deg)
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > sharp_rad:
            edge.smooth = False

    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    es = obj.modifiers.new(name="SharpSplit", type="EDGE_SPLIT")
    es.use_edge_angle = False
    es.use_edge_sharp = True
    return obj


def _save_np_image(name: str, rgb: np.ndarray, out_path: Path, non_color: bool = False) -> bpy.types.Image:
    h, w, _ = rgb.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False, float_buffer=False)
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(out_path.resolve())
    img.file_format = "PNG"
    img.save()
    img.pack()
    return img


def _load_packed_image(name: str, img_path: Path, non_color: bool = False) -> bpy.types.Image:
    if not img_path.is_file():
        raise FileNotFoundError(f"Expected pre-synthesized PBR texture missing: {img_path}")
    img = bpy.data.images.load(str(img_path.resolve()), check_existing=False)
    img.name = name
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    img.pack()
    return img


def _height_to_normal(height: np.ndarray, strength: float = 2.5, wrap_u: bool = False) -> np.ndarray:
    h_arr = height.astype(np.float32)
    gy = np.gradient(h_arr, axis=0)
    gx = 0.5 * (np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1)) if wrap_u else np.gradient(h_arr, axis=1)
    nx, ny, nz = -gx * strength, -gy * strength, np.ones_like(h_arr, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    return np.stack(((nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5), axis=-1)


def make_pbr_image_material(
    name: str,
    albedo_img: bpy.types.Image,
    roughness_img: bpy.types.Image,
    metallic_val: float,
    normal_img: bpy.types.Image | None = None,
    normal_strength: float = 1.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.16,
    specular_ior: float = 0.50,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out_node = nt.nodes.new("ShaderNodeOutputMaterial")
    out_node.location = (520, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)
    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])

    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = albedo_img
    tex_alb.location = (-360, 260)
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    tex_rgh = nt.nodes.new("ShaderNodeTexImage")
    tex_rgh.image = roughness_img
    tex_rgh.location = (-360, -40)
    nt.links.new(tex_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    bsdf.inputs["Metallic"].default_value = float(metallic_val)

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)

    if normal_img is not None:
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.image = normal_img
        tex_nrm.location = (-360, -340)
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.inputs["Strength"].default_value = normal_strength
        nrm_node.location = (-60, -340)
        nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def make_lightweight_fuzz_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    for pname in (*REQUIRED_PARTS, "Brake_Hardware", "Brake_Pad_Friction", "Center_Cap_Carbon", "Rotor_Hat", "Machined_Silver"):
        mat = bpy.data.materials.new(name=f"Fuzz_{pname}")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf and pname == "Tire_Rubber":
            bsdf.inputs["Metallic"].default_value = 0.0
            bsdf.inputs["Roughness"].default_value = 0.68
            if "Coat Weight" in bsdf.inputs:
                bsdf.inputs["Coat Weight"].default_value = 0.0
        mats[pname] = mat
    return mats


def load_wheel_materials_from_disk(
    tex_dir: Path,
    style_cfg: dict[str, Any],
) -> dict[str, bpy.types.Material]:
    """Reload the exact packed PBR materials generated by LOD0 without re-synthesizing numpy arrays."""
    rim_metal = float(style_cfg.get("rim_metallic", 0.92))
    return {
        "Tire_Rubber": make_pbr_image_material(
            "Mat_Tire_Rubber",
            _load_packed_image("Tire_Albedo", tex_dir / "tire_albedo.png", non_color=False),
            _load_packed_image("Tire_Roughness", tex_dir / "tire_roughness.png", non_color=True),
            metallic_val=0.0,
            normal_img=_load_packed_image("Tire_Normal", tex_dir / "tire_normal.png", non_color=True),
            normal_strength=1.58,
            coat_weight=0.0,
            specular_ior=0.34,
        ),
        "Rim_Alloy": make_pbr_image_material(
            "Mat_Rim_Alloy",
            _load_packed_image("Rim_Albedo", tex_dir / "rim_albedo.png", non_color=False),
            _load_packed_image("Rim_Roughness", tex_dir / "rim_roughness.png", non_color=True),
            metallic_val=rim_metal,
            normal_img=_load_packed_image("Rim_Normal", tex_dir / "rim_normal.png", non_color=True),
            normal_strength=0.25,
            coat_weight=0.22,
            coat_roughness=0.12,
        ),
        "Center_Cap_Carbon": make_pbr_image_material(
            "Mat_Center_Cap_Carbon",
            _load_packed_image("Carbon_Albedo", tex_dir / "carbon_albedo.png", non_color=False),
            _load_packed_image("Carbon_Roughness", tex_dir / "carbon_roughness.png", non_color=True),
            metallic_val=0.06,
            normal_img=_load_packed_image("Carbon_Normal", tex_dir / "carbon_normal.png", non_color=True),
            normal_strength=0.95,
            coat_weight=0.45,
            coat_roughness=0.10,
        ),
        "Machined_Silver": make_pbr_image_material(
            "Mat_Machined_Silver",
            _load_packed_image("Silver_Albedo", tex_dir / "silver_albedo.png", non_color=False),
            _load_packed_image("Silver_Roughness", tex_dir / "silver_roughness.png", non_color=True),
            metallic_val=0.95,
            normal_img=_load_packed_image("Silver_Normal", tex_dir / "silver_normal.png", non_color=True),
            normal_strength=0.22,
            coat_weight=0.15,
            coat_roughness=0.10,
        ),
        "Brake_Rotor": make_pbr_image_material(
            "Mat_Brake_Rotor",
            _load_packed_image("Rotor_Albedo", tex_dir / "rotor_albedo.png", non_color=False),
            _load_packed_image("Rotor_Roughness", tex_dir / "rotor_roughness.png", non_color=True),
            metallic_val=0.90,
            normal_img=_load_packed_image("Rotor_Normal", tex_dir / "rotor_normal.png", non_color=True),
            normal_strength=1.40,
            coat_weight=0.0,
        ),
        "Rotor_Hat": make_pbr_image_material(
            "Mat_Rotor_Hat",
            _load_packed_image("RotorHat_Albedo", tex_dir / "rotor_hat_albedo.png", non_color=False),
            _load_packed_image("RotorHat_Roughness", tex_dir / "rotor_hat_roughness.png", non_color=True),
            metallic_val=0.52,
            normal_img=_load_packed_image("RotorHat_Normal", tex_dir / "rotor_hat_normal.png", non_color=True),
            normal_strength=0.35,
            coat_weight=0.0,
            specular_ior=0.40,
        ),
        "Brake_Caliper": make_pbr_image_material(
            "Mat_Brake_Caliper",
            _load_packed_image("Caliper_Albedo", tex_dir / "caliper_albedo.png", non_color=False),
            _load_packed_image("Caliper_Roughness", tex_dir / "caliper_roughness.png", non_color=True),
            metallic_val=0.30,
            normal_img=_load_packed_image("Caliper_Normal", tex_dir / "caliper_normal.png", non_color=True),
            normal_strength=0.22,
            coat_weight=0.35,
            coat_roughness=0.14,
        ),
        "Brake_Hardware": make_pbr_image_material(
            "Mat_Brake_Hardware",
            _load_packed_image("Hardware_Albedo", tex_dir / "hardware_albedo.png", non_color=False),
            _load_packed_image("Hardware_Roughness", tex_dir / "hardware_roughness.png", non_color=True),
            metallic_val=0.90,
            normal_img=_load_packed_image("Hardware_Normal", tex_dir / "hardware_normal.png", non_color=True),
            normal_strength=0.30,
            coat_weight=0.0,
        ),
        "Brake_Pad_Friction": make_pbr_image_material(
            "Mat_Brake_Pad_Friction",
            _load_packed_image("Pad_Albedo", tex_dir / "pad_albedo.png", non_color=False),
            _load_packed_image("Pad_Roughness", tex_dir / "pad_roughness.png", non_color=True),
            metallic_val=0.16,
            normal_img=_load_packed_image("Pad_Normal", tex_dir / "pad_normal.png", non_color=True),
            normal_strength=0.80,
            coat_weight=0.0,
            specular_ior=0.35,
        ),
    }


def synthesize_wheel_materials(
    tex_dir: Path,
    tex_size: int,
    style_cfg: dict[str, Any],
    spec: dict[str, Any],
) -> dict[str, bpy.types.Material]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1) Tire Rubber — High-Relief Sports Tyre (Exact Channel Masks + Deep Swept V-Tread + OUTSIDE/INSIDE Sidewalls)
    w, h = tex_size, tex_size // 2
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32)[:, None]
    v_sym = np.abs(v - 0.50)

    tread_env = 1.0 - _smoothstep(0.184, 0.203, v_sym)
    shoulder_env = _smoothstep(0.128, 0.145, v_sym) * (1.0 - _smoothstep(0.184, 0.203, v_sym))
    center_rib_env = 1.0 - _smoothstep(0.022, 0.029, v_sym)

    chan_in = _smoothstep(0.027, 0.031, v_sym) * (1.0 - _smoothstep(0.053, 0.057, v_sym))
    chan_out = _smoothstep(0.101, 0.105, v_sym) * (1.0 - _smoothstep(0.126, 0.130, v_sym))
    chan_mask = np.clip(chan_in + chan_out, 0.0, 1.0)
    non_chan = 1.0 - chan_mask

    n_pitch = 46.0
    sweep = 1.65 * (v_sym ** 1.35) * 10.0
    phase_main = np.mod(n_pitch * u - sweep, 1.0)
    main_slot = (1.0 - _smoothstep(0.10, 0.16, np.abs(phase_main - 0.50))) * tread_env * non_chan * (1.0 - center_rib_env * 0.85)
    phase_sub = np.mod(n_pitch * u - sweep + 0.50, 1.0)
    sub_sipe = (1.0 - _smoothstep(0.035, 0.065, np.abs(phase_sub - 0.50))) * shoulder_env * 0.65
    phase_ctr = np.mod(n_pitch * u - 1.2 * v_sym, 1.0)
    ctr_notch = (1.0 - _smoothstep(0.05, 0.09, np.abs(phase_ctr - 0.50))) * center_rib_env * 0.55

    tread_cut = np.clip(main_slot * 0.94 + sub_sipe + ctr_notch, 0.0, 1.0)

    velvet_band = _smoothstep(0.218, 0.224, v_sym) * (1.0 - _smoothstep(0.264, 0.270, v_sym))
    sw_ribs = (
        np.exp(-((v_sym - 0.212) / 0.0028) ** 2)
        + np.exp(-((v_sym - 0.276) / 0.0028) ** 2)
    )
    sw_velvet_rib = velvet_band * (0.5 + 0.5 * np.sin(2.0 * np.pi * (240.0 * u))) * 0.18

    size_code = str(spec.get("sidewall_code", "245/40 ZR19 98Y"))
    out_str = f"APEX SPORT   {size_code}   OUTSIDE   TREADWEAR 220   ROTATION ->"
    in_str = f"APEX SPORT   {size_code}   INSIDE   TREADWEAR 220   ROTATION ->"
    text_mask = _render_sidewall_text_mask(w, h, out_str, in_str)

    micro_grain = rng.normal(0.0, 0.016, size=(h, w)).astype(np.float32)
    tire_height = np.clip(
        0.76
        - tread_cut * 0.72
        - chan_mask * 0.36
        + sw_ribs * 0.20
        - sw_velvet_rib
        + text_mask * 0.34
        + micro_grain,
        0.0,
        1.0,
    )

    tire_alb = np.zeros((h, w, 3), dtype=np.float32)
    bv = np.clip(
        0.225
        - tread_cut * 0.140
        - chan_mask * 0.095
        - velvet_band * 0.042
        + sw_ribs * 0.018
        + text_mask * 0.095
        + micro_grain * 0.30,
        0.075,
        0.33,
    )
    tire_alb[:, :, 0], tire_alb[:, :, 1], tire_alb[:, :, 2] = bv, bv, bv * 1.04

    r_val = np.clip(
        0.60 + 0.06 * (1.0 - tread_env) + 0.26 * tread_cut + 0.22 * chan_mask + 0.16 * velvet_band - 0.14 * text_mask + micro_grain * 0.25,
        0.52,
        0.92,
    )
    tire_rgh = np.repeat(r_val[:, :, None], 3, axis=-1)
    tire_nrm = _height_to_normal(tire_height, strength=5.4, wrap_u=True)

    tire_mat = make_pbr_image_material(
        "Mat_Tire_Rubber",
        _save_np_image("Tire_Albedo", tire_alb, tex_dir / "tire_albedo.png", non_color=False),
        _save_np_image("Tire_Roughness", tire_rgh, tex_dir / "tire_roughness.png", non_color=True),
        metallic_val=0.0,
        normal_img=_save_np_image("Tire_Normal", tire_nrm, tex_dir / "tire_normal.png", non_color=True),
        normal_strength=1.58,
        coat_weight=0.0,
        specular_ior=0.34,
    )

    # 2) Forged Liquid Satin Gunmetal Alloy Rim (isotropic micro-flake, zero scanlines)
    s = min(tex_size, 1024)
    rim_rgb = np.array(style_cfg.get("rim_color_rgb", [0.40, 0.42, 0.46]), dtype=np.float32)
    rim_rough = float(style_cfg.get("rim_roughness", 0.20))
    rim_metal = float(style_cfg.get("rim_metallic", 0.92))
    flake = rng.normal(0.0, 0.010, size=(s, s)).astype(np.float32)
    sparkle = (rng.random((s, s)) > 0.96).astype(np.float32) * 0.028
    rim_alb = np.clip(rim_rgb[None, None, :] + (flake + sparkle)[:, :, None], 0.08, 0.85)
    r_rim = np.clip(rim_rough + flake * 1.4 - sparkle * 1.2, 0.14, 0.36)
    rim_rgh = np.repeat(r_rim[:, :, None], 3, axis=-1)
    rim_nrm = _height_to_normal(flake * 0.7, strength=0.65, wrap_u=True)

    rim_mat = make_pbr_image_material(
        "Mat_Rim_Alloy",
        _save_np_image("Rim_Albedo", rim_alb, tex_dir / "rim_albedo.png", non_color=False),
        _save_np_image("Rim_Roughness", rim_rgh, tex_dir / "rim_roughness.png", non_color=True),
        metallic_val=rim_metal,
        normal_img=_save_np_image("Rim_Normal", rim_nrm, tex_dir / "rim_normal.png", non_color=True),
        normal_strength=0.25,
        coat_weight=0.22,
        coat_roughness=0.12,
    )

    # 2b) Woven 2x2 Twill Carbon-Fiber Center Cap Insert (Slot 1 on Rim_Alloy)
    cf_s = 512
    cf_u = np.linspace(0.0, 1.0, cf_s, endpoint=False, dtype=np.float32)[None, :]
    cf_v = np.linspace(0.0, 1.0, cf_s, endpoint=False, dtype=np.float32)[:, None]
    cells = 24.0
    ix = np.floor(cf_u * cells).astype(np.int32)
    iy = np.floor(cf_v * cells).astype(np.int32)
    fx = (cf_u * cells) - ix
    fy = (cf_v * cells) - iy
    twill_warp = (((ix + iy) % 4) < 2).astype(np.float32)
    warp_arch = np.sin(np.pi * fx) * twill_warp
    weft_arch = np.sin(np.pi * fy) * (1.0 - twill_warp)
    cf_h = np.clip(0.30 + 0.65 * (warp_arch + weft_arch), 0.0, 1.0)
    cf_v_alb = np.clip(0.055 + 0.075 * warp_arch + 0.040 * weft_arch, 0.04, 0.18)
    cf_alb = np.stack((cf_v_alb, cf_v_alb * 1.01, cf_v_alb * 1.04), axis=-1)
    cf_r_val = np.clip(0.28 - 0.10 * warp_arch - 0.05 * weft_arch, 0.14, 0.36)
    cf_rgh = np.repeat(cf_r_val[:, :, None], 3, axis=-1)
    cf_nrm = _height_to_normal(cf_h, strength=3.0, wrap_u=True)

    cap_carbon_mat = make_pbr_image_material(
        "Mat_Center_Cap_Carbon",
        _save_np_image("Carbon_Albedo", cf_alb, tex_dir / "carbon_albedo.png", non_color=False),
        _save_np_image("Carbon_Roughness", cf_rgh, tex_dir / "carbon_roughness.png", non_color=True),
        metallic_val=0.06,
        normal_img=_save_np_image("Carbon_Normal", cf_nrm, tex_dir / "carbon_normal.png", non_color=True),
        normal_strength=0.95,
        coat_weight=0.45,
        coat_roughness=0.10,
    )

    # 2c) Diamond-Cut Bright CNC Machined Silver (Center Emblem, Bezel Ring, Lug Heads, Valve Stem & Rotor Bobbins)
    hs = 512
    sil_grain = rng.normal(0.0, 0.008, size=(hs, hs)).astype(np.float32)
    sil_base = np.array([0.80, 0.82, 0.85], dtype=np.float32)
    sil_alb = np.clip(sil_base[None, None, :] + sil_grain[:, :, None], 0.65, 0.94)
    sil_r = np.clip(0.15 + sil_grain * 1.2, 0.09, 0.24)
    sil_rgh = np.repeat(sil_r[:, :, None], 3, axis=-1)
    sil_nrm = _height_to_normal(sil_grain, strength=0.45, wrap_u=True)

    silver_mat = make_pbr_image_material(
        "Mat_Machined_Silver",
        _save_np_image("Silver_Albedo", sil_alb, tex_dir / "silver_albedo.png", non_color=False),
        _save_np_image("Silver_Roughness", sil_rgh, tex_dir / "silver_roughness.png", non_color=True),
        metallic_val=0.95,
        normal_img=_save_np_image("Silver_Normal", sil_nrm, tex_dir / "silver_normal.png", non_color=True),
        normal_strength=0.22,
        coat_weight=0.15,
        coat_roughness=0.10,
    )

    # 3) High-Def 2048px Cast-Iron Brake Rotor Disc (Deep Chamfered Cross-Drilled Holes & Curved J-Hook Slots)
    rs = min(tex_size, 2048)
    lin = np.linspace(-1.0, 1.0, rs, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy)
    ang = np.arctan2(yy, xx)
    disc_mask = _smoothstep(0.520, 0.538, rr)

    grooves = 0.5 + 0.5 * np.sin(rr * 520.0)
    aa = 2.6 / rs
    holes = np.zeros((rs, rs), dtype=np.float32)
    chamfer = np.zeros((rs, rs), dtype=np.float32)
    r_hole = 0.0252
    for k in range(18):
        base_a = (2.0 * math.pi * k) / 18.0
        for j, hr in enumerate((0.63, 0.75, 0.87)):
            ha = base_a + j * 0.085
            dist = np.sqrt((xx - hr * math.cos(ha)) ** 2 + (yy - hr * math.sin(ha)) ** 2)
            holes = np.maximum(holes, 1.0 - _smoothstep(r_hole - aa, r_hole + aa, dist))
            chamfer = np.maximum(chamfer, 1.0 - _smoothstep(r_hole, r_hole + 5.2 * aa, dist))

    slot_period = (2.0 * math.pi) / 6.0
    slot_phase = np.mod(ang - rr * 1.12 + math.pi, slot_period)
    slot_dist = np.minimum(slot_phase, slot_period - slot_phase) * np.maximum(rr, 0.1)
    r_win = _smoothstep(0.59, 0.61, rr) * (1.0 - _smoothstep(0.92, 0.94, rr))
    slots = (1.0 - _smoothstep(0.0082 - aa, 0.0082 + aa, slot_dist)) * r_win
    slot_cham = (1.0 - _smoothstep(0.0082, 0.0082 + 4.8 * aa, slot_dist)) * r_win

    cuts = np.clip(holes + slots * 0.92, 0.0, 1.0) * disc_mask
    bevels = np.clip(chamfer + slot_cham * 0.85, 0.0, 1.0) * disc_mask
    rotor_h = np.clip(0.92 + 0.025 * grooves * disc_mask - bevels * 0.34 - cuts * 0.58, 0.0, 1.0)

    rotor_alb = np.zeros((rs, rs, 3), dtype=np.float32)
    cham_glint = np.clip(bevels - cuts, 0.0, 1.0) * 0.11
    iron_v = np.clip(0.46 + 0.025 * grooves + cham_glint - cuts * 0.445, 0.012, 0.70)
    rotor_alb[:, :, 0] = iron_v
    rotor_alb[:, :, 1] = iron_v * 0.98
    rotor_alb[:, :, 2] = iron_v * 0.96

    r_rot = np.clip(0.25 + 0.05 * (1.0 - grooves) - cham_glint * 0.65 + cuts * 0.66, 0.15, 0.95)
    rotor_rgh = np.repeat(r_rot[:, :, None], 3, axis=-1)
    rotor_nrm = _height_to_normal(rotor_h, strength=2.9, wrap_u=False)

    rotor_mat = make_pbr_image_material(
        "Mat_Brake_Rotor",
        _save_np_image("Rotor_Albedo", rotor_alb, tex_dir / "rotor_albedo.png", non_color=False),
        _save_np_image("Rotor_Roughness", rotor_rgh, tex_dir / "rotor_roughness.png", non_color=True),
        metallic_val=0.90,
        normal_img=_save_np_image("Rotor_Normal", rotor_nrm, tex_dir / "rotor_normal.png", non_color=True),
        normal_strength=1.40,
        coat_weight=0.0,
    )

    # 3b) Matte Dark Anodized Aluminum Bell Hat (Slot 1 on Brake_Rotor -> ZERO back-view glare!)
    hat_grain = rng.normal(0.0, 0.010, size=(hs, hs)).astype(np.float32)
    hat_base = np.array([0.11, 0.115, 0.125], dtype=np.float32)
    hat_alb = np.clip(hat_base[None, None, :] + hat_grain[:, :, None], 0.06, 0.22)
    hat_r = np.clip(0.50 + hat_grain * 1.4, 0.40, 0.62)
    hat_rgh = np.repeat(hat_r[:, :, None], 3, axis=-1)
    hat_nrm = _height_to_normal(hat_grain, strength=0.65, wrap_u=True)

    rotor_hat_mat = make_pbr_image_material(
        "Mat_Rotor_Hat",
        _save_np_image("RotorHat_Albedo", hat_alb, tex_dir / "rotor_hat_albedo.png", non_color=False),
        _save_np_image("RotorHat_Roughness", hat_rgh, tex_dir / "rotor_hat_roughness.png", non_color=True),
        metallic_val=0.52,
        normal_img=_save_np_image("RotorHat_Normal", hat_nrm, tex_dir / "rotor_hat_normal.png", non_color=True),
        normal_strength=0.35,
        coat_weight=0.0,
        specular_ior=0.40,
    )

    # 4) Powder-Coated Racing Red Performance Caliper
    cs = 512
    cal_rgb = np.array(style_cfg.get("caliper_color_rgb", [0.62, 0.022, 0.022]), dtype=np.float32)
    peel = rng.normal(0.0, 0.008, size=(cs, cs)).astype(np.float32)
    cal_alb = np.clip(cal_rgb[None, None, :] + peel[:, :, None], 0.01, 0.92)
    r_cal = np.clip(0.24 + peel * 1.2, 0.16, 0.38)
    cal_rgh = np.repeat(r_cal[:, :, None], 3, axis=-1)
    cal_nrm = _height_to_normal(peel, strength=0.45, wrap_u=True)

    cal_mat = make_pbr_image_material(
        "Mat_Brake_Caliper",
        _save_np_image("Caliper_Albedo", cal_alb, tex_dir / "caliper_albedo.png", non_color=False),
        _save_np_image("Caliper_Roughness", cal_rgh, tex_dir / "caliper_roughness.png", non_color=True),
        metallic_val=0.30,
        normal_img=_save_np_image("Caliper_Normal", cal_nrm, tex_dir / "caliper_normal.png", non_color=True),
        normal_strength=0.22,
        coat_weight=0.35,
        coat_roughness=0.14,
    )

    # 5) Bright CNC Stainless Titanium Brake Hardware
    hw_grain = rng.normal(0.0, 0.011, size=(hs, hs)).astype(np.float32)
    hw_base = np.array([0.54, 0.56, 0.60], dtype=np.float32)
    hw_alb = np.clip(hw_base[None, None, :] + hw_grain[:, :, None], 0.35, 0.78)
    r_hw = np.clip(0.24 + hw_grain * 1.4, 0.16, 0.38)
    hw_rgh = np.repeat(r_hw[:, :, None], 3, axis=-1)
    hw_nrm = _height_to_normal(hw_grain, strength=0.65, wrap_u=True)

    hw_mat = make_pbr_image_material(
        "Mat_Brake_Hardware",
        _save_np_image("Hardware_Albedo", hw_alb, tex_dir / "hardware_albedo.png", non_color=False),
        _save_np_image("Hardware_Roughness", hw_rgh, tex_dir / "hardware_roughness.png", non_color=True),
        metallic_val=0.90,
        normal_img=_save_np_image("Hardware_Normal", hw_nrm, tex_dir / "hardware_normal.png", non_color=True),
        normal_strength=0.30,
        coat_weight=0.0,
    )

    # 6) Sintered Metallic-Charcoal Brake Pad Friction Compound
    ps = 512
    pad_noise = rng.normal(0.0, 0.030, size=(ps, ps)).astype(np.float32)
    copper_fleck = (rng.random((ps, ps)) > 0.94).astype(np.float32) * 0.14
    pad_alb = np.zeros((ps, ps, 3), dtype=np.float32)
    pad_alb[:, :, 0] = np.clip(0.19 + pad_noise + copper_fleck * 1.2, 0.08, 0.42)
    pad_alb[:, :, 1] = np.clip(0.175 + pad_noise + copper_fleck * 0.75, 0.08, 0.38)
    pad_alb[:, :, 2] = np.clip(0.165 + pad_noise + copper_fleck * 0.35, 0.08, 0.35)
    r_pad = np.clip(0.84 + pad_noise * 1.2 - copper_fleck * 0.9, 0.58, 0.95)
    pad_rgh = np.repeat(r_pad[:, :, None], 3, axis=-1)
    pad_nrm = _height_to_normal(pad_noise * 2.0 + copper_fleck * 0.5, strength=2.2, wrap_u=True)

    pad_mat = make_pbr_image_material(
        "Mat_Brake_Pad_Friction",
        _save_np_image("Pad_Albedo", pad_alb, tex_dir / "pad_albedo.png", non_color=False),
        _save_np_image("Pad_Roughness", pad_rgh, tex_dir / "pad_roughness.png", non_color=True),
        metallic_val=0.16,
        normal_img=_save_np_image("Pad_Normal", pad_nrm, tex_dir / "pad_normal.png", non_color=True),
        normal_strength=0.80,
        coat_weight=0.0,
        specular_ior=0.35,
    )

    return {
        "Tire_Rubber": tire_mat,
        "Rim_Alloy": rim_mat,
        "Center_Cap_Carbon": cap_carbon_mat,
        "Machined_Silver": silver_mat,
        "Brake_Rotor": rotor_mat,
        "Rotor_Hat": rotor_hat_mat,
        "Brake_Caliper": cal_mat,
        "Brake_Hardware": hw_mat,
        "Brake_Pad_Friction": pad_mat,
    }


def _eval_world_bmesh(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> bmesh.types.BMesh:
    obj_eval = obj.evaluated_get(depsgraph)
    mesh_eval = obj_eval.to_mesh()
    bm = bmesh.new()
    bm.from_mesh(mesh_eval)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    obj_eval.to_mesh_clear()
    return bm


def _min_vert_to_bvh_distance(bm: bmesh.types.BMesh, bvh: BVHTree) -> float:
    min_d = 999.0
    for v in bm.verts:
        loc, _, _, dist = bvh.find_nearest(v.co)
        if loc is not None and dist < min_d:
            min_d = dist
    return min_d


def run_math_and_physics_audit(
    spec: dict[str, Any],
    max_tris: int = 65000,
    lod_label: str = "LOD0",
) -> dict[str, Any]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    checks: dict[str, Any] = {"spec_label": spec["label"], "lod": lod_label, "max_tris_cap": max_tris}
    penalties: list[dict[str, Any]] = []
    score = 100

    def deduct(pts: int, code: str, detail: str) -> None:
        nonlocal score
        score = max(0, score - pts)
        penalties.append({"code": code, "deduct": pts, "detail": detail})

    extra_meshes = [o.name for o in bpy.data.objects if o.type == "MESH" and o.name not in REQUIRED_PARTS]
    checks["unregistered_meshes"] = extra_meshes
    if extra_meshes:
        deduct(15, "UNREGISTERED_MESH_OBJECT", f"Extra mesh objects outside 4-part contract: {extra_meshes}")

    objs: dict[str, bpy.types.Object] = {}
    for pname in REQUIRED_PARTS:
        obj = bpy.data.objects.get(pname)
        if obj is None or obj.type != "MESH":
            deduct(25, f"MISSING_{pname}", f"Required mesh object '{pname}' missing")
        else:
            objs[pname] = obj

    bms: dict[str, bmesh.types.BMesh] = {}
    bvhs: dict[str, BVHTree] = {}
    tri_counts: dict[str, int] = {}

    for pname, obj in objs.items():
        bm = _eval_world_bmesh(obj, depsgraph)
        bms[pname] = bm
        bvhs[pname] = BVHTree.FromBMesh(bm)
        tri_counts[pname] = len(bm.faces)

        if len(bm.faces) < 24:
            deduct(15, f"LOW_GEOM_{pname}", f"{pname} has only {len(bm.faces)} triangles")
        if not obj.data.uv_layers:
            deduct(8, f"NO_UV_{pname}", f"{pname} has no UV map")

        base_bm = bmesh.new()
        base_bm.from_mesh(obj.data)
        bad_edges = sum(1 for e in base_bm.edges if (not e.is_manifold) or (not e.is_contiguous))
        base_bm.free()
        checks[f"{pname}_bad_topology_edges"] = bad_edges
        if bad_edges > 0:
            deduct(8, f"BAD_TOPOLOGY_{pname}", f"{pname} has {bad_edges} non-manifold or flipped-normal edges")

        used_slots = sorted({p.material_index for p in obj.data.polygons})
        if pname == "Brake_Caliper":
            checks["caliper_active_material_slots"] = used_slots
            if len(used_slots) < 3:
                deduct(20, "CALIPER_SINGLE_MATERIAL_BUG", f"Brake_Caliper only uses material slots {used_slots} (expected 3)")
        elif pname == "Brake_Rotor":
            checks["rotor_active_material_slots"] = used_slots
            if len(used_slots) < 3:
                deduct(12, "ROTOR_MATERIAL_SLOT_BUG", f"Brake_Rotor only uses material slots {used_slots} (expected 3: disc, hat, bobbins)")
        elif pname == "Rim_Alloy":
            checks["rim_active_material_slots"] = used_slots
            if len(used_slots) < 3:
                deduct(10, "RIM_MATERIAL_SLOT_BUG", f"Rim_Alloy only uses material slots {used_slots} (expected 3: alloy, carbon, silver)")

        for slot in obj.material_slots:
            mat = slot.material
            if mat and mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.type in ("TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "VALTORGB", "BUMP"):
                        deduct(10, f"PROCEDURAL_NODE_{pname}", f"Forbidden glTF procedural node {node.type} in {mat.name}")
                    if pname == "Tire_Rubber" and node.type == "BSDF_PRINCIPLED":
                        m_in = node.inputs["Metallic"]
                        c_in = node.inputs.get("Coat Weight")
                        if m_in.is_linked or m_in.default_value > 0.05:
                            deduct(25, "TIRE_CHROME_OR_GLOSS", "Tire_Rubber Metallic must be unlinked and <= 0.05")
                        if c_in and (c_in.is_linked or c_in.default_value > 0.05):
                            deduct(15, "TIRE_CLEARCOAT_GLOSS", "Tire_Rubber Coat Weight must be <= 0.05")

    tire_img = bpy.data.images.get("Tire_Albedo")
    if tire_img is not None and len(tire_img.pixels) > 0:
        px = np.empty(len(tire_img.pixels), dtype=np.float32)
        tire_img.pixels.foreach_get(px)
        rgb_mean = float(px.reshape(-1, 4)[:, :3].mean())
        checks["tire_albedo_mean_srgb"] = round(rgb_mean, 4)
        if rgb_mean < 0.14:
            deduct(15, "TIRE_PITCH_BLACK", f"Tire albedo mean {rgb_mean:.3f} < 0.14 (crushed black)")
        elif rgb_mean > 0.36:
            deduct(10, "TIRE_TOO_GREY", f"Tire albedo mean {rgb_mean:.3f} > 0.36 (washed out)")

    if "Tire_Rubber" in bms:
        verts = [v.co for v in bms["Tire_Rubber"].verts]
        dia_y = max(v.y for v in verts) - min(v.y for v in verts)
        dia_z = max(v.z for v in verts) - min(v.z for v in verts)
        width_x = max(v.x for v in verts) - min(v.x for v in verts)
        circ_err_mm = abs(dia_y - dia_z) * 1000.0
        od_err_mm = abs(((dia_y + dia_z) * 0.5) - spec["tire_outer_dia_m"]) * 1000.0
        width_err_mm = abs(width_x - spec["tire_width_m"]) * 1000.0

        checks["tire_dia_mm"] = round(((dia_y + dia_z) * 0.5) * 1000.0, 3)
        checks["tire_width_mm"] = round(width_x * 1000.0, 3)
        checks["tire_circularity_err_mm"] = round(circ_err_mm, 3)
        checks["tire_od_err_mm"] = round(od_err_mm, 3)
        checks["tire_width_err_mm"] = round(width_err_mm, 3)

        if circ_err_mm > 0.5:
            deduct(20, "TIRE_NOT_CIRCULAR", f"Circularity error {circ_err_mm:.2f} mm > 0.5 mm")
        if od_err_mm > 3.0:
            deduct(12, "TIRE_OD_DRIFT", f"Outer diameter error {od_err_mm:.2f} mm > 3.0 mm")
        if width_err_mm > 4.0:
            deduct(10, "TIRE_WIDTH_DRIFT", f"Width error {width_err_mm:.2f} mm > 4.0 mm")

    if "Rim_Alloy" in bms:
        rv = [v.co for v in bms["Rim_Alloy"].verts]
        r_od = 0.5 * ((max(v.y for v in rv) - min(v.y for v in rv)) + (max(v.z for v in rv) - min(v.z for v in rv)))
        rim_od_err_mm = abs(r_od - spec["rim_flange_outer_r_m"] * 2.0) * 1000.0
        checks["rim_flange_od_mm"] = round(r_od * 1000.0, 3)
        checks["rim_od_err_mm"] = round(rim_od_err_mm, 3)
        if rim_od_err_mm > 6.0:
            deduct(15, "RIM_OD_DRIFT", f"Rim flange OD error {rim_od_err_mm:.2f} mm > 6.0 mm")

    if "Tire_Rubber" in bms and "Rim_Alloy" in bvhs:
        min_bead_dist = _min_vert_to_bvh_distance(bms["Tire_Rubber"], bvhs["Rim_Alloy"])
        checks["tire_to_rim_seat_gap_mm"] = round(min_bead_dist * 1000.0, 3)
        if min_bead_dist > 0.004:
            deduct(12, "TIRE_FLOATING", f"Tire not seated on rim bead ({min_bead_dist*1000:.2f} mm > 4.0 mm)")

    collision_report: dict[str, int] = {}
    for a, b in FORBIDDEN_COLLISION_PAIRS:
        if a in bvhs and b in bvhs:
            n_hit = len(bvhs[a].overlap(bvhs[b]))
            collision_report[f"{a}_vs_{b}"] = n_hit
            if n_hit > 0:
                deduct(20, f"COLLISION_{a}_{b}", f"{a} intersects {b} ({n_hit} face pairs)")
    checks["collisions"] = collision_report

    if "Brake_Caliper" in bms and "Rim_Alloy" in bvhs:
        min_dist = _min_vert_to_bvh_distance(bms["Brake_Caliper"], bvhs["Rim_Alloy"])
        checks["caliper_to_rim_min_clearance_mm"] = round(min_dist * 1000.0, 3)
        if min_dist < spec["min_caliper_clearance_m"]:
            deduct(15, "LOW_CALIPER_CLEARANCE", f"Caliper-to-rim clearance {min_dist*1000:.2f} mm < 4.0 mm")

    total_tris = sum(tri_counts.values())
    checks["part_tris"] = tri_counts
    checks["total_tris"] = total_tris
    if total_tris > max_tris:
        deduct(8, "HIGH_POLYCOUNT", f"{lod_label} total tris {total_tris} > {max_tris:,} cap")

    for bm in bms.values():
        bm.free()

    return {"math_score": score, "hard_pass": score == 100, "penalties": penalties, "checks": checks}


def _filter_rna(op: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    valid = set(op.get_rna_type().properties.keys())
    return {k: v for k, v in kwargs.items() if k in valid}


def export_wheel_formats(
    out_dir: Path,
    file_stem: str = "champion_wheel",
    save_blend: bool = True,
    save_uncompressed_glb: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    blend_p = out_dir / f"{file_stem}.blend"
    fbx_p = out_dir / f"{file_stem}.fbx"
    glb_p = out_dir / f"{file_stem}.glb"
    webp_p = out_dir / f"{file_stem}_webp.glb"

    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(blend_p), compress=True)
    bpy.ops.object.select_all(action="DESELECT")
    for pname in (*RIG_EMPTIES, *REQUIRED_PARTS):
        obj = bpy.data.objects.get(pname)
        if obj:
            obj.select_set(True)

    # FBX writes stripped bare filenames (zero CI path leak) & skips duplicate embedded PNGs
    bpy.ops.export_scene.fbx(
        **_filter_rna(
            bpy.ops.export_scene.fbx,
            {
                "filepath": str(fbx_p),
                "use_selection": True,
                "apply_unit_scale": True,
                "apply_scale_options": "FBX_SCALE_ALL",
                "use_mesh_modifiers": True,
                "path_mode": "STRIP",
                "embed_textures": False,
            },
        )
    )
    if save_uncompressed_glb:
        bpy.ops.export_scene.gltf(
            **_filter_rna(
                bpy.ops.export_scene.gltf,
                {"filepath": str(glb_p), "export_format": "GLB", "use_selection": True, "export_apply": True, "export_yup": True},
            )
        )
    bpy.ops.export_scene.gltf(
        **_filter_rna(
            bpy.ops.export_scene.gltf,
            {
                "filepath": str(webp_p),
                "export_format": "GLB",
                "use_selection": True,
                "export_apply": True,
                "export_yup": True,
                "export_image_format": "WEBP",
                "export_image_quality": 90,
                "export_draco_mesh_compression_enable": True,
                "export_draco_position_quantization": 14,
                "export_draco_normal_quantization": 10,
                "export_draco_texcoord_quantization": 12,
            },
        )
    )

    if save_blend and blend_p.stat().st_size < 4096:
        raise RuntimeError(f"Exported {blend_p.name} is unexpectedly small ({blend_p.stat().st_size} bytes)")
    with open(fbx_p, "rb") as fh:
        if fh.read(18) != b"Kaydara FBX Binary":
            raise RuntimeError(f"Exported {fbx_p.name} failed binary FBX header check!")

    glb_check_list = [glb_p, webp_p] if save_uncompressed_glb else [webp_p]
    for gp in glb_check_list:
        with open(gp, "rb") as fh:
            if fh.read(4) != b"glTF":
                raise RuntimeError(f"Exported {gp.name} failed binary glTF magic header check!")

    result: dict[str, Any] = {
        "dir": str(out_dir),
        "file_stem": file_stem,
        "fbx_bytes": fbx_p.stat().st_size,
        "webp_glb_bytes": webp_p.stat().st_size,
    }
    if save_uncompressed_glb:
        result["glb_bytes"] = glb_p.stat().st_size
    if save_blend:
        result["blend_bytes"] = blend_p.stat().st_size
    return result


def _look_at(cam: bpy.types.Object, target: Vector) -> None:
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


def _stitch_contact_sheet(paths: list[Path], out_png: Path, out_jpg: Path, res: int) -> tuple[Path, Path]:
    arrays: list[np.ndarray] = []
    tile_w, tile_h = res, res
    for p in paths[:4]:
        img = bpy.data.images.load(str(p), check_existing=False)
        tile_w, tile_h = img.size[0], img.size[1]
        arr = np.empty(tile_w * tile_h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        bpy.data.images.remove(img)
        arrays.append(arr.reshape((tile_h, tile_w, 4)))

    grid = np.zeros((tile_h * 2, tile_w * 2, 4), dtype=np.float32)
    grid[:, :, 3] = 1.0
    grid[tile_h:, :tile_w, :] = arrays[0]
    grid[tile_h:, tile_w:, :] = arrays[1]
    grid[:tile_h, :tile_w, :] = arrays[2]
    grid[:tile_h, tile_w:, :] = arrays[3]
    grid[tile_h - 2 : tile_h + 2, :, :3] = 0.25
    grid[:, tile_w - 2 : tile_w + 2, :3] = 0.25

    sheet = bpy.data.images.new(name="ContactSheet_2x2", width=tile_w * 2, height=tile_h * 2, alpha=False, float_buffer=False)
    sheet.pixels.foreach_set(grid.ravel())
    sheet.filepath_raw = str(out_png.resolve())
    sheet.file_format = "PNG"
    sheet.save()

    sheet.filepath_raw = str(out_jpg.resolve())
    sheet.file_format = "JPEG"
    sheet.save()
    bpy.data.images.remove(sheet)
    return out_png, out_jpg


def _make_temp_wireframe_material() -> bpy.types.Material:
    """Create temporary Cycles clay+wireframe material for marketplace listing preview (deleted after render)."""
    mat = bpy.data.materials.new(name="_Tmp_Clay_Wireframe")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    clay = nt.nodes.new("ShaderNodeBsdfPrincipled")
    clay.inputs["Base Color"].default_value = (0.78, 0.80, 0.83, 1.0)
    clay.inputs["Roughness"].default_value = 0.65
    clay.inputs["Metallic"].default_value = 0.0

    wire_col = nt.nodes.new("ShaderNodeBsdfDiffuse")
    wire_col.inputs["Color"].default_value = (0.04, 0.05, 0.07, 1.0)

    wf = nt.nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = 1.15

    nt.links.new(wf.outputs["Fac"], mix.inputs["Fac"])
    nt.links.new(clay.outputs["BSDF"], mix.inputs[1])
    nt.links.new(wire_col.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def render_diagnostic_pack(out_dir: Path, res: int, samples: int) -> dict[str, Any]:
    render_dir = out_dir / "renders"
    render_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.72, 0.74, 0.78, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    for name, loc, energy, size in (
        ("KeyLightFront", (-1.55, -1.15, 1.45), 250.0, 1.3),
        ("FillLightFront", (-1.15, 1.40, 0.45), 120.0, 1.8),
        ("InboardKeyBack", (1.50, 0.95, 1.05), 230.0, 1.3),
        ("TreadTopLight", (0.0, -0.35, 1.65), 160.0, 1.0),
    ):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy, ldata.size = energy, size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        _look_at(lobj, Vector((0.0, 0.0, 0.0)))
        scene.collection.objects.link(lobj)

    cam_data = bpy.data.cameras.new("DiagCam")
    cam_data.lens = 65.0
    cam = bpy.data.objects.new("DiagCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    views: list[Path] = []
    cam.location = Vector((-1.18, -0.96, 0.42))
    _look_at(cam, Vector((0.0, 0.0, 0.0)))
    p1 = render_dir / "01_hero_3q.png"
    scene.render.filepath = str(p1)
    bpy.ops.render.render(write_still=True)
    views.append(p1)

    cam_data.lens = 82.0
    cam.location = Vector((-0.46, -0.18, 0.11))
    _look_at(cam, Vector((-0.07, 0.04, 0.02)))
    p2 = render_dir / "02_macro_hub_spokes.png"
    scene.render.filepath = str(p2)
    bpy.ops.render.render(write_still=True)
    views.append(p2)

    cam_data.lens = 62.0
    cam.location = Vector((1.10, 0.72, 0.28))
    _look_at(cam, Vector((0.02, 0.04, 0.01)))
    p3 = render_dir / "03_inboard_brake_back.png"
    scene.render.filepath = str(p3)
    bpy.ops.render.render(write_still=True)
    views.append(p3)

    orig_objs = [bpy.data.objects.get(n) for n in REQUIRED_PARTS if bpy.data.objects.get(n)]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cut_objs: list[bpy.types.Object] = []
    for obj in orig_objs:
        obj.hide_render = True
        bm = _eval_world_bmesh(obj, depsgraph)
        bmesh.ops.bisect_plane(
            bm,
            geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            dist=1e-5,
            plane_co=(0.0, 0.0, 0.0),
            plane_no=(0.0, 1.0, 0.0),
            clear_inner=True,
            clear_outer=False,
        )
        cmesh = bpy.data.meshes.new(f"{obj.name}_CutMesh")
        for s in obj.material_slots:
            if s.material:
                cmesh.materials.append(s.material)
        bm.to_mesh(cmesh)
        bm.free()
        cobj = bpy.data.objects.new(f"{obj.name}_Cut", cmesh)
        scene.collection.objects.link(cobj)
        cut_objs.append(cobj)

    cam_data.lens = 65.0
    cam.location = Vector((-0.44, -1.35, 0.20))
    _look_at(cam, Vector((0.0, 0.02, 0.0)))
    p4 = render_dir / "04_cutaway_section.png"
    scene.render.filepath = str(p4)
    bpy.ops.render.render(write_still=True)
    views.append(p4)

    for cobj in cut_objs:
        bpy.data.objects.remove(cobj, do_unlink=True)
    for obj in orig_objs:
        obj.hide_render = False

    # 5) Clean 1024x1024 Marketplace Hero Thumbnail (pure white studio background)
    if bg:
        bg.inputs["Color"].default_value = (0.96, 0.97, 0.98, 1.0)
        bg.inputs["Strength"].default_value = 0.95
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.cycles.samples = max(samples, 36)
    cam_data.lens = 75.0
    cam.location = Vector((-1.42, -0.62, 0.24))
    _look_at(cam, Vector((0.0, 0.0, 0.0)))
    p5 = render_dir / "05_marketplace_hero_clean.png"
    scene.render.filepath = str(p5)
    bpy.ops.render.render(write_still=True)

    # 6) Clean 1024x1024 Marketplace Wireframe Topology Render
    wire_mat = _make_temp_wireframe_material()
    saved_mats: dict[str, list[bpy.types.Material | None]] = {}
    for obj in orig_objs:
        saved_mats[obj.name] = [slot.material for slot in obj.material_slots]
        for slot in obj.material_slots:
            slot.material = wire_mat
    scene.cycles.samples = 20
    p6 = render_dir / "06_marketplace_wireframe.png"
    scene.render.filepath = str(p6)
    bpy.ops.render.render(write_still=True)
    for obj in orig_objs:
        for slot, orig_m in zip(obj.material_slots, saved_mats[obj.name]):
            slot.material = orig_m
    bpy.data.materials.remove(wire_mat)

    _, sheet_jpg = _stitch_contact_sheet(
        views,
        render_dir / "00_contact_sheet_2x2.png",
        render_dir / "00_contact_sheet_vlm.jpg",
        res,
    )
    return {"views": [str(v) for v in (*views, p5, p6)], "contact_sheet": str(sheet_jpg)}


def render_lod_preview(out_path: Path, res: int = 512, samples: int = 16) -> str:
    """Fast 3/4 Cycles preview for visual verification of LOD1/LOD2 (invoked strictly AFTER export)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    try:
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("LodPreviewWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.76, 0.78, 0.82, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    for name, loc, energy, size in (
        ("LodKey", (-1.55, -1.15, 1.45), 250.0, 1.3),
        ("LodFill", (-1.15, 1.40, 0.45), 120.0, 1.8),
    ):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy, ldata.size = energy, size
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        _look_at(lobj, Vector((0.0, 0.0, 0.0)))
        scene.collection.objects.link(lobj)

    cam_data = bpy.data.cameras.new("LodCam")
    cam_data.lens = 65.0
    cam = bpy.data.objects.new("LodCam", cam_data)
    cam.location = Vector((-1.18, -0.96, 0.42))
    _look_at(cam, Vector((0.0, 0.0, 0.0)))
    scene.collection.objects.link(cam)
    scene.camera = cam

    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    return str(out_path)


def load_design_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("wheel_design_mod", str(path.resolve()))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import design script: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_wheel_assembly"):
        raise RuntimeError("wheel_design.py must define build_wheel_assembly(spec, engine)")
    return mod


def _invoke_design_build(
    design_mod: Any,
    spec: dict[str, Any],
    engine_ctx: dict[str, Any],
    lod: str = "LOD0",
    name_suffix: str = "",
) -> None:
    if hasattr(design_mod, "LOD_PRESETS"):
        design_mod.build_wheel_assembly(spec, engine_ctx, lod=lod, name_suffix=name_suffix)
    else:
        design_mod.build_wheel_assembly(spec, engine_ctx)


def _resolve_requested_lods(args_lods: str, design_mod: Any) -> list[str]:
    if not hasattr(design_mod, "LOD_PRESETS"):
        return ["LOD0"]
    presets = design_mod.LOD_PRESETS
    raw = [tok.strip().upper() for tok in args_lods.split(",") if tok.strip()]
    ordered: list[str] = []
    if "LOD0" not in raw:
        ordered.append("LOD0")
    for tok in raw:
        if tok not in presets:
            raise ValueError(f"Unknown LOD '{tok}' in --lods. Valid: {tuple(presets.keys())}")
        if tok not in ordered:
            ordered.append(tok)
    return ordered


def _export_combined_all_lods_blend(
    design_mod: Any,
    hero_spec: dict[str, Any],
    tex_dir: Path,
    style_cfg: dict[str, Any],
    lod_list: list[str],
    out_path: Path,
) -> dict[str, Any]:
    """Build a single clean ZSTD-compressed .blend with LOD0_Hero, LOD1_GameReady, and LOD2_Mobile collections."""
    reset_scene()
    materials = load_wheel_materials_from_disk(tex_dir, style_cfg)
    engine_ctx = {"build_revolved_mesh": build_revolved_mesh, "materials": materials}

    for lod in lod_list:
        preset = design_mod.LOD_PRESETS[lod]
        col = bpy.data.collections.new(str(preset["label"]))
        bpy.context.scene.collection.children.link(col)
        suffix = f"_{lod}"
        _invoke_design_build(design_mod, hero_spec, engine_ctx, lod=lod, name_suffix=suffix)
        attach_functional_rig(target_col=col, name_suffix=suffix)
        if lod != "LOD0":
            col.hide_viewport = True
            col.hide_render = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path), compress=True)
    if out_path.stat().st_size < 4096:
        raise RuntimeError(f"Combined all-LODs blend unexpectedly small: {out_path}")
    return {
        "path": str(out_path),
        "bytes": out_path.stat().st_size,
        "collections": [design_mod.LOD_PRESETS[l]["label"] for l in lod_list],
    }


def main() -> int:
    args = parse_args()
    args.out_dir = args.out_dir.resolve()
    args.design = args.design.resolve()
    design_mod = load_design_module(args.design)
    style_cfg = getattr(design_mod, "DESIGN_PARAMS", {})
    hero_spec = ETRTO_PROFILES[args.hero_size]
    tex_dir = args.out_dir / "textures"

    lod_list = _resolve_requested_lods(args.lods, design_mod)
    lod_reports: dict[str, dict[str, Any]] = {}
    all_penalties: list[dict[str, Any]] = []
    hero_lod0_audit: dict[str, Any] = {}
    hero_lod0_size_scores: dict[str, int] = {}
    hero_lod0_exports: dict[str, Any] = {}
    render_info: dict[str, Any] = {"views": [], "contact_sheet": ""}

    for lod in lod_list:
        preset = design_mod.LOD_PRESETS[lod] if hasattr(design_mod, "LOD_PRESETS") else {"label": "LOD0_Hero", "target_max_tris": 65000}
        max_tris = int(preset.get("target_max_tris", 65000))
        lod_label = str(preset.get("label", lod))

        fuzz_audits: dict[str, dict[str, Any]] = {}
        if args.fuzz_all_sizes:
            for sz in ("17", "21"):
                if sz == args.hero_size:
                    continue
                reset_scene()
                mats_fuzz = make_lightweight_fuzz_materials()
                _invoke_design_build(design_mod, ETRTO_PROFILES[sz], {"build_revolved_mesh": build_revolved_mesh, "materials": mats_fuzz}, lod=lod)
                attach_functional_rig()
                fuzz_audits[sz] = run_math_and_physics_audit(ETRTO_PROFILES[sz], max_tris=max_tris, lod_label=lod)

        reset_scene()
        if lod == "LOD0":
            materials = synthesize_wheel_materials(tex_dir, args.tex_size, style_cfg, hero_spec)
        else:
            materials = load_wheel_materials_from_disk(tex_dir, style_cfg)

        _invoke_design_build(design_mod, hero_spec, {"build_revolved_mesh": build_revolved_mesh, "materials": materials}, lod=lod)
        attach_functional_rig()
        hero_audit = run_math_and_physics_audit(hero_spec, max_tris=max_tris, lod_label=lod)
        fuzz_audits[args.hero_size] = hero_audit

        lod_size_scores = {k: int(v["math_score"]) for k, v in fuzz_audits.items()}
        lod_min_score = min(lod_size_scores.values())
        lod_penalties = [{"lod": lod, "size": sz, **pen} for sz, a in fuzz_audits.items() for pen in a["penalties"]]
        all_penalties.extend(lod_penalties)

        if lod == "LOD0":
            exports = export_wheel_formats(
                args.out_dir,
                file_stem="champion_wheel",
                save_blend=True,
                save_uncompressed_glb=True,
            )
            if not args.skip_renders:
                render_info = render_diagnostic_pack(args.out_dir, args.render_res, args.render_samples)
            hero_lod0_audit = hero_audit
            hero_lod0_size_scores = lod_size_scores
            hero_lod0_exports = exports
        else:
            lod_dir = args.out_dir / "lods" / lod_label
            exports = export_wheel_formats(
                lod_dir,
                file_stem=f"champion_wheel_{lod}",
                save_blend=False,
                save_uncompressed_glb=False,
            )
            if not args.skip_renders:
                lod_prev = render_lod_preview(args.out_dir / "renders" / f"lod_preview_{lod}.png")
                render_info["views"].append(lod_prev)

        lod_reports[lod] = {
            "label": lod_label,
            "math_score": lod_min_score,
            "hard_pass": lod_min_score == 100,
            "size_scores": lod_size_scores,
            "penalties": lod_penalties,
            "total_tris": hero_audit["checks"].get("total_tris", 0),
            "part_tris": hero_audit["checks"].get("part_tris", {}),
            "collisions": hero_audit["checks"].get("collisions", {}),
            "max_tris_cap": max_tris,
            "exports": exports,
        }

    all_lods_blend_info: dict[str, Any] = {}
    if len(lod_list) > 1 and hasattr(design_mod, "LOD_PRESETS"):
        all_lods_blend_info = _export_combined_all_lods_blend(
            design_mod,
            hero_spec,
            tex_dir,
            style_cfg,
            lod_list,
            args.out_dir / "lods" / "champion_wheel_all_lods.blend",
        )

    overall_min_score = min(int(r["math_score"]) for r in lod_reports.values())
    lod_scores = {lod: int(r["math_score"]) for lod, r in lod_reports.items()}

    combined_audit = {
        "math_score": overall_min_score,
        "hard_pass": overall_min_score == 100,
        "size_scores": hero_lod0_size_scores,
        "lod_scores": lod_scores,
        "penalties": all_penalties,
        "checks": hero_lod0_audit["checks"],
    }
    report = {
        "spec": hero_spec["label"],
        "design_params": style_cfg,
        "audit": combined_audit,
        "exports": hero_lod0_exports,
        "lods": lod_reports,
        "all_lods_blend": all_lods_blend_info,
        "renders": render_info["views"],
        "contact_sheet": render_info["contact_sheet"],
    }
    (args.out_dir / "wheel_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(combined_audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
