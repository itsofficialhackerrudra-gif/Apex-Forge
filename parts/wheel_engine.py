#!/usr/bin/env python3
"""Apex-Forge Locked Wheel Engine (Blender 4.2.0 LTS) — Production v4.4 (Forensic Fixed).

Critical fixes verified:
  - Fixed `build_revolved_mesh` zero-face bug (`v.index == -1` on new BMVerts) using vertex identity `set(quad)`.
  - Removed invalid `use_fill` kwarg from `bmesh.ops.bisect_plane()` in Cutaway render.
  - Added empty-mesh guards in `run_math_and_physics_audit()` so buggy AI meshes score low instead of crashing.
  - Explicit `resolution_percentage = 100` + dynamic image size check in 2x2 contact sheet stitcher.
  - sRGB-calibrated tire rubber albedo so tread grooves pop clearly in studio renders.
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


def _make_etrto_spec(label: str, width_m: float, aspect: float, rim_in: float, rim_w_in: float) -> dict[str, Any]:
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
    "17": _make_etrto_spec("215/45 R17 on 7.5J x 17", 0.2150, 0.45, 17.0, 7.5),
    "19": _make_etrto_spec("245/40 R19 on 8.5J x 19", 0.2450, 0.40, 19.0, 8.5),
    "21": _make_etrto_spec("285/30 R21 on 10.0J x 21", 0.2850, 0.30, 21.0, 10.0),
}

REQUIRED_PARTS = ("Tire_Rubber", "Rim_Alloy", "Brake_Rotor", "Brake_Caliper")
FORBIDDEN_COLLISION_PAIRS = (
    ("Rim_Alloy", "Brake_Caliper"),
    ("Rim_Alloy", "Brake_Rotor"),
    ("Brake_Caliper", "Brake_Rotor"),
    ("Tire_Rubber", "Brake_Caliper"),
    ("Tire_Rubber", "Brake_Rotor"),
)


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(description="Build, multi-size fuzz, audit, render, and export parametric wheel.")
    p.add_argument("--design", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--hero-size", default="19", choices=("17", "19", "21"))
    p.add_argument("--fuzz-all-sizes", action="store_true")
    p.add_argument("--tex-size", type=int, default=2048, choices=(1024, 2048, 4096))
    p.add_argument("--render-res", type=int, default=640)
    p.add_argument("--render-samples", type=int, default=24)
    p.add_argument("--skip-renders", action="store_true")
    return p.parse_args(argv)


def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0


def build_revolved_mesh(
    name: str,
    profile_xr: list[tuple[float, float]],
    radial_segments: int = 64,
    closed_profile: bool = True,
    u_tiles: float = 1.0,
    sharp_angle_deg: float = 38.0,
) -> bpy.types.Object:
    """Revolve 2D (x_axial, radius) profile around world X with seam-safe face-loop UVs."""
    bm = bmesh.new()
    # Deduplicate consecutive identical points to avoid degenerate zero-area quads
    pts: list[tuple[float, float]] = []
    for x_raw, r_raw in profile_xr:
        pt = (float(x_raw), max(float(r_raw), 1e-5))
        if not pts or math.hypot(pt[0] - pts[-1][0], pt[1] - pts[-1][1]) > 1e-6:
            pts.append(pt)

    if closed_profile and len(pts) >= 2:
        if math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) > 1e-6:
            pts.append(pts[0])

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
    seg_count = m_unique if closed_profile else max(0, m_unique - 1)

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

    if bm.faces:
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
    img.pixels.foreach_set(rgba.ravel())
    if non_color:
        img.colorspace_settings.name = "Non-Color"
    img.filepath_raw = str(out_path.resolve())
    img.file_format = "PNG"
    img.save()
    img.pack()
    return img


def _height_to_normal(height: np.ndarray, strength: float = 2.5, wrap_u: bool = False) -> np.ndarray:
    h_arr = height.astype(np.float32)
    gy = np.gradient(h_arr, axis=0)
    gx = 0.5 * (np.roll(h_arr, -1, axis=1) - np.roll(h_arr, 1, axis=1)) if wrap_u else np.gradient(h_arr, axis=1)
    nx, ny, nz = -gx * strength, -gy * strength, np.ones_like(h_arr, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
    return np.stack(((nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5), axis=-1)


def _get_gltf_ao_group() -> bpy.types.NodeTree:
    name = "glTF Material Output"
    ng = bpy.data.node_groups.get(name)
    if ng is None:
        ng = bpy.data.node_groups.new(name=name, type="ShaderNodeTree")
        ng.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    return ng


def make_pbr_image_material(
    name: str,
    albedo_img: bpy.types.Image,
    orm_img: bpy.types.Image,
    normal_img: bpy.types.Image | None = None,
    normal_strength: float = 1.0,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.12,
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

    tex_orm = nt.nodes.new("ShaderNodeTexImage")
    tex_orm.image = orm_img
    tex_orm.location = (-360, -40)
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-80, -40)
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    ao_grp = nt.nodes.new("ShaderNodeGroup")
    ao_grp.node_tree = _get_gltf_ao_group()
    ao_grp.location = (180, -280)
    nt.links.new(sep.outputs["Red"], ao_grp.inputs["Occlusion"])

    if normal_img is not None:
        tex_nrm = nt.nodes.new("ShaderNodeTexImage")
        tex_nrm.image = normal_img
        tex_nrm.location = (-360, -340)
        nrm_node = nt.nodes.new("ShaderNodeNormalMap")
        nrm_node.inputs["Strength"].default_value = normal_strength
        nrm_node.location = (-60, -340)
        nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
        nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])

    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    return mat


def make_lightweight_fuzz_materials() -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}
    for pname in REQUIRED_PARTS:
        mat = bpy.data.materials.new(name=f"Fuzz_{pname}")
        mat.use_nodes = True
        mats[pname] = mat
    return mats


def synthesize_wheel_materials(tex_dir: Path, tex_size: int, style_cfg: dict[str, Any]) -> dict[str, bpy.types.Material]:
    tex_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1) Tire Rubber — symmetric crown tread band v in [0.33, 0.67] centered at v = 0.50
    w, h = tex_size, tex_size // 2
    u = np.linspace(0.0, 1.0, w, endpoint=False, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, h, endpoint=False, dtype=np.float32)[:, None]

    tread_mask = ((v >= 0.33) & (v <= 0.67)).astype(np.float32)
    chan = np.zeros((h, w), dtype=np.float32)
    for vc in (0.39, 0.46, 0.54, 0.61):
        chan = np.maximum(chan, np.exp(-((v - vc) / 0.008) ** 2))
    v_sym = np.abs(v - 0.50)
    chevron = 0.5 + 0.5 * np.sin(2.0 * np.pi * (36.0 * u - 2.6 * v_sym))
    sipes = (chevron > 0.78).astype(np.float32) * (1.0 - chan * 0.85)
    micro_grain = rng.normal(0.0, 0.025, size=(h, w)).astype(np.float32)
    tire_height = np.clip(1.0 - tread_mask * np.clip(chan * 0.88 + sipes * 0.48, 0.0, 1.0) + micro_grain, 0.0, 1.0)

    tire_alb = np.zeros((h, w, 3), dtype=np.float32)
    bv = 0.13 + 0.05 * tire_height
    tire_alb[:, :, 0], tire_alb[:, :, 1], tire_alb[:, :, 2] = bv, bv, bv * 1.04

    tire_orm = np.zeros((h, w, 3), dtype=np.float32)
    tire_orm[:, :, 0] = np.clip(0.35 + 0.65 * tire_height, 0.2, 1.0)
    tire_orm[:, :, 1] = np.clip(0.75 + 0.14 * (1.0 - tread_mask) + micro_grain * 0.4, 0.55, 0.96)
    tire_orm[:, :, 2] = 0.0
    tire_nrm = _height_to_normal(tire_height, strength=3.2, wrap_u=True)

    tire_mat = make_pbr_image_material(
        "Mat_Tire_Rubber",
        _save_np_image("Tire_Albedo", tire_alb, tex_dir / "tire_albedo.png", non_color=False),
        _save_np_image("Tire_ORM", tire_orm, tex_dir / "tire_orm.png", non_color=True),
        _save_np_image("Tire_Normal", tire_nrm, tex_dir / "tire_normal.png", non_color=True),
        normal_strength=1.15,
    )

    # 2) Forged Alloy Rim
    s = min(tex_size, 1024)
    rim_rgb = np.array(style_cfg.get("rim_color_rgb", [0.72, 0.74, 0.78]), dtype=np.float32)
    rim_rough = float(style_cfg.get("rim_roughness", 0.20))
    rim_metal = float(style_cfg.get("rim_metallic", 0.95))
    brush = rng.normal(0.0, 0.015, size=(s, 1)).astype(np.float32) * np.ones((1, s), dtype=np.float32)
    rim_alb = np.clip(rim_rgb[None, None, :] + brush[:, :, None], 0.02, 0.98)
    rim_orm = np.zeros((s, s, 3), dtype=np.float32)
    rim_orm[:, :, 0] = 1.0
    rim_orm[:, :, 1] = np.clip(rim_rough + brush * 1.4, 0.08, 0.65)
    rim_orm[:, :, 2] = rim_metal
    rim_nrm = _height_to_normal(brush, strength=1.2, wrap_u=True)

    rim_mat = make_pbr_image_material(
        "Mat_Rim_Alloy",
        _save_np_image("Rim_Albedo", rim_alb, tex_dir / "rim_albedo.png", non_color=False),
        _save_np_image("Rim_ORM", rim_orm, tex_dir / "rim_orm.png", non_color=True),
        _save_np_image("Rim_Normal", rim_nrm, tex_dir / "rim_normal.png", non_color=True),
        normal_strength=0.35,
        coat_weight=0.65,
        coat_roughness=0.08,
    )

    # 3) Cross-Drilled Cast-Iron Brake Rotor
    yy, xx = np.mgrid[-1.0:1.0:complex(s), -1.0:1.0:complex(s)].astype(np.float32)
    rr = np.sqrt(xx * xx + yy * yy)
    grooves = 0.5 + 0.5 * np.sin(rr * 260.0)
    holes = np.zeros((s, s), dtype=np.float32)
    for k in range(18):
        base_a = (2.0 * math.pi * k) / 18.0
        for j, hr in enumerate((0.60, 0.72, 0.84)):
            ha = base_a + j * 0.09
            d2 = (xx - hr * math.cos(ha)) ** 2 + (yy - hr * math.sin(ha)) ** 2
            holes = np.maximum(holes, (d2 < 0.00055).astype(np.float32))
    rotor_h = 0.85 + 0.15 * grooves - holes * 0.95
    rotor_alb = np.zeros((s, s, 3), dtype=np.float32)
    rv = np.clip(0.46 + 0.08 * grooves - holes * 0.42, 0.04, 0.85)
    rotor_alb[:, :, 0], rotor_alb[:, :, 1], rotor_alb[:, :, 2] = rv, rv * 0.98, rv * 0.96
    rotor_orm = np.zeros((s, s, 3), dtype=np.float32)
    rotor_orm[:, :, 0] = np.clip(1.0 - holes * 0.85, 0.1, 1.0)
    rotor_orm[:, :, 1] = np.clip(0.30 + 0.12 * (1.0 - grooves) + holes * 0.45, 0.18, 0.90)
    rotor_orm[:, :, 2] = np.clip(0.92 - holes * 0.70, 0.1, 0.98)
    rotor_nrm = _height_to_normal(rotor_h, strength=2.2, wrap_u=False)

    rotor_mat = make_pbr_image_material(
        "Mat_Brake_Rotor",
        _save_np_image("Rotor_Albedo", rotor_alb, tex_dir / "rotor_albedo.png", non_color=False),
        _save_np_image("Rotor_ORM", rotor_orm, tex_dir / "rotor_orm.png", non_color=True),
        _save_np_image("Rotor_Normal", rotor_nrm, tex_dir / "rotor_normal.png", non_color=True),
        normal_strength=0.9,
    )

    # 4) Powder-Coated Performance Caliper
    cs = 512
    cal_rgb = np.array(style_cfg.get("caliper_color_rgb", [0.78, 0.04, 0.04]), dtype=np.float32)
    peel = rng.normal(0.0, 0.012, size=(cs, cs)).astype(np.float32)
    cal_alb = np.clip(cal_rgb[None, None, :] + peel[:, :, None], 0.01, 0.98)
    cal_orm = np.zeros((cs, cs, 3), dtype=np.float32)
    cal_orm[:, :, 0] = 1.0
    cal_orm[:, :, 1] = np.clip(0.28 + peel * 1.5, 0.12, 0.55)
    cal_orm[:, :, 2] = 0.25
    cal_nrm = _height_to_normal(peel, strength=0.6, wrap_u=True)

    cal_mat = make_pbr_image_material(
        "Mat_Brake_Caliper",
        _save_np_image("Caliper_Albedo", cal_alb, tex_dir / "caliper_albedo.png", non_color=False),
        _save_np_image("Caliper_ORM", cal_orm, tex_dir / "caliper_orm.png", non_color=True),
        _save_np_image("Caliper_Normal", cal_nrm, tex_dir / "caliper_normal.png", non_color=True),
        normal_strength=0.3,
        coat_weight=0.75,
        coat_roughness=0.10,
    )

    return {
        "Tire_Rubber": tire_mat,
        "Rim_Alloy": rim_mat,
        "Brake_Rotor": rotor_mat,
        "Brake_Caliper": cal_mat,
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


def run_math_and_physics_audit(spec: dict[str, Any]) -> dict[str, Any]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    checks: dict[str, Any] = {"spec_label": spec["label"]}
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

        for slot in obj.material_slots:
            mat = slot.material
            if mat and mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.type in ("TEX_NOISE", "TEX_VORONOI", "TEX_WAVE", "TEX_MUSGRAVE", "VALTORGB", "BUMP"):
                        deduct(10, f"PROCEDURAL_NODE_{pname}", f"Forbidden glTF procedural node {node.type} in {mat.name}")

    if "Tire_Rubber" in bms and len(bms["Tire_Rubber"].verts) > 0:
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

    if "Rim_Alloy" in bms and len(bms["Rim_Alloy"].verts) > 0:
        rv = [v.co for v in bms["Rim_Alloy"].verts]
        r_od = 0.5 * ((max(v.y for v in rv) - min(v.y for v in rv)) + (max(v.z for v in rv) - min(v.z for v in rv)))
        rim_od_err_mm = abs(r_od - spec["rim_flange_outer_r_m"] * 2.0) * 1000.0
        checks["rim_flange_od_mm"] = round(r_od * 1000.0, 3)
        checks["rim_od_err_mm"] = round(rim_od_err_mm, 3)
        if rim_od_err_mm > 6.0:
            deduct(15, "RIM_OD_DRIFT", f"Rim flange OD error {rim_od_err_mm:.2f} mm > 6.0 mm")

    if "Tire_Rubber" in bms and "Rim_Alloy" in bvhs and len(bms["Tire_Rubber"].verts) > 0:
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

    if "Brake_Caliper" in bms and "Rim_Alloy" in bvhs and len(bms["Brake_Caliper"].verts) > 0:
        min_dist = _min_vert_to_bvh_distance(bms["Brake_Caliper"], bvhs["Rim_Alloy"])
        checks["caliper_to_rim_min_clearance_mm"] = round(min_dist * 1000.0, 3)
        if min_dist < spec["min_caliper_clearance_m"]:
            deduct(15, "LOW_CALIPER_CLEARANCE", f"Caliper-to-rim clearance {min_dist*1000:.2f} mm < 4.0 mm")

    total_tris = sum(tri_counts.values())
    checks["part_tris"] = tri_counts
    checks["total_tris"] = total_tris
    if total_tris > 32000:
        deduct(8, "HIGH_POLYCOUNT", f"Total tris {total_tris} > 32,000 cap")

    for bm in bms.values():
        bm.free()

    return {"math_score": score, "hard_pass": score == 100, "penalties": penalties, "checks": checks}


def _filter_rna(op: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    valid = set(op.get_rna_type().properties.keys())
    return {k: v for k, v in kwargs.items() if k in valid}


def export_wheel_formats(out_dir: Path) -> dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    blend_p = out_dir / "champion_wheel.blend"
    fbx_p = out_dir / "champion_wheel.fbx"
    glb_p = out_dir / "champion_wheel.glb"
    webp_p = out_dir / "champion_wheel_webp.glb"

    bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))
    bpy.ops.object.select_all(action="DESELECT")
    for pname in REQUIRED_PARTS:
        obj = bpy.data.objects.get(pname)
        if obj:
            obj.select_set(True)

    bpy.ops.export_scene.fbx(
        **_filter_rna(
            bpy.ops.export_scene.fbx,
            {
                "filepath": str(fbx_p),
                "use_selection": True,
                "apply_unit_scale": True,
                "apply_scale_options": "FBX_SCALE_ALL",
                "use_mesh_modifiers": True,
                "path_mode": "COPY",
                "embed_textures": True,
            },
        )
    )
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
                "export_image_quality": 85,
                "export_draco_mesh_compression_enable": True,
                "export_draco_position_quantization": 14,
                "export_draco_normal_quantization": 10,
                "export_draco_texcoord_quantization": 12,
            },
        )
    )

    for gp in (glb_p, webp_p):
        with open(gp, "rb") as fh:
            if fh.read(4) != b"glTF":
                raise RuntimeError(f"Exported {gp.name} failed binary glTF magic header check!")

    return {
        "blend_bytes": blend_p.stat().st_size,
        "fbx_bytes": fbx_p.stat().st_size,
        "glb_bytes": glb_p.stat().st_size,
        "webp_glb_bytes": webp_p.stat().st_size,
    }


def _look_at(cam: bpy.types.Object, target: Vector) -> None:
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()


def _make_zebra_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new("Diag_Zebra_ClassA")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wave = nt.nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = 9.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (0.04, 0.04, 0.05, 1.0)
    ramp.color_ramp.elements[1].position = 0.5
    ramp.color_ramp.elements[1].color = (0.95, 0.95, 0.97, 1.0)

    nt.links.new(tc.outputs["Reflection"], wave.inputs["Vector"])
    nt.links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def _stitch_contact_sheet(paths: list[Path], out_path: Path, res: int) -> Path:
    arrays: list[np.ndarray] = []
    tile_w, tile_h = res, res
    for p in paths[:4]:
        img = bpy.data.images.load(str(p), check_existing=False)
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            bpy.data.images.remove(img)
            raise RuntimeError(f"Failed to load rendered image: {p}")
        tile_w, tile_h = w, h
        arr = np.empty(tile_w * tile_h * 4, dtype=np.float32)
        img.pixels.foreach_get(arr)
        bpy.data.images.remove(img)
        arrays.append(arr.reshape((tile_h, tile_w, 4)))

    if len(arrays) < 4:
        raise RuntimeError(f"Expected 4 diagnostic renders, got {len(arrays)}")

    grid = np.zeros((tile_h * 2, tile_w * 2, 4), dtype=np.float32)
    grid[:, :, 3] = 1.0
    grid[tile_h:, :tile_w, :] = arrays[0]
    grid[tile_h:, tile_w:, :] = arrays[1]
    grid[:tile_h, :tile_w, :] = arrays[2]
    grid[:tile_h, tile_w:, :] = arrays[3]
    grid[tile_h - 2 : tile_h + 2, :, :3] = 0.85
    grid[:, tile_w - 2 : tile_w + 2, :3] = 0.85

    sheet = bpy.data.images.new(name="ContactSheet_2x2", width=tile_w * 2, height=tile_h * 2, alpha=False, float_buffer=False)
    sheet.pixels.foreach_set(grid.ravel())
    sheet.filepath_raw = str(out_path.resolve())
    sheet.file_format = "PNG"
    sheet.save()
    bpy.data.images.remove(sheet)
    return out_path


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
        bg.inputs["Color"].default_value = (0.14, 0.15, 0.17, 1.0)
        bg.inputs["Strength"].default_value = 0.8

    for name, loc, energy, size in (
        ("KeyLight", (-1.5, -1.2, 1.4), 200.0, 1.3),
        ("FillLight", (-1.1, 1.5, 0.5), 85.0, 1.6),
        ("RimLight", (1.3, 0.7, 1.4), 150.0, 0.9),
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
    cam.location = Vector((-1.25, -0.92, 0.40))
    _look_at(cam, Vector((0.0, 0.0, 0.0)))
    p1 = render_dir / "01_hero_3q.png"
    scene.render.filepath = str(p1)
    bpy.ops.render.render(write_still=True)
    views.append(p1)

    cam_data.lens = 95.0
    cam.location = Vector((-0.66, -0.36, 0.16))
    _look_at(cam, Vector((-0.02, 0.12, 0.08)))
    p2 = render_dir / "02_macro_caliper_zoom.png"
    scene.render.filepath = str(p2)
    bpy.ops.render.render(write_still=True)
    views.append(p2)

    zebra_mat = _make_zebra_mat()
    saved_mats: dict[str, list[bpy.types.Material | None]] = {}
    for pname in REQUIRED_PARTS:
        obj = bpy.data.objects.get(pname)
        if obj:
            saved_mats[pname] = [s.material for s in obj.material_slots]
            obj.data.materials.clear()
            obj.data.materials.append(zebra_mat)
    cam_data.lens = 65.0
    cam.location = Vector((-1.25, -0.88, 0.34))
    _look_at(cam, Vector((0.0, 0.0, 0.0)))
    p3 = render_dir / "03_zebra_reflection.png"
    scene.render.filepath = str(p3)
    bpy.ops.render.render(write_still=True)
    views.append(p3)

    for pname, mats in saved_mats.items():
        obj = bpy.data.objects.get(pname)
        if obj:
            obj.data.materials.clear()
            for m in mats:
                if m:
                    obj.data.materials.append(m)

    # 4) 50% Cutaway Cross-Section (valid bmesh.ops.bisect_plane args for Blender 4.2)
    orig_objs = [bpy.data.objects.get(n) for n in REQUIRED_PARTS if bpy.data.objects.get(n)]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cut_objs: list[bpy.types.Object] = []
    for obj in orig_objs:
        bm = _eval_world_bmesh(obj, depsgraph)
        obj.hide_render = True
        if bm.verts:
            bmesh.ops.bisect_plane(
                bm,
                geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                plane_co=(0.0, 0.0, 0.0),
                plane_no=(0.0, 1.0, 0.0),
                clear_inner=True,
                clear_outer=False,
            )
        cmesh = bpy.data.meshes.new(f"{obj.name}_CutMesh")
        bm.to_mesh(cmesh)
        bm.free()
        cobj = bpy.data.objects.new(f"{obj.name}_Cut", cmesh)
        for s in obj.material_slots:
            if s.material:
                cobj.data.materials.append(s.material)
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

    sheet = _stitch_contact_sheet(views, render_dir / "00_contact_sheet_2x2.png", res)
    return {"views": [str(v) for v in views], "contact_sheet": str(sheet)}


def load_design_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("wheel_design_mod", str(path.resolve()))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import design script: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "build_wheel_assembly"):
        raise RuntimeError("wheel_design.py must define build_wheel_assembly(spec, engine)")
    return mod


def main() -> int:
    args = parse_args()
    args.out_dir = args.out_dir.resolve()
    args.design = args.design.resolve()
    design_mod = load_design_module(args.design)
    style_cfg = getattr(design_mod, "DESIGN_PARAMS", {})

    fuzz_audits: dict[str, dict[str, Any]] = {}
    if args.fuzz_all_sizes:
        for sz in ("17", "21"):
            if sz == args.hero_size:
                continue
            reset_scene()
            mats_fuzz = make_lightweight_fuzz_materials()
            design_mod.build_wheel_assembly(ETRTO_PROFILES[sz], {"build_revolved_mesh": build_revolved_mesh, "materials": mats_fuzz})
            fuzz_audits[sz] = run_math_and_physics_audit(ETRTO_PROFILES[sz])

    hero_spec = ETRTO_PROFILES[args.hero_size]
    reset_scene()
    materials = synthesize_wheel_materials(args.out_dir / "textures", args.tex_size, style_cfg)
    design_mod.build_wheel_assembly(hero_spec, {"build_revolved_mesh": build_revolved_mesh, "materials": materials})
    hero_audit = run_math_and_physics_audit(hero_spec)
    fuzz_audits[args.hero_size] = hero_audit

    all_scores = {k: int(v["math_score"]) for k, v in fuzz_audits.items()}
    min_score = min(all_scores.values())
    combined_penalties = [{"size": sz, **pen} for sz, a in fuzz_audits.items() for pen in a["penalties"]]

    exports = export_wheel_formats(args.out_dir)
    render_info = {"views": [], "contact_sheet": ""} if args.skip_renders else render_diagnostic_pack(args.out_dir, args.render_res, args.render_samples)

    combined_audit = {
        "math_score": min_score,
        "hard_pass": min_score == 100,
        "size_scores": all_scores,
        "penalties": combined_penalties,
        "checks": hero_audit["checks"],
    }
    report = {
        "spec": hero_spec["label"],
        "design_params": style_cfg,
        "audit": combined_audit,
        "exports": exports,
        "renders": render_info["views"],
        "contact_sheet": render_info["contact_sheet"],
    }
    (args.out_dir / "wheel_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(combined_audit, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
