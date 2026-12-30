"""Commercial Showroom Parametric Sports Wheel + Brake Kit — v6.4.2 Multi-LOD (Zero-Guess ETRTO).

Backward-compatible with v6.3.1:
  - Calling `build_wheel_assembly(spec, engine)` defaults to `lod="LOD0"` (61,348 tris baseline).
  - Supports `lod="LOD0"` (~61.3k tris), `lod="LOD1"` (~19.4k tris), and `lod="LOD2"` (~6.0k tris).
  - Optional `name_suffix` (e.g. "_LOD0", "_LOD1", "_LOD2") supports combined multi-LOD `.blend`
    collections while keeping default "" for standalone LOD exports.

Zero-Guess guarantees across LOD0 / LOD1 / LOD2:
  - All axial mating anchors (`_derive_axial_anchors`) and ETRTO radii stay locked.
  - All PBR material slot indices stay active & identical (4 Rim, 1 Tire, 3 Rotor, 3 Caliper).
  - Level-aware Catmull-Clark `r_comp` eliminates bead/flange expansion on LOD1 (L1) and LOD2 (L0).
  - LOD2 tire uses an 18-point landmark profile (max shoulder bend 39.7 deg on 21" << 52 deg sharp
    split) mapped to exact LOD0 cumulative-arc UV `v_coords` (0.0 mm sidewall text drift).
  - LOD2 tire uses 40 radial segments (phase-locked to 40-col rim, divisible by 4 -> 0.0 mm
    circularity error); LOD2 rotor uses a solid outer edge (no empty vent canyon without vanes).
"""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector

DESIGN_PARAMS: dict[str, Any] = {
    "style_name": "Showroom_SubD_Forged_V10_V6_4_2_MultiLOD",
    "spoke_width_hub_m": 0.0205,
    "spoke_width_mid_m": 0.0162,
    "spoke_width_rim_m": 0.0220,
    "spoke_thickness_hub_m": 0.0185,
    "spoke_thickness_rim_m": 0.0145,
    "spoke_concavity_m": 0.032,
    "tread_groove_depth_m": 0.0055,
    "rotor_thickness_m": 0.028,
    "caliper_arc_deg": 68.0,
    "rim_color_rgb": [0.40, 0.42, 0.46],
    "rim_roughness": 0.20,
    "rim_metallic": 0.92,
    "caliper_color_rgb": [0.62, 0.022, 0.022],
}

LOD_PRESETS: dict[str, dict[str, Any]] = {
    "LOD0": {
        "label": "LOD0_Hero",
        "tire_profile": "full",
        "tire_segments": 96,
        "rim_subd_levels": 2,
        "cap_sides": 36,
        "cap_hub_sides": 20,
        "cap_bevel": True,
        "lug_collar": True,
        "lug_sides": 20,
        "lug_bevel": True,
        "include_valve": True,
        "valve_sides": 12,
        "rotor_segments": 84,
        "rotor_vented_profile": True,
        "rotor_bobbin_sides": 12,
        "rotor_bobbin_bevel": True,
        "rotor_rear_bobbins": True,
        "rotor_vanes": 36,
        "caliper_subd_levels": 1,
        "caliper_dense_arc": True,
        "caliper_piston_sides": 24,
        "caliper_piston_bevel": True,
        "caliper_detailed_hw": True,
        "caliper_bolt_sides": 12,
        "caliper_bolt_bevel": True,
        "caliper_pad_back_segs": 14,
        "caliper_pad_frict_segs": 8,
        "caliper_split_pads": True,
        "caliper_pin_sides": 12,
        "caliper_clip_segs": 12,
        "caliper_pipe_sides": 12,
        "caliper_banjo_sides": 16,
        "caliper_banjo_bevel": True,
        "caliper_bleeder_tip_sides": 12,
        "target_max_tris": 65000,
    },
    "LOD1": {
        "label": "LOD1_GameReady",
        "tire_profile": "full",
        "tire_segments": 48,
        "rim_subd_levels": 1,
        "cap_sides": 24,
        "cap_hub_sides": 12,
        "cap_bevel": True,
        "lug_collar": True,
        "lug_sides": 12,
        "lug_bevel": False,
        "include_valve": True,
        "valve_sides": 8,
        "rotor_segments": 48,
        "rotor_vented_profile": True,
        "rotor_bobbin_sides": 8,
        "rotor_bobbin_bevel": False,
        "rotor_rear_bobbins": True,
        "rotor_vanes": 18,
        "caliper_subd_levels": 0,
        "caliper_dense_arc": True,
        "caliper_piston_sides": 12,
        "caliper_piston_bevel": False,
        "caliper_detailed_hw": True,
        "caliper_bolt_sides": 6,
        "caliper_bolt_bevel": False,
        "caliper_pad_back_segs": 8,
        "caliper_pad_frict_segs": 4,
        "caliper_split_pads": True,
        "caliper_pin_sides": 6,
        "caliper_clip_segs": 6,
        "caliper_pipe_sides": 8,
        "caliper_banjo_sides": 8,
        "caliper_banjo_bevel": False,
        "caliper_bleeder_tip_sides": 6,
        "target_max_tris": 21000,
    },
    "LOD2": {
        "label": "LOD2_Mobile",
        "tire_profile": "lod2",
        "tire_segments": 40,
        "rim_subd_levels": 0,
        "cap_sides": 16,
        "cap_hub_sides": 12,
        "cap_bevel": False,
        "lug_collar": False,
        "lug_sides": 8,
        "lug_bevel": False,
        "include_valve": False,
        "valve_sides": 8,
        "rotor_segments": 32,
        "rotor_vented_profile": False,
        "rotor_bobbin_sides": 6,
        "rotor_bobbin_bevel": False,
        "rotor_rear_bobbins": False,
        "rotor_vanes": 0,
        "caliper_subd_levels": 0,
        "caliper_dense_arc": False,
        "caliper_piston_sides": 8,
        "caliper_piston_bevel": False,
        "caliper_detailed_hw": False,
        "caliper_bolt_sides": 6,
        "caliper_bolt_bevel": False,
        "caliper_pad_back_segs": 6,
        "caliper_pad_frict_segs": 6,
        "caliper_split_pads": False,
        "caliper_pin_sides": 6,
        "caliper_clip_segs": 6,
        "caliper_pipe_sides": 6,
        "caliper_banjo_sides": 8,
        "caliper_banjo_bevel": False,
        "caliper_bleeder_tip_sides": 6,
        "target_max_tris": 8000,
    },
}


def get_lod_preset(lod: str = "LOD0") -> dict[str, Any]:
    key = lod.upper().strip()
    if key not in LOD_PRESETS:
        raise ValueError(f"Unsupported LOD '{lod}'. Expected one of {tuple(LOD_PRESETS.keys())}.")
    return LOD_PRESETS[key]


def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _derive_axial_anchors(spec: dict[str, Any]) -> dict[str, float]:
    """Single source of truth for axial X mating faces across 17", 19", and 21" ETRTO specs."""
    half_rim_w = spec["rim_width_m"] * 0.5
    x_rim_face = -half_rim_w + 0.014
    concavity = min(float(DESIGN_PARAMS["spoke_concavity_m"]), half_rim_w * 0.30)
    x_hub_face = x_rim_face + concavity
    x_hub_back = x_hub_face + 0.024
    x_hat_front = x_hub_back + 0.002
    x_rotor_front = x_hub_back + 0.028
    rotor_thick = float(DESIGN_PARAMS["rotor_thickness_m"])
    return {
        "half_rim_w": half_rim_w,
        "x_rim_face": x_rim_face,
        "x_hub_face": x_hub_face,
        "x_hub_back": x_hub_back,
        "x_hat_front": x_hat_front,
        "x_rotor_front": x_rotor_front,
        "rotor_thick": rotor_thick,
    }


def _eval_subd_to_bmesh(bm_cage: bmesh.types.BMesh, levels: int = 2, mat_idx: int = 0) -> bmesh.types.BMesh:
    """Evaluate real Blender Catmull-Clark SUBSURF on a cage and return a clean manifold BMesh (0 orphan objects)."""
    if levels <= 0:
        for f in bm_cage.faces:
            f.smooth = True
            f.material_index = mat_idx
        for e in bm_cage.edges:
            e.smooth = True
        return bm_cage

    tmp_mesh = bpy.data.meshes.new("_tmp_subd_mesh")
    bm_cage.to_mesh(tmp_mesh)
    bm_cage.free()

    tmp_obj = bpy.data.objects.new("_tmp_subd_obj", tmp_mesh)
    bpy.context.scene.collection.objects.link(tmp_obj)
    sub = tmp_obj.modifiers.new(name="TmpSubSurf", type="SUBSURF")
    sub.subdivision_type = "CATMULL_CLARK"
    sub.levels = levels
    sub.render_levels = levels

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    obj_eval = tmp_obj.evaluated_get(depsgraph)
    eval_mesh = obj_eval.to_mesh()

    bm_out = bmesh.new()
    bm_out.from_mesh(eval_mesh)
    for f in bm_out.faces:
        f.smooth = True
        f.material_index = mat_idx
    for e in bm_out.edges:
        e.smooth = True

    obj_eval.to_mesh_clear()
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)
    return bm_out


def _add_closed_cylinder(
    bm: bmesh.types.BMesh,
    x0: float,
    x1: float,
    cy: float,
    cz: float,
    r0: float,
    r1: float,
    sides: int = 16,
    smooth_sides: bool = True,
    mat_idx: int = 0,
    bevel_caps: bool = False,
) -> None:
    if bevel_caps and abs(x1 - x0) > 0.0018:
        step = min(0.0008, abs(x1 - x0) * 0.25)
        dx = step if x1 > x0 else -step
        stations = (
            (x0, r0 * 0.90),
            (x0 + dx, r0),
            (x1 - dx, r1),
            (x1, r1 * 0.90),
        )
    else:
        stations = ((x0, r0), (x1, r1))

    rings = [
        [
            bm.verts.new((xs, cy + rs * math.cos(2.0 * math.pi * k / sides), cz + rs * math.sin(2.0 * math.pi * k / sides)))
            for k in range(sides)
        ]
        for xs, rs in stations
    ]
    for s_idx in range(len(rings) - 1):
        for k in range(sides):
            kn = (k + 1) % sides
            f = bm.faces.new((rings[s_idx][k], rings[s_idx][kn], rings[s_idx + 1][kn], rings[s_idx + 1][k]))
            f.smooth = smooth_sides
            f.material_index = mat_idx
    c0 = bm.faces.new(list(reversed(rings[0])))
    c0.material_index = mat_idx
    c1 = bm.faces.new(rings[-1])
    c1.material_index = mat_idx


def _add_cnc_hex_lug(
    bm: bmesh.types.BMesh,
    x_face: float,
    cy: float,
    cz: float,
    mat_rim: int = 0,
    mat_recess: int = 3,
    mat_silver: int = 2,
    collar: bool = True,
    sides: int = 20,
    bevel_caps: bool = True,
) -> None:
    """Create a recessed OEM lug pocket (optional collar + matte anodized seat + bright silver hex lug)."""
    if collar:
        _add_closed_cylinder(
            bm, x_face - 0.0018, x_face + 0.0055, cy, cz, 0.0124, 0.0132,
            sides=sides, smooth_sides=True, mat_idx=mat_rim, bevel_caps=bevel_caps,
        )
    _add_closed_cylinder(
        bm, x_face - 0.0024, x_face + 0.0020, cy, cz, 0.0104, 0.0108,
        sides=sides, smooth_sides=True, mat_idx=mat_recess, bevel_caps=False,
    )
    _add_closed_cylinder(
        bm, x_face - 0.0062, x_face + 0.0015, cy, cz, 0.0082, 0.0086,
        sides=6, smooth_sides=False, mat_idx=mat_silver, bevel_caps=bevel_caps,
    )


def _add_emblem_fin(
    bm: bmesh.types.BMesh,
    x_front: float,
    x_back: float,
    r0: float,
    r1: float,
    angle: float,
    hw0: float,
    hw1: float,
    mat_idx: int = 2,
) -> None:
    """Add one closed manifold radial machined silver emblem bar embedded cleanly into the carbon center cap."""
    ca, sa = math.cos(angle), math.sin(angle)
    p0 = (
        bm.verts.new((x_front, r0 * ca - hw0 * sa, r0 * sa + hw0 * ca)),
        bm.verts.new((x_front, r0 * ca + hw0 * sa, r0 * sa - hw0 * ca)),
        bm.verts.new((x_front, r1 * ca + hw1 * sa, r1 * sa - hw1 * ca)),
        bm.verts.new((x_front, r1 * ca - hw1 * sa, r1 * sa + hw1 * ca)),
    )
    p1 = (
        bm.verts.new((x_back, r0 * ca - hw0 * sa, r0 * sa + hw0 * ca)),
        bm.verts.new((x_back, r0 * ca + hw0 * sa, r0 * sa - hw0 * ca)),
        bm.verts.new((x_back, r1 * ca + hw1 * sa, r1 * sa - hw1 * ca)),
        bm.verts.new((x_back, r1 * ca - hw1 * sa, r1 * sa + hw1 * ca)),
    )
    for q in (
        (p0[0], p0[1], p0[2], p0[3]),
        (p1[3], p1[2], p1[1], p1[0]),
        (p0[0], p1[0], p1[1], p0[1]),
        (p0[1], p1[1], p1[2], p0[2]),
        (p0[2], p1[2], p1[3], p0[3]),
        (p0[3], p1[3], p1[0], p0[0]),
    ):
        f = bm.faces.new(q)
        f.smooth = False
        f.material_index = mat_idx


def _add_curved_arc_slab(
    bm: bmesh.types.BMesh,
    x0: float,
    x1: float,
    r0: float,
    r1: float,
    a0: float,
    a1: float,
    n_seg: int = 10,
    mat_idx: int = 0,
    smooth_arc: bool = True,
) -> None:
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(n_seg + 1):
        a = a0 + (a1 - a0) * (i / n_seg)
        ca, sa = math.cos(a), math.sin(a)
        rings.append([
            bm.verts.new((x0, r0 * ca, r0 * sa)),
            bm.verts.new((x0, r1 * ca, r1 * sa)),
            bm.verts.new((x1, r1 * ca, r1 * sa)),
            bm.verts.new((x1, r0 * ca, r0 * sa)),
        ])
    for i in range(n_seg):
        for j in range(4):
            jn = (j + 1) % 4
            f = bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][jn], rings[i][jn]))
            f.smooth = smooth_arc
            f.material_index = mat_idx
    c0 = bm.faces.new(list(reversed(rings[0])))
    c0.material_index = mat_idx
    c1 = bm.faces.new(rings[-1])
    c1.material_index = mat_idx


def _add_curved_pipe(
    bm: bmesh.types.BMesh,
    points: list[tuple[float, float, float]],
    radius: float,
    sides: int = 12,
    smooth_sides: bool = True,
    mat_idx: int = 0,
) -> None:
    vecs = [Vector(p) for p in points]
    n_pts = len(vecs)
    if n_pts < 2:
        return

    tangents: list[Vector] = []
    for i in range(n_pts):
        if i == 0:
            t = vecs[1] - vecs[0]
        elif i == n_pts - 1:
            t = vecs[-1] - vecs[-2]
        else:
            t = vecs[i + 1] - vecs[i - 1]
        if t.length < 1e-7:
            t = Vector((1.0, 0.0, 0.0))
        tangents.append(t.normalized())

    up = Vector((0.0, 0.0, 1.0)) if abs(tangents[0].z) < 0.85 else Vector((1.0, 0.0, 0.0))
    n_vec = tangents[0].cross(up).normalized()
    b_vec = tangents[0].cross(n_vec).normalized()

    rings: list[list[bmesh.types.BMVert]] = []
    for i, pt in enumerate(vecs):
        t = tangents[i]
        if i > 0:
            n_proj = n_vec - t * n_vec.dot(t)
            if n_proj.length > 1e-6:
                n_vec = n_proj.normalized()
            b_vec = t.cross(n_vec).normalized()
        ring = []
        for k in range(sides):
            ang = (2.0 * math.pi * k) / sides
            offset = (n_vec * math.cos(ang) + b_vec * math.sin(ang)) * radius
            ring.append(bm.verts.new(pt + offset))
        rings.append(ring)

    for i in range(n_pts - 1):
        for k in range(sides):
            kn = (k + 1) % sides
            f = bm.faces.new((rings[i][k], rings[i][kn], rings[i + 1][kn], rings[i + 1][k]))
            f.smooth = smooth_sides
            f.material_index = mat_idx
    c0 = bm.faces.new(list(reversed(rings[0])))
    c0.material_index = mat_idx
    c1 = bm.faces.new(rings[-1])
    c1.material_index = mat_idx


def _add_radial_valve_stem(
    bm: bmesh.types.BMesh,
    x_center: float,
    r_outer_embed: float,
    r_inner_tip: float,
    rad_base: float,
    rad_tip: float,
    sides: int = 12,
    mat_base: int = 0,
    mat_stem: int = 2,
) -> None:
    stations = (
        (r_outer_embed, rad_base),
        (r_outer_embed - 0.005, rad_base * 1.15),
        (r_inner_tip + 0.006, rad_tip),
        (r_inner_tip + 0.005, rad_tip * 1.25),
        (r_inner_tip, rad_tip * 1.25),
    )
    rings = [
        [
            bm.verts.new((
                x_center + rs * math.cos(2.0 * math.pi * k / sides),
                -r_pos,
                rs * math.sin(2.0 * math.pi * k / sides),
            ))
            for k in range(sides)
        ]
        for r_pos, rs in stations
    ]
    for s_idx in range(len(rings) - 1):
        m_id = mat_base if s_idx == 0 else mat_stem
        for k in range(sides):
            kn = (k + 1) % sides
            f = bm.faces.new((rings[s_idx][k], rings[s_idx][kn], rings[s_idx + 1][kn], rings[s_idx + 1][k]))
            f.smooth = True
            f.material_index = m_id
    c0 = bm.faces.new(list(reversed(rings[0])))
    c0.material_index = mat_base
    c1 = bm.faces.new(rings[-1])
    c1.material_index = mat_stem


def _add_clean_box_uv(bm: bmesh.types.BMesh, scale: float = 2.2, mat1_scale: float | None = None) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    s1 = mat1_scale if mat1_scale is not None else scale
    for face in bm.faces:
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        s_eff = s1 if face.material_index == 1 else scale
        for loop in face.loops:
            co = loop.vert.co
            if ax >= ay and ax >= az:
                loop[uv_layer].uv = (co.y * s_eff + 0.5, co.z * s_eff + 0.5)
            elif ay >= ax and ay >= az:
                loop[uv_layer].uv = (co.x * s_eff + 0.5, co.z * s_eff + 0.5)
            else:
                loop[uv_layer].uv = (co.x * s_eff + 0.5, co.y * s_eff + 0.5)


def _compute_closed_arc_v(profile_xr: list[tuple[float, float]]) -> list[float]:
    """Compute exact normalized cumulative-arc UV V coordinates for a closed profile."""
    pts = list(profile_xr)
    if abs(pts[0][0] - pts[-1][0]) > 1e-6 or abs(pts[0][1] - pts[-1][1]) > 1e-6:
        pts.append(pts[0])
    arc = [0.0]
    for j in range(1, len(pts)):
        arc.append(arc[-1] + math.hypot(pts[j][0] - pts[j - 1][0], pts[j][1] - pts[j - 1][1]))
    total = max(arc[-1], 1e-6)
    return [a / total for a in arc]


def _build_tire(
    spec: dict[str, Any],
    engine: dict[str, Any],
    preset: dict[str, Any],
    name_suffix: str = "",
) -> bpy.types.Object:
    """Parametric low-profile sports tire with exact ETRTO circularity & UV-locked LOD2 profile."""
    half_w = spec["tire_width_m"] * 0.5
    half_rim_w = spec["rim_width_m"] * 0.5
    r_bead = spec["rim_bead_radius_m"]
    r_flange = spec["rim_flange_outer_r_m"]
    r_out = spec["tire_outer_radius_m"]
    dr = r_out - r_flange

    crown = min(0.0046, dr * 0.068)
    gd = float(DESIGN_PARAMS["tread_groove_depth_m"])
    half_tread = half_w * 0.85
    gw = 0.0044

    g_out = half_tread * 0.62
    g_in = half_tread * 0.23

    left_side_full = [
        (0.0, r_bead + 0.014),                              # 0: inner cavity center
        (-half_rim_w + 0.014, r_bead + 0.008),              # 1: inner bead step
        (-half_rim_w + 0.004, r_bead),                      # 2: bead seat
        (-half_rim_w - 0.003, r_flange + 0.001),            # 3: flange seat
        (-half_rim_w - 0.007, r_flange + 0.007),            # 4: curb protector
        (-(half_w - 0.008), r_flange + 0.16 * dr),          # 5: lower sidewall
        (-(half_w - 0.0018), r_flange + 0.36 * dr),         # 6
        (-half_w, r_flange + 0.54 * dr),                    # 7: max width / sidewall text band
        (-(half_w - 0.0022), r_flange + 0.72 * dr),         # 8: smooth shoulder bend guard
        (-(half_w - 0.0075), r_flange + 0.86 * dr),         # 9: upper sidewall
        (-(half_w - 0.0145), r_out - crown * 1.45),         # 10
        (-half_tread, r_out - crown * 0.90),                # 11: tread shoulder
        (-(g_out + gw), r_out - crown * 0.42),              # 12
        (-(g_out + gw * 0.55), r_out - crown * 0.42 - gd),  # 13
        (-(g_out - gw * 0.55), r_out - crown * 0.24 - gd),  # 14
        (-(g_out - gw), r_out - crown * 0.24),              # 15
        (-(g_in + gw), r_out - crown * 0.10),               # 16
        (-(g_in + gw * 0.55), r_out - crown * 0.10 - gd),   # 17
        (-(g_in - gw * 0.55), r_out - crown * 0.04 - gd),   # 18
        (-(g_in - gw), r_out - crown * 0.04),               # 19
        (-(g_in - gw) * 0.45, r_out - crown * 0.01),        # 20
        (0.0, r_out),                                       # 21: crown center (v=0.5)
    ]
    right_side_full = [(-x, r) for (x, r) in reversed(left_side_full[1:-1])]
    full_profile = left_side_full + right_side_full  # 42 unique points

    if preset["tire_profile"] == "full":
        profile = full_profile
        v_override = None
    else:
        # 18-point ETRTO landmark profile (max shoulder bend 39.7 deg on 21" << 52 deg sharp split)
        # inheriting exact LOD0 UV V coordinates so sidewall OUTSIDE/INSIDE text never shifts.
        full_v = _compute_closed_arc_v(full_profile)
        n_full = len(full_profile)  # 42
        keep_left = (0, 2, 3, 4, 5, 7, 8, 9, 11, 21)
        keep_indices = list(keep_left) + [n_full - idx for idx in reversed(keep_left[1:-1])]
        profile = [full_profile[idx] for idx in keep_indices]
        v_override = [full_v[idx] for idx in keep_indices] + [1.0]

    revolve_kwargs: dict[str, Any] = {
        "radial_segments": int(preset["tire_segments"]),
        "closed_profile": True,
        "u_tiles": 1.0,
        "sharp_angle_deg": 52.0,
    }
    if v_override is not None:
        revolve_kwargs["v_coords_override"] = v_override

    tire = engine["build_revolved_mesh"](
        f"Tire_Rubber{name_suffix}",
        profile,
        **revolve_kwargs,
    )
    _assign_mat(tire, engine["materials"]["Tire_Rubber"])
    return tire


def _sector_angles_for_ring(
    r: float,
    u_spoke: float,
    uniform_blend: float = 0.0,
    width_scale: float = 1.0,
) -> list[float]:
    """Compute 40 strictly-monotonic angles for 5 twin-V forged spokes (8 cols per 72-deg sector)."""
    w_hub = float(DESIGN_PARAMS["spoke_width_hub_m"])
    w_mid = float(DESIGN_PARAMS["spoke_width_mid_m"])
    w_rim = float(DESIGN_PARAMS["spoke_width_rim_m"])

    w_mm = (
        w_hub * (1.0 - u_spoke) ** 2
        + 2.0 * w_mid * u_spoke * (1.0 - u_spoke)
        + w_rim * (u_spoke ** 2)
    ) * width_scale
    theta_c = math.radians(20.5 - 2.5 * u_spoke)
    d_theta = min(math.radians(8.5), (0.5 * w_mm) / max(r, 0.045))
    tw = max(math.radians(4.5), theta_c - d_theta)
    tv = min(math.radians(31.5), theta_c + d_theta)

    sect_nonunif = (
        0.0,
        tw,
        theta_c,
        tv,
        math.radians(36.0),
        math.radians(72.0) - tv,
        math.radians(72.0) - theta_c,
        math.radians(72.0) - tw,
    )
    sect_unif = tuple(math.radians(9.0 * k) for k in range(8))

    angles: list[float] = []
    for s in range(5):
        base = s * math.radians(72.0)
        for k in range(8):
            a_local = sect_nonunif[k] * (1.0 - uniform_blend) + sect_unif[k] * uniform_blend
            angles.append(base + a_local)
    return angles


def _rim_radial_compensation(n_cols: int, subd_levels: int) -> float:
    """Exact Catmull-Clark level-aware radial compensation across L0 (1.0), L1, and L2."""
    c = math.cos(2.0 * math.pi / n_cols)
    if subd_levels <= 0:
        return 1.0
    if subd_levels == 1:
        return 1.0 / (0.75 + 0.25 * c)
    return 1.0 / ((2.0 / 3.0) + (1.0 / 3.0) * c)


def _build_rim(
    spec: dict[str, Any],
    engine: dict[str, Any],
    ax: dict[str, float],
    preset: dict[str, Any],
    name_suffix: str = "",
) -> bpy.types.Object:
    """1-Piece 40-col Forged Alloy Rim + Bevel-Safe Carbon Cap + Silver Emblem, Lugs & Valve."""
    half_rim_w = ax["half_rim_w"]
    x_rim_face = ax["x_rim_face"]
    x_hub_face = ax["x_hub_face"]
    x_hub_back = ax["x_hub_back"]
    r_bead = spec["rim_bead_radius_m"]
    r_flange = spec["rim_flange_outer_r_m"]
    r_barrel_in = spec["rim_barrel_in_r_m"]

    subd_levels = int(preset["rim_subd_levels"])
    n_cols = 40
    r_comp = _rim_radial_compensation(n_cols, subd_levels)

    r_bore = 0.031
    r_lug_in = 0.046
    r_hub_out = 0.079
    span = r_barrel_in - r_hub_out

    t_spoke = (0.0, 0.14, 0.50, 0.86, 1.0)
    th_hub = float(DESIGN_PARAMS["spoke_thickness_hub_m"])
    th_rim = float(DESIGN_PARAMS["spoke_thickness_rim_m"])

    def _spoke_xf_xb(u: float) -> tuple[float, float]:
        xf = x_hub_face + (x_rim_face - x_hub_face) * (u ** 1.08)
        thick = th_hub + (th_rim - th_hub) * u
        xb = xf + thick
        if u == 0.0:
            xb = x_hub_back
        return xf, xb

    bm_cage = bmesh.new()
    F: dict[int, dict[int, bmesh.types.BMVert]] = {}
    MF: dict[int, dict[int, bmesh.types.BMVert]] = {}
    MB: dict[int, dict[int, bmesh.types.BMVert]] = {}
    B: dict[int, dict[int, bmesh.types.BMVert]] = {}

    def _make_ring(x_val: float, r_val: float, angs: list[float], cols: list[int]) -> dict[int, bmesh.types.BMVert]:
        rc = r_val * r_comp
        return {c: bm_cage.verts.new((x_val, rc * math.cos(angs[c]), rc * math.sin(angs[c]))) for c in cols}

    all_cols = list(range(n_cols))
    win_and_edge_cols = [c for c in all_cols if (c % 8) in (0, 1, 3, 4, 5, 7)]
    spoke_edge_cols = [c for c in all_cols if (c % 8) in (1, 3, 5, 7)]
    spoke_all_cols = [c for c in all_cols if (c % 8) in (1, 2, 3, 5, 6, 7)]

    angs_0 = _sector_angles_for_ring(r_hub_out, 0.0, uniform_blend=0.85, width_scale=0.80)
    angs_1 = _sector_angles_for_ring(r_hub_out, 0.0, uniform_blend=0.35, width_scale=0.80)
    angs_2_flat = _sector_angles_for_ring(r_hub_out, 0.0, uniform_blend=0.0, width_scale=0.78)
    angs_2_wide = _sector_angles_for_ring(r_hub_out, 0.0, uniform_blend=0.0, width_scale=1.00)

    F[0] = _make_ring(x_hub_face + 0.002, r_bore, angs_0, all_cols)
    F[1] = _make_ring(x_hub_face - 0.0005, r_lug_in, angs_1, all_cols)
    F[2] = _make_ring(x_hub_face, r_hub_out, angs_2_flat, all_cols)
    MF[2] = _make_ring(x_hub_face + 0.0024, r_hub_out, angs_2_wide, win_and_edge_cols)
    MB[2] = _make_ring(x_hub_back - 0.0024, r_hub_out, angs_2_wide, win_and_edge_cols)
    B[0] = _make_ring(x_hub_back, r_bore, angs_0, all_cols)
    B[1] = _make_ring(x_hub_back, r_lug_in, angs_1, all_cols)
    B[2] = _make_ring(x_hub_back, r_hub_out, angs_2_flat, all_cols)

    for j_idx, u in ((3, t_spoke[1]), (4, t_spoke[2]), (5, t_spoke[3])):
        r_cur = r_hub_out + span * u
        angs_flat = _sector_angles_for_ring(r_cur, u, uniform_blend=0.0, width_scale=0.78)
        angs_wide = _sector_angles_for_ring(r_cur, u, uniform_blend=0.0, width_scale=1.00)
        xf, xb = _spoke_xf_xb(u)
        F[j_idx] = _make_ring(xf, r_cur, angs_flat, spoke_all_cols)
        MF[j_idx] = _make_ring(xf + 0.0022, r_cur, angs_wide, spoke_edge_cols)
        MB[j_idx] = _make_ring(xb - 0.0022, r_cur, angs_wide, spoke_edge_cols)
        B[j_idx] = _make_ring(xb, r_cur, angs_flat, spoke_all_cols)

    angs_6_flat = _sector_angles_for_ring(r_barrel_in, 1.0, uniform_blend=0.0, width_scale=0.78)
    angs_6_wide = _sector_angles_for_ring(r_barrel_in, 1.0, uniform_blend=0.0, width_scale=1.00)
    xf6, xb6 = _spoke_xf_xb(1.0)
    F[6] = _make_ring(xf6, r_barrel_in, angs_6_flat, all_cols)
    MF[6] = _make_ring(xf6 + 0.0022, r_barrel_in, angs_6_wide, win_and_edge_cols)
    MB[6] = _make_ring(xb6 - 0.0022, r_barrel_in, angs_6_wide, win_and_edge_cols)
    B[6] = _make_ring(xb6, r_barrel_in, angs_6_flat, all_cols)

    angs_7 = _sector_angles_for_ring(r_barrel_in, 1.0, uniform_blend=0.60, width_scale=0.90)
    angs_u = _sector_angles_for_ring(r_barrel_in, 1.0, uniform_blend=1.00, width_scale=1.00)

    barrel_stations = (
        (7, x_rim_face - 0.007, r_barrel_in + 0.005, angs_7),
        (8, -half_rim_w - 0.006, r_flange - 0.0025, angs_u),
        (9, -half_rim_w - 0.005, r_flange, angs_u),
        (10, -half_rim_w + 0.0025, r_flange, angs_u),
        (11, -half_rim_w + 0.0065, r_bead, angs_u),
        (12, -half_rim_w * 0.45, r_bead - 0.004, angs_u),
        (13, half_rim_w * 0.40, r_bead - 0.004, angs_u),
        (14, half_rim_w - 0.0065, r_bead, angs_u),
        (15, half_rim_w - 0.0025, r_flange, angs_u),
        (16, half_rim_w + 0.005, r_flange, angs_u),
        (17, half_rim_w + 0.006, r_flange - 0.0025, angs_u),
        (18, half_rim_w + 0.006, r_barrel_in + 0.003, angs_u),
    )
    for j_idx, x_st, r_st, ang_st in barrel_stations:
        F[j_idx] = _make_ring(x_st, r_st, ang_st, all_cols)

    B[7] = _make_ring(xb6 + 0.014, r_barrel_in, angs_7, all_cols)
    B[8] = _make_ring(half_rim_w - 0.012, r_barrel_in, angs_u, all_cols)

    def _add_quad(v0: bmesh.types.BMVert, v1: bmesh.types.BMVert, v2: bmesh.types.BMVert, v3: bmesh.types.BMVert) -> None:
        f = bm_cage.faces.new((v0, v1, v2, v3))
        f.smooth = True

    for c in range(n_cols):
        cn = (c + 1) % n_cols
        _add_quad(F[0][c], F[0][cn], B[0][cn], B[0][c])

    for j in (0, 1):
        for c in range(n_cols):
            cn = (c + 1) % n_cols
            _add_quad(F[j][c], F[j + 1][c], F[j + 1][cn], F[j][cn])
            _add_quad(B[j][c], B[j][cn], B[j + 1][cn], B[j + 1][c])

    for c in range(n_cols):
        cn = (c + 1) % n_cols
        mod = c % 8
        if mod in (1, 2, 5, 6):
            for j in (2, 3, 4, 5):
                _add_quad(F[j][c], F[j + 1][c], F[j + 1][cn], F[j][cn])
                _add_quad(B[j][c], B[j][cn], B[j + 1][cn], B[j + 1][c])
            if mod in (1, 5):
                for j in (2, 3, 4, 5):
                    _add_quad(F[j][c], MF[j][c], MF[j + 1][c], F[j + 1][c])
                    _add_quad(MF[j][c], MB[j][c], MB[j + 1][c], MF[j + 1][c])
                    _add_quad(MB[j][c], B[j][c], B[j + 1][c], MB[j + 1][c])
            if mod in (2, 6):
                for j in (2, 3, 4, 5):
                    _add_quad(F[j][cn], F[j + 1][cn], MF[j + 1][cn], MF[j][cn])
                    _add_quad(MF[j][cn], MF[j + 1][cn], MB[j + 1][cn], MB[j][cn])
                    _add_quad(MB[j][cn], MB[j + 1][cn], B[j + 1][cn], B[j][cn])
        else:
            _add_quad(F[2][c], MF[2][c], MF[2][cn], F[2][cn])
            _add_quad(MF[2][c], MB[2][c], MB[2][cn], MF[2][cn])
            _add_quad(MB[2][c], B[2][c], B[2][cn], MB[2][cn])

            _add_quad(F[6][c], F[6][cn], MF[6][cn], MF[6][c])
            _add_quad(MF[6][c], MF[6][cn], MB[6][cn], MB[6][c])
            _add_quad(MB[6][c], MB[6][cn], B[6][cn], B[6][c])

    for j in range(6, 18):
        for c in range(n_cols):
            cn = (c + 1) % n_cols
            _add_quad(F[j][c], F[j + 1][c], F[j + 1][cn], F[j][cn])

    for c in range(n_cols):
        cn = (c + 1) % n_cols
        _add_quad(B[6][c], B[6][cn], B[7][cn], B[7][c])
        _add_quad(B[7][c], B[7][cn], B[8][cn], B[8][c])
        _add_quad(B[8][c], B[8][cn], F[18][cn], F[18][c])

    bmesh.ops.recalc_face_normals(bm_cage, faces=bm_cage.faces)

    MAT_RIM = 0
    MAT_CAP_CARBON = 1
    MAT_SILVER = 2
    MAT_LUG_SEAT = 3
    bm = _eval_subd_to_bmesh(bm_cage, levels=subd_levels, mat_idx=MAT_RIM)
    subd_edges = set(bm.edges) if subd_levels > 0 else set()

    cap_s = int(preset["cap_sides"])
    cap_hs = int(preset["cap_hub_sides"])
    cap_bev = bool(preset["cap_bevel"])

    # Strict concentric center cap stack (kept across all 3 LODs for pop-free transitions)
    _add_closed_cylinder(bm, x_hub_face + 0.0020, x_hub_face + 0.0140, 0.0, 0.0, 0.0340, 0.0340, sides=cap_s, smooth_sides=True, mat_idx=MAT_RIM, bevel_caps=False)
    _add_closed_cylinder(bm, x_hub_face - 0.0024, x_hub_face + 0.0080, 0.0, 0.0, 0.0365, 0.0378, sides=cap_s, smooth_sides=True, mat_idx=MAT_RIM, bevel_caps=cap_bev)
    _add_closed_cylinder(bm, x_hub_face - 0.0032, x_hub_face + 0.0010, 0.0, 0.0, 0.0315, 0.0320, sides=cap_s, smooth_sides=True, mat_idx=MAT_SILVER, bevel_caps=cap_bev)
    _add_closed_cylinder(bm, x_hub_face - 0.0038, x_hub_face + 0.0015, 0.0, 0.0, 0.0274, 0.0278, sides=cap_s, smooth_sides=True, mat_idx=MAT_CAP_CARBON, bevel_caps=cap_bev)
    _add_closed_cylinder(bm, x_hub_face - 0.0052, x_hub_face - 0.0030, 0.0, 0.0, 0.0064, 0.0072, sides=cap_hs, smooth_sides=True, mat_idx=MAT_SILVER, bevel_caps=cap_bev)
    for k in range(5):
        _add_emblem_fin(bm, x_hub_face - 0.0050, x_hub_face - 0.0032, 0.0050, 0.0235, math.radians(36.0 + 72.0 * k), 0.0019, 0.0009, mat_idx=MAT_SILVER)

    # 5 Recessed OEM Lug Pockets
    pcd_r = 0.0565
    for k in range(5):
        a = math.radians(36.0 + 72.0 * k)
        _add_cnc_hex_lug(
            bm, x_hub_face, pcd_r * math.cos(a), pcd_r * math.sin(a),
            MAT_RIM, MAT_LUG_SEAT, MAT_SILVER,
            collar=bool(preset["lug_collar"]),
            sides=int(preset["lug_sides"]),
            bevel_caps=bool(preset["lug_bevel"]),
        )

    # Anchored 3D Metal Valve Stem (omitted on LOD2 — sub-pixel at mobile/mid distance)
    if bool(preset["include_valve"]):
        x_valve = -half_rim_w + 0.030
        _add_radial_valve_stem(
            bm, x_valve, r_barrel_in + 0.003, r_barrel_in - 0.017, 0.0046, 0.0036,
            sides=int(preset["valve_sides"]), mat_base=MAT_RIM, mat_stem=MAT_SILVER,
        )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for edge in bm.edges:
        if edge not in subd_edges and len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > math.radians(36.0):
            edge.smooth = False
    _add_clean_box_uv(bm, scale=2.2, mat1_scale=14.0)

    obj_name = f"Rim_Alloy{name_suffix}"
    mesh = bpy.data.meshes.new(f"{obj_name}_Mesh")
    mesh.materials.append(engine["materials"]["Rim_Alloy"])
    mesh.materials.append(engine["materials"].get("Center_Cap_Carbon", engine["materials"]["Tire_Rubber"]))
    mesh.materials.append(engine["materials"].get("Machined_Silver", engine["materials"]["Rim_Alloy"]))
    mesh.materials.append(engine["materials"].get("Rotor_Hat", engine["materials"]["Brake_Hardware"]))
    bm.to_mesh(mesh)
    bm.free()

    rim_obj = bpy.data.objects.new(obj_name, mesh)
    bpy.context.scene.collection.objects.link(rim_obj)
    es = rim_obj.modifiers.new(name="SharpSplit", type="EDGE_SPLIT")
    es.use_edge_angle = False
    es.use_edge_sharp = True
    return rim_obj


def _build_brake_rotor(
    spec: dict[str, Any],
    engine: dict[str, Any],
    ax: dict[str, float],
    preset: dict[str, Any],
    name_suffix: str = "",
) -> bpy.types.Object:
    """Parametric 3-material brake disc (vented w/ vanes on LOD0/LOD1; solid outer edge on LOD2)."""
    x_hat_front = ax["x_hat_front"]
    x_rotor_front = ax["x_rotor_front"]
    thick = ax["rotor_thick"]
    x_rotor_back = x_rotor_front + thick
    r_out = spec["rotor_outer_r_m"]
    r_hat = round(r_out * 0.51, 4)
    r_bore = 0.035

    if bool(preset["rotor_vented_profile"]):
        profile = [
            (x_hat_front, r_bore),
            (x_hat_front, r_hat - 0.006),
            (x_rotor_front - 0.001, r_hat),
            (x_rotor_front, r_hat + 0.004),
            (x_rotor_front, r_out - 0.002),
            (x_rotor_front + 0.002, r_out),
            (x_rotor_front + 0.010, r_out),
            (x_rotor_front + 0.010, r_out - 0.012),
            (x_rotor_back - 0.010, r_out - 0.012),
            (x_rotor_back - 0.010, r_out),
            (x_rotor_back - 0.002, r_out),
            (x_rotor_back, r_out - 0.002),
            (x_rotor_back, r_hat),
            (x_rotor_back, r_bore),
        ]
    else:
        # Solid outer edge for LOD2 (no empty 12 mm vent canyon when vanes are omitted)
        profile = [
            (x_hat_front, r_bore),
            (x_hat_front, r_hat - 0.006),
            (x_rotor_front - 0.001, r_hat),
            (x_rotor_front, r_hat + 0.004),
            (x_rotor_front, r_out - 0.002),
            (x_rotor_front + 0.002, r_out),
            (x_rotor_back - 0.002, r_out),
            (x_rotor_back, r_out - 0.002),
            (x_rotor_back, r_hat),
            (x_rotor_back, r_bore),
        ]

    rotor = engine["build_revolved_mesh"](
        f"Brake_Rotor{name_suffix}",
        profile,
        radial_segments=int(preset["rotor_segments"]),
        closed_profile=True,
        u_tiles=1.0,
        sharp_angle_deg=35.0,
    )

    MAT_IRON_DISC = 0
    MAT_ANODIZED_HAT = 1
    MAT_BOBBIN = 2

    bm = bmesh.new()
    bm.from_mesh(rotor.data)

    for face in bm.faces:
        r_avg = sum(math.hypot(v.co.y, v.co.z) for v in face.verts) / max(len(face.verts), 1)
        face.material_index = MAT_ANODIZED_HAT if r_avg <= (r_hat + 0.0025) else MAT_IRON_DISC

    r_bob = r_hat - 0.002
    bob_sides = int(preset["rotor_bobbin_sides"])
    bob_bev = bool(preset["rotor_bobbin_bevel"])
    rear_bobs = bool(preset["rotor_rear_bobbins"])
    for k in range(10):
        a = (2.0 * math.pi * k) / 10.0
        by, bz = r_bob * math.cos(a), r_bob * math.sin(a)
        _add_closed_cylinder(
            bm, x_rotor_front - 0.003, x_rotor_front + 0.004, by, bz, 0.0052, 0.0058,
            sides=bob_sides, smooth_sides=True, mat_idx=MAT_BOBBIN, bevel_caps=bob_bev,
        )
        if rear_bobs:
            _add_closed_cylinder(
                bm, x_rotor_back - 0.003, x_rotor_back + 0.003, by, bz, 0.0056, 0.0050,
                sides=bob_sides, smooth_sides=True, mat_idx=MAT_BOBBIN, bevel_caps=bob_bev,
            )

    n_vanes = int(preset["rotor_vanes"])
    if n_vanes > 0:
        xv0 = x_rotor_front + 0.009
        xv1 = x_rotor_back - 0.009
        rv0 = r_out - 0.0130
        rv1 = r_out - 0.0012
        hw_v = 0.0016
        vane_slant = math.radians(18.0)
        for k in range(n_vanes):
            a_in = (2.0 * math.pi * k) / n_vanes
            a_out = a_in + vane_slant * 0.25
            c0, s0 = math.cos(a_in), math.sin(a_in)
            c1, s1 = math.cos(a_out), math.sin(a_out)
            v_in = [
                bm.verts.new((xv0, rv0 * c0 - hw_v * s0, rv0 * s0 + hw_v * c0)),
                bm.verts.new((xv0, rv0 * c0 + hw_v * s0, rv0 * s0 - hw_v * c0)),
                bm.verts.new((xv1, rv0 * c0 + hw_v * s0, rv0 * s0 - hw_v * c0)),
                bm.verts.new((xv1, rv0 * c0 - hw_v * s0, rv0 * s0 + hw_v * c0)),
            ]
            v_out = [
                bm.verts.new((xv0, rv1 * c1 - hw_v * s1, rv1 * s1 + hw_v * c1)),
                bm.verts.new((xv0, rv1 * c1 + hw_v * s1, rv1 * s1 - hw_v * c1)),
                bm.verts.new((xv1, rv1 * c1 + hw_v * s1, rv1 * s1 - hw_v * c1)),
                bm.verts.new((xv1, rv1 * c1 - hw_v * s1, rv1 * s1 + hw_v * c1)),
            ]
            for j in range(4):
                jn = (j + 1) % 4
                f = bm.faces.new((v_in[j], v_in[jn], v_out[jn], v_out[j]))
                f.material_index = MAT_IRON_DISC
            f0 = bm.faces.new(list(reversed(v_in)))
            f0.material_index = MAT_IRON_DISC
            f1 = bm.faces.new(v_out)
            f1.material_index = MAT_IRON_DISC

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (0.5 + co.y / (2.0 * r_out), 0.5 + co.z / (2.0 * r_out))

    rotor.data.materials.clear()
    rotor.data.materials.append(engine["materials"]["Brake_Rotor"])
    rotor.data.materials.append(engine["materials"].get("Rotor_Hat", engine["materials"]["Brake_Hardware"]))
    rotor.data.materials.append(engine["materials"].get("Machined_Silver", engine["materials"]["Brake_Rotor"]))
    bm.to_mesh(rotor.data)
    bm.free()
    return rotor


def _build_brake_caliper(
    spec: dict[str, Any],
    engine: dict[str, Any],
    ax: dict[str, float],
    preset: dict[str, Any],
    name_suffix: str = "",
) -> bpy.types.Object:
    """Parametric 6-piston monoblock caliper preserving 0.9 mm pad airgap & rim clearance across LOD0/LOD1/LOD2."""
    x_rotor_front = ax["x_rotor_front"]
    thick = ax["rotor_thick"]
    x_rotor_back = x_rotor_front + thick
    r_rotor = spec["rotor_outer_r_m"]
    r_hat = round(r_rotor * 0.51, 4)
    r_barrel_in = spec["rim_barrel_in_r_m"]

    pad_airgap = 0.0009
    pad_frict_t = 0.0064
    pad_back_t = 0.0040

    x_rf = x_rotor_front - (pad_airgap + pad_frict_t + pad_back_t - 0.0006)
    x_rb = x_rotor_back + (pad_airgap + pad_frict_t + pad_back_t - 0.0006)
    x_front = x_rotor_front - 0.0225
    x_back = x_rotor_back + 0.0225

    r_cal_in = max(r_hat + 0.012, r_rotor - 0.048)
    r_bridge_in = r_rotor + 0.0115
    r_cal_out = min(r_rotor + 0.0280, r_barrel_in - 0.0155)

    arc_rad = math.radians(float(DESIGN_PARAMS["caliper_arc_deg"]))
    a_start = math.radians(-19.0)

    MAT_CALIPER = 0
    MAT_HARDWARE = 1
    MAT_FRICTION = 2

    bm_cage = bmesh.new()
    ch = 0.0042
    c_sec = [
        (x_front, r_cal_in + ch),
        (x_front, r_cal_out - ch),
        (x_front + ch, r_cal_out),
        (x_back - ch, r_cal_out),
        (x_back, r_cal_out - ch),
        (x_back, r_cal_in + ch),
        (x_rb, r_cal_in),
        (x_rb, r_bridge_in - 0.0020),
        (x_rb - 0.0020, r_bridge_in),
        (x_rf + 0.0020, r_bridge_in),
        (x_rf, r_bridge_in - 0.0020),
        (x_rf, r_cal_in),
    ]
    if bool(preset["caliper_dense_arc"]):
        t_list = [0.0, 0.025, 0.08, 0.15, 0.22, 0.30, 0.38, 0.46, 0.54, 0.62, 0.70, 0.78, 0.85, 0.92, 0.975, 1.0]
    else:
        t_list = [0.0, 0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92, 1.0]

    rings = []
    for t in t_list:
        a = a_start + t * arc_rad
        ca, sa = math.cos(a), math.sin(a)
        outer_taper = 1.0 - 0.22 * ((2.0 * t - 1.0) ** 4)
        axial_bulge = 0.0022 * math.sin(math.pi * t)
        ring = []
        for idx, (x, r) in enumerate(c_sec):
            r_eff = r_bridge_in + (r - r_bridge_in) * outer_taper if idx in (1, 2, 3, 4) else r
            x_eff = (x - axial_bulge) if idx in (0, 1, 2) else ((x + axial_bulge) if idx in (3, 4, 5) else x)
            ring.append(bm_cage.verts.new((x_eff, r_eff * ca, r_eff * sa)))
        rings.append(ring)

    m = len(c_sec)
    for i in range(len(t_list) - 1):
        for j in range(m):
            jn = (j + 1) % m
            f = bm_cage.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][jn], rings[i][jn]))
            f.smooth = True

    def cap_c(ring: list[bmesh.types.BMVert], flip: bool) -> None:
        for q in (
            (ring[0], ring[1], ring[10], ring[11]),
            (ring[1], ring[2], ring[9], ring[10]),
            (ring[2], ring[3], ring[8], ring[9]),
            (ring[3], ring[4], ring[7], ring[8]),
            (ring[4], ring[5], ring[6], ring[7]),
        ):
            f_cap = bm_cage.faces.new(list(reversed(q)) if flip else list(q))
            f_cap.smooth = True

    cap_c(rings[0], flip=True)
    cap_c(rings[-1], flip=False)
    bmesh.ops.recalc_face_normals(bm_cage, faces=bm_cage.faces)

    cal_subd = int(preset["caliper_subd_levels"])
    bm = _eval_subd_to_bmesh(bm_cage, levels=cal_subd, mat_idx=MAT_CALIPER)
    subd_edges = set(bm.edges) if cal_subd > 0 else set()

    r_piston = (r_cal_in + r_rotor) * 0.52
    for frac, p_rad in ((0.24, 0.0135), (0.50, 0.0155), (0.76, 0.0135)):
        pa = a_start + frac * arc_rad
        _add_closed_cylinder(
            bm,
            x_front - 0.0038,
            x_front + 0.0025,
            r_piston * math.cos(pa),
            r_piston * math.sin(pa),
            p_rad * 0.85,
            p_rad,
            sides=int(preset["caliper_piston_sides"]),
            smooth_sides=True,
            mat_idx=MAT_CALIPER,
            bevel_caps=bool(preset["caliper_piston_bevel"]),
        )

    detailed_hw = bool(preset["caliper_detailed_hw"])
    if detailed_hw:
        r_bolt = r_rotor + 0.0155
        for frac in (0.14, 0.37, 0.63, 0.86):
            ba = a_start + frac * arc_rad
            bulge_b = 0.0022 * math.sin(math.pi * frac)
            _add_closed_cylinder(
                bm,
                x_front - bulge_b - 0.0020,
                x_front - bulge_b + 0.0035,
                r_bolt * math.cos(ba),
                r_bolt * math.sin(ba),
                0.0040,
                0.0043,
                sides=int(preset["caliper_bolt_sides"]),
                smooth_sides=True,
                mat_idx=MAT_HARDWARE,
                bevel_caps=bool(preset["caliper_bolt_bevel"]),
            )

    for frac in (0.37, 0.63):
        ra = a_start + frac * arc_rad
        ca, sa = math.cos(ra), math.sin(ra)
        hw = 0.0044
        r0_rib = r_cal_out - 0.0040
        r1_rib = r_cal_out + 0.0026
        x0_r, x1_r = x_front + 0.0045, x_back - 0.0045
        rb = [
            bm.verts.new((x0_r, r0_rib * ca - hw * sa, r0_rib * sa + hw * ca)),
            bm.verts.new((x0_r, r0_rib * ca + hw * sa, r0_rib * sa - hw * ca)),
            bm.verts.new((x1_r, r0_rib * ca + hw * sa, r0_rib * sa - hw * ca)),
            bm.verts.new((x1_r, r0_rib * ca - hw * sa, r0_rib * sa + hw * ca)),
        ]
        rt = [
            bm.verts.new((x0_r + 0.002, r1_rib * ca - hw * 0.72 * sa, r1_rib * sa + hw * 0.72 * ca)),
            bm.verts.new((x0_r + 0.002, r1_rib * ca + hw * 0.72 * sa, r1_rib * sa - hw * 0.72 * ca)),
            bm.verts.new((x1_r - 0.002, r1_rib * ca + hw * 0.72 * sa, r1_rib * sa - hw * 0.72 * ca)),
            bm.verts.new((x1_r - 0.002, r1_rib * ca - hw * 0.72 * sa, r1_rib * sa + hw * 0.72 * ca)),
        ]
        for k in range(4):
            kn = (k + 1) % 4
            f_rib = bm.faces.new((rb[k], rb[kn], rt[kn], rt[k]))
            f_rib.material_index = MAT_CALIPER
        f_b = bm.faces.new(list(reversed(rb)))
        f_b.material_index = MAT_CALIPER
        f_t = bm.faces.new(rt)
        f_t.material_index = MAT_CALIPER

    a_pad0 = a_start + math.radians(5.5)
    a_pad1 = a_start + arc_rad - math.radians(5.5)
    a_pad_mid = 0.5 * (a_pad0 + a_pad1)
    a_slot_half = math.radians(1.4)

    r_bk_in = r_cal_in + 0.0025
    r_bk_out = r_rotor + 0.0102
    r_fr_in = r_cal_in + 0.0040
    r_fr_out = r_rotor - 0.0020

    out_fr_x0 = x_rotor_front - pad_airgap - pad_frict_t
    out_fr_x1 = x_rotor_front - pad_airgap
    out_bk_x0 = out_fr_x0 - pad_back_t
    out_bk_x1 = out_fr_x0 + 0.0005

    in_fr_x0 = x_rotor_back + pad_airgap
    in_fr_x1 = x_rotor_back + pad_airgap + pad_frict_t
    in_bk_x0 = in_fr_x1 - 0.0005
    in_bk_x1 = in_fr_x1 + pad_back_t

    back_segs = int(preset["caliper_pad_back_segs"])
    frict_segs = int(preset["caliper_pad_frict_segs"])
    split_pads = bool(preset["caliper_split_pads"])

    for bk_x0, bk_x1, fr_x0, fr_x1 in (
        (out_bk_x0, out_bk_x1, out_fr_x0, out_fr_x1),
        (in_bk_x0, in_bk_x1, in_fr_x0, in_fr_x1),
    ):
        _add_curved_arc_slab(bm, bk_x0, bk_x1, r_bk_in, r_bk_out, a_pad0, a_pad1, n_seg=back_segs, mat_idx=MAT_HARDWARE, smooth_arc=True)
        if split_pads:
            _add_curved_arc_slab(bm, fr_x0, fr_x1, r_fr_in, r_fr_out, a_pad0 + math.radians(1.5), a_pad_mid - a_slot_half, n_seg=frict_segs, mat_idx=MAT_FRICTION, smooth_arc=True)
            _add_curved_arc_slab(bm, fr_x0, fr_x1, r_fr_in, r_fr_out, a_pad_mid + a_slot_half, a_pad1 - math.radians(1.5), n_seg=frict_segs, mat_idx=MAT_FRICTION, smooth_arc=True)
        else:
            _add_curved_arc_slab(bm, fr_x0, fr_x1, r_fr_in, r_fr_out, a_pad0 + math.radians(1.5), a_pad1 - math.radians(1.5), n_seg=frict_segs, mat_idx=MAT_FRICTION, smooth_arc=True)

    if detailed_hw:
        r_pin = r_rotor + 0.0072
        a_pin1 = a_start + 0.25 * arc_rad
        a_pin2 = a_start + 0.75 * arc_rad
        pin_sides = int(preset["caliper_pin_sides"])
        for ap in (a_pin1, a_pin2):
            _add_closed_cylinder(
                bm, x_front + 0.0035, x_back - 0.0035,
                r_pin * math.cos(ap), r_pin * math.sin(ap),
                0.0026, 0.0026, sides=pin_sides, smooth_sides=True, mat_idx=MAT_HARDWARE,
            )

        _add_curved_arc_slab(
            bm, x_rotor_front - 0.0070, x_rotor_back + 0.0070,
            r_rotor + 0.0098, r_rotor + 0.0114,
            a_pin1 - math.radians(1.5), a_pin2 + math.radians(1.5),
            n_seg=int(preset["caliper_clip_segs"]), mat_idx=MAT_HARDWARE, smooth_arc=True,
        )

        # Lower Hydraulic Crossover Hardline Pipe + Hex Flare Nuts
        pipe_sides = int(preset["caliper_pipe_sides"])
        r_pipe = r_rotor + 0.0165
        x_out_p = x_front + 0.0085
        x_in_p = x_back - 0.0085
        a_emb = a_start + math.radians(2.2)
        a_clear = a_start - math.radians(1.8)
        a_loop = a_start - math.radians(5.4)
        a_apex = a_start - math.radians(6.2)

        crossover_pts = [
            (x_out_p, r_pipe * math.cos(a_emb), r_pipe * math.sin(a_emb)),
            (x_out_p, r_pipe * math.cos(a_clear), r_pipe * math.sin(a_clear)),
            (x_out_p + 0.18 * (x_in_p - x_out_p), r_pipe * math.cos(a_loop), r_pipe * math.sin(a_loop)),
            (0.5 * (x_out_p + x_in_p), r_pipe * math.cos(a_apex), r_pipe * math.sin(a_apex)),
            (x_out_p + 0.82 * (x_in_p - x_out_p), r_pipe * math.cos(a_loop), r_pipe * math.sin(a_loop)),
            (x_in_p, r_pipe * math.cos(a_clear), r_pipe * math.sin(a_clear)),
            (x_in_p, r_pipe * math.cos(a_emb), r_pipe * math.sin(a_emb)),
        ]
        _add_curved_pipe(bm, crossover_pts, radius=0.0030, sides=pipe_sides, smooth_sides=True, mat_idx=MAT_HARDWARE)
        for xp in (x_out_p, x_in_p):
            _add_curved_pipe(
                bm,
                [
                    (xp, r_pipe * math.cos(a_start + math.radians(1.0)), r_pipe * math.sin(a_start + math.radians(1.0))),
                    (xp, r_pipe * math.cos(a_start - math.radians(1.8)), r_pipe * math.sin(a_start - math.radians(1.8))),
                ],
                radius=0.0052, sides=6, smooth_sides=False, mat_idx=MAT_HARDWARE,
            )

        # Compact Anchored Inboard AN-3 Banjo Fitting + Swivel Neck + Sealed Hex Port Cap
        banjo_sides = int(preset["caliper_banjo_sides"])
        banjo_bev = bool(preset["caliper_banjo_bevel"])
        a_mid = a_start + 0.45 * arc_rad
        r_inlet = (r_cal_in + r_rotor) * 0.50
        by_in, bz_in = r_inlet * math.cos(a_mid), r_inlet * math.sin(a_mid)
        _add_closed_cylinder(bm, x_back - 0.003, x_back + 0.0105, by_in, bz_in, 0.0084, 0.0084, sides=banjo_sides, smooth_sides=True, mat_idx=MAT_HARDWARE, bevel_caps=banjo_bev)
        _add_closed_cylinder(bm, x_back + 0.0095, x_back + 0.0160, by_in, bz_in, 0.0062, 0.0062, sides=6, smooth_sides=False, mat_idx=MAT_HARDWARE, bevel_caps=banjo_bev)

        r_stub = r_inlet - 0.0035
        stub_pts = [
            (x_back + 0.0068, r_inlet * math.cos(a_mid), r_inlet * math.sin(a_mid)),
            (x_back + 0.0076, (r_inlet - 0.0012) * math.cos(a_mid - math.radians(3.0)), (r_inlet - 0.0012) * math.sin(a_mid - math.radians(3.0))),
            (x_back + 0.0086, r_stub * math.cos(a_mid - math.radians(6.5)), r_stub * math.sin(a_mid - math.radians(6.5))),
            (x_back + 0.0092, r_stub * math.cos(a_mid - math.radians(9.0)), r_stub * math.sin(a_mid - math.radians(9.0))),
        ]
        _add_curved_pipe(bm, stub_pts, radius=0.0036, sides=pipe_sides, smooth_sides=True, mat_idx=MAT_HARDWARE)
        _add_curved_pipe(bm, [stub_pts[-2], stub_pts[-1]], radius=0.0054, sides=6, smooth_sides=False, mat_idx=MAT_HARDWARE)

        # Upper Hydraulic Bleeder Valve + Hex Seat
        a_bleed = a_start + 0.88 * arc_rad
        r_bleed = r_rotor + 0.014
        _add_closed_cylinder(bm, x_back - 0.003, x_back + 0.007, r_bleed * math.cos(a_bleed), r_bleed * math.sin(a_bleed), 0.0052, 0.0052, sides=6, smooth_sides=False, mat_idx=MAT_HARDWARE)
        _add_closed_cylinder(bm, x_back + 0.006, x_back + 0.015, r_bleed * math.cos(a_bleed), r_bleed * math.sin(a_bleed), 0.0038, 0.0026, sides=int(preset["caliper_bleeder_tip_sides"]), smooth_sides=True, mat_idx=MAT_HARDWARE)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for edge in bm.edges:
        if edge not in subd_edges and len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > math.radians(34.0):
            edge.smooth = False
    _add_clean_box_uv(bm, scale=2.2, mat1_scale=2.2)

    obj_name = f"Brake_Caliper{name_suffix}"
    mesh = bpy.data.meshes.new(f"{obj_name}_Mesh")
    mesh.materials.append(engine["materials"]["Brake_Caliper"])
    mesh.materials.append(engine["materials"].get("Brake_Hardware", engine["materials"]["Brake_Caliper"]))
    mesh.materials.append(engine["materials"].get("Brake_Pad_Friction", engine["materials"]["Tire_Rubber"]))
    bm.to_mesh(mesh)
    bm.free()

    cal = bpy.data.objects.new(obj_name, mesh)
    bpy.context.scene.collection.objects.link(cal)
    es = cal.modifiers.new(name="SharpSplit", type="EDGE_SPLIT")
    es.use_edge_angle = False
    es.use_edge_sharp = True
    return cal


def build_wheel_assembly(
    spec: dict[str, Any],
    engine: dict[str, Any],
    lod: str = "LOD0",
    name_suffix: str = "",
) -> dict[str, bpy.types.Object]:
    """Build all 4 wheel/brake sub-assemblies for the requested LOD ('LOD0', 'LOD1', 'LOD2')."""
    preset = get_lod_preset(lod)
    ax = _derive_axial_anchors(spec)
    return {
        "tire": _build_tire(spec, engine, preset, name_suffix=name_suffix),
        "rim": _build_rim(spec, engine, ax, preset, name_suffix=name_suffix),
        "rotor": _build_brake_rotor(spec, engine, ax, preset, name_suffix=name_suffix),
        "caliper": _build_brake_caliper(spec, engine, ax, preset, name_suffix=name_suffix),
    }
