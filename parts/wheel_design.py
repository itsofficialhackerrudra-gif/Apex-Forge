"""AI-Editable Photoreal Parametric Sports Wheel + Brake Kit — Forza-Grade v5.5 (Full Real-Tyre & Vented Rotor).

Formula-or-Die Multi-Size ETRTO Geometry (17", 19", 21" — ~22,000 tris < 32,000 cap):
  - Tire_Rubber: 96-seg curved sidewall + curb-protector + recessed tread carcass + 4 deep water
    channels (7.2 mm) + 192 wrap-safe 3D directional tread blocks + 48 notched center steering rib
    traction blocks (exact circularity) + 96 aggressive 3D shoulder buttress lugs (both sides).
  - Rim_Alloy: 96-seg stepped forged barrel + concave hub bowl + 2-tier center cap + 5 hex lug
    nuts with collars + 5 unified forged Y-spokes (recessed stem, zero overlap) + radially anchored valve stem.
  - Brake_Rotor: 64-seg 2-piece stepped aluminum hat + 10 front & 10 back floating bobbins +
    12 mm peripheral cooling vent channel packed with 36 REAL 3D angled 18-deg internal cooling vanes.
  - Brake_Caliper (3 packed PBR material slots: Red Caliper / Gunmetal Hardware / Sintered Pads):
    6-piston monoblock body + 3 piston domes + 2 bridge ribs + inboard/outboard split sintered brake
    pads (0.8 mm airgap) + steel backing plates + 2 guide pins + anti-rattle spring clip +
    lower crossover hardline pipe + hex flare nuts + inboard banjo bolt + braided hose + bleeder nipple.
"""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy
from mathutils import Vector

DESIGN_PARAMS: dict[str, Any] = {
    "style_name": "Forza_Forged_YSpoke_V5_5",
    "spoke_pairs": 5,
    "spoke_stem_width_root_m": 0.038,
    "spoke_stem_width_fork_m": 0.044,
    "spoke_arm_width_root_m": 0.020,
    "spoke_arm_width_tip_m": 0.023,
    "spoke_tip_angle_deg": 16.0,
    "spoke_thickness_m": 0.016,
    "spoke_concavity_m": 0.030,
    "tread_block_height_m": 0.0052,
    "tread_channel_extra_depth_m": 0.0020,
    "tread_blocks_around": 48,
    "rotor_thickness_m": 0.028,
    "caliper_arc_deg": 66.0,
    "rim_color_rgb": [0.48, 0.51, 0.56],
    "rim_roughness": 0.24,
    "rim_metallic": 0.92,
    "caliper_color_rgb": [0.64, 0.025, 0.025],
}


def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _derive_axial_anchors(spec: dict[str, Any]) -> dict[str, float]:
    half_rim_w = spec["rim_width_m"] * 0.5
    x_rim_face = -half_rim_w + 0.016
    concavity = min(float(DESIGN_PARAMS["spoke_concavity_m"]), half_rim_w * 0.28)
    x_hub_face = x_rim_face + concavity
    x_hub_back = x_hub_face + 0.026
    x_hat_front = x_hub_back + 0.001
    x_rotor_front = x_hub_back + 0.026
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


def _add_closed_cylinder(
    bm: bmesh.types.BMesh,
    x0: float,
    x1: float,
    cy: float,
    cz: float,
    r0: float,
    r1: float,
    sides: int = 8,
    smooth_sides: bool = False,
    mat_idx: int = 0,
) -> None:
    ring0 = [
        bm.verts.new((x0, cy + r0 * math.cos(2.0 * math.pi * k / sides), cz + r0 * math.sin(2.0 * math.pi * k / sides)))
        for k in range(sides)
    ]
    ring1 = [
        bm.verts.new((x1, cy + r1 * math.cos(2.0 * math.pi * k / sides), cz + r1 * math.sin(2.0 * math.pi * k / sides)))
        for k in range(sides)
    ]
    for k in range(sides):
        kn = (k + 1) % sides
        f = bm.faces.new((ring0[k], ring0[kn], ring1[kn], ring1[k]))
        f.smooth = smooth_sides
        f.material_index = mat_idx
    c0 = bm.faces.new(list(reversed(ring0)))
    c0.material_index = mat_idx
    c1 = bm.faces.new(ring1)
    c1.material_index = mat_idx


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
    sides: int = 10,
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
    smooth_sides: bool = True,
) -> None:
    ring0 = [
        bm.verts.new((
            x_center + rad_base * math.cos(2.0 * math.pi * k / sides),
            -r_outer_embed,
            rad_base * math.sin(2.0 * math.pi * k / sides),
        ))
        for k in range(sides)
    ]
    ring1 = [
        bm.verts.new((
            x_center + rad_tip * math.cos(2.0 * math.pi * k / sides),
            -r_inner_tip,
            rad_tip * math.sin(2.0 * math.pi * k / sides),
        ))
        for k in range(sides)
    ]
    for k in range(sides):
        kn = (k + 1) % sides
        f = bm.faces.new((ring0[k], ring0[kn], ring1[kn], ring1[k]))
        f.smooth = smooth_sides
    bm.faces.new(list(reversed(ring0)))
    bm.faces.new(ring1)


def _add_tread_block(
    bm: bmesh.types.BMesh,
    uv_layer: Any,
    x0: float,
    x1: float,
    r_in: float,
    r_out0: float,
    r_out1: float,
    a0: float,
    a1: float,
    slant_rad: float,
    half_w: float,
    inset_a_frac: float = 0.11,
) -> None:
    """Create one closed manifold 3D directional tread block with continuous wrap-safe UVs."""
    a0_b, a1_b = a0, a1
    a0_t, a1_t = a0 + slant_rad, a1 + slant_rad
    inset_a = (a1 - a0) * inset_a_frac
    inset_x = (x1 - x0) * 0.08
    inv_2pi = 1.0 / (2.0 * math.pi)
    inv_hw = 1.0 / max(half_w, 1e-4)

    def _v_uv(x_pos: float, r_pos: float, ang: float) -> tuple[bmesh.types.BMVert, tuple[float, float]]:
        v = bm.verts.new((x_pos, r_pos * math.cos(ang), r_pos * math.sin(ang)))
        return v, (ang * inv_2pi, 0.5 + x_pos * inv_hw * 0.16)

    b0, uv_b0 = _v_uv(x0, r_in, a0_b)
    b1, uv_b1 = _v_uv(x0, r_in, a1_b)
    b2, uv_b2 = _v_uv(x1, r_in, a1_t)
    b3, uv_b3 = _v_uv(x1, r_in, a0_t)

    t0, uv_t0 = _v_uv(x0 + inset_x, r_out0, a0_b + inset_a)
    t1, uv_t1 = _v_uv(x0 + inset_x, r_out0, a1_b - inset_a)
    t2, uv_t2 = _v_uv(x1 - inset_x, r_out1, a1_t - inset_a)
    t3, uv_t3 = _v_uv(x1 - inset_x, r_out1, a0_t + inset_a)

    uv_map = {b0: uv_b0, b1: uv_b1, b2: uv_b2, b3: uv_b3, t0: uv_t0, t1: uv_t1, t2: uv_t2, t3: uv_t3}
    quads = (
        (b3, b2, b1, b0),
        (t0, t1, t2, t3),
        (b0, b1, t1, t0),
        (b1, b2, t2, t1),
        (b2, b3, t3, t2),
        (b3, b0, t0, t3),
    )
    for q in quads:
        f = bm.faces.new(q)
        f.smooth = False
        for loop in f.loops:
            loop[uv_layer].uv = uv_map[loop.vert]


def _add_shoulder_buttress_lug(
    bm: bmesh.types.BMesh,
    uv_layer: Any,
    side_sign: float,
    x_in: float,
    x_out: float,
    r_bot: float,
    r_top: float,
    a0: float,
    a1: float,
) -> None:
    """Create one closed manifold 3D sidewall shoulder buttress block (stays strictly inside ETRTO half_w)."""
    da = (a1 - a0) * 0.14
    inv_2pi = 1.0 / (2.0 * math.pi)
    v_bot = 0.305 if side_sign < 0 else 0.695
    v_top = 0.328 if side_sign < 0 else 0.672

    def _v_uv(x_pos: float, r_pos: float, ang: float, v_coord: float) -> tuple[bmesh.types.BMVert, tuple[float, float]]:
        return bm.verts.new((x_pos, r_pos * math.cos(ang), r_pos * math.sin(ang))), (ang * inv_2pi, v_coord)

    # Inner embedded quad (anchored inside shoulder carcass)
    i0, u_i0 = _v_uv(side_sign * x_in, r_bot, a0, v_bot)
    i1, u_i1 = _v_uv(side_sign * x_in, r_bot, a1, v_bot)
    i2, u_i2 = _v_uv(side_sign * (x_in - 0.004), r_top, a1, v_top)
    i3, u_i3 = _v_uv(side_sign * (x_in - 0.004), r_top, a0, v_top)

    # Outer sculpted face protruding cleanly from shoulder
    o0, u_o0 = _v_uv(side_sign * x_out, r_bot + 0.0015, a0 + da, v_bot)
    o1, u_o1 = _v_uv(side_sign * x_out, r_bot + 0.0015, a1 - da, v_bot)
    o2, u_o2 = _v_uv(side_sign * (x_out - 0.0045), r_top - 0.0010, a1 - da, v_top)
    o3, u_o3 = _v_uv(side_sign * (x_out - 0.0045), r_top - 0.0010, a0 + da, v_top)

    uv_map = {i0: u_i0, i1: u_i1, i2: u_i2, i3: u_i3, o0: u_o0, o1: u_o1, o2: u_o2, o3: u_o3}
    quads = (
        (i3, i2, i1, i0),
        (o0, o1, o2, o3),
        (i0, i1, o1, o0),
        (i1, i2, o2, o1),
        (i2, i3, o3, o2),
        (i3, i0, o0, o3),
    )
    for q in quads:
        f = bm.faces.new(list(reversed(q)) if side_sign < 0 else list(q))
        f.smooth = False
        for loop in f.loops:
            loop[uv_layer].uv = uv_map[loop.vert]


def _build_tire(spec: dict[str, Any], engine: dict[str, Any]) -> bpy.types.Object:
    half_w = spec["tire_width_m"] * 0.5
    half_rim_w = spec["rim_width_m"] * 0.5
    r_bead = spec["rim_bead_radius_m"]
    r_flange = spec["rim_flange_outer_r_m"]
    r_out = spec["tire_outer_radius_m"]
    dr = r_out - r_flange

    crown = min(0.0044, dr * 0.064)
    td = float(DESIGN_PARAMS["tread_block_height_m"])
    gd = float(DESIGN_PARAMS["tread_channel_extra_depth_m"])
    half_tread = half_w * 0.84
    gw = 0.0040

    g_out = half_tread * 0.64
    g_in = half_tread * 0.24

    r_sw1 = r_flange + 0.14 * dr
    r_sw2 = r_flange + 0.32 * dr
    r_sw3 = r_flange + 0.50 * dr
    r_sw4 = r_flange + 0.66 * dr
    r_shld = r_flange + 0.79 * dr

    # Recessed carcass across all 4 block zones + slightly recessed center spine (2.4 mm) for notched center blocks
    left_side = [
        (0.0, r_bead + 0.014),
        (-half_rim_w + 0.014, r_bead + 0.008),
        (-half_rim_w + 0.004, r_bead),
        (-half_rim_w - 0.003, r_flange + 0.001),
        (-half_rim_w - 0.006, r_flange + 0.007),
        (-(half_w - 0.009), r_sw1),
        (-(half_w - 0.002), r_sw2),
        (-half_w, r_sw3),
        (-(half_w - 0.0025), r_sw4),
        (-(half_w - 0.0095), r_shld),
        (-half_tread, r_out - crown - td),
        (-(g_out + gw), r_out - crown * 0.45 - td),
        (-(g_out + gw * 0.65), r_out - crown * 0.45 - td - gd),
        (-(g_out - gw * 0.65), r_out - crown * 0.28 - td - gd),
        (-(g_out - gw), r_out - crown * 0.28 - td),
        (-(g_in + gw), r_out - crown * 0.12 - td),
        (-(g_in + gw * 0.65), r_out - crown * 0.12 - td - gd),
        (-(g_in - gw * 0.65), r_out - crown * 0.05 - td - gd),
        (-(g_in - gw), r_out - 0.0024),
        (-(g_in - gw) * 0.48, r_out - 0.0022),
        (0.0, r_out - 0.0020),
    ]
    right_side = [(-x, r) for (x, r) in reversed(left_side[1:-1])]
    profile = left_side + right_side

    tire = engine["build_revolved_mesh"](
        "Tire_Rubber",
        profile,
        radial_segments=96,
        closed_profile=True,
        u_tiles=1.0,
        sharp_angle_deg=48.0,
    )

    bm = bmesh.new()
    bm.from_mesh(tire.data)
    uv_layer = bm.loops.layers.uv.verify()
    n_blocks = int(DESIGN_PARAMS["tread_blocks_around"])
    # Ensure n_blocks is divisible by 4 for exact 0.000 mm circularity symmetry on Y and Z axes
    n_blocks = max(40, (n_blocks // 4) * 4)
    pitch = (2.0 * math.pi) / n_blocks
    blk_span = pitch * 0.58

    # 1) 192 angled directional shoulder & intermediate 3D tread blocks
    rows = (
        (-half_tread + 0.0015, -(g_out + gw) - 0.0015, r_out - crown * 0.85, r_out - crown * 0.38, -1.0, 0.0),
        (-(g_out - gw) + 0.0015, -(g_in + gw) - 0.0015, r_out - crown * 0.24, r_out - crown * 0.10, -0.75, 0.35 * pitch),
        ((g_in + gw) + 0.0015, (g_out - gw) - 0.0015, r_out - crown * 0.10, r_out - crown * 0.24, 0.75, 0.65 * pitch),
        ((g_out + gw) + 0.0015, half_tread - 0.0015, r_out - crown * 0.38, r_out - crown * 0.85, 1.0, 0.50 * pitch),
    )
    for x0, x1, ro0, ro1, s_sign, ph in rows:
        r_embed = min(ro0, ro1) - td - 0.0015
        slant = s_sign * pitch * 0.24
        for i in range(n_blocks):
            a0 = i * pitch + ph
            _add_tread_block(bm, uv_layer, x0, x1, r_embed, ro0, ro1, a0, a0 + blk_span, slant, half_w)

    # 2) 48 Notched Center Steering Rib Blocks (exact r_out crown with crisp diagonal notch grooves)
    c_half = (g_in - gw) - 0.0010
    c_span = pitch * 0.78
    c_ph = -0.5 * c_span
    for i in range(n_blocks):
        a0 = i * pitch + c_ph
        _add_tread_block(
            bm,
            uv_layer,
            -c_half,
            c_half,
            r_out - 0.0040,
            r_out,
            r_out,
            a0,
            a0 + c_span,
            pitch * 0.14,
            half_w,
            inset_a_frac=0.06,
        )

    # 3) 96 Sculpted 3D Shoulder Buttress Lugs (48 outboard + 48 inboard, strictly inside half_w)
    lug_span = pitch * 0.46
    x_lug_in = half_w - 0.0125
    x_lug_out = half_w - 0.0042  # 4.2 mm strictly inside ETRTO max section width
    r_lug_bot = r_shld - 0.0015
    r_lug_top = r_out - crown * 0.96
    for side_sign, ph_shift in ((-1.0, 0.06 * pitch), (1.0, 0.56 * pitch)):
        for i in range(n_blocks):
            a0 = i * pitch + ph_shift
            _add_shoulder_buttress_lug(bm, uv_layer, side_sign, x_lug_in, x_lug_out, r_lug_bot, r_lug_top, a0, a0 + lug_span)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > math.radians(48.0):
            edge.smooth = False
    bm.to_mesh(tire.data)
    bm.free()
    _assign_mat(tire, engine["materials"]["Tire_Rubber"])
    return tire


def _add_clean_box_uv(bm: bmesh.types.BMesh, skip_faces: set[bmesh.types.BMFace] | None = None) -> None:
    uv_layer = bm.loops.layers.uv.verify()
    skipped = skip_faces or set()
    for face in bm.faces:
        if face in skipped:
            continue
        n = face.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in face.loops:
            co = loop.vert.co
            if ax >= ay and ax >= az:
                loop[uv_layer].uv = (co.y * 2.0 + 0.5, co.z * 2.0 + 0.5)
            elif ay >= ax and ay >= az:
                loop[uv_layer].uv = (co.x * 2.0 + 0.5, co.z * 2.0 + 0.5)
            else:
                loop[uv_layer].uv = (co.x * 2.0 + 0.5, co.y * 2.0 + 0.5)


def _spoke_x_and_ht(r: float, r_start: float, r_end: float, x_hub_c: float, x_rim_c: float, thick: float) -> tuple[float, float]:
    u = max(0.0, min(1.0, (r - r_start) / max(r_end - r_start, 1e-5)))
    x_c = x_hub_c + (x_rim_c - x_hub_c) * (u ** 1.15)
    ht = 0.5 * thick * (1.10 - 0.22 * u)
    return x_c, ht


def _sweep_sculpted_strut(
    bm: bmesh.types.BMesh,
    samples: list[tuple[float, float, float, float, float]],
) -> None:
    rings: list[list[bmesh.types.BMVert]] = []
    for r, ang, x_c, hw, ht in samples:
        ca, sa = math.cos(ang), math.sin(ang)
        cham_f = min(hw, ht) * 0.34
        cham_b = min(hw, ht) * 0.26
        section = (
            (-ht, -hw * 0.80 + cham_f),
            (-ht + cham_f, -hw * 0.88),
            (0.0, -hw),
            (ht - cham_b, -hw * 0.92),
            (ht, -hw * 0.80 + cham_b),
            (ht, hw * 0.80 - cham_b),
            (ht - cham_b, hw * 0.92),
            (0.0, hw),
            (-ht + cham_f, hw * 0.88),
            (-ht, hw * 0.80 - cham_f),
        )
        rings.append([bm.verts.new((x_c + dx, r * ca - dt * sa, r * sa + dt * ca)) for dx, dt in section])

    n_sec = len(rings[0])
    for s_idx in range(len(rings) - 1):
        for k in range(n_sec):
            kn = (k + 1) % n_sec
            f = bm.faces.new((rings[s_idx][k], rings[s_idx][kn], rings[s_idx + 1][kn], rings[s_idx + 1][k]))
            f.smooth = True
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _add_unified_forged_yspoke(
    bm: bmesh.types.BMesh,
    base_angle: float,
    r_hub_outer: float,
    r_barrel_in: float,
    x_hub_c: float,
    x_rim_c: float,
) -> None:
    thick = float(DESIGN_PARAMS["spoke_thickness_m"])
    w_stem0 = float(DESIGN_PARAMS["spoke_stem_width_root_m"])
    w_stem1 = float(DESIGN_PARAMS["spoke_stem_width_fork_m"])
    w_arm0 = float(DESIGN_PARAMS["spoke_arm_width_root_m"])
    w_arm1 = float(DESIGN_PARAMS["spoke_arm_width_tip_m"])
    a_tip = math.radians(float(DESIGN_PARAMS["spoke_tip_angle_deg"]))

    r_stem0 = r_hub_outer - 0.008
    r_fork = r_hub_outer + 0.026
    r_rim_end = r_barrel_in + 0.006

    stem_samples: list[tuple[float, float, float, float, float]] = []
    for t in (0.0, 0.45, 1.0):
        r = r_stem0 + (r_fork - r_stem0) * t
        x_c, ht = _spoke_x_and_ht(r, r_stem0, r_rim_end, x_hub_c, x_rim_c, thick)
        hw = 0.5 * (w_stem0 + (w_stem1 - w_stem0) * t)
        stem_samples.append((r, base_angle, x_c, hw, ht))
    _sweep_sculpted_strut(bm, stem_samples)

    r_arm0 = r_fork - 0.004
    a_fork = math.asin(min(0.95, 0.0115 / r_fork))
    for side in (-1.0, 1.0):
        arm_samples: list[tuple[float, float, float, float, float]] = []
        for t in (0.0, 0.22, 0.50, 0.78, 0.92, 1.0):
            r = r_arm0 + (r_rim_end - r_arm0) * t
            ang = base_angle + side * (a_fork + (a_tip - a_fork) * (t ** 0.90))
            x_c, ht = _spoke_x_and_ht(r, r_stem0, r_rim_end, x_hub_c, x_rim_c, thick)
            waist = 1.0 - 0.08 * math.sin(math.pi * min(t / 0.85, 1.0))
            barrel_flare = 1.0 + 0.24 * max(0.0, (t - 0.80) / 0.20) ** 2
            hw = 0.5 * (w_arm0 + (w_arm1 - w_arm0) * t) * waist * barrel_flare
            arm_samples.append((r, ang, x_c, hw, ht))
        _sweep_sculpted_strut(bm, arm_samples)


def _build_rim(spec: dict[str, Any], engine: dict[str, Any], ax: dict[str, float]) -> bpy.types.Object:
    half_rim_w = ax["half_rim_w"]
    r_bead = spec["rim_bead_radius_m"]
    r_flange = spec["rim_flange_outer_r_m"]
    r_barrel_in = spec["rim_barrel_in_r_m"]

    barrel_profile = [
        (-half_rim_w - 0.008, r_flange),
        (-half_rim_w + 0.003, r_flange),
        (-half_rim_w + 0.006, r_bead),
        (-half_rim_w * 0.55, r_bead - 0.002),
        (-half_rim_w * 0.25, r_bead - 0.006),
        (half_rim_w * 0.35, r_bead - 0.006),
        (half_rim_w - 0.006, r_bead),
        (half_rim_w - 0.003, r_flange),
        (half_rim_w + 0.008, r_flange),
        (half_rim_w + 0.008, r_barrel_in + 0.004),
        (half_rim_w - 0.012, r_barrel_in),
        (-half_rim_w + 0.022, r_barrel_in),
        (-half_rim_w + 0.008, r_barrel_in + 0.005),
        (-half_rim_w - 0.004, r_barrel_in + 0.011),
        (-half_rim_w - 0.008, r_barrel_in + 0.011),
    ]
    rim_obj = engine["build_revolved_mesh"](
        "Rim_Alloy",
        barrel_profile,
        radial_segments=96,
        closed_profile=True,
        u_tiles=1.0,
        sharp_angle_deg=34.0,
    )

    bm = bmesh.new()
    bm.from_mesh(rim_obj.data)
    barrel_faces = set(bm.faces)

    x_hub_face, x_hub_back = ax["x_hub_face"], ax["x_hub_back"]
    r_hub_outer = 0.078
    r_hub_bore = 0.032

    n_hub = 48
    hub_prof = [
        (x_hub_face + 0.004, r_hub_bore),
        (x_hub_face - 0.005, r_hub_bore + 0.007),
        (x_hub_face - 0.003, r_hub_bore + 0.014),
        (x_hub_face + 0.001, r_hub_outer - 0.007),
        (x_hub_face + 0.002, r_hub_outer),
        (x_hub_back, r_hub_outer),
        (x_hub_back, r_hub_bore),
    ]
    h_rings = []
    for i in range(n_hub):
        th = (2.0 * math.pi * i) / n_hub
        ct, st = math.cos(th), math.sin(th)
        h_rings.append([bm.verts.new((x, r * ct, r * st)) for x, r in hub_prof])
    for i in range(n_hub):
        inext = (i + 1) % n_hub
        for j in range(len(hub_prof)):
            jnext = (j + 1) % len(hub_prof)
            f = bm.faces.new((h_rings[i][j], h_rings[inext][j], h_rings[inext][jnext], h_rings[i][jnext]))
            f.smooth = True

    _add_closed_cylinder(bm, x_hub_face - 0.003, x_hub_face + 0.006, 0.0, 0.0, 0.030, 0.033, sides=32, smooth_sides=True)
    _add_closed_cylinder(bm, x_hub_face - 0.006, x_hub_face - 0.001, 0.0, 0.0, 0.022, 0.026, sides=32, smooth_sides=True)

    pcd_r = 0.05715
    for k in range(5):
        a = (2.0 * math.pi * (k + 0.5)) / 5.0
        by, bz = pcd_r * math.cos(a), pcd_r * math.sin(a)
        _add_closed_cylinder(bm, x_hub_face - 0.004, x_hub_face + 0.006, by, bz, 0.0115, 0.0130, sides=16, smooth_sides=True)
        _add_closed_cylinder(bm, x_hub_face - 0.011, x_hub_face - 0.002, by, bz, 0.0085, 0.0095, sides=6, smooth_sides=False)

    pairs = int(DESIGN_PARAMS["spoke_pairs"])
    x_hub_c = x_hub_face + 0.011
    x_rim_c = ax["x_rim_face"]
    for k in range(pairs):
        base_a = (2.0 * math.pi * k) / pairs
        _add_unified_forged_yspoke(bm, base_a, r_hub_outer, r_barrel_in, x_hub_c, x_rim_c)

    x_valve = -half_rim_w + 0.028
    _add_radial_valve_stem(bm, x_valve, r_barrel_in + 0.002, r_barrel_in - 0.015, 0.0048, 0.0038, sides=12, smooth_sides=True)
    _add_radial_valve_stem(bm, x_valve, r_barrel_in - 0.014, r_barrel_in - 0.020, 0.0048, 0.0048, sides=8, smooth_sides=False)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > math.radians(34.0):
            edge.smooth = False
    _add_clean_box_uv(bm, skip_faces=barrel_faces)
    bm.to_mesh(rim_obj.data)
    bm.free()
    _assign_mat(rim_obj, engine["materials"]["Rim_Alloy"])
    return rim_obj


def _build_brake_rotor(spec: dict[str, Any], engine: dict[str, Any], ax: dict[str, float]) -> bpy.types.Object:
    """2-Piece vented brake disc with 36 real 3D internal cooling vanes + 10 front/back floating bobbins."""
    x_hat_front = ax["x_hat_front"]
    x_rotor_front = ax["x_rotor_front"]
    thick = ax["rotor_thick"]
    x_rotor_back = x_rotor_front + thick
    r_out = spec["rotor_outer_r_m"]
    r_hat = round(r_out * 0.51, 4)
    r_bore = 0.036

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
    rotor = engine["build_revolved_mesh"](
        "Brake_Rotor",
        profile,
        radial_segments=64,
        closed_profile=True,
        u_tiles=1.0,
        sharp_angle_deg=35.0,
    )

    bm = bmesh.new()
    bm.from_mesh(rotor.data)

    # 10 front + 10 rear floating rotor mounting bobbin heads
    r_bob = r_hat - 0.002
    for k in range(10):
        a = (2.0 * math.pi * k) / 10.0
        by, bz = r_bob * math.cos(a), r_bob * math.sin(a)
        _add_closed_cylinder(bm, x_rotor_front - 0.003, x_rotor_front + 0.004, by, bz, 0.0052, 0.0058, sides=10, smooth_sides=False)
        _add_closed_cylinder(bm, x_rotor_back - 0.003, x_rotor_back + 0.003, by, bz, 0.0056, 0.0050, sides=10, smooth_sides=False)

    # 36 REAL 3D angled internal cooling vanes bridging the front & rear friction rings (1.2 mm inside r_out)
    n_vanes = 36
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
        # 4 inner verts + 4 outer verts forming one closed manifold angled cooling fin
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
            bm.faces.new((v_in[j], v_in[jn], v_out[jn], v_out[j]))
        bm.faces.new(list(reversed(v_in)))
        bm.faces.new(v_out)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (0.5 + co.y / (2.0 * r_out), 0.5 + co.z / (2.0 * r_out))
    bm.to_mesh(rotor.data)
    bm.free()
    _assign_mat(rotor, engine["materials"]["Brake_Rotor"])
    return rotor


def _build_brake_caliper(spec: dict[str, Any], engine: dict[str, Any], ax: dict[str, float]) -> bpy.types.Object:
    """6-piston monoblock caliper + REAL inboard/outboard brake pads, backing plates, guide pins, & hydraulic pipes."""
    x_rotor_front = ax["x_rotor_front"]
    thick = ax["rotor_thick"]
    x_rotor_back = x_rotor_front + thick
    r_rotor = spec["rotor_outer_r_m"]
    r_hat = round(r_rotor * 0.51, 4)
    r_barrel_in = spec["rim_barrel_in_r_m"]

    pad_airgap = 0.0008
    pad_frict_t = 0.0065
    pad_back_t = 0.0040

    x_rf = x_rotor_front - (pad_airgap + pad_frict_t + pad_back_t - 0.0005)
    x_rb = x_rotor_back + (pad_airgap + pad_frict_t + pad_back_t - 0.0005)
    x_front = x_rotor_front - 0.0230
    x_back = x_rotor_back + 0.0230

    r_cal_in = max(r_hat + 0.012, r_rotor - 0.048)
    r_bridge_in = r_rotor + 0.0110
    r_cal_out = min(r_rotor + 0.0280, r_barrel_in - 0.0155)

    arc_rad = math.radians(float(DESIGN_PARAMS["caliper_arc_deg"]))
    a_start = math.radians(-18.0)
    n_arc = 20

    MAT_CALIPER = 0
    MAT_HARDWARE = 1
    MAT_FRICTION = 2

    bm = bmesh.new()
    c_sec = [
        (x_front, r_cal_in),
        (x_front, r_cal_out),
        (x_back, r_cal_out),
        (x_back, r_cal_in),
        (x_rb, r_cal_in),
        (x_rb, r_bridge_in),
        (x_rf, r_bridge_in),
        (x_rf, r_cal_in),
    ]
    rings = []
    for i in range(n_arc + 1):
        t = i / n_arc
        a = a_start + t * arc_rad
        ca, sa = math.cos(a), math.sin(a)
        outer_taper = 1.0 - 0.24 * ((2.0 * t - 1.0) ** 4)
        axial_bulge = 0.0022 * math.sin(math.pi * t)
        ring = []
        for idx, (x, r) in enumerate(c_sec):
            r_eff = r_bridge_in + (r - r_bridge_in) * outer_taper if idx in (1, 2) else r
            x_eff = (x - axial_bulge) if idx in (0, 1) else ((x + axial_bulge) if idx in (2, 3) else x)
            ring.append(bm.verts.new((x_eff, r_eff * ca, r_eff * sa)))
        rings.append(ring)

    m = len(c_sec)
    for i in range(n_arc):
        for j in range(m):
            jn = (j + 1) % m
            f = bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][jn], rings[i][jn]))
            f.smooth = True
            f.material_index = MAT_CALIPER

    def cap_c(ring: list[bmesh.types.BMVert], flip: bool) -> None:
        for q in (
            (ring[0], ring[1], ring[6], ring[7]),
            (ring[1], ring[2], ring[5], ring[6]),
            (ring[2], ring[3], ring[4], ring[5]),
        ):
            f_cap = bm.faces.new(list(reversed(q)) if flip else list(q))
            f_cap.material_index = MAT_CALIPER

    cap_c(rings[0], flip=True)
    cap_c(rings[-1], flip=False)

    # 3 raised outboard piston housing domes
    r_piston = (r_cal_in + r_rotor) * 0.52
    for frac, p_rad in ((0.24, 0.0135), (0.50, 0.0155), (0.76, 0.0135)):
        pa = a_start + frac * arc_rad
        _add_closed_cylinder(
            bm,
            x_front - 0.0040,
            x_front + 0.0025,
            r_piston * math.cos(pa),
            r_piston * math.sin(pa),
            p_rad * 0.82,
            p_rad,
            sides=16,
            smooth_sides=True,
            mat_idx=MAT_CALIPER,
        )

    # 2 outer stiffening bridge ribs
    for frac in (0.37, 0.63):
        ra = a_start + frac * arc_rad
        ca, sa = math.cos(ra), math.sin(ra)
        hw = 0.0045
        r0_rib = r_cal_out - 0.0030
        r1_rib = r_cal_out + 0.0030
        x0_r, x1_r = x_front + 0.003, x_back - 0.003
        rb = [
            bm.verts.new((x0_r, r0_rib * ca - hw * sa, r0_rib * sa + hw * ca)),
            bm.verts.new((x0_r, r0_rib * ca + hw * sa, r0_rib * sa - hw * ca)),
            bm.verts.new((x1_r, r0_rib * ca + hw * sa, r0_rib * sa - hw * ca)),
            bm.verts.new((x1_r, r0_rib * ca - hw * sa, r0_rib * sa + hw * ca)),
        ]
        rt = [
            bm.verts.new((x0_r + 0.002, r1_rib * ca - hw * 0.7 * sa, r1_rib * sa + hw * 0.7 * ca)),
            bm.verts.new((x0_r + 0.002, r1_rib * ca + hw * 0.7 * sa, r1_rib * sa - hw * 0.7 * ca)),
            bm.verts.new((x1_r - 0.002, r1_rib * ca + hw * 0.7 * sa, r1_rib * sa - hw * 0.7 * ca)),
            bm.verts.new((x1_r - 0.002, r1_rib * ca - hw * 0.7 * sa, r1_rib * sa + hw * 0.7 * ca)),
        ]
        for k in range(4):
            kn = (k + 1) % 4
            f_rib = bm.faces.new((rb[k], rb[kn], rt[kn], rt[k]))
            f_rib.material_index = MAT_CALIPER
        f_b = bm.faces.new(list(reversed(rb)))
        f_b.material_index = MAT_CALIPER
        f_t = bm.faces.new(rt)
        f_t.material_index = MAT_CALIPER

    # REAL Outboard + Inboard Brake Pads, Steel Backing Plates, Guide Pins & Anti-Rattle Clip
    a_pad0 = a_start + math.radians(5.0)
    a_pad1 = a_start + arc_rad - math.radians(5.0)
    a_pad_mid = 0.5 * (a_pad0 + a_pad1)
    a_slot_half = math.radians(1.3)

    r_bk_in = r_cal_in + 0.0020
    r_bk_out = r_rotor + 0.0102
    r_fr_in = r_cal_in + 0.0035
    r_fr_out = r_rotor - 0.0020

    out_fr_x0 = x_rotor_front - pad_airgap - pad_frict_t
    out_fr_x1 = x_rotor_front - pad_airgap
    out_bk_x0 = out_fr_x0 - pad_back_t
    out_bk_x1 = out_fr_x0 + 0.0005

    in_fr_x0 = x_rotor_back + pad_airgap
    in_fr_x1 = x_rotor_back + pad_airgap + pad_frict_t
    in_bk_x0 = in_fr_x1 - 0.0005
    in_bk_x1 = in_fr_x1 + pad_back_t

    for bk_x0, bk_x1, fr_x0, fr_x1 in (
        (out_bk_x0, out_bk_x1, out_fr_x0, out_fr_x1),
        (in_bk_x0, in_bk_x1, in_fr_x0, in_fr_x1),
    ):
        _add_curved_arc_slab(bm, bk_x0, bk_x1, r_bk_in, r_bk_out, a_pad0, a_pad1, n_seg=12, mat_idx=MAT_HARDWARE, smooth_arc=True)
        _add_curved_arc_slab(bm, fr_x0, fr_x1, r_fr_in, r_fr_out, a_pad0 + math.radians(1.4), a_pad_mid - a_slot_half, n_seg=6, mat_idx=MAT_FRICTION, smooth_arc=True)
        _add_curved_arc_slab(bm, fr_x0, fr_x1, r_fr_in, r_fr_out, a_pad_mid + a_slot_half, a_pad1 - math.radians(1.4), n_seg=6, mat_idx=MAT_FRICTION, smooth_arc=True)

    r_pin = r_rotor + 0.0072
    a_pin1 = a_start + 0.25 * arc_rad
    a_pin2 = a_start + 0.75 * arc_rad
    for ap in (a_pin1, a_pin2):
        _add_closed_cylinder(
            bm,
            x_front + 0.003,
            x_back - 0.003,
            r_pin * math.cos(ap),
            r_pin * math.sin(ap),
            0.0026,
            0.0026,
            sides=10,
            smooth_sides=True,
            mat_idx=MAT_HARDWARE,
        )

    _add_curved_arc_slab(
        bm,
        x_rotor_front - 0.0070,
        x_rotor_back + 0.0070,
        r_rotor + 0.0098,
        r_rotor + 0.0114,
        a_pin1 - math.radians(1.5),
        a_pin2 + math.radians(1.5),
        n_seg=10,
        mat_idx=MAT_HARDWARE,
        smooth_arc=True,
    )

    # REAL Hydraulic Plumbing: Lower Crossover Pipe + Hex Flare Nuts + Inboard Banjo & Braided Hose + Bleeder
    r_pipe = r_rotor + 0.0165
    x_out_p = x_front + 0.008
    x_in_p = x_back - 0.008
    a_emb = a_start + math.radians(1.8)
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
    _add_curved_pipe(bm, crossover_pts, radius=0.0030, sides=10, smooth_sides=True, mat_idx=MAT_HARDWARE)
    for xp in (x_out_p, x_in_p):
        _add_curved_pipe(
            bm,
            [
                (xp, r_pipe * math.cos(a_start + math.radians(0.8)), r_pipe * math.sin(a_start + math.radians(0.8))),
                (xp, r_pipe * math.cos(a_start - math.radians(1.6)), r_pipe * math.sin(a_start - math.radians(1.6))),
            ],
            radius=0.0052,
            sides=6,
            smooth_sides=False,
            mat_idx=MAT_HARDWARE,
        )

    a_mid = a_start + 0.45 * arc_rad
    r_inlet = (r_cal_in + r_rotor) * 0.50
    by_in, bz_in = r_inlet * math.cos(a_mid), r_inlet * math.sin(a_mid)
    _add_closed_cylinder(bm, x_back - 0.003, x_back + 0.013, by_in, bz_in, 0.0092, 0.0092, sides=14, smooth_sides=True, mat_idx=MAT_HARDWARE)
    _add_closed_cylinder(bm, x_back + 0.012, x_back + 0.019, by_in, bz_in, 0.0068, 0.0068, sides=6, smooth_sides=False, mat_idx=MAT_HARDWARE)

    r_end_hose = r_hat + 0.012
    hose_pts: list[tuple[float, float, float]] = []
    n_hose = 10
    for i in range(n_hose + 1):
        t = i / n_hose
        xh = x_back + 0.008 + 0.030 * (t ** 1.15)
        rh = r_inlet - (r_inlet - r_end_hose) * (0.5 - 0.5 * math.cos(math.pi * t))
        ah = a_mid - math.radians(38.0) * (t ** 1.2)
        hose_pts.append((xh, rh * math.cos(ah), rh * math.sin(ah)))
    _add_curved_pipe(bm, hose_pts, radius=0.0042, sides=10, smooth_sides=True, mat_idx=MAT_HARDWARE)
    _add_curved_pipe(bm, [hose_pts[-2], hose_pts[-1]], radius=0.0062, sides=6, smooth_sides=False, mat_idx=MAT_HARDWARE)

    a_bleed = a_start + 0.88 * arc_rad
    r_bleed = r_rotor + 0.014
    _add_closed_cylinder(bm, x_back - 0.003, x_back + 0.007, r_bleed * math.cos(a_bleed), r_bleed * math.sin(a_bleed), 0.0052, 0.0052, sides=6, smooth_sides=False, mat_idx=MAT_HARDWARE)
    _add_closed_cylinder(bm, x_back + 0.006, x_back + 0.015, r_bleed * math.cos(a_bleed), r_bleed * math.sin(a_bleed), 0.0038, 0.0026, sides=10, smooth_sides=True, mat_idx=MAT_HARDWARE)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > math.radians(32.0):
            edge.smooth = False
    _add_clean_box_uv(bm)

    mesh = bpy.data.meshes.new("Brake_Caliper_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    cal = bpy.data.objects.new("Brake_Caliper", mesh)
    bpy.context.scene.collection.objects.link(cal)
    es = cal.modifiers.new(name="SharpSplit", type="EDGE_SPLIT")
    es.use_edge_angle = False
    es.use_edge_sharp = True

    cal.data.materials.clear()
    cal.data.materials.append(engine["materials"]["Brake_Caliper"])
    cal.data.materials.append(engine["materials"].get("Brake_Hardware", engine["materials"]["Brake_Caliper"]))
    cal.data.materials.append(engine["materials"].get("Brake_Pad_Friction", engine["materials"]["Tire_Rubber"]))
    return cal


def build_wheel_assembly(spec: dict[str, Any], engine: dict[str, Any]) -> None:
    ax = _derive_axial_anchors(spec)
    _build_tire(spec, engine)
    _build_rim(spec, engine, ax)
    _build_brake_rotor(spec, engine, ax)
    _build_brake_caliper(spec, engine, ax)
