"""AI-Editable Photoreal Parametric Sports Wheel + Brake Kit — Forza-Grade v5.1 (Zero-Guess Verified).

Formula-or-Die Multi-Size ETRTO Geometry (17", 19", 21"):
  - Tire_Rubber: 96-seg curved sidewall + rim curb-protector + recessed tread carcass + solid center
    steering rib at exact r_out + 4 deep circumferential water channels (7.2 mm) + 192 TRUE 3D
    angled directional tread blocks standing 5.2-5.5 mm proud of the carcass.
  - Rim_Alloy: 96-seg stepped forged barrel + concave hub bowl + solid bevelled center cap +
    5 hex lug nuts with collars + 5 muscular sweeping forged Y-spokes + radially anchored 3D valve stem.
  - Brake_Rotor: 64-seg 2-piece stepped aluminum hat (formula r_hat = 0.51 * r_out) + vented
    peripheral cooling channel + 10 real 3D floating mounting bobbins.
  - Brake_Caliper: 20-seg 66-deg sculpted Brembo-style 6-piston monoblock body +
    3 raised outboard piston housing domes + 2 outer stiffening bridge ribs.
"""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy

DESIGN_PARAMS: dict[str, Any] = {
    "style_name": "Forza_Forged_YSpoke_V5_1",
    "spoke_pairs": 5,
    "spoke_root_angle_deg": 4.4,
    "spoke_tip_angle_deg": 15.8,
    "spoke_width_root_m": 0.023,
    "spoke_width_tip_m": 0.017,
    "spoke_thickness_m": 0.016,
    "spoke_concavity_m": 0.030,
    "tread_block_height_m": 0.0052,
    "tread_channel_extra_depth_m": 0.0020,
    "tread_blocks_around": 48,
    "rotor_thickness_m": 0.028,
    "caliper_arc_deg": 66.0,
    "rim_color_rgb": [0.46, 0.49, 0.54],
    "rim_roughness": 0.24,
    "rim_metallic": 0.92,
    "caliper_color_rgb": [0.64, 0.022, 0.022],
}


def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _derive_axial_anchors(spec: dict[str, Any]) -> dict[str, float]:
    """Single source of truth for axial X mating planes across 17", 19", and 21" specs."""
    half_rim_w = spec["rim_width_m"] * 0.5
    x_rim_face = -half_rim_w + 0.012
    concavity = min(float(DESIGN_PARAMS["spoke_concavity_m"]), half_rim_w * 0.28)
    x_hub_face = x_rim_face + concavity
    x_hub_back = x_hub_face + 0.026
    x_hat_front = x_hub_back + 0.001
    x_rotor_front = x_hub_back + 0.022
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
) -> None:
    """Create a 100% closed manifold tapered cylinder/hex bolt aligned along world X."""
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
    bm.faces.new(list(reversed(ring0)))
    bm.faces.new(ring1)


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
    """Create a closed manifold valve stem protruding radially inward from rim barrel at 180 deg (-Y)."""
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
) -> None:
    """Create one closed manifold 3D directional tread block standing 5+ mm proud with clean UVs."""
    a0_b = a0
    a1_b = a1
    a0_t = a0 + slant_rad
    a1_t = a1 + slant_rad
    inset_a = (a1 - a0) * 0.11
    inset_x = (x1 - x0) * 0.08

    b0 = bm.verts.new((x0, r_in * math.cos(a0_b), r_in * math.sin(a0_b)))
    b1 = bm.verts.new((x0, r_in * math.cos(a1_b), r_in * math.sin(a1_b)))
    b2 = bm.verts.new((x1, r_in * math.cos(a1_t), r_in * math.sin(a1_t)))
    b3 = bm.verts.new((x1, r_in * math.cos(a0_t), r_in * math.sin(a0_t)))

    t0 = bm.verts.new((x0 + inset_x, r_out0 * math.cos(a0_b + inset_a), r_out0 * math.sin(a0_b + inset_a)))
    t1 = bm.verts.new((x0 + inset_x, r_out0 * math.cos(a1_b - inset_a), r_out0 * math.sin(a1_b - inset_a)))
    t2 = bm.verts.new((x1 - inset_x, r_out1 * math.cos(a1_t - inset_a), r_out1 * math.sin(a1_t - inset_a)))
    t3 = bm.verts.new((x1 - inset_x, r_out1 * math.cos(a0_t + inset_a), r_out1 * math.sin(a0_t + inset_a)))

    quads = (
        (b3, b2, b1, b0),  # bottom (embedded inside carcass)
        (t0, t1, t2, t3),  # top contact patch
        (b0, b1, t1, t0),  # inner x0 wall
        (b1, b2, t2, t1),  # trailing block wall
        (b2, b3, t3, t2),  # outer x1 wall
        (b3, b0, t0, t3),  # leading block wall
    )
    for q in quads:
        f = bm.faces.new(q)
        f.smooth = False
        for loop in f.loops:
            co = loop.vert.co
            u_coord = (math.atan2(co.z, co.y) / (2.0 * math.pi)) % 1.0
            v_coord = 0.5 + (co.x / max(half_w, 1e-4)) * 0.16
            loop[uv_layer].uv = (u_coord, v_coord)


def _build_tire(spec: dict[str, Any], engine: dict[str, Any]) -> bpy.types.Object:
    half_w = spec["tire_width_m"] * 0.5
    half_rim_w = spec["rim_width_m"] * 0.5
    r_bead = spec["rim_bead_radius_m"]
    r_flange = spec["rim_flange_outer_r_m"]
    r_out = spec["tire_outer_radius_m"]
    dr = r_out - r_flange

    crown = min(0.0044, dr * 0.064)
    td = float(DESIGN_PARAMS["tread_block_height_m"])          # 5.2 mm true 3D tread block height
    gd = float(DESIGN_PARAMS["tread_channel_extra_depth_m"])   # +2.0 mm deeper water channels (7.2 mm total)
    half_tread = half_w * 0.84
    gw = 0.0040

    g_out = half_tread * 0.64
    g_in = half_tread * 0.24

    # Smooth monotonic sidewall radial stations (r_shld strictly < r_out - crown - td across 17/19/21")
    r_sw1 = r_flange + 0.14 * dr
    r_sw2 = r_flange + 0.32 * dr
    r_sw3 = r_flange + 0.50 * dr
    r_sw4 = r_flange + 0.66 * dr
    r_shld = r_flange + 0.79 * dr

    # Left half: recessed tread carcass beneath 4 block rows + solid center steering rib at exact r_out
    left_side = [
        (0.0, r_bead + 0.014),
        (-half_rim_w + 0.014, r_bead + 0.008),
        (-half_rim_w + 0.004, r_bead),
        (-half_rim_w - 0.003, r_flange + 0.001),
        (-half_rim_w - 0.006, r_flange + 0.007),                    # Rim curb-protector lip
        (-(half_w - 0.009), r_sw1),
        (-(half_w - 0.002), r_sw2),
        (-half_w, r_sw3),                                           # Exact ETRTO section width peak
        (-(half_w - 0.0025), r_sw4),
        (-(half_w - 0.0095), r_shld),
        (-half_tread, r_out - crown - td),                          # Recessed shoulder carcass base
        # Outer circumferential water channel (left)
        (-(g_out + gw), r_out - crown * 0.45 - td),
        (-(g_out + gw * 0.65), r_out - crown * 0.45 - td - gd),
        (-(g_out - gw * 0.65), r_out - crown * 0.28 - td - gd),
        (-(g_out - gw), r_out - crown * 0.28 - td),
        # Inner circumferential water channel (left)
        (-(g_in + gw), r_out - crown * 0.12 - td),
        (-(g_in + gw * 0.65), r_out - crown * 0.12 - td - gd),
        (-(g_in - gw * 0.65), r_out - crown * 0.05 - td - gd),
        (-(g_in - gw), r_out - crown * 0.05),                       # Solid central steering rib wall
        (-(g_in - gw) * 0.48, r_out - crown * 0.01),
        (0.0, r_out),                                               # Exact ETRTO outer radius crown center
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

    # Add 192 TRUE 3D directional tread blocks rising 5.2-5.5 mm proud above recessed carcass
    bm = bmesh.new()
    bm.from_mesh(tire.data)
    uv_layer = bm.loops.layers.uv.verify()
    n_blocks = int(DESIGN_PARAMS["tread_blocks_around"])
    pitch = (2.0 * math.pi) / n_blocks
    blk_span = pitch * 0.58

    rows = (
        # (x0, x1, r_out0, r_out1, slant_sign, phase_offset)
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


def _add_curved_yspoke_arm(
    bm: bmesh.types.BMesh,
    base_angle: float,
    side: float,
    r_start: float,
    r_end: float,
    x_hub: float,
    x_rim: float,
    w_root: float,
    w_tip: float,
    thick: float,
) -> None:
    """Create a muscular forged sweeping Y-spoke arm with chamfered octagonal sculpted profile."""
    a_root = math.radians(float(DESIGN_PARAMS["spoke_root_angle_deg"]))
    a_tip = math.radians(float(DESIGN_PARAMS["spoke_tip_angle_deg"]))
    stations = (0.0, 0.16, 0.36, 0.62, 0.84, 1.0)
    rings: list[list[bmesh.types.BMVert]] = []

    for t in stations:
        r = r_start + (r_end - r_start) * t
        fork_t = t ** 0.85
        ang = base_angle + side * (a_root + (a_tip - a_root) * fork_t)
        ca, sa = math.cos(ang), math.sin(ang)

        x_c = x_hub + (x_rim - x_hub) * (t ** 1.15)
        flare = 1.0 + 0.18 * ((t - 0.55) ** 2)
        hw = 0.5 * (w_root + (w_tip - w_root) * t) * flare
        ht = 0.5 * thick * (1.16 - 0.24 * t)
        cham_f = min(hw, ht) * 0.34
        cham_b = min(hw, ht) * 0.26

        section = (
            (-ht, -hw * 0.78 + cham_f),
            (-ht + cham_f, -hw * 0.86),
            (0.0, -hw),
            (ht - cham_b, -hw * 0.92),
            (ht, -hw * 0.78 + cham_b),
            (ht, hw * 0.78 - cham_b),
            (ht - cham_b, hw * 0.92),
            (0.0, hw),
            (-ht + cham_f, hw * 0.86),
            (-ht, hw * 0.78 - cham_f),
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
        (x_hub_face + 0.001, r_hub_outer - 0.008),
        (x_hub_face - 0.002, r_hub_outer),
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

    # Solid multi-tier machined center cap
    _add_closed_cylinder(bm, x_hub_face - 0.003, x_hub_face + 0.006, 0.0, 0.0, 0.030, 0.033, sides=32, smooth_sides=True)
    _add_closed_cylinder(bm, x_hub_face - 0.006, x_hub_face - 0.001, 0.0, 0.0, 0.022, 0.026, sides=32, smooth_sides=True)

    # 5 lug bolt collars + hex nuts on 114.3 mm PCD (aligned between Y-spokes)
    pcd_r = 0.05715
    for k in range(5):
        a = (2.0 * math.pi * (k + 0.5)) / 5.0
        by, bz = pcd_r * math.cos(a), pcd_r * math.sin(a)
        _add_closed_cylinder(bm, x_hub_face - 0.004, x_hub_face + 0.006, by, bz, 0.0115, 0.0130, sides=16, smooth_sides=True)
        _add_closed_cylinder(bm, x_hub_face - 0.011, x_hub_face - 0.002, by, bz, 0.0085, 0.0095, sides=6, smooth_sides=False)

    # 5 muscular forged split Y-spoke pairs (10 sweeping arms)
    pairs = int(DESIGN_PARAMS["spoke_pairs"])
    for k in range(pairs):
        base_a = (2.0 * math.pi * k) / pairs
        for side in (-1.0, 1.0):
            _add_curved_yspoke_arm(
                bm,
                base_angle=base_a,
                side=side,
                r_start=r_hub_outer - 0.006,
                r_end=r_barrel_in + 0.005,
                x_hub=x_hub_face + 0.007,
                x_rim=ax["x_rim_face"] + 0.007,
                w_root=float(DESIGN_PARAMS["spoke_width_root_m"]),
                w_tip=float(DESIGN_PARAMS["spoke_width_tip_m"]),
                thick=float(DESIGN_PARAMS["spoke_thickness_m"]),
            )

    # Radially anchored 3D metal valve stem embedded 2 mm into flat inner barrel wall at 180 deg (-Y)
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
    """2-Piece vented floating brake disc with formula-derived hat, cooling channel & 10 bobbins."""
    x_hat_front = ax["x_hat_front"]
    x_rotor_front = ax["x_rotor_front"]
    thick = ax["rotor_thick"]
    r_out = spec["rotor_outer_r_m"]
    r_hat = round(r_out * 0.51, 4)  # FORMULA: matches dark anodized hat texture band across 17/19/21"
    r_bore = 0.036

    profile = [
        (x_hat_front, r_bore),
        (x_hat_front, r_hat - 0.006),
        (x_rotor_front - 0.001, r_hat),
        (x_rotor_front, r_hat + 0.004),
        (x_rotor_front, r_out - 0.002),
        (x_rotor_front + 0.002, r_out),
        (x_rotor_front + 0.010, r_out),
        (x_rotor_front + 0.010, r_out - 0.012),           # 3D cooling vent channel
        (x_rotor_front + thick - 0.010, r_out - 0.012),   # 3D cooling vent channel
        (x_rotor_front + thick - 0.010, r_out),
        (x_rotor_front + thick - 0.002, r_out),
        (x_rotor_front + thick, r_out - 0.002),
        (x_rotor_front + thick, r_hat),
        (x_rotor_front + thick, r_bore),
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

    r_bob = r_hat - 0.002
    for k in range(10):
        a = (2.0 * math.pi * k) / 10.0
        _add_closed_cylinder(
            bm,
            x_rotor_front - 0.003,
            x_rotor_front + 0.004,
            r_bob * math.cos(a),
            r_bob * math.sin(a),
            0.0052,
            0.0058,
            sides=10,
            smooth_sides=False,
        )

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
    """Brembo-style 6-piston monoblock caliper with piston domes & stiffening ribs (zero collision)."""
    x_rotor_front = ax["x_rotor_front"]
    thick = ax["rotor_thick"]
    r_rotor = spec["rotor_outer_r_m"]
    r_hat = round(r_rotor * 0.51, 4)
    r_barrel_in = spec["rim_barrel_in_r_m"]

    gap = 0.0030
    x_rf, x_rb = x_rotor_front - gap, x_rotor_front + thick + gap
    x_front, x_back = x_rotor_front - 0.017, x_rotor_front + thick + 0.017

    r_cal_in = max(r_hat + 0.010, r_rotor - 0.050)
    r_bridge_in = r_rotor + 0.005
    r_cal_out = min(r_rotor + 0.027, r_barrel_in - 0.016)

    arc_rad = math.radians(float(DESIGN_PARAMS["caliper_arc_deg"]))
    a_start = math.radians(-18.0)
    n_arc = 20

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
        axial_bulge = 0.0025 * math.sin(math.pi * t)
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

    def cap_c(ring: list[bmesh.types.BMVert], flip: bool) -> None:
        for q in (
            (ring[0], ring[1], ring[6], ring[7]),
            (ring[1], ring[2], ring[5], ring[6]),
            (ring[2], ring[3], ring[4], ring[5]),
        ):
            bm.faces.new(list(reversed(q)) if flip else list(q))

    cap_c(rings[0], flip=True)
    cap_c(rings[-1], flip=False)

    # 3 raised outboard piston housing domes
    r_piston = (r_cal_in + r_bridge_in) * 0.50
    for frac, p_rad in ((0.24, 0.0135), (0.50, 0.0155), (0.76, 0.0135)):
        pa = a_start + frac * arc_rad
        _add_closed_cylinder(
            bm,
            x_front - 0.0045,
            x_front + 0.0025,
            r_piston * math.cos(pa),
            r_piston * math.sin(pa),
            p_rad * 0.82,
            p_rad,
            sides=16,
            smooth_sides=True,
        )

    # 2 outer stiffening bridge ribs across caliper top spine
    for frac in (0.37, 0.63):
        ra = a_start + frac * arc_rad
        ca, sa = math.cos(ra), math.sin(ra)
        hw = 0.0045
        r0_rib = r_cal_out - 0.003
        r1_rib = r_cal_out + 0.0032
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
            bm.faces.new((rb[k], rb[kn], rt[kn], rt[k]))
        bm.faces.new(list(reversed(rb)))
        bm.faces.new(rt)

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
    _assign_mat(cal, engine["materials"]["Brake_Caliper"])
    return cal


def build_wheel_assembly(spec: dict[str, Any], engine: dict[str, Any]) -> None:
    ax = _derive_axial_anchors(spec)
    _build_tire(spec, engine)
    _build_rim(spec, engine, ax)
    _build_brake_rotor(spec, engine, ax)
    _build_brake_caliper(spec, engine, ax)
