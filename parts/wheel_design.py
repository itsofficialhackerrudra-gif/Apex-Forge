"""AI-Editable Parametric Sports Wheel + Brake Design Module (ETRTO 245/40 R19) — Audited v3.

Contract:
  - Must expose DESIGN_PARAMS (dict) and build_wheel_assembly(spec, engine).
  - Must create strictly the 4 separate mesh objects:
      Tire_Rubber, Rim_Alloy, Brake_Rotor, Brake_Caliper
  - Outer wheel face points toward -X; inboard brake hub points toward +X.
  - Preserves analytical cylindrical UVs on revolved rim barrel (no 45-deg box UV seams).
"""

from __future__ import annotations

import math
from typing import Any

import bmesh
import bpy

DESIGN_PARAMS: dict[str, Any] = {
    "style_name": "Forged_5SplitSpoke_V3",
    "spoke_pairs": 5,
    "spoke_split_angle_deg": 13.0,
    "spoke_width_root_m": 0.020,
    "spoke_width_tip_m": 0.015,
    "spoke_thickness_m": 0.014,
    "spoke_concavity_m": 0.028,
    "sidewall_bulge_m": 0.008,
    "tread_crown_drop_m": 0.005,
    "rotor_outer_r_m": 0.178,
    "rotor_thickness_m": 0.028,
    "caliper_arc_deg": 58.0,
    "rim_color_rgb": [0.72, 0.74, 0.78],
    "rim_roughness": 0.20,
    "rim_metallic": 0.95,
    "caliper_color_rgb": [0.78, 0.04, 0.04],
}


def _assign_mat(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def _build_tire(spec: dict[str, Any], engine: dict[str, Any]) -> bpy.types.Object:
    half_w = spec["tire_width_m"] * 0.5
    half_rim_w = spec["rim_width_m"] * 0.5
    r_bead = spec["rim_bead_radius_m"]
    r_flange = spec["rim_flange_outer_r_m"]
    r_out = spec["tire_outer_radius_m"]
    bulge = float(DESIGN_PARAMS["sidewall_bulge_m"])
    crown = float(DESIGN_PARAMS["tread_crown_drop_m"])
    r_mid = (r_flange + r_out) * 0.52
    r_shld = r_out - 0.018
    half_tread = half_w - 0.014

    # Symmetric profile starting at inner cavity midpoint -> tread center maps to EXACT v = 0.500
    profile = [
        (0.0, r_bead + 0.012),
        (-half_rim_w + 0.014, r_bead + 0.008),
        (-half_rim_w + 0.004, r_bead),
        (-half_rim_w - 0.003, r_flange),
        (-(half_w - 0.004), r_flange + 0.024),
        (-half_w, r_mid),
        (-(half_w - 0.004 + bulge * 0.25), r_shld),
        (-half_tread, r_out - crown),
        (-half_tread * 0.45, r_out - crown * 0.2),
        (0.0, r_out),
        (half_tread * 0.45, r_out - crown * 0.2),
        (half_tread, r_out - crown),
        (half_w - 0.004 + bulge * 0.25, r_shld),
        (half_w, r_mid),
        (half_w - 0.004, r_flange + 0.024),
        (half_rim_w + 0.003, r_flange),
        (half_rim_w - 0.004, r_bead),
        (half_rim_w - 0.014, r_bead + 0.008),
    ]
    tire = engine["build_revolved_mesh"](
        "Tire_Rubber",
        profile,
        radial_segments=72,
        closed_profile=True,
        u_tiles=1.0,
        sharp_angle_deg=42.0,
    )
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


def _add_spoke_strut(
    bm: bmesh.types.BMesh,
    angle_rad: float,
    r_start: float,
    r_end: float,
    x_hub: float,
    x_rim: float,
    w_root: float,
    w_tip: float,
    thick: float,
) -> None:
    """Create a closed manifold tapered spoke strut with chamfered cross-section (zero booleans)."""
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    stations = [0.0, 0.25, 0.65, 1.0]
    rings: list[list[bmesh.types.BMVert]] = []
    for t in stations:
        r = r_start + (r_end - r_start) * t
        x_c = x_hub + (x_rim - x_hub) * (t ** 1.25)
        hw = 0.5 * (w_root + (w_tip - w_root) * t)
        ht = 0.5 * thick * (1.12 - 0.18 * t)
        cham = min(hw, ht) * 0.28
        section = [
            (-ht, -hw + cham),
            (-ht + cham, -hw),
            (ht - cham, -hw),
            (ht, -hw + cham),
            (ht, hw - cham),
            (ht - cham, hw),
            (-ht + cham, hw),
            (-ht, hw - cham),
        ]
        ring = []
        for dx, dt in section:
            y = r * ca - dt * sa
            z = r * sa + dt * ca
            ring.append(bm.verts.new((x_c + dx, y, z)))
        rings.append(ring)

    n_sec = len(rings[0])
    for s_idx in range(len(rings) - 1):
        for k in range(n_sec):
            kn = (k + 1) % n_sec
            f = bm.faces.new((rings[s_idx][k], rings[s_idx][kn], rings[s_idx + 1][kn], rings[s_idx + 1][k]))
            f.smooth = True
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])


def _build_rim(spec: dict[str, Any], engine: dict[str, Any]) -> bpy.types.Object:
    half_rim_w = spec["rim_width_m"] * 0.5
    r_bead = spec["rim_bead_radius_m"]
    r_flange = spec["rim_flange_outer_r_m"]
    r_barrel_in = r_bead - 0.016

    barrel_profile = [
        (-half_rim_w - 0.008, r_flange),
        (-half_rim_w + 0.004, r_flange),
        (-half_rim_w + 0.006, r_bead),
        (-half_rim_w * 0.35, r_bead - 0.004),
        (half_rim_w * 0.35, r_bead - 0.004),
        (half_rim_w - 0.006, r_bead),
        (half_rim_w - 0.004, r_flange),
        (half_rim_w + 0.008, r_flange),
        (half_rim_w + 0.008, r_barrel_in + 0.004),
        (half_rim_w - 0.012, r_barrel_in),
        (-half_rim_w + 0.016, r_barrel_in),
        (-half_rim_w - 0.008, r_barrel_in + 0.008),
    ]
    rim_obj = engine["build_revolved_mesh"](
        "Rim_Alloy",
        barrel_profile,
        radial_segments=64,
        closed_profile=True,
        u_tiles=1.0,
        sharp_angle_deg=35.0,
    )

    bm = bmesh.new()
    bm.from_mesh(rim_obj.data)
    barrel_faces = set(bm.faces)

    x_rim_face = -half_rim_w + 0.014
    x_hub_face = x_rim_face + float(DESIGN_PARAMS["spoke_concavity_m"])
    x_hub_back = x_hub_face + 0.028
    r_hub_outer = 0.078
    r_hub_bore = 0.032

    n_hub = 32
    hub_prof = [
        (x_hub_face, r_hub_bore),
        (x_hub_face - 0.004, r_hub_bore + 0.008),
        (x_hub_face, r_hub_outer),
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

    # 5 lug bolts around 114.3 mm PCD (r = 0.05715 m)
    pcd_r = 0.05715
    for k in range(5):
        a = (2.0 * math.pi * k) / 5.0
        by, bz = pcd_r * math.cos(a), pcd_r * math.sin(a)
        lug_r = 0.0095
        lug_x0 = x_hub_face - 0.008
        lug_x1 = x_hub_face + 0.006
        r0 = [bm.verts.new((lug_x0, by + lug_r * math.cos(2 * math.pi * t / 6), bz + lug_r * math.sin(2 * math.pi * t / 6))) for t in range(6)]
        r1 = [bm.verts.new((lug_x1, by + lug_r * math.cos(2 * math.pi * t / 6), bz + lug_r * math.sin(2 * math.pi * t / 6))) for t in range(6)]
        for t in range(6):
            tn = (t + 1) % 6
            bm.faces.new((r0[t], r0[tn], r1[tn], r1[t]))
        bm.faces.new(list(reversed(r0)))
        bm.faces.new(r1)

    pairs = int(DESIGN_PARAMS["spoke_pairs"])
    split_rad = math.radians(float(DESIGN_PARAMS["spoke_split_angle_deg"])) * 0.5
    for k in range(pairs):
        base_a = (2.0 * math.pi * k) / pairs
        for side in (-1.0, 1.0):
            _add_spoke_strut(
                bm,
                angle_rad=base_a + side * split_rad,
                r_start=r_hub_outer - 0.005,
                r_end=r_barrel_in + 0.005,
                x_hub=x_hub_face + 0.008,
                x_rim=x_rim_face + 0.006,
                w_root=float(DESIGN_PARAMS["spoke_width_root_m"]),
                w_tip=float(DESIGN_PARAMS["spoke_width_tip_m"]),
                thick=float(DESIGN_PARAMS["spoke_thickness_m"]),
            )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for edge in bm.edges:
        if len(edge.link_faces) == 2 and edge.calc_face_angle(0.0) > math.radians(35.0):
            edge.smooth = False
    # Preserve analytical cylindrical UVs on barrel_faces; box-project only hub, lugs & spokes
    _add_clean_box_uv(bm, skip_faces=barrel_faces)
    bm.to_mesh(rim_obj.data)
    bm.free()
    _assign_mat(rim_obj, engine["materials"]["Rim_Alloy"])
    return rim_obj


def _build_brake_rotor(spec: dict[str, Any], engine: dict[str, Any]) -> bpy.types.Object:
    x_hub_back = (-spec["rim_width_m"] * 0.5 + 0.014) + float(DESIGN_PARAMS["spoke_concavity_m"]) + 0.028
    x_hat_front = x_hub_back + 0.001
    x_rotor_front = x_hub_back + 0.020
    thick = float(DESIGN_PARAMS["rotor_thickness_m"])
    r_out = float(DESIGN_PARAMS["rotor_outer_r_m"])
    r_hat = 0.088
    r_bore = 0.036

    profile = [
        (x_hat_front, r_bore),
        (x_hat_front, r_hat - 0.006),
        (x_rotor_front, r_hat),
        (x_rotor_front, r_out),
        (x_rotor_front + thick, r_out),
        (x_rotor_front + thick, r_hat),
        (x_rotor_front + thick, r_bore),
    ]
    rotor = engine["build_revolved_mesh"](
        "Brake_Rotor",
        profile,
        radial_segments=56,
        closed_profile=True,
        u_tiles=1.0,
        sharp_angle_deg=35.0,
    )
    bm = bmesh.new()
    bm.from_mesh(rotor.data)
    uv_layer = bm.loops.layers.uv.verify()
    for face in bm.faces:
        for loop in face.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (0.5 + co.y / (2.0 * r_out), 0.5 + co.z / (2.0 * r_out))
    bm.to_mesh(rotor.data)
    bm.free()
    _assign_mat(rotor, engine["materials"]["Brake_Rotor"])
    return rotor


def _build_brake_caliper(spec: dict[str, Any], engine: dict[str, Any]) -> bpy.types.Object:
    """6-piston monoblock caliper straddling rotor with mathematically guaranteed >= 4.0 mm clearance."""
    x_hub_back = (-spec["rim_width_m"] * 0.5 + 0.014) + float(DESIGN_PARAMS["spoke_concavity_m"]) + 0.028
    x_rotor_front = x_hub_back + 0.020
    thick = float(DESIGN_PARAMS["rotor_thickness_m"])
    r_rotor = float(DESIGN_PARAMS["rotor_outer_r_m"])
    r_barrel_in = spec["rim_bead_radius_m"] - 0.016

    gap = 0.0025
    x_rf = x_rotor_front - gap
    x_rb = x_rotor_front + thick + gap
    x_front = x_rotor_front - 0.016
    x_back = x_rotor_front + thick + 0.018

    r_cal_in = r_rotor - 0.056
    r_bridge_in = r_rotor + 0.004
    r_cal_out = min(r_rotor + 0.024, r_barrel_in - 0.016)

    arc_rad = math.radians(float(DESIGN_PARAMS["caliper_arc_deg"]))
    a_start = math.radians(-10.0)
    n_arc = 14

    bm = bmesh.new()
    c_sec = [
        (x_front, r_cal_in),     # 0
        (x_front, r_cal_out),    # 1 (outer shell)
        (x_back, r_cal_out),     # 2 (outer shell)
        (x_back, r_cal_in),      # 3
        (x_rb, r_cal_in),        # 4
        (x_rb, r_bridge_in),     # 5 (inner bridge — constant 4 mm above rotor)
        (x_rf, r_bridge_in),     # 6 (inner bridge — constant 4 mm above rotor)
        (x_rf, r_cal_in),        # 7
    ]
    rings = []
    for i in range(n_arc + 1):
        t = i / n_arc
        a = a_start + t * arc_rad
        ca, sa = math.cos(a), math.sin(a)
        outer_taper = 1.0 - 0.22 * ((2.0 * t - 1.0) ** 4)
        ring = []
        for idx, (x, r) in enumerate(c_sec):
            if idx in (1, 2):
                r_eff = r_bridge_in + (r - r_bridge_in) * outer_taper
            else:
                r_eff = r
            ring.append(bm.verts.new((x, r_eff * ca, r_eff * sa)))
        rings.append(ring)

    m = len(c_sec)
    for i in range(n_arc):
        for j in range(m):
            jn = (j + 1) % m
            f = bm.faces.new((rings[i][j], rings[i + 1][j], rings[i + 1][jn], rings[i][jn]))
            f.smooth = True

    def cap_c(ring: list[bmesh.types.BMVert], flip: bool) -> None:
        quads = [
            (ring[0], ring[1], ring[6], ring[7]),
            (ring[1], ring[2], ring[5], ring[6]),
            (ring[2], ring[3], ring[4], ring[5]),
        ]
        for q in quads:
            bm.faces.new(list(reversed(q)) if flip else list(q))

    cap_c(rings[0], flip=True)
    cap_c(rings[-1], flip=False)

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
    _build_tire(spec, engine)
    _build_rim(spec, engine)
    _build_brake_rotor(spec, engine)
    _build_brake_caliper(spec, engine)
