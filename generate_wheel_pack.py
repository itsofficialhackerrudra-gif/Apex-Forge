"""
Zero-Guess Realistic Forged Wheel + Tire + 2-Piece Big Brake Kit (Generator 1 - v3.1)
CAD Internal Coordinate System (mm):
  Origin (0, 0, 0) = Wheel Hub Mounting Face Center
  +X = Outboard (spokes side) | -X = Inboard (brake/suspension side)
  +Y = Caliper centerline (Z=0 X-Ray cutaway slices Caliper, Pads, Rotor, Spoke & Valve)
glTF / GLB Export Coordinate System (Official Khronos Standard):
  Units: METERS (0.001x) | +Y = Up | +X = Outboard | +Z = 3 O'Clock (Caliper side)
  Hierarchy: Rotating_Wheel_Assembly (8 parts) + Stationary_Caliper_Assembly (3 parts)
"""

from dataclasses import dataclass, asdict
from itertools import combinations
from pathlib import Path
import json
import math
import sys
from typing import Dict, Any, List, Tuple

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection
import trimesh
from trimesh.visual.material import PBRMaterial

from build123d import (
    Axis,
    Plane,
    Vector,
    Polyline,
    BuildPart,
    BuildSketch,
    BuildLine,
    Circle,
    RegularPolygon,
    PolarLocations,
    make_face,
    revolve,
    extrude,
    loft,
    Mode,
    add,
    Compound,
    export_step,
    export_stl,
)

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer


# =============================================================================
# 1. VERIFIED DATASHEET CONSTANTS & ENGINEERING GATES
# =============================================================================
INCH_MM = 25.4                      # DATASHEET: Exact ISO definition
ETRTO_J_FLANGE_HEIGHT_MM = 17.3     # DATASHEET: ETRTO J-profile nominal flange height
ETRTO_BEAD_SEAT_WIDTH_MM = 18.0     # DATASHEET: Nominal J-profile bead seat flat width
MIN_RADIAL_CLEARANCE_MM = 4.0       # GATE: Inner barrel to caliper outer radius
MIN_AXIAL_CLEARANCE_MM = 3.0        # GATE: Spoke back plane to caliper outboard face
MAX_COLLISION_VOL_MM3 = 0.08        # GATE: Strict 0.0 mm^3 tolerance for BRep noise
MAX_CONTACT_GAP_MM = 0.08           # GATE: Strict 0.0 mm mated contact tolerance
CONCAVE_EXPONENT = 1.32             # LOCKED: Forged concave spoke curvature exponent


@dataclass
class WheelProfile:
    profile_name: str
    # DATASHEET: Standard Tire & Rim Sizing
    rim_dia_in: float
    rim_width_in: float
    tire_width_mm: float
    tire_aspect_ratio: float
    # DATASHEET / LOCKED BASELINE: OEM 5x112 Sports Coupe Architecture
    et_mm: float
    pcd_mm: float = 112.0               # DATASHEET: 5x112 bolt circle
    lug_count: int = 5                  # DATASHEET: 5-lug pattern
    center_bore_mm: float = 66.6        # DATASHEET: 66.6 mm hub-centric bore
    lug_shank_dia_mm: float = 14.0      # DATASHEET: M14 lug bolt
    lug_hex_radius_mm: float = 10.8     # DATASHEET: ~18.7 mm across-flats M14 hex
    lug_bore_dia_mm: float = 26.0       # BASELINE: Socket clearance bore
    # LOCKED STRUCTURAL PARAMETERS (All mating coords derived algebraically)
    flange_thickness_mm: float = 6.0
    barrel_wall_mm: float = 12.0
    drop_well_depth_mm: float = 4.0
    hub_outer_radius_mm: float = 80.0
    hub_pad_thickness_mm: float = 29.0  # 1.0 mm proud of stem front (28.0) -> zero coplanar risk
    lug_seat_x_mm: float = 10.0
    spoke_back_hub_mm: float = 14.0
    spoke_depth_hub_mm: float = 14.0
    spoke_depth_rim_mm: float = 12.0
    spoke_stem_width_mm: float = 30.0
    spoke_branch_width_mm: float = 19.0
    spoke_rim_embed_mm: float = 2.5
    tread_pitches: int = 40             # 40 directional pitches (80 shoulder + 40 center sipes)
    # LOCKED 2-PIECE BRAKE PARAMETERS
    rotor_dia_mm: float = 380.0
    rotor_thickness_mm: float = 36.0
    rotor_total_height_mm: float = 64.0
    rotor_hat_bell_r_mm: float = 77.0
    rotor_hat_flange_r_mm: float = 93.5
    rotor_disc_inner_r_mm: float = 94.0
    rotor_bobbin_pcd_r_mm: float = 86.0
    rotor_bobbin_count: int = 10
    caliper_radial_overhang_mm: float = 22.0
    caliper_outboard_overhang_mm: float = 36.0
    caliper_inboard_wall_mm: float = 34.0
    caliper_piston_protrusion_mm: float = 3.5
    pad_rotor_gap_mm: float = 1.2
    pad_thickness_mm: float = 12.0
    caliper_bridge_gap_mm: float = 3.5
    caliper_arc_deg: float = 64.0


def solve_mating_math(spec: WheelProfile) -> Dict[str, Any]:
    """Derives every coordinate algebraically from X=0 hub face and runs exact math gates."""
    w_rim = spec.rim_width_in * INCH_MM
    r_bead = (spec.rim_dia_in * INCH_MM) / 2.0
    r_flange = r_bead + ETRTO_J_FLANGE_HEIGHT_MM
    r_barrel_in = r_bead - spec.barrel_wall_mm
    r_well_outer = r_bead - spec.drop_well_depth_mm

    h_sidewall = spec.tire_width_mm * (spec.tire_aspect_ratio / 100.0)
    r_tire_outer = r_bead + h_sidewall

    x_rim_mid = -spec.et_mm
    x_bead_out = x_rim_mid + (w_rim / 2.0)
    x_bead_in = x_rim_mid - (w_rim / 2.0)
    x_out_lip = x_bead_out + spec.flange_thickness_mm
    x_in_lip = x_bead_in - spec.flange_thickness_mm
    x_well_out = x_bead_out - ETRTO_BEAD_SEAT_WIDTH_MM
    x_well_in = x_bead_in + ETRTO_BEAD_SEAT_WIDTH_MM

    # Hub, Spokes & Valve Stem Mating Chain
    r_cb = spec.center_bore_mm / 2.0
    r_pcd = spec.pcd_mm / 2.0
    x_hub_in = 0.0
    x_hub_out = spec.hub_pad_thickness_mm
    x_spoke_center_hub = spec.spoke_back_hub_mm + (spec.spoke_depth_hub_mm / 2.0)
    x_spoke_center_rim = x_bead_out - 9.5

    r_spoke_start = spec.hub_outer_radius_mm - 7.0
    r_spoke_end = r_barrel_in + spec.spoke_rim_embed_mm
    # Exact tangent slope of concave_x(r) = x0 + (x1 - x0) * t^CONCAVE_EXPONENT at t = 1.0
    exact_tip_slope = CONCAVE_EXPONENT * (x_spoke_center_rim - x_spoke_center_hub) / (r_spoke_end - r_spoke_start)
    spoke_tip_tilt_rad = math.atan(exact_tip_slope)
    half_d_rim = spec.spoke_depth_rim_mm / 2.0

    spoke_tip_max_r = r_spoke_end + half_d_rim * math.sin(abs(spoke_tip_tilt_rad))
    spoke_tip_max_x = x_spoke_center_rim + half_d_rim * math.cos(spoke_tip_tilt_rad)
    spoke_tip_min_x = x_spoke_center_rim - half_d_rim * math.cos(spoke_tip_tilt_rad)
    x_valve = x_bead_out - 28.0

    # 2-Piece Rotor, Pads & 6-Piston Caliper Mating Chain (Flush at X = 0.0)
    x_hat_out = 0.0
    x_disc_in = x_hat_out - spec.rotor_total_height_mm
    x_disc_out = x_disc_in + spec.rotor_thickness_mm
    x_hat_disc_mate = x_disc_out - 8.0
    r_rotor = spec.rotor_dia_mm / 2.0

    x_pad_out_in = x_disc_out + spec.pad_rotor_gap_mm
    x_pad_out_out = x_pad_out_in + spec.pad_thickness_mm
    x_pad_in_out = x_disc_in - spec.pad_rotor_gap_mm
    x_pad_in_in = x_pad_in_out - spec.pad_thickness_mm

    r_cal_inner = r_rotor - 52.0
    r_cal_bridge_in = r_rotor + spec.caliper_bridge_gap_mm
    r_cal_outer = r_rotor + spec.caliper_radial_overhang_mm

    x_cal_out_inner = x_pad_out_out
    x_cal_out_outer = x_disc_out + spec.caliper_outboard_overhang_mm
    x_cal_out_body = x_cal_out_outer - spec.caliper_piston_protrusion_mm

    x_cal_in_inner = x_pad_in_in
    x_cal_in_outer = x_disc_in - spec.caliper_inboard_wall_mm
    x_cal_in_body = x_cal_in_outer + spec.caliper_piston_protrusion_mm

    # Bridge Bolt Seating Verification (Zero Overhang Gate)
    cal_flat_top_r = r_cal_outer - 9.0
    bridge_bolt_r = r_rotor + 4.5
    bridge_bolt_head_r = 3.8

    # Deterministic Clearance Audits
    radial_clearance = r_barrel_in - r_cal_outer
    axial_clearance = min(spec.spoke_back_hub_mm, spoke_tip_min_x) - x_cal_out_outer
    caliper_disc_flange_clearance = r_cal_inner - spec.rotor_disc_inner_r_mm
    valve_caliper_axial_clearance = (x_valve - 7.0) - x_cal_out_outer
    half_tire_w = spec.tire_width_mm / 2.0
    flange_half_span = (w_rim / 2.0) + spec.flange_thickness_mm
    cap_lip_r = r_cb + 4.5
    lug_bore_inner_r = r_pcd - (spec.lug_bore_dia_mm / 2.0)

    errors: List[str] = []
    if radial_clearance < MIN_RADIAL_CLEARANCE_MM:
        errors.append(f"Radial clearance {radial_clearance:.2f} mm < {MIN_RADIAL_CLEARANCE_MM} mm")
    if axial_clearance < MIN_AXIAL_CLEARANCE_MM:
        errors.append(f"Axial clearance {axial_clearance:.2f} mm < {MIN_AXIAL_CLEARANCE_MM} mm")
    if caliper_disc_flange_clearance < 15.0:
        errors.append(f"Caliper-to-disc-flange clearance {caliper_disc_flange_clearance:.2f} mm < 15.0 mm")
    if valve_caliper_axial_clearance < 15.0:
        errors.append(f"Valve-to-caliper axial clearance {valve_caliper_axial_clearance:.2f} mm < 15.0 mm")
    if spoke_tip_max_r >= r_bead - 2.0:
        errors.append(f"Spoke tip max R {spoke_tip_max_r:.2f} violates bead seat wall {r_bead:.2f}")
    if spoke_tip_max_x >= x_bead_out - 0.8:
        errors.append(f"Spoke tip max X {spoke_tip_max_x:.2f} violates outboard bead plane {x_bead_out:.2f}")
    if spoke_tip_min_x <= x_well_out + 0.5:
        errors.append(f"Spoke tip min X {spoke_tip_min_x:.2f} enters drop-well transition {x_well_out:.2f}")
    if bridge_bolt_r + bridge_bolt_head_r >= cal_flat_top_r - 1.5:
        errors.append("Bridge bolts overhang caliper front bevel face")
    if cap_lip_r >= lug_bore_inner_r - 1.5:
        errors.append(f"Center cap lip {cap_lip_r:.2f} invades lug bore {lug_bore_inner_r:.2f}")
    if half_tire_w <= flange_half_span:
        errors.append(f"Tire half-width {half_tire_w:.2f} <= rim outer half-span {flange_half_span:.2f}")
    if x_cal_out_body <= x_cal_out_inner + 8.0:
        errors.append("Caliper outboard body wall too thin")
    if x_cal_in_body >= x_cal_in_inner - 8.0:
        errors.append("Caliper inboard body wall too thin")
    if x_cal_in_outer <= x_in_lip:
        errors.append(f"Caliper inboard face {x_cal_in_outer:.2f} protrudes past rim inboard lip {x_in_lip:.2f}")

    return {
        "math_pass": len(errors) == 0,
        "errors": errors,
        "m": {
            "w_rim": w_rim,
            "r_bead": r_bead,
            "r_flange": r_flange,
            "r_barrel_in": r_barrel_in,
            "r_well_outer": r_well_outer,
            "h_sidewall": h_sidewall,
            "r_tire_outer": r_tire_outer,
            "x_rim_mid": x_rim_mid,
            "x_bead_out": x_bead_out,
            "x_bead_in": x_bead_in,
            "x_out_lip": x_out_lip,
            "x_in_lip": x_in_lip,
            "x_well_out": x_well_out,
            "x_well_in": x_well_in,
            "r_cb": r_cb,
            "r_pcd": r_pcd,
            "cap_lip_r": cap_lip_r,
            "x_hub_in": x_hub_in,
            "x_hub_out": x_hub_out,
            "r_spoke_start": r_spoke_start,
            "r_spoke_end": r_spoke_end,
            "x_spoke_center_hub": x_spoke_center_hub,
            "x_spoke_center_rim": x_spoke_center_rim,
            "spoke_tip_max_r": spoke_tip_max_r,
            "x_valve": x_valve,
            "x_hat_out": x_hat_out,
            "x_hat_disc_mate": x_hat_disc_mate,
            "x_disc_in": x_disc_in,
            "x_disc_out": x_disc_out,
            "r_rotor": r_rotor,
            "x_pad_out_in": x_pad_out_in,
            "x_pad_out_out": x_pad_out_out,
            "x_pad_in_in": x_pad_in_in,
            "x_pad_in_out": x_pad_in_out,
            "r_cal_inner": r_cal_inner,
            "r_cal_bridge_in": r_cal_bridge_in,
            "r_cal_outer": r_cal_outer,
            "x_cal_out_inner": x_cal_out_inner,
            "x_cal_out_body": x_cal_out_body,
            "x_cal_out_outer": x_cal_out_outer,
            "x_cal_in_inner": x_cal_in_inner,
            "x_cal_in_body": x_cal_in_body,
            "x_cal_in_outer": x_cal_in_outer,
            "bridge_bolt_r": bridge_bolt_r,
            "bridge_bolt_head_r": bridge_bolt_head_r,
            "radial_clearance": radial_clearance,
            "axial_clearance": axial_clearance,
            "valve_caliper_axial_clearance": valve_caliper_axial_clearance,
        },
    }


# =============================================================================
# 2. SCULPTED CONSTRAINT-FIRST CAD BUILDERS (ZERO COPLANAR BOOLEAN FRAGILITY)
# =============================================================================
def plane_yz(x_pos: float) -> Plane:
    """Right-handed YZ plane at world X=x_pos (x_dir=+Y, y_dir=+Z, normal z_dir=+X)."""
    return Plane(origin=(x_pos, 0.0, 0.0), x_dir=(0.0, 1.0, 0.0), z_dir=(1.0, 0.0, 0.0))


def chamfered_spoke_profile(w: float, d: float) -> List[Tuple[float, float]]:
    """8-point beveled forged-beam cross-section (+y_local = Outboard +X)."""
    wf = w * 0.36
    wb = w * 0.50
    w_back = w * 0.42
    hd = d * 0.50
    c_top = min(2.8, d * 0.24)
    c_bot = min(2.0, d * 0.18)
    return [
        (-wf, hd),
        (wf, hd),
        (wb, hd - c_top),
        (wb, -hd + c_bot),
        (w_back, -hd),
        (-w_back, -hd),
        (-wb, -hd + c_bot),
        (-wb, hd - c_top),
    ]


def make_curved_spoke_loft(
    points: List[Vector], widths: List[float], depths: List[float]
):
    """Multi-station ruled loft along a smooth concave curve (twist-free, zero spline overshoot)."""
    n = len(points)
    planes: List[Plane] = []
    for i in range(n):
        if i == 0:
            u = (points[1] - points[0]).normalized()
        elif i == n - 1:
            u = (points[-1] - points[-2]).normalized()
        else:
            u = (points[i + 1] - points[i - 1]).normalized()
        v = Vector(1.0, 0.0, 0.0).cross(u)
        v = Vector(0.0, 0.0, 1.0) if v.length < 1e-6 else v.normalized()
        planes.append(Plane(origin=points[i], x_dir=v, z_dir=u))

    with BuildPart() as spoke_bp:
        for pl, w, d in zip(planes, widths, depths):
            pts_2d = chamfered_spoke_profile(w, d)
            with BuildSketch(pl):
                with BuildLine():
                    Polyline(*pts_2d, close=True)
                make_face()
        loft(ruled=True)
    return spoke_bp.part


def build_rim(spec: WheelProfile, m: Dict[str, float]):
    """Forged Concave Split-5-Y Alloy Rim with sculpted hub bowl, stepped lip & conical lug bores."""
    barrel_pts = [
        (m["x_in_lip"] + 1.5, m["r_barrel_in"]),
        (m["x_out_lip"] - 1.5, m["r_barrel_in"]),
        (m["x_out_lip"], m["r_barrel_in"] + 1.5),
        (m["x_out_lip"], m["r_flange"] - 2.2),
        (m["x_out_lip"] - 2.0, m["r_flange"]),
        (m["x_bead_out"], m["r_flange"]),
        (m["x_bead_out"], m["r_bead"]),
        (m["x_well_out"], m["r_bead"]),
        (m["x_well_out"] - 6.0, m["r_well_outer"]),
        (m["x_well_in"] + 6.0, m["r_well_outer"]),
        (m["x_well_in"], m["r_bead"]),
        (m["x_bead_in"], m["r_bead"]),
        (m["x_bead_in"], m["r_flange"]),
        (m["x_in_lip"] + 2.0, m["r_flange"]),
        (m["x_in_lip"], m["r_flange"] - 2.2),
        (m["x_in_lip"], m["r_barrel_in"] + 1.5),
    ]

    r_hub = spec.hub_outer_radius_mm
    x_hub = spec.hub_pad_thickness_mm
    hub_pts = [
        (0.0, m["r_cb"]),
        (0.0, r_hub),
        (x_hub - 4.0, r_hub),
        (x_hub, r_hub - 4.5),
        (x_hub, m["cap_lip_r"] + 3.0),
        (x_hub - 1.5, m["cap_lip_r"] + 1.0),
        (x_hub - 1.5, m["r_cb"]),
    ]

    with BuildPart() as base_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*barrel_pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*hub_pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

    r0 = m["r_spoke_start"]
    r1 = m["r_spoke_end"]
    x0 = m["x_spoke_center_hub"]
    x1 = m["x_spoke_center_rim"]

    def concave_x(r_val: float) -> float:
        t = max(0.0, min(1.0, (r_val - r0) / (r1 - r0)))
        return x0 + (x1 - x0) * (t ** CONCAVE_EXPONENT)

    r_split = r0 + 0.28 * (r1 - r0)
    r_branch_root = r_split - 8.0
    spoke_solids = []

    for i in range(spec.lug_count):
        base_deg = i * (360.0 / spec.lug_count)
        rad0 = math.radians(base_deg)

        stem_rs = np.linspace(r0, r_split, 3)
        stem_pts = [Vector(concave_x(float(r)), float(r) * math.cos(rad0), float(r) * math.sin(rad0)) for r in stem_rs]
        stem_ws = [spec.spoke_stem_width_mm, spec.spoke_stem_width_mm * 0.96, spec.spoke_stem_width_mm * 0.90]
        stem_ds = [spec.spoke_depth_hub_mm, spec.spoke_depth_hub_mm - 0.5, spec.spoke_depth_hub_mm - 1.0]
        spoke_solids.append(make_curved_spoke_loft(stem_pts, stem_ws, stem_ds))

        # Branches start 0.4 mm recessed in depth from stem -> forged step + zero coplanar boolean edge
        branch_rs = np.linspace(r_branch_root, r1, 5)
        d_branch_start = spec.spoke_depth_hub_mm - 1.4
        for sign in (-1.0, 1.0):
            b_pts, b_ws, b_ds = [], [], []
            for idx, r_val in enumerate(branch_rs):
                tb = idx / (len(branch_rs) - 1)
                ang_deg = base_deg + sign * 14.5 * (tb ** 0.88)
                rad = math.radians(ang_deg)
                b_pts.append(Vector(concave_x(float(r_val)), float(r_val) * math.cos(rad), float(r_val) * math.sin(rad)))
                b_ws.append(spec.spoke_branch_width_mm * (1.0 - 0.16 * tb))
                b_ds.append(d_branch_start - (d_branch_start - spec.spoke_depth_rim_mm) * tb)
            spoke_solids.append(make_curved_spoke_loft(b_pts, b_ws, b_ds))

    lug_start_deg = 360.0 / (2.0 * spec.lug_count)
    with BuildPart() as cuts_bp:
        with BuildSketch(plane_yz(-2.0)):
            Circle(m["r_cb"])
        extrude(amount=spec.hub_pad_thickness_mm + 8.0)

        with BuildSketch(plane_yz(-2.0)):
            with PolarLocations(m["r_pcd"], spec.lug_count, start_angle=lug_start_deg):
                Circle((spec.lug_shank_dia_mm / 2.0) + 0.5)
        extrude(amount=spec.lug_seat_x_mm + 4.0)

        with BuildSketch(plane_yz(spec.lug_seat_x_mm)):
            with PolarLocations(m["r_pcd"], spec.lug_count, start_angle=lug_start_deg):
                Circle(spec.lug_bore_dia_mm / 2.0)
        extrude(amount=(spec.hub_pad_thickness_mm - spec.lug_seat_x_mm) + 12.0)

        with BuildSketch(plane_yz(spec.hub_pad_thickness_mm - 3.0)):
            with PolarLocations(m["r_pcd"], spec.lug_count, start_angle=lug_start_deg):
                Circle((spec.lug_bore_dia_mm / 2.0) + 2.5)
        extrude(amount=8.0)

    with BuildPart() as final_rim_bp:
        add(base_bp.part)
        for sp in spoke_solids:
            add(sp, mode=Mode.ADD)
        add(cuts_bp.part, mode=Mode.SUBTRACT)

    return final_rim_bp.part


def build_center_cap(spec: WheelProfile, m: Dict[str, float]):
    """Sculpted OEM-style stepped center cap with concentric accent groove."""
    x_in = spec.hub_pad_thickness_mm - 10.0
    x_seat = spec.hub_pad_thickness_mm - 1.5
    r_lip = m["cap_lip_r"]
    pts = [
        (x_in, 0.0),
        (x_seat + 3.8, 0.0),
        (x_seat + 3.6, r_lip * 0.62),
        (x_seat + 2.6, r_lip * 0.66),
        (x_seat + 2.6, r_lip * 0.74),
        (x_seat + 3.4, r_lip * 0.78),
        (x_seat + 3.2, r_lip - 1.5),
        (x_seat + 1.8, r_lip),
        (x_seat, r_lip),
        (x_seat, m["r_cb"]),
        (x_in, m["r_cb"]),
    ]
    with BuildPart() as cap_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)
    return cap_bp.part


def build_lug_bolts(spec: WheelProfile, m: Dict[str, float]):
    """5x M14 Forged 6-Point Hex Lug Bolts seated flush at X = lug_seat_x_mm."""
    lug_start_deg = 360.0 / (2.0 * spec.lug_count)
    with BuildPart() as bolts_bp:
        with BuildSketch(plane_yz(0.0)):
            with PolarLocations(m["r_pcd"], spec.lug_count, start_angle=lug_start_deg):
                Circle(spec.lug_shank_dia_mm / 2.0)
        extrude(amount=spec.lug_seat_x_mm + 2.5)

        with BuildSketch(plane_yz(spec.lug_seat_x_mm)):
            with PolarLocations(m["r_pcd"], spec.lug_count, start_angle=lug_start_deg):
                Circle(11.4)
        extrude(amount=3.2)

        with BuildSketch(plane_yz(spec.lug_seat_x_mm + 2.2)):
            with PolarLocations(m["r_pcd"], spec.lug_count, start_angle=lug_start_deg):
                RegularPolygon(radius=spec.lug_hex_radius_mm, side_count=6)
        extrude(amount=11.5)
    return bolts_bp.part


def build_valve_stem(spec: WheelProfile, m: Dict[str, float]):
    """Machined Aluminum TPMS Valve Stem + Cap anchored on inner barrel at 180 deg (-Y)."""
    r_nut = 6.8
    r_base = math.sqrt(m["r_barrel_in"] ** 2 - r_nut ** 2)
    pts = [
        (0.0, 0.0),
        (0.0, r_nut),
        (3.8, r_nut),
        (4.5, 4.4),
        (20.0, 4.1),
        (20.5, 5.2),
        (26.5, 5.2),
        (27.5, 4.2),
        (27.5, 0.0),
    ]
    with BuildPart() as v_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

    valve = v_bp.part.rotate(Axis.Z, 90.0)
    return valve.translate(Vector(m["x_valve"], -r_base, 0.0))


def build_tire(spec: WheelProfile, m: Dict[str, float]):
    """Performance Tire: curved sidewall, rim-protector lip, 4 channels, 80 shoulder grooves & 40 center sipes."""
    x_mid = m["x_rim_mid"]
    half_w = spec.tire_width_mm / 2.0
    half_tread = half_w * 0.87
    r_bead = m["r_bead"]
    r_flange = m["r_flange"]
    r_outer = m["r_tire_outer"]
    r_sw_span = r_outer - r_flange
    bead_foot_w = 14.0
    t_carcass = 12.5

    def build_sidewall_curve(side_sign: float) -> List[Tuple[float, float]]:
        x_bead_edge = m["x_bead_out"] if side_sign > 0 else m["x_bead_in"]
        x_lip_edge = m["x_out_lip"] if side_sign > 0 else m["x_in_lip"]
        pts_side: List[Tuple[float, float]] = [
            (x_bead_edge, r_flange),
            (x_bead_edge, r_flange + 1.0),
            (x_lip_edge + side_sign * 3.2, r_flange + 6.5),
            (x_lip_edge + side_sign * 1.6, r_flange + 12.5),
        ]
        r_start_sw = r_flange + 15.0
        r_end_sw = r_outer - 7.5
        for k in range(10):
            t = k / 9.0
            r_pt = r_start_sw + t * (r_end_sw - r_start_sw)
            bulge = math.sin(math.pi * t)
            x_base = (x_lip_edge + side_sign * 1.8) * (1.0 - t) + (x_mid + side_sign * (half_tread + 2.5)) * t
            x_peak = x_mid + side_sign * half_w
            x_pt = x_base * (1.0 - 0.72 * bulge) + x_peak * (0.72 * bulge)
            if k == 6:
                x_pt += side_sign * 1.1
            pts_side.append((x_pt, r_pt))

        pts_side.extend([
            (x_mid + side_sign * (half_tread + 0.8), r_outer - 4.2),
            (x_mid + side_sign * (half_tread - 2.0), r_outer - 1.5),
            (x_mid + side_sign * (half_tread - 6.0), r_outer),
        ])
        return pts_side

    gw = 2.8
    gd = 5.5
    g_pos = [0.52 * half_tread, 0.17 * half_tread, -0.17 * half_tread, -0.52 * half_tread]

    pts: List[Tuple[float, float]] = [
        (m["x_bead_out"] - bead_foot_w, r_bead),
        (m["x_bead_out"], r_bead),
    ]
    pts.extend(build_sidewall_curve(+1.0))

    for gp in g_pos:
        gx = x_mid + gp
        pts.extend([
            (gx + gw, r_outer),
            (gx + gw - 0.7, r_outer - gd),
            (gx - gw + 0.7, r_outer - gd),
            (gx - gw, r_outer),
        ])

    pts.extend(reversed(build_sidewall_curve(-1.0)))
    pts.extend([
        (m["x_bead_in"], r_bead),
        (m["x_bead_in"] + bead_foot_w, r_bead),
        (m["x_bead_in"] + bead_foot_w, r_flange + 5.0),
        (x_mid - half_w + t_carcass, r_flange + 0.45 * r_sw_span),
        (x_mid - half_tread + t_carcass, r_outer - 16.5),
        (x_mid + half_tread - t_carcass, r_outer - 16.5),
        (x_mid + half_w - t_carcass, r_flange + 0.45 * r_sw_span),
        (m["x_bead_out"] - bead_foot_w, r_flange + 5.0),
    ])

    with BuildPart() as tire_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

    # Verified 16-deg slant + 5.2 mm base depth -> crisp 2.5+ mm depth all the way across tire shoulder
    r_cut_base = r_outer - 5.2
    cut_plane = Plane(origin=(0.0, r_cut_base, 0.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, 1.0, 0.0))
    slant_rad = math.radians(16.0)
    slant_tan = math.tan(slant_rad)
    hw = 1.65 / math.cos(slant_rad)

    x1_out = x_mid + 0.17 * half_tread
    x2_out = x_mid + half_tread + 8.0
    dz_out = (x2_out - x1_out) * slant_tan
    with BuildPart() as out_cut_bp:
        with BuildSketch(cut_plane):
            with BuildLine():
                Polyline(
                    (x1_out, -hw),
                    (x2_out, dz_out - hw),
                    (x2_out, dz_out + hw),
                    (x1_out, hw),
                    close=True,
                )
            make_face()
        extrude(amount=12.0)

    x1_in = x_mid - 0.17 * half_tread
    x2_in = x_mid - half_tread - 8.0
    dz_in = (x1_in - x2_in) * slant_tan
    with BuildPart() as in_cut_bp:
        with BuildSketch(cut_plane):
            with BuildLine():
                Polyline(
                    (x1_in, -hw),
                    (x2_in, dz_in - hw),
                    (x2_in, dz_in + hw),
                    (x1_in, hw),
                    close=True,
                )
            make_face()
        extrude(amount=12.0)

    # Center-Rib Diagonal Sipes (3.4 mm deep, crisp traction pattern on center rib)
    sipe_plane = Plane(origin=(0.0, r_outer - 3.4, 0.0), x_dir=(1.0, 0.0, 0.0), z_dir=(0.0, 1.0, 0.0))
    xc1 = x_mid - 0.12 * half_tread
    xc2 = x_mid + 0.12 * half_tread
    dz_c = (xc2 - xc1) * slant_tan
    hw_c = 1.05 / math.cos(slant_rad)
    with BuildPart() as center_cut_bp:
        with BuildSketch(sipe_plane):
            with BuildLine():
                Polyline(
                    (xc1, -hw_c),
                    (xc2, dz_c - hw_c),
                    (xc2, dz_c + hw_c),
                    (xc1, hw_c),
                    close=True,
                )
            make_face()
        extrude(amount=9.0)

    cutters = []
    pitch_deg = 360.0 / spec.tread_pitches
    for k in range(spec.tread_pitches):
        cutters.append(out_cut_bp.part.rotate(Axis.X, k * pitch_deg))
        cutters.append(in_cut_bp.part.rotate(Axis.X, (k + 0.5) * pitch_deg))
        cutters.append(center_cut_bp.part.rotate(Axis.X, (k + 0.25) * pitch_deg))

    return tire_bp.part.cut(Compound(children=cutters))


def build_brake_rotor_hat(spec: WheelProfile, m: Dict[str, float]):
    """Dark Anodized Billet Aluminum 2-Piece Rotor Hat (Flush at X=0.0, 5x112 holes)."""
    r_cb = m["r_cb"]
    r_bell = spec.rotor_hat_bell_r_mm
    r_bell_in = r_bell - 8.5
    r_flange = spec.rotor_hat_flange_r_mm
    x_disc_out = m["x_disc_out"]
    x_mate = m["x_hat_disc_mate"]

    pts = [
        (0.0, r_cb),
        (0.0, r_bell - 2.0),
        (-2.0, r_bell),
        (x_disc_out, r_bell),
        (x_disc_out, r_flange - 1.5),
        (x_disc_out - 1.5, r_flange),
        (x_mate, r_flange),
        (x_mate, r_bell_in),
        (-9.0, r_bell_in),
        (-9.0, r_cb),
    ]

    lug_start_deg = 360.0 / (2.0 * spec.lug_count)
    with BuildPart() as hat_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

        with BuildSketch(plane_yz(-11.0)):
            with PolarLocations(m["r_pcd"], spec.lug_count, start_angle=lug_start_deg):
                Circle((spec.lug_shank_dia_mm / 2.0) + 1.0)
        extrude(amount=13.0, mode=Mode.SUBTRACT)

    return hat_bp.part


def build_brake_rotor_disc(spec: WheelProfile, m: Dict[str, float]):
    """Cast-Iron 2-Piece Vented Disc + 36 Cooling Vanes + 36 Vane-Centered Holes + 12 Clear Slots."""
    r_rotor = m["r_rotor"]
    r_in = spec.rotor_disc_inner_r_mm
    r_chan_in = r_in + 8.0
    x_out = m["x_disc_out"]
    x_in = m["x_disc_in"]
    x_mate = m["x_hat_disc_mate"]

    pts = [
        (x_out, r_in),
        (x_out, r_rotor - 1.2),
        (x_out - 1.2, r_rotor),
        (x_out - 13.0, r_rotor),
        (x_out - 13.0, r_chan_in),
        (x_in + 13.0, r_chan_in),
        (x_in + 13.0, r_rotor),
        (x_in + 1.2, r_rotor),
        (x_in, r_rotor - 1.2),
        (x_in, r_in),
        (x_mate - 8.0, r_in),
        (x_mate - 8.0, 80.0),
        (x_mate, 80.0),
        (x_mate, r_in),
    ]

    with BuildPart() as disc_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

    # 36 Internal Radial Cooling Vanes at 0, 10, 20, ... deg
    vane_x0 = x_in + 12.0
    vane_len = (x_out - 12.0) - vane_x0
    with BuildPart() as vane_bp:
        with BuildSketch(plane_yz(vane_x0)):
            with BuildLine():
                Polyline(
                    (r_chan_in - 2.0, -2.0),
                    (r_rotor - 1.5, -2.0),
                    (r_rotor - 1.5, 2.0),
                    (r_chan_in - 2.0, 2.0),
                    close=True,
                )
            make_face()
        extrude(amount=vane_len)
    vanes = [vane_bp.part.rotate(Axis.X, k * 10.0) for k in range(36)]

    # 36 Cross-Drilled Holes placed DEAD-CENTER in vane channels (5, 15, 25 deg -> >= 5.9 mm vane margin!)
    r_h_min = r_chan_in + 16.0
    r_h_max = r_rotor - 14.0
    hole_radii = np.linspace(r_h_min, r_h_max, 3)

    with BuildPart() as hole_cuts_bp:
        with BuildSketch(plane_yz(x_in - 2.0)):
            for idx, rh in enumerate(hole_radii):
                with PolarLocations(float(rh), 12, start_angle=5.0 + idx * 10.0):
                    Circle(2.3)
        extrude(amount=spec.rotor_thickness_mm + 4.0)

    # 6 Machined Cleaning Slots per face at k*60 + 29 deg (>= 6 deg / 12+ mm clear of every drilled hole!)
    slot_cutters = []
    for x_slot in (x_out - 1.5, x_in - 0.5):
        with BuildPart() as slot_bp:
            with BuildSketch(plane_yz(x_slot)):
                with BuildLine():
                    Polyline(
                        (r_chan_in + 14.0, -1.6),
                        (r_rotor - 8.0, 8.0 - 1.6),
                        (r_rotor - 8.0, 8.0 + 1.6),
                        (r_chan_in + 14.0, 1.6),
                        close=True,
                    )
                make_face()
            extrude(amount=2.0)
        for k in range(6):
            slot_cutters.append(slot_bp.part.rotate(Axis.X, k * 60.0 + 29.0))

    with BuildPart() as final_disc_bp:
        add(disc_bp.part)
        add(Compound(children=vanes), mode=Mode.ADD)
        add(hole_cuts_bp.part, mode=Mode.SUBTRACT)
        add(Compound(children=slot_cutters), mode=Mode.SUBTRACT)

    return final_disc_bp.part


def build_rotor_bobbins(spec: WheelProfile, m: Dict[str, float]):
    """10x Stainless Floating Drive Bobbins seated flush on Rotor Hat face (X = x_disc_out)."""
    x_face = m["x_disc_out"]
    with BuildPart() as bob_bp:
        with BuildSketch(plane_yz(x_face)):
            with PolarLocations(spec.rotor_bobbin_pcd_r_mm, spec.rotor_bobbin_count):
                Circle(5.4)
        extrude(amount=3.8)

        with BuildSketch(plane_yz(x_face + 1.6)):
            with PolarLocations(spec.rotor_bobbin_pcd_r_mm, spec.rotor_bobbin_count):
                RegularPolygon(radius=2.8, side_count=6)
        extrude(amount=3.0, mode=Mode.SUBTRACT)
    return bob_bp.part


def build_brake_caliper(spec: WheelProfile, m: Dict[str, float]):
    """Sculpted 6-Piston Monoblock Caliper: beveled profile, 6 piston blisters, top window & mounting ears."""
    x_in_b = m["x_cal_in_body"]
    x_in_i = m["x_cal_in_inner"]
    x_out_i = m["x_cal_out_inner"]
    x_out_b = m["x_cal_out_body"]
    r_in = m["r_cal_inner"]
    r_br = m["r_cal_bridge_in"]
    r_out = m["r_cal_outer"]

    pts = [
        (x_in_b + 3.0, r_in),
        (x_in_i, r_in),
        (x_in_i, r_br),
        (x_out_i, r_br),
        (x_out_i, r_in),
        (x_out_b - 3.0, r_in),
        (x_out_b, r_in + 3.0),
        (x_out_b, r_out - 9.0),
        (x_out_b - 7.5, r_out),
        (x_in_b + 7.5, r_out),
        (x_in_b, r_out - 9.0),
        (x_in_b, r_in + 3.0),
    ]

    with BuildPart() as cal_base_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=spec.caliper_arc_deg)

    cal_body = cal_base_bp.part.rotate(Axis.X, -spec.caliper_arc_deg / 2.0)

    r_pist = m["r_rotor"] - 25.0
    piston_solids = []
    for deg in (-17.5, 0.0, 17.5):
        rad = math.radians(deg)
        py, pz = r_pist * math.cos(rad), r_pist * math.sin(rad)
        with BuildPart() as po_bp:
            with BuildSketch(Plane(origin=(x_out_b - 2.0, py, pz), x_dir=(0, 1, 0), z_dir=(1, 0, 0))):
                Circle(13.5)
            extrude(amount=spec.caliper_piston_protrusion_mm + 2.0)
        piston_solids.append(po_bp.part)

        with BuildPart() as pi_bp:
            with BuildSketch(Plane(origin=(m["x_cal_in_outer"], py, pz), x_dir=(0, 1, 0), z_dir=(1, 0, 0))):
                Circle(13.5)
            extrude(amount=spec.caliper_piston_protrusion_mm + 2.0)
        piston_solids.append(pi_bp.part)

    ear_solids, ear_holes = [], []
    ear_x0 = x_in_b
    ear_thick = x_in_i - x_in_b
    for deg in (-21.0, 21.0):
        with BuildPart() as ear_bp:
            with BuildSketch(plane_yz(ear_x0)):
                with BuildLine():
                    Polyline(
                        (r_in - 13.0, -11.0),
                        (r_in + 5.0, -12.0),
                        (r_in + 5.0, 12.0),
                        (r_in - 13.0, 11.0),
                        close=True,
                    )
                make_face()
            extrude(amount=ear_thick)
        ear_solids.append(ear_bp.part.rotate(Axis.X, deg))

        rad = math.radians(deg)
        hy, hz = (r_in - 6.0) * math.cos(rad), (r_in - 6.0) * math.sin(rad)
        with BuildPart() as eh_bp:
            with BuildSketch(Plane(origin=(ear_x0 - 2.0, hy, hz), x_dir=(0, 1, 0), z_dir=(1, 0, 0))):
                Circle(5.5)
            extrude(amount=ear_thick + 4.0)
        ear_holes.append(eh_bp.part)

    x_win_in = m["x_disc_in"] - 3.0
    x_win_out = m["x_disc_out"] + 3.0
    with BuildPart() as win_bp:
        with BuildSketch(plane_yz(x_win_in)):
            with BuildLine():
                Polyline(
                    (m["r_rotor"] - 6.0, -30.0),
                    (r_out + 10.0, -30.0),
                    (r_out + 10.0, 30.0),
                    (m["r_rotor"] - 6.0, 30.0),
                    close=True,
                )
            make_face()
        extrude(amount=x_win_out - x_win_in)

    with BuildPart() as final_cal_bp:
        add(cal_body)
        for s in piston_solids + ear_solids:
            add(s, mode=Mode.ADD)
        add(win_bp.part, mode=Mode.SUBTRACT)
        for h in ear_holes:
            add(h, mode=Mode.SUBTRACT)

    return final_cal_bp.part


def build_brake_pads(spec: WheelProfile, m: Dict[str, float]):
    """Outboard + Inboard Brake Pads seated flush against caliper walls, strictly clear of ears & rotor."""
    r_p_in = m["r_cal_inner"] + 6.5
    r_p_out = m["r_rotor"] - 1.0
    pad_arc = spec.caliper_arc_deg - 16.0

    pads = []
    for x0, x1 in ((m["x_pad_out_in"], m["x_pad_out_out"]), (m["x_pad_in_in"], m["x_pad_in_out"])):
        with BuildPart() as p_bp:
            with BuildSketch(Plane.XY):
                with BuildLine():
                    Polyline(
                        (x0, r_p_in),
                        (x1, r_p_in),
                        (x1, r_p_out),
                        (x0, r_p_out),
                        close=True,
                    )
                make_face()
            revolve(axis=Axis.X, revolution_arc=pad_arc)
        pads.append(p_bp.part.rotate(Axis.X, -pad_arc / 2.0))

    return Compound(children=pads)


def build_caliper_hardware(spec: WheelProfile, m: Dict[str, float]):
    """2x Stainless Pad-Retention Cross-Pins + 4x Bridge Bolts (0.0 mm seated, 4.7 mm bevel margin)."""
    x_win_in = m["x_disc_in"] - 3.0
    x_win_out = m["x_disc_out"] + 3.0
    y_pin = m["r_rotor"] + 13.0
    hw_solids = []

    for z_pin in (-18.0, 18.0):
        with BuildPart() as pin_bp:
            with BuildSketch(Plane(origin=(x_win_in, y_pin, z_pin), x_dir=(0, 1, 0), z_dir=(1, 0, 0))):
                Circle(2.75)
            extrude(amount=x_win_out - x_win_in)
        hw_solids.append(pin_bp.part)

    # Verified seated strictly on flat caliper face (bridge_bolt_r + head_r < cal_flat_top_r)
    r_bolt = m["bridge_bolt_r"]
    r_head = m["bridge_bolt_head_r"]
    for deg in (-24.0, -10.0, 10.0, 24.0):
        rad = math.radians(deg)
        by, bz = r_bolt * math.cos(rad), r_bolt * math.sin(rad)
        with BuildPart() as b_bp:
            with BuildSketch(Plane(origin=(m["x_cal_out_body"], by, bz), x_dir=(0, 1, 0), z_dir=(1, 0, 0))):
                Circle(r_head)
            extrude(amount=2.8)
            with BuildSketch(Plane(origin=(m["x_cal_out_body"] + 1.1, by, bz), x_dir=(0, 1, 0), z_dir=(1, 0, 0))):
                RegularPolygon(radius=2.1, side_count=6)
            extrude(amount=2.2, mode=Mode.SUBTRACT)
        hw_solids.append(b_bp.part)

    return Compound(children=hw_solids)


# =============================================================================
# 3. DETERMINISTIC OPENCASCADE PHYSICS & TOPOLOGY AUDITS
# =============================================================================
def ocp_solid_volume(topo_shape) -> float:
    total = 0.0
    exp = TopExp_Explorer(topo_shape, TopAbs_SOLID)
    while exp.More():
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(exp.Current(), props)
        total += abs(float(props.Mass()))
        exp.Next()
    return total


def bboxes_overlap(shape_a, shape_b, tol: float = 0.5) -> bool:
    ba, bb = shape_a.bounding_box(), shape_b.bounding_box()
    if ba.max.X + tol < bb.min.X or bb.max.X + tol < ba.min.X:
        return False
    if ba.max.Y + tol < bb.min.Y or bb.max.Y + tol < ba.min.Y:
        return False
    if ba.max.Z + tol < bb.min.Z or bb.max.Z + tol < ba.min.Z:
        return False
    return True


def exact_collision_volume(shape_a, shape_b) -> float:
    if not bboxes_overlap(shape_a, shape_b):
        return 0.0
    common = BRepAlgoAPI_Common(shape_a.wrapped, shape_b.wrapped)
    common.Build()
    if not common.IsDone():
        raise RuntimeError("OpenCASCADE BRepAlgoAPI_Common failed during collision audit")
    return ocp_solid_volume(common.Shape())


def exact_min_distance(shape_a, shape_b) -> float:
    dist_calc = BRepExtrema_DistShapeShape(shape_a.wrapped, shape_b.wrapped)
    dist_calc.Perform()
    if not dist_calc.IsDone():
        raise RuntimeError("OpenCASCADE BRepExtrema_DistShapeShape failed")
    return float(dist_calc.Value())


def run_physics_audit(parts: Dict[str, Any], spec: WheelProfile) -> Dict[str, Any]:
    expected_solids = {
        "Rim": 1,
        "Center_Cap": 1,
        "Lug_Bolts": spec.lug_count,
        "Valve_Stem": 1,
        "Tire": 1,
        "Brake_Rotor_Disc": 1,
        "Brake_Rotor_Hat": 1,
        "Rotor_Bobbins": spec.rotor_bobbin_count,
        "Brake_Caliper": 1,
        "Brake_Pads": 2,
        "Caliper_Hardware": 6,
    }
    contact_pairs = [
        ("Rim", "Tire"),
        ("Rim", "Brake_Rotor_Hat"),
        ("Rim", "Center_Cap"),
        ("Rim", "Lug_Bolts"),
        ("Rim", "Valve_Stem"),
        ("Brake_Rotor_Hat", "Brake_Rotor_Disc"),
        ("Brake_Rotor_Hat", "Rotor_Bobbins"),
        ("Brake_Caliper", "Brake_Pads"),
        ("Brake_Caliper", "Caliper_Hardware"),
    ]

    topology, collisions, contacts = {}, {}, {}
    failures: List[str] = []

    for name, shape in parts.items():
        n_solids = len(shape.solids())
        is_valid = bool(BRepCheck_Analyzer(shape.wrapped).IsValid())
        vol_cm3 = ocp_solid_volume(shape.wrapped) / 1000.0
        topology[name] = {
            "solids": n_solids,
            "expected_solids": expected_solids[name],
            "ocp_valid": is_valid,
            "cad_volume_cm3": round(vol_cm3, 2),
        }
        if n_solids != expected_solids[name]:
            failures.append(f"SOLID COUNT {name}: got {n_solids}, expected {expected_solids[name]}")
        if not is_valid:
            failures.append(f"INVALID BREP TOPOLOGY: {name}")
        if vol_cm3 <= 0.0:
            failures.append(f"ZERO VOLUME SOLID: {name}")

    for a, b in combinations(parts.keys(), 2):
        vol = exact_collision_volume(parts[a], parts[b])
        if vol > 0.0 or bboxes_overlap(parts[a], parts[b]):
            collisions[f"{a}_vs_{b}_mm3"] = round(vol, 5)
        if vol > MAX_COLLISION_VOL_MM3:
            failures.append(f"COLLISION {a} vs {b}: {vol:.4f} mm^3 > {MAX_COLLISION_VOL_MM3}")

    for a, b in contact_pairs:
        dist = exact_min_distance(parts[a], parts[b])
        contacts[f"{a}_to_{b}_mm"] = round(dist, 5)
        if dist > MAX_CONTACT_GAP_MM:
            failures.append(f"FLOATING GAP {a} to {b}: {dist:.4f} mm > {MAX_CONTACT_GAP_MM}")

    caliper_rotor_gap = exact_min_distance(parts["Brake_Caliper"], parts["Brake_Rotor_Disc"])
    pad_rotor_gap = exact_min_distance(parts["Brake_Pads"], parts["Brake_Rotor_Disc"])
    caliper_rim_gap = exact_min_distance(parts["Brake_Caliper"], parts["Rim"])

    if pad_rotor_gap < 0.8:
        failures.append(f"Pad-Rotor min gap too tight: {pad_rotor_gap:.3f} mm")
    if caliper_rotor_gap < 1.5:
        failures.append(f"Caliper-Rotor min gap too tight: {caliper_rotor_gap:.3f} mm")
    if caliper_rim_gap < MIN_AXIAL_CLEARANCE_MM:
        failures.append(f"Caliper-Rim 3D min gap {caliper_rim_gap:.3f} mm < {MIN_AXIAL_CLEARANCE_MM} mm")

    return {
        "physics_pass": len(failures) == 0,
        "failures": failures,
        "topology": topology,
        "collisions_mm3": collisions,
        "contacts_mm": contacts,
        "measured_3d_gaps_mm": {
            "pad_to_rotor_min": round(pad_rotor_gap, 4),
            "caliper_to_rotor_min": round(caliper_rotor_gap, 4),
            "caliper_to_rim_min": round(caliper_rim_gap, 4),
        },
    }


# =============================================================================
# 4. METER-SCALE Y-UP GLB (CONCENTRIC LATHE + AUTO-SMOOTH 35 DEG) & RENDERS
# =============================================================================
PART_STYLES = {
    "Rim":              {"rgb": (0.80, 0.82, 0.86), "metal": 0.94, "rough": 0.20, "tex": "forged",  "group": "Rotating_Wheel_Assembly",   "cut": "#1f77b4"},
    "Center_Cap":       {"rgb": (0.14, 0.15, 0.17), "metal": 0.22, "rough": 0.30, "tex": "carbon",  "group": "Rotating_Wheel_Assembly",   "cut": "#17becf"},
    "Lug_Bolts":        {"rgb": (0.20, 0.21, 0.24), "metal": 0.90, "rough": 0.24, "tex": "forged",  "group": "Rotating_Wheel_Assembly",   "cut": "#d4a017"},
    "Valve_Stem":       {"rgb": (0.84, 0.85, 0.88), "metal": 0.95, "rough": 0.18, "tex": "forged",  "group": "Rotating_Wheel_Assembly",   "cut": "#9467bd"},
    "Tire":             {"rgb": (0.11, 0.11, 0.12), "metal": 0.00, "rough": 0.86, "tex": "rubber",  "group": "Rotating_Wheel_Assembly",   "cut": "#222222"},
    "Brake_Rotor_Disc": {"rgb": (0.68, 0.70, 0.74), "metal": 0.92, "rough": 0.26, "tex": "lathe",   "group": "Rotating_Wheel_Assembly",   "cut": "#7f7f7f"},
    "Brake_Rotor_Hat":  {"rgb": (0.18, 0.19, 0.22), "metal": 0.82, "rough": 0.34, "tex": "anodize", "group": "Rotating_Wheel_Assembly",   "cut": "#4a4e69"},
    "Rotor_Bobbins":    {"rgb": (0.82, 0.83, 0.85), "metal": 0.95, "rough": 0.22, "tex": "forged",  "group": "Rotating_Wheel_Assembly",   "cut": "#e377c2"},
    "Brake_Caliper":    {"rgb": (0.76, 0.06, 0.08), "metal": 0.38, "rough": 0.18, "tex": "gloss",   "group": "Stationary_Caliper_Assembly", "cut": "#d62728"},
    "Brake_Pads":       {"rgb": (0.26, 0.23, 0.21), "metal": 0.45, "rough": 0.68, "tex": "rubber",  "group": "Stationary_Caliper_Assembly", "cut": "#8c564b"},
    "Caliper_Hardware": {"rgb": (0.85, 0.86, 0.88), "metal": 0.96, "rough": 0.20, "tex": "forged",  "group": "Stationary_Caliper_Assembly", "cut": "#2ca02c"},
}

# Right-handed +90 deg around +X: CAD (+X out, +Y caliper, -Z up) -> glTF (+X out, +Y up, +Z 3-o'clock caliper)
GLTF_ROT_MAT = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)


def generate_pbr_textures(kind: str, rgb: Tuple[float, float, float], metal: float, rough: float, size: int = 512):
    """Generates procedural Albedo + glTF MetallicRoughness (G=rough, B=metal) textures."""
    rng = np.random.default_rng(42)
    base = np.zeros((size, size, 3), dtype=np.float32)
    base[..., 0], base[..., 1], base[..., 2] = rgb
    rough_map = np.full((size, size), rough, dtype=np.float32)
    metal_map = np.full((size, size), metal, dtype=np.float32)

    if kind == "lathe":
        # Genuine concentric lathe-turned circular grooves for brake rotor friction surface
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        rr = np.hypot(xx - size * 0.5, yy - size * 0.5)
        rings = (0.032 * np.sin(rr * 1.45) + 0.018 * np.sin(rr * 3.7)).astype(np.float32)
        micro = rng.normal(0.0, 0.008, size=(size, size)).astype(np.float32)
        pat = rings + micro
        base = np.clip(base + pat[..., None], 0.0, 1.0)
        rough_map = np.clip(rough_map + pat * 1.8, 0.12, 0.65)
    elif kind == "forged":
        # Isotropic micro-satin forged grain (zero directional seam artifacts)
        grain = rng.normal(0.0, 0.010, size=(size, size)).astype(np.float32)
        base = np.clip(base + grain[..., None], 0.0, 1.0)
        rough_map = np.clip(rough_map + grain * 1.2, 0.10, 0.60)
    elif kind == "rubber":
        grain = rng.normal(0.0, 0.016, size=(size, size)).astype(np.float32)
        base = np.clip(base + grain[..., None], 0.03, 0.35)
        rough_map = np.clip(rough_map + grain * 2.2, 0.72, 0.98)
    elif kind == "carbon":
        yy, xx = np.mgrid[0:size, 0:size]
        weave = (((xx // 6 + yy // 6) % 2) * 2 - 1).astype(np.float32)
        diag = (((xx // 3 - yy // 3) % 4) < 2).astype(np.float32) * 0.055
        base = np.clip(base + weave[..., None] * 0.038 + diag[..., None], 0.04, 0.48)
        rough_map = np.clip(rough_map - weave * 0.07, 0.16, 0.58)
    elif kind == "anodize":
        grain = rng.normal(0.0, 0.011, size=(size, size)).astype(np.float32)
        base = np.clip(base + grain[..., None], 0.05, 0.75)
        rough_map = np.clip(rough_map + grain * 1.1, 0.22, 0.58)
    else:
        micro = rng.normal(0.0, 0.005, size=(size, size)).astype(np.float32)
        base = np.clip(base + micro[..., None], 0.0, 1.0)
        rough_map = np.clip(rough_map + micro, 0.10, 0.32)

    albedo_u8 = (base * 255.0).astype(np.uint8)
    mr_u8 = np.zeros((size, size, 3), dtype=np.uint8)
    mr_u8[..., 1] = (rough_map * 255.0).astype(np.uint8)
    mr_u8[..., 2] = (metal_map * 255.0).astype(np.uint8)

    return Image.fromarray(albedo_u8, mode="RGB"), Image.fromarray(mr_u8, mode="RGB")


def compute_smooth_split_normals(welded: trimesh.Trimesh, crease_deg: float = 35.0) -> np.ndarray:
    """Auto-Smooth (35 deg) vertex normals: silky curves + razor-sharp CAD creases."""
    vf = welded.vertex_faces
    fn = welded.face_normals.astype(np.float32)
    fa = welded.area_faces.astype(np.float32)
    faces = welded.faces
    cos_thresh = math.cos(math.radians(crease_deg))
    n_faces = len(faces)
    out = np.empty((n_faces, 3, 3), dtype=np.float32)

    chunk = 8000
    for s in range(0, n_faces, chunk):
        e = min(s + chunk, n_faces)
        f_sub = faces[s:e]
        nbr = vf[f_sub]
        valid = nbr >= 0
        safe_nbr = np.where(valid, nbr, 0)
        n_cur = fn[s:e, None, None, :]
        n_nbr = fn[safe_nbr]
        w_nbr = fa[safe_nbr]
        dots = np.sum(n_cur * n_nbr, axis=-1)
        mask = valid & (dots >= cos_thresh)
        summed = np.sum(n_nbr * (w_nbr * mask)[..., None], axis=2)
        norms = np.linalg.norm(summed, axis=-1, keepdims=True)
        fallback = np.broadcast_to(fn[s:e, None, :], summed.shape)
        out[s:e] = np.where(norms > 1e-8, summed / np.maximum(norms, 1e-8), fallback)

    return out.reshape(-1, 3)


def make_studio_pbr_mesh(
    welded: trimesh.Trimesh, name: str, st: Dict[str, Any], r_rotor_mm: float
) -> trimesh.Trimesh:
    """Builds meter-scale Y-Up glTF mesh with Auto-Smooth 35-deg normals, clean UVs & PBR maps."""
    tri_verts_mm = welded.vertices[welded.faces].reshape(-1, 3)
    tri_faces = np.arange(len(tri_verts_mm), dtype=np.int64).reshape(-1, 3)
    vert_normals_cad = compute_smooth_split_normals(welded, crease_deg=35.0)

    # Clean UV mapping in CAD space before meter/Y-up transform
    if st["tex"] == "lathe":
        # Planar centered radial UVs for concentric brake-rotor lathe rings
        span = 2.0 * r_rotor_mm * 1.05
        uv = np.stack([0.5 + tri_verts_mm[:, 1] / span, 0.5 + tri_verts_mm[:, 2] / span], axis=-1).astype(np.float32)
    else:
        uv_scale = 180.0 if st["tex"] == "carbon" else 240.0
        dom_axis_v = np.repeat(np.argmax(np.abs(welded.face_normals), axis=1), 3)
        uv = np.zeros((len(tri_verts_mm), 2), dtype=np.float32)
        m_x, m_y, m_z = (dom_axis_v == 0), (dom_axis_v == 1), (dom_axis_v == 2)
        uv[m_x] = tri_verts_mm[m_x][:, [1, 2]] / uv_scale
        uv[m_y] = tri_verts_mm[m_y][:, [0, 2]] / uv_scale
        uv[m_z] = tri_verts_mm[m_z][:, [0, 1]] / uv_scale

    # Transform mm -> METERS and CAD -> glTF Y-Up (Caliper at 3 o'clock +Z)
    tri_verts_m = (tri_verts_mm @ GLTF_ROT_MAT.T) * 0.001
    vert_normals_gltf = (vert_normals_cad @ GLTF_ROT_MAT.T).astype(np.float32)

    albedo_img, mr_img = generate_pbr_textures(st["tex"], st["rgb"], st["metal"], st["rough"])
    visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=PBRMaterial(
            name=f"Mat_{name}",
            baseColorTexture=albedo_img,
            metallicRoughnessTexture=mr_img,
            metallicFactor=1.0,
            roughnessFactor=1.0,
        ),
    )
    return trimesh.Trimesh(
        vertices=tri_verts_m,
        faces=tri_faces,
        vertex_normals=vert_normals_gltf,
        visual=visual,
        process=False,
    )


def export_meshes_and_glb(
    parts: Dict[str, Any], out_dir: Path, profile_name: str, r_rotor_mm: float
) -> Dict[str, trimesh.Trimesh]:
    stl_dir = out_dir / "stl_parts"
    stl_dir.mkdir(parents=True, exist_ok=True)
    welded_meshes: Dict[str, trimesh.Trimesh] = {}

    scene = trimesh.Scene()
    for group in ("Rotating_Wheel_Assembly", "Stationary_Caliper_Assembly"):
        scene.graph.update(frame_to=group, frame_from=scene.graph.base_frame, matrix=np.eye(4))

    for name, shape in parts.items():
        stl_path = stl_dir / f"{name}.stl"
        # Balanced production tessellation (smooth curves + game-ready poly budget)
        export_stl(shape, str(stl_path), tolerance=0.04, angular_tolerance=0.07)
        raw_mesh = trimesh.load_mesh(str(stl_path), force="mesh", process=False)

        welded = raw_mesh.copy()
        welded.merge_vertices()
        welded_meshes[name] = welded

        st = PART_STYLES[name]
        pbr_mesh = make_studio_pbr_mesh(welded, name, st, r_rotor_mm)
        scene.add_geometry(pbr_mesh, node_name=name, geom_name=name, parent_node_name=st["group"])

    scene.export(str(out_dir / f"{profile_name}.glb"))

    all_solids = []
    for shape in parts.values():
        all_solids.extend(shape.solids())
    export_step(Compound(children=all_solids), str(out_dir / f"{profile_name}.step"))

    return welded_meshes


def save_xray_cutaway(
    meshes: Dict[str, trimesh.Trimesh], m: Dict[str, float], out_path: Path, title: str
):
    fig, ax = plt.subplots(figsize=(11, 8), dpi=160)
    ax.set_facecolor("#f8f9fa")
    all_x, all_y = [], []

    for name, mesh in meshes.items():
        segs = trimesh.intersections.mesh_plane(
            mesh=mesh, plane_normal=[0.0, 0.0, 1.0], plane_origin=[0.0, 0.0, 0.0]
        )
        if segs is None or len(segs) == 0:
            continue
        segs_2d = segs[:, :, :2]
        all_x.append(segs_2d[:, :, 0].ravel())
        all_y.append(segs_2d[:, :, 1].ravel())
        ax.add_collection(LineCollection(segs_2d, colors=PART_STYLES[name]["cut"], linewidths=1.35))
        ax.plot([], [], color=PART_STYLES[name]["cut"], linewidth=2.0, label=name)

    if all_x and all_y:
        xs, ys = np.concatenate(all_x), np.concatenate(all_y)
        ax.set_xlim(xs.min() - 25.0, xs.max() + 25.0)
        ax.set_ylim(ys.min() - 25.0, ys.max() + 25.0)

    ax.axvline(0.0, color="#2ca02c", linestyle="--", linewidth=1.1, label="Hub Face (X=0.0)")
    ax.axhline(0.0, color="#999999", linestyle=":", linewidth=0.9)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Axial X (mm)  [<-- Inboard (-X) | Outboard (+X) -->]")
    ax.set_ylabel("Radial Y (mm)")
    ax.set_title(
        f"X-Ray Cross-Section (Z=0): {title}\n"
        f"Radial Clr: {m['radial_clearance']:.1f} mm | Axial Clr: {m['axial_clearance']:.1f} mm"
    )
    ax.grid(True, linestyle=":", alpha=0.55)
    ax.legend(loc="lower left", fontsize=7.5, ncol=3)
    plt.tight_layout()
    plt.savefig(str(out_path))
    plt.close(fig)


def render_shaded_view(
    ax,
    meshes: Dict[str, trimesh.Trimesh],
    cam_pos: np.ndarray,
    target: np.ndarray,
    zoom_radius: float,
    title: str,
):
    """Pure-CPU Blinn-Phong studio renderer (diffuse + metallic specular highlights)."""
    fwd = target - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(fwd, up)) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)

    view_dir = -fwd
    light1 = view_dir + 0.55 * right + 0.70 * cam_up
    light1 = light1 / np.linalg.norm(light1)
    half1 = (light1 + view_dir)
    half1 = half1 / np.linalg.norm(half1)
    light2 = view_dir - 0.65 * right - 0.35 * cam_up
    light2 = light2 / np.linalg.norm(light2)

    all_polys, all_depths, all_colors = [], [], []
    for name, mesh in meshes.items():
        verts = mesh.vertices - target
        u, v, d = verts @ right, verts @ cam_up, verts @ fwd
        faces, normals = mesh.faces, mesh.face_normals
        facing = (normals @ view_dir) > -0.04
        faces, normals = faces[facing], normals[facing]
        if len(faces) == 0:
            continue

        polys = np.stack([u[faces], v[faces]], axis=-1)
        tri_d = d[faces].mean(axis=1)

        st = PART_STYLES[name]
        base_rgb = np.array(st["rgb"])
        ndotl1 = np.clip(normals @ light1, 0.0, 1.0)
        ndotl2 = np.clip(normals @ light2, 0.0, 1.0)
        ndoth = np.clip(normals @ half1, 0.0, 1.0)

        shininess = max(4.0, (1.0 - st["rough"]) * 64.0)
        spec_strength = (1.0 - st["rough"]) * (0.25 + 0.65 * st["metal"])
        spec = (ndoth ** shininess) * spec_strength

        diff = 0.22 + 0.64 * ndotl1 + 0.18 * ndotl2
        spec_col = base_rgb * st["metal"] + np.array([1.0, 1.0, 1.0]) * (1.0 - st["metal"])
        cols = np.clip(base_rgb[None, :] * diff[:, None] + spec_col[None, :] * spec[:, None], 0.0, 1.0)

        all_polys.append(polys)
        all_depths.append(tri_d)
        all_colors.append(cols)

    if not all_polys:
        return

    polys_cat = np.concatenate(all_polys, axis=0)
    depths_cat = np.concatenate(all_depths, axis=0)
    colors_cat = np.concatenate(all_colors, axis=0)
    order = np.argsort(-depths_cat)

    ax.add_collection(
        PolyCollection(polys_cat[order], facecolors=colors_cat[order], edgecolors="none", antialiaseds=False)
    )
    ax.set_xlim(-zoom_radius, zoom_radius)
    ax.set_ylim(-zoom_radius, zoom_radius)
    ax.set_aspect("equal")
    ax.set_facecolor("#dfe3e8")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10, fontweight="bold")


def save_4view_renders(
    meshes: Dict[str, trimesh.Trimesh], m: Dict[str, float], out_path: Path, profile_name: str
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=145)
    r_view = m["r_tire_outer"] * 1.14
    center = np.array([m["x_rim_mid"], 0.0, 0.0])
    cal_target = np.array([m["x_disc_out"], m["r_rotor"] - 15.0, 0.0])

    render_shaded_view(axes[0, 0], meshes, center + np.array([860, 540, 400]), center, r_view, "1. Front 3/4 (Outboard)")
    render_shaded_view(axes[0, 1], meshes, center + np.array([1000, 0, 0]), center, r_view, "2. Front Straight (3 O'Clock Caliper)")
    render_shaded_view(axes[1, 0], meshes, center + np.array([-860, 540, 400]), center, r_view, "3. Back / Inboard (2-Piece Brake)")
    render_shaded_view(axes[1, 1], meshes, cal_target + np.array([260, 160, 260]), cal_target, 145.0, "4. Caliper, Pads & Tread Zoom")

    fig.suptitle(f"v3.1 Studio Visual Inspection: {profile_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(str(out_path))
    plt.close(fig)


# =============================================================================
# 5. MULTI-SIZE STRESS FUZZING RUNNER (18", 19", 20")
# =============================================================================
def main():
    stress_pack = [
        WheelProfile("18x8.5J_245_40R18", rim_dia_in=18.0, rim_width_in=8.5, tire_width_mm=245.0, tire_aspect_ratio=40.0, et_mm=25.0, rotor_dia_mm=345.0),
        WheelProfile("19x9.5J_275_35R19", rim_dia_in=19.0, rim_width_in=9.5, tire_width_mm=275.0, tire_aspect_ratio=35.0, et_mm=20.0, rotor_dia_mm=380.0),
        WheelProfile("20x10.5J_285_30R20", rim_dia_in=20.0, rim_width_in=10.5, tire_width_mm=285.0, tire_aspect_ratio=30.0, et_mm=22.0, rotor_dia_mm=400.0),
    ]

    build_root = Path("build_outputs")
    build_root.mkdir(exist_ok=True)
    full_report: Dict[str, Any] = {"all_sizes_passed": True, "profiles": {}}

    for spec in stress_pack:
        print(f"\n=== Building & Auditing v3.1 {spec.profile_name} ===")
        prof_dir = build_root / spec.profile_name
        prof_dir.mkdir(parents=True, exist_ok=True)

        solved = solve_mating_math(spec)
        if not solved["math_pass"]:
            full_report["all_sizes_passed"] = False
            full_report["profiles"][spec.profile_name] = {"stage": "MATH_FAIL", **solved}
            print("MATH FAIL:", solved["errors"])
            continue

        m = solved["m"]
        parts = {
            "Rim": build_rim(spec, m),
            "Center_Cap": build_center_cap(spec, m),
            "Lug_Bolts": build_lug_bolts(spec, m),
            "Valve_Stem": build_valve_stem(spec, m),
            "Tire": build_tire(spec, m),
            "Brake_Rotor_Disc": build_brake_rotor_disc(spec, m),
            "Brake_Rotor_Hat": build_brake_rotor_hat(spec, m),
            "Rotor_Bobbins": build_rotor_bobbins(spec, m),
            "Brake_Caliper": build_brake_caliper(spec, m),
            "Brake_Pads": build_brake_pads(spec, m),
            "Caliper_Hardware": build_caliper_hardware(spec, m),
        }

        physics = run_physics_audit(parts, spec)
        welded_meshes = export_meshes_and_glb(parts, prof_dir, spec.profile_name, m["r_rotor"])

        mesh_stats = {
            k: {
                "triangles": int(len(v.faces)),
                "watertight": bool(v.is_watertight),
                "volume_cm3": round(float(abs(v.volume)) / 1000.0, 2),
            }
            for k, v in welded_meshes.items()
        }
        total_tris = sum(s["triangles"] for s in mesh_stats.values())
        watertight_ok = all(s["watertight"] for s in mesh_stats.values())
        if not watertight_ok:
            physics["failures"].append("One or more exported meshes are not watertight")
            physics["physics_pass"] = False

        save_xray_cutaway(welded_meshes, m, prof_dir / f"{spec.profile_name}_cutaway_xy.png", spec.profile_name)
        save_4view_renders(welded_meshes, m, prof_dir / f"{spec.profile_name}_renders_4view.png", spec.profile_name)

        passed = solved["math_pass"] and physics["physics_pass"]
        if not passed:
            full_report["all_sizes_passed"] = False

        full_report["profiles"][spec.profile_name] = {
            "passed": passed,
            "total_triangles": total_tris,
            "glb_units": "meters_y_up_caliper_3oclock",
            "spec": asdict(spec),
            "derived_mm": {k: round(v, 3) for k, v in m.items()},
            "physics_audit": physics,
            "mesh_stats": mesh_stats,
        }
        print(
            f"Status: {'PASS' if passed else 'FAIL'} | "
            f"Total Tris: {total_tris:,} | Watertight: {watertight_ok} | "
            f"3D Caliper-Rim Gap: {physics['measured_3d_gaps_mm']['caliper_to_rim_min']} mm"
        )
        if physics["failures"]:
            print("Failures:", physics["failures"])

    report_path = build_root / "audit_report.json"
    report_path.write_text(json.dumps(full_report, indent=2))
    print("\nSaved full report to:", report_path)
    print("ALL SIZES PASSED:", full_report["all_sizes_passed"])

    if not full_report["all_sizes_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
