"""
Zero-Guess Parametric Wheel + Tire + Brake Kit Generator (Generator 1 - Audited v2)
Coordinate System:
  Origin (0, 0, 0) = Wheel Hub Mounting Face Center
  +X = Outboard (spokes side) | -X = Inboard (brake/suspension side)
  Y-Z Plane = Radial plane (Caliper & Spoke 0 centered on +Y, Z=0 for Z=0 X-Ray Cutaway)
"""

from dataclasses import dataclass, asdict
from itertools import combinations
from pathlib import Path
import json
import math
import sys
from typing import Dict, Any, List

import numpy as np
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
    Rectangle,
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
MAX_COLLISION_VOL_MM3 = 0.05        # GATE: Strict 0.0 mm^3 tolerance for BRep noise
MAX_CONTACT_GAP_MM = 0.05           # GATE: Strict 0.0 mm mated contact tolerance


@dataclass
class WheelProfile:
    profile_name: str
    # DATASHEET: Standard Tire & Rim Sizing
    rim_dia_in: float
    rim_width_in: float
    tire_width_mm: float
    tire_aspect_ratio: float
    # DATASHEET / LOCKED BASELINE: OEM 5x112 Sports Coupe Architecture
    et_mm: float                        # Positive offset shifts rim centerline inboard (-X)
    pcd_mm: float = 112.0               # DATASHEET: 5x112 bolt circle
    lug_count: int = 5                  # DATASHEET: 5-lug pattern
    center_bore_mm: float = 66.6        # DATASHEET: 66.6 mm hub-centric bore
    lug_shank_dia_mm: float = 14.0      # DATASHEET: M14 lug bolt
    lug_head_dia_mm: float = 23.6       # BASELINE: Socket lug head inside 26 mm bore
    lug_bore_dia_mm: float = 26.0       # BASELINE: Socket clearance bore
    # LOCKED STRUCTURAL PARAMETERS (All mating coords derived algebraically)
    flange_thickness_mm: float = 6.0
    barrel_wall_mm: float = 12.0        # Leaves 8.0 mm wall even under 4.0 mm drop well
    drop_well_depth_mm: float = 4.0
    hub_outer_radius_mm: float = 78.0
    hub_pad_thickness_mm: float = 26.0
    lug_seat_x_mm: float = 10.0
    spoke_back_hub_mm: float = 14.0
    spoke_depth_mm: float = 12.0
    spoke_stem_width_mm: float = 26.0
    spoke_branch_width_mm: float = 15.0
    spoke_rim_embed_mm: float = 2.5     # Embedded safely inside 12 mm bead-seat barrel wall
    # LOCKED BRAKE PARAMETERS
    rotor_dia_mm: float = 380.0
    rotor_thickness_mm: float = 36.0
    rotor_total_height_mm: float = 64.0
    rotor_hat_radius_mm: float = 77.0
    caliper_radial_overhang_mm: float = 22.0
    caliper_outboard_overhang_mm: float = 36.0
    caliper_inboard_wall_mm: float = 32.0
    caliper_pad_gap_mm: float = 1.5
    caliper_bridge_gap_mm: float = 3.0
    caliper_arc_deg: float = 64.0


def solve_mating_math(spec: WheelProfile) -> Dict[str, Any]:
    """Derives every coordinate algebraically from X=0 hub face and runs math gates."""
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

    # Hub & Spoke Mating Chain
    r_cb = spec.center_bore_mm / 2.0
    r_pcd = spec.pcd_mm / 2.0
    x_hub_in = 0.0
    x_hub_out = spec.hub_pad_thickness_mm
    x_spoke_center_hub = spec.spoke_back_hub_mm + (spec.spoke_depth_mm / 2.0)
    # Anchor spoke tip strictly under the thick flat bead seat (9 mm inboard of x_bead_out)
    x_spoke_center_rim = x_bead_out - 9.0

    r_spoke_start = spec.hub_outer_radius_mm - 5.0
    r_spoke_end = r_barrel_in + spec.spoke_rim_embed_mm
    spoke_tilt_rad = math.atan2(x_spoke_center_rim - x_spoke_center_hub, r_spoke_end - r_spoke_start)
    half_d = spec.spoke_depth_mm / 2.0

    spoke_tip_max_r = r_spoke_end + half_d * math.sin(abs(spoke_tilt_rad))
    spoke_tip_max_x = x_spoke_center_rim + half_d * math.cos(spoke_tilt_rad)
    spoke_tip_min_x = x_spoke_center_rim - half_d * math.cos(spoke_tilt_rad)
    spoke_hub_max_x = x_spoke_center_hub + half_d * math.cos(spoke_tilt_rad)
    spoke_hub_min_r = r_spoke_start - half_d * math.sin(abs(spoke_tilt_rad))

    # Rotor & Caliper Mating Chain (Flush at X = 0.0)
    x_hat_out = 0.0
    x_disc_in = x_hat_out - spec.rotor_total_height_mm
    x_disc_out = x_disc_in + spec.rotor_thickness_mm
    r_rotor = spec.rotor_dia_mm / 2.0

    r_cal_inner = r_rotor - 52.0
    r_cal_bridge_in = r_rotor + spec.caliper_bridge_gap_mm
    r_cal_outer = r_rotor + spec.caliper_radial_overhang_mm
    x_cal_out_inner = x_disc_out + spec.caliper_pad_gap_mm
    x_cal_out_outer = x_disc_out + spec.caliper_outboard_overhang_mm
    x_cal_in_inner = x_disc_in - spec.caliper_pad_gap_mm
    x_cal_in_outer = x_disc_in - spec.caliper_inboard_wall_mm

    # Deterministic Clearance & Envelope Gates
    radial_clearance = r_barrel_in - r_cal_outer
    axial_clearance = min(spec.spoke_back_hub_mm, spoke_tip_min_x) - x_cal_out_outer
    caliper_hat_clearance = r_cal_inner - spec.rotor_hat_radius_mm
    half_tire_w = spec.tire_width_mm / 2.0
    flange_half_span = (w_rim / 2.0) + spec.flange_thickness_mm
    lug_bore_outer_r = r_pcd + (spec.lug_bore_dia_mm / 2.0)
    lug_bore_inner_r = r_pcd - (spec.lug_bore_dia_mm / 2.0)
    cap_lip_r = r_cb + 4.0

    errors: List[str] = []
    if radial_clearance < MIN_RADIAL_CLEARANCE_MM:
        errors.append(f"Radial clearance {radial_clearance:.2f} mm < {MIN_RADIAL_CLEARANCE_MM} mm")
    if axial_clearance < MIN_AXIAL_CLEARANCE_MM:
        errors.append(f"Axial clearance {axial_clearance:.2f} mm < {MIN_AXIAL_CLEARANCE_MM} mm")
    if caliper_hat_clearance < 10.0:
        errors.append(f"Caliper-to-hat clearance {caliper_hat_clearance:.2f} mm < 10.0 mm")
    if spoke_tip_max_r >= r_well_outer - 1.5:
        errors.append(f"Spoke tip max R {spoke_tip_max_r:.2f} approaches/exceeds barrel outer wall {r_well_outer:.2f}")
    if spoke_tip_max_x >= x_bead_out - 1.0:
        errors.append(f"Spoke tip max X {spoke_tip_max_x:.2f} violates outboard bead plane {x_bead_out:.2f}")
    if spoke_tip_min_x <= x_well_out + 1.0:
        errors.append(f"Spoke tip min X {spoke_tip_min_x:.2f} enters drop-well transition {x_well_out:.2f}")
    if spoke_hub_max_x >= x_hub_out:
        errors.append(f"Spoke hub face {spoke_hub_max_x:.2f} exceeds hub pad {x_hub_out:.2f}")
    if spoke_hub_min_r <= lug_bore_outer_r + 1.0:
        errors.append(f"Spoke hub root {spoke_hub_min_r:.2f} invades lug bore {lug_bore_outer_r:.2f}")
    if cap_lip_r >= lug_bore_inner_r - 2.0:
        errors.append(f"Center cap lip {cap_lip_r:.2f} invades lug bore {lug_bore_inner_r:.2f}")
    if half_tire_w <= flange_half_span:
        errors.append(f"Tire half-width {half_tire_w:.2f} <= rim outer half-span {flange_half_span:.2f}")
    if x_cal_in_outer <= x_in_lip:
        errors.append(f"Caliper inboard face {x_cal_in_outer:.2f} protrudes past rim inboard lip {x_in_lip:.2f}")
    if x_well_out - 12.0 <= x_well_in + 12.0:
        errors.append("Rim width too narrow for drop-well transition")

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
            "x_hat_out": x_hat_out,
            "x_disc_in": x_disc_in,
            "x_disc_out": x_disc_out,
            "r_rotor": r_rotor,
            "r_cal_inner": r_cal_inner,
            "r_cal_bridge_in": r_cal_bridge_in,
            "r_cal_outer": r_cal_outer,
            "x_cal_out_inner": x_cal_out_inner,
            "x_cal_out_outer": x_cal_out_outer,
            "x_cal_in_inner": x_cal_in_inner,
            "x_cal_in_outer": x_cal_in_outer,
            "radial_clearance": radial_clearance,
            "axial_clearance": axial_clearance,
            "caliper_hat_clearance": caliper_hat_clearance,
        },
    }


# =============================================================================
# 2. CONSTRAINT-FIRST CAD GEOMETRY BUILDERS (NO NESTED BuildPart CONTEXTS)
# =============================================================================
def plane_yz(x_pos: float) -> Plane:
    """Right-handed YZ plane at world X=x_pos (x_dir=+Y, y_dir=+Z, normal z_dir=+X)."""
    return Plane(origin=(x_pos, 0.0, 0.0), x_dir=(0.0, 1.0, 0.0), z_dir=(1.0, 0.0, 0.0))


def make_tapered_bar(p0: Vector, p1: Vector, w0: float, d0: float, w1: float, d1: float):
    """Twist-free watertight tapered spoke bar between P0 and P1."""
    u = (p1 - p0).normalized()
    ref = Vector(1.0, 0.0, 0.0)
    if abs(u.dot(ref)) > 0.99:
        ref = Vector(0.0, 1.0, 0.0)
    v = u.cross(ref).normalized()
    plane0 = Plane(origin=p0, x_dir=v, z_dir=u)
    plane1 = Plane(origin=p1, x_dir=v, z_dir=u)
    with BuildPart() as bar:
        with BuildSketch(plane0):
            Rectangle(w0, d0)
        with BuildSketch(plane1):
            Rectangle(w1, d1)
        loft(ruled=True)
    return bar.part


def build_rim(spec: WheelProfile, m: Dict[str, float]):
    """Builds 1 single continuous watertight Split-5-Y-Spoke forged alloy rim."""
    barrel_pts = [
        (m["x_in_lip"], m["r_barrel_in"]),
        (m["x_out_lip"], m["r_barrel_in"]),
        (m["x_out_lip"], m["r_flange"]),
        (m["x_bead_out"], m["r_flange"]),
        (m["x_bead_out"], m["r_bead"]),
        (m["x_well_out"], m["r_bead"]),
        (m["x_well_out"] - 6.0, m["r_well_outer"]),
        (m["x_well_in"] + 6.0, m["r_well_outer"]),
        (m["x_well_in"], m["r_bead"]),
        (m["x_bead_in"], m["r_bead"]),
        (m["x_bead_in"], m["r_flange"]),
        (m["x_in_lip"], m["r_flange"]),
    ]

    # A. Base Barrel + Hub Pad (Standalone BuildPart)
    with BuildPart() as base_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*barrel_pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

        with BuildSketch(plane_yz(m["x_hub_in"])):
            Circle(spec.hub_outer_radius_mm)
        extrude(amount=spec.hub_pad_thickness_mm)

    # B. Split 5-Y-Spokes (Built cleanly OUTSIDE any parent BuildPart)
    r_start = m["r_spoke_start"]
    r_end = m["r_spoke_end"]
    r_split = r_start + 0.34 * (r_end - r_start)
    x_hub_c = m["x_spoke_center_hub"]
    x_rim_c = m["x_spoke_center_rim"]
    x_split_c = x_hub_c + 0.34 * (x_rim_c - x_hub_c)

    r_branch_root = r_split - 5.0
    x_branch_root = x_hub_c + ((r_branch_root - r_start) / (r_end - r_start)) * (x_rim_c - x_hub_c)

    d = spec.spoke_depth_mm
    spoke_solids = []
    for i in range(spec.lug_count):
        base_deg = i * (360.0 / spec.lug_count)
        rad0 = math.radians(base_deg)
        p_hub = Vector(x_hub_c, r_start * math.cos(rad0), r_start * math.sin(rad0))
        p_split = Vector(x_split_c, r_split * math.cos(rad0), r_split * math.sin(rad0))
        spoke_solids.append(
            make_tapered_bar(p_hub, p_split, spec.spoke_stem_width_mm, d, spec.spoke_stem_width_mm * 0.92, d)
        )

        p_root = Vector(x_branch_root, r_branch_root * math.cos(rad0), r_branch_root * math.sin(rad0))
        for delta_deg in (-14.0, 14.0):
            rad_tip = math.radians(base_deg + delta_deg)
            p_tip = Vector(x_rim_c, r_end * math.cos(rad_tip), r_end * math.sin(rad_tip))
            spoke_solids.append(
                make_tapered_bar(p_root, p_tip, spec.spoke_branch_width_mm, d, spec.spoke_branch_width_mm * 0.85, d)
            )

    # C. Bore & Counterbore Cuts (Standalone BuildPart)
    with BuildPart() as cuts_bp:
        with BuildSketch(plane_yz(-2.0)):
            Circle(m["r_cb"])
        extrude(amount=spec.hub_pad_thickness_mm + 6.0)

        with BuildSketch(plane_yz(-2.0)):
            with PolarLocations(m["r_pcd"], spec.lug_count):
                Circle((spec.lug_shank_dia_mm / 2.0) + 0.5)
        extrude(amount=spec.lug_seat_x_mm + 4.0)

        with BuildSketch(plane_yz(spec.lug_seat_x_mm)):
            with PolarLocations(m["r_pcd"], spec.lug_count):
                Circle(spec.lug_bore_dia_mm / 2.0)
        extrude(amount=(spec.hub_pad_thickness_mm - spec.lug_seat_x_mm) + 10.0)

    # D. Unified Boolean Assembly
    with BuildPart() as final_rim_bp:
        add(base_bp.part)
        for sp in spoke_solids:
            add(sp, mode=Mode.ADD)
        add(cuts_bp.part, mode=Mode.SUBTRACT)

    return final_rim_bp.part


def build_center_cap(spec: WheelProfile, m: Dict[str, float]):
    """OEM-style stepped center cap seated in center bore with flush outboard lip."""
    x_in = spec.hub_pad_thickness_mm - 8.0
    x_face = spec.hub_pad_thickness_mm
    pts = [
        (x_in, 0.0),
        (x_face + 2.5, 0.0),
        (x_face + 2.5, m["cap_lip_r"] - 1.2),
        (x_face + 1.3, m["cap_lip_r"]),
        (x_face, m["cap_lip_r"]),
        (x_face, m["r_cb"]),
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
    """5x M14 lug bolts seated cleanly at X = lug_seat_x_mm with solid internal overlap."""
    with BuildPart() as bolts_bp:
        # Shank overlaps 2.0 mm inside head for guaranteed watertight BRep union
        with BuildSketch(plane_yz(0.0)):
            with PolarLocations(m["r_pcd"], spec.lug_count):
                Circle(spec.lug_shank_dia_mm / 2.0)
        extrude(amount=spec.lug_seat_x_mm + 2.0)

        with BuildSketch(plane_yz(spec.lug_seat_x_mm)):
            with PolarLocations(m["r_pcd"], spec.lug_count):
                Circle(spec.lug_head_dia_mm / 2.0)
        extrude(amount=12.0)
    return bolts_bp.part


def build_tire(spec: WheelProfile, m: Dict[str, float]):
    """Hollow performance tire with 0.0 mm ETRTO bead contact and 3 rain grooves."""
    x_mid = m["x_rim_mid"]
    half_w = spec.tire_width_mm / 2.0
    half_tread = half_w * 0.86
    r_bead = m["r_bead"]
    r_flange = m["r_flange"]
    r_outer = m["r_tire_outer"]
    r_bulge = r_flange + 0.45 * (r_outer - r_flange)
    r_shoulder = r_outer - 5.5
    bead_foot_w = 14.0
    t_carcass = 12.0

    gw = 3.5  # half groove width
    gd = 5.5  # groove depth
    g_off = half_tread * 0.38

    pts = [
        (m["x_bead_out"] - bead_foot_w, r_bead),
        (m["x_bead_out"], r_bead),
        (m["x_bead_out"], r_flange),
        (x_mid + half_w, r_bulge),
        (x_mid + half_tread, r_shoulder),
        (x_mid + half_tread - 5.0, r_outer),
        (x_mid + g_off + gw, r_outer),
        (x_mid + g_off + gw - 0.8, r_outer - gd),
        (x_mid + g_off - gw + 0.8, r_outer - gd),
        (x_mid + g_off - gw, r_outer),
        (x_mid + gw, r_outer),
        (x_mid + gw - 0.8, r_outer - gd),
        (x_mid - gw + 0.8, r_outer - gd),
        (x_mid - gw, r_outer),
        (x_mid - g_off + gw, r_outer),
        (x_mid - g_off + gw - 0.8, r_outer - gd),
        (x_mid - g_off - gw + 0.8, r_outer - gd),
        (x_mid - g_off - gw, r_outer),
        (x_mid - half_tread + 5.0, r_outer),
        (x_mid - half_tread, r_shoulder),
        (x_mid - half_w, r_bulge),
        (m["x_bead_in"], r_flange),
        (m["x_bead_in"], r_bead),
        (m["x_bead_in"] + bead_foot_w, r_bead),
        (m["x_bead_in"] + bead_foot_w, r_flange + 4.0),
        (x_mid - half_w + t_carcass, r_bulge),
        (x_mid - half_tread + t_carcass, r_outer - 16.0),
        (x_mid + half_tread - t_carcass, r_outer - 16.0),
        (x_mid + half_w - t_carcass, r_bulge),
        (m["x_bead_out"] - bead_foot_w, r_flange + 4.0),
    ]

    with BuildPart() as tire_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)
    return tire_bp.part


def build_brake_rotor(spec: WheelProfile, m: Dict[str, float]):
    """Vented, cross-drilled performance rotor + top-hat flush at X = 0.0."""
    r_cb = m["r_cb"]
    r_hat = spec.rotor_hat_radius_mm
    r_hat_in = r_hat - 8.0
    x_disc_in = m["x_disc_in"]
    x_disc_out = m["x_disc_out"]
    x_vent_mid = (x_disc_in + x_disc_out) / 2.0
    r_rotor = m["r_rotor"]

    pts = [
        (0.0, r_cb),
        (0.0, r_hat),
        (x_disc_out, r_hat),
        (x_disc_out, r_rotor),
        (x_vent_mid + 5.0, r_rotor),
        (x_vent_mid + 5.0, r_rotor - 14.0),
        (x_vent_mid - 5.0, r_rotor - 14.0),
        (x_vent_mid - 5.0, r_rotor),
        (x_disc_in, r_rotor),
        (x_disc_in, r_hat_in),
        (-8.0, r_hat_in),
        (-8.0, r_cb),
    ]

    with BuildPart() as rotor_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=360)

        # Cross-drilled cooling holes kept strictly clear of hat (+18 mm) and vent slot (-22 mm)
        r_h_min = r_hat + 18.0
        r_h_max = r_rotor - 22.0
        hole_radii = np.linspace(r_h_min, r_h_max, 3)
        with BuildSketch(plane_yz(x_disc_in - 2.0)):
            for idx, rh in enumerate(hole_radii):
                with PolarLocations(float(rh), 12, start_angle=idx * 4.5):
                    Circle(3.2)
        extrude(amount=spec.rotor_thickness_mm + 4.0, mode=Mode.SUBTRACT)

    return rotor_bp.part


def build_brake_caliper(spec: WheelProfile, m: Dict[str, float]):
    """Monoblock 6-piston caliper centered on +Y (Z=0) straddling rotor cleanly."""
    pts = [
        (m["x_cal_in_outer"], m["r_cal_inner"]),
        (m["x_cal_in_inner"], m["r_cal_inner"]),
        (m["x_cal_in_inner"], m["r_cal_bridge_in"]),
        (m["x_cal_out_inner"], m["r_cal_bridge_in"]),
        (m["x_cal_out_inner"], m["r_cal_inner"]),
        (m["x_cal_out_outer"], m["r_cal_inner"]),
        (m["x_cal_out_outer"], m["r_cal_outer"] - 5.0),
        (m["x_cal_out_outer"] - 5.0, m["r_cal_outer"]),
        (m["x_cal_in_outer"] + 5.0, m["r_cal_outer"]),
        (m["x_cal_in_outer"], m["r_cal_outer"] - 5.0),
    ]

    with BuildPart() as cal_bp:
        with BuildSketch(Plane.XY):
            with BuildLine():
                Polyline(*pts, close=True)
            make_face()
        revolve(axis=Axis.X, revolution_arc=spec.caliper_arc_deg)

    return cal_bp.part.rotate(Axis.X, -spec.caliper_arc_deg / 2.0)


# =============================================================================
# 3. DETERMINISTIC OPENCASCADE PHYSICS & TOPOLOGY AUDITS
# =============================================================================
def ocp_solid_volume(topo_shape) -> float:
    """Sums exact volume over TopAbs_SOLID sub-shapes only (immune to touching faces)."""
    total = 0.0
    exp = TopExp_Explorer(topo_shape, TopAbs_SOLID)
    while exp.More():
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(exp.Current(), props)
        total += abs(float(props.Mass()))
        exp.Next()
    return total


def exact_collision_volume(shape_a, shape_b) -> float:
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
        "Tire": 1,
        "Brake_Rotor": 1,
        "Brake_Caliper": 1,
    }
    contact_pairs = [
        ("Rim", "Tire"),
        ("Rim", "Brake_Rotor"),
        ("Rim", "Center_Cap"),
        ("Rim", "Lug_Bolts"),
    ]

    topology: Dict[str, Any] = {}
    collisions: Dict[str, float] = {}
    contacts: Dict[str, float] = {}
    failures: List[str] = []

    # A. Topology Validity & Exact Solid Count Audit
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

    # B. Exhaustive All-Pairs Collision Audit (All 15 Unique Pairs)
    for a, b in combinations(parts.keys(), 2):
        vol = exact_collision_volume(parts[a], parts[b])
        collisions[f"{a}_vs_{b}_mm3"] = round(vol, 5)
        if vol > MAX_COLLISION_VOL_MM3:
            failures.append(f"COLLISION {a} vs {b}: {vol:.4f} mm^3 > {MAX_COLLISION_VOL_MM3}")

    # C. Mated Contact Audit (Target 0.0 mm gap)
    for a, b in contact_pairs:
        dist = exact_min_distance(parts[a], parts[b])
        contacts[f"{a}_to_{b}_mm"] = round(dist, 5)
        if dist > MAX_CONTACT_GAP_MM:
            failures.append(f"FLOATING GAP {a} to {b}: {dist:.4f} mm > {MAX_CONTACT_GAP_MM}")

    # D. Running Clearance Audit (Caliper vs Rotor & Rim)
    caliper_rotor_gap = exact_min_distance(parts["Brake_Caliper"], parts["Brake_Rotor"])
    caliper_rim_gap = exact_min_distance(parts["Brake_Caliper"], parts["Rim"])
    if caliper_rotor_gap < 1.0:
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
            "caliper_to_rotor_min": round(caliper_rotor_gap, 4),
            "caliper_to_rim_min": round(caliper_rim_gap, 4),
        },
    }


# =============================================================================
# 4. PBR + UV EXPORTS (.GLB + .STEP) & PURE-CPU VISUAL AUDITS
# =============================================================================
PART_STYLES = {
    "Rim":           {"rgb": (0.76, 0.78, 0.82), "metal": 0.92, "rough": 0.22, "cut": "#1f77b4"},
    "Center_Cap":    {"rgb": (0.12, 0.13, 0.15), "metal": 0.30, "rough": 0.35, "cut": "#17becf"},
    "Lug_Bolts":     {"rgb": (0.85, 0.72, 0.30), "metal": 0.95, "rough": 0.25, "cut": "#d4a017"},
    "Tire":          {"rgb": (0.10, 0.10, 0.11), "metal": 0.00, "rough": 0.88, "cut": "#222222"},
    "Brake_Rotor":   {"rgb": (0.62, 0.64, 0.67), "metal": 0.88, "rough": 0.32, "cut": "#7f7f7f"},
    "Brake_Caliper": {"rgb": (0.78, 0.08, 0.10), "metal": 0.45, "rough": 0.30, "cut": "#d62728"},
}


def make_uv_pbr_mesh(
    raw_mesh: trimesh.Trimesh, name: str, st: Dict[str, Any], uv_scale_mm: float = 400.0
) -> trimesh.Trimesh:
    """Builds a crisp-normal mesh with distortion-free triplanar TEXCOORD_0 UVs & PBR material."""
    tri_verts = raw_mesh.vertices[raw_mesh.faces].reshape(-1, 3)
    tri_faces = np.arange(len(tri_verts), dtype=np.int64).reshape(-1, 3)
    face_normals = raw_mesh.face_normals
    vert_normals = np.repeat(face_normals, 3, axis=0)

    dom_axis = np.argmax(np.abs(face_normals), axis=1)
    dom_axis_v = np.repeat(dom_axis, 3)
    uv = np.zeros((len(tri_verts), 2), dtype=np.float32)

    m_x = dom_axis_v == 0
    m_y = dom_axis_v == 1
    m_z = dom_axis_v == 2
    uv[m_x] = tri_verts[m_x][:, [1, 2]] / uv_scale_mm
    uv[m_y] = tri_verts[m_y][:, [0, 2]] / uv_scale_mm
    uv[m_z] = tri_verts[m_z][:, [0, 1]] / uv_scale_mm

    rgba = [int(c * 255) for c in st["rgb"]] + [255]
    visual = trimesh.visual.TextureVisuals(
        uv=uv,
        material=PBRMaterial(
            name=f"Mat_{name}",
            baseColorFactor=rgba,
            metallicFactor=float(st["metal"]),
            roughnessFactor=float(st["rough"]),
        ),
    )
    return trimesh.Trimesh(
        vertices=tri_verts,
        faces=tri_faces,
        vertex_normals=vert_normals,
        visual=visual,
        process=False,
    )


def export_meshes_and_glb(
    parts: Dict[str, Any], out_dir: Path, profile_name: str
) -> Dict[str, trimesh.Trimesh]:
    stl_dir = out_dir / "stl_parts"
    stl_dir.mkdir(parents=True, exist_ok=True)
    welded_meshes: Dict[str, trimesh.Trimesh] = {}
    scene = trimesh.Scene()

    for name, shape in parts.items():
        stl_path = stl_dir / f"{name}.stl"
        # Smooth production tessellation (~78 segments around 360 deg)
        export_stl(shape, str(stl_path), tolerance=0.05, angular_tolerance=0.08)
        raw_mesh = trimesh.load_mesh(str(stl_path), force="mesh", process=False)

        welded = raw_mesh.copy()
        welded.merge_vertices()
        welded_meshes[name] = welded

        pbr_mesh = make_uv_pbr_mesh(raw_mesh, name, PART_STYLES[name])
        scene.add_geometry(pbr_mesh, node_name=name, geom_name=name)

    scene.export(str(out_dir / f"{profile_name}.glb"))

    all_solids = []
    for shape in parts.values():
        all_solids.extend(shape.solids())
    export_step(Compound(children=all_solids), str(out_dir / f"{profile_name}.step"))

    return welded_meshes


def save_xray_cutaway(
    meshes: Dict[str, trimesh.Trimesh], m: Dict[str, float], out_path: Path, title: str
):
    """Exact Z=0 X-Ray cross-section via trimesh.intersections.mesh_plane (zero Path3D dependency)."""
    fig, ax = plt.subplots(figsize=(11, 8), dpi=160)
    ax.set_facecolor("#f8f9fa")

    all_x: List[np.ndarray] = []
    all_y: List[np.ndarray] = []

    for name, mesh in meshes.items():
        segs = trimesh.intersections.mesh_plane(
            mesh=mesh,
            plane_normal=[0.0, 0.0, 1.0],
            plane_origin=[0.0, 0.0, 0.0],
        )
        if segs is None or len(segs) == 0:
            continue
        segs_2d = segs[:, :, :2]  # (N, 2, 2) in (X, Y)
        all_x.append(segs_2d[:, :, 0].ravel())
        all_y.append(segs_2d[:, :, 1].ravel())
        lc = LineCollection(segs_2d, colors=PART_STYLES[name]["cut"], linewidths=1.5)
        ax.add_collection(lc)
        ax.plot([], [], color=PART_STYLES[name]["cut"], linewidth=2.0, label=name)

    if all_x and all_y:
        xs = np.concatenate(all_x)
        ys = np.concatenate(all_y)
        pad = 25.0
        ax.set_xlim(xs.min() - pad, xs.max() + pad)
        ax.set_ylim(ys.min() - pad, ys.max() + pad)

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
    ax.legend(loc="lower left", fontsize=8, ncol=2)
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
    """Pure-CPU shaded orthographic renderer (zero OpenGL / X11 dependency)."""
    fwd = target - cam_pos
    fwd = fwd / np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(fwd, up)) > 0.98:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right = right / np.linalg.norm(right)
    cam_up = np.cross(right, fwd)

    light1 = -fwd + 0.55 * right + 0.65 * cam_up
    light1 = light1 / np.linalg.norm(light1)

    all_polys = []
    all_depths = []
    all_colors = []

    for name, mesh in meshes.items():
        verts = mesh.vertices - target
        u = verts @ right
        v = verts @ cam_up
        d = verts @ fwd

        faces = mesh.faces
        normals = mesh.face_normals
        facing = (normals @ (-fwd)) > -0.05
        faces = faces[facing]
        normals = normals[facing]
        if len(faces) == 0:
            continue

        tri_u = u[faces]
        tri_v = v[faces]
        tri_d = d[faces].mean(axis=1)
        polys = np.stack([tri_u, tri_v], axis=-1)

        ndotl = np.clip(normals @ light1, 0.0, 1.0)
        base_rgb = np.array(PART_STYLES[name]["rgb"])
        shade = 0.28 + 0.72 * ndotl
        cols = np.clip(base_rgb[None, :] * shade[:, None], 0.0, 1.0)

        all_polys.append(polys)
        all_depths.append(tri_d)
        all_colors.append(cols)

    if not all_polys:
        return

    polys_cat = np.concatenate(all_polys, axis=0)
    depths_cat = np.concatenate(all_depths, axis=0)
    colors_cat = np.concatenate(all_colors, axis=0)

    order = np.argsort(-depths_cat)
    pc = PolyCollection(
        polys_cat[order],
        facecolors=colors_cat[order],
        edgecolors="none",
        antialiaseds=False,
    )
    ax.add_collection(pc)
    ax.set_xlim(-zoom_radius, zoom_radius)
    ax.set_ylim(-zoom_radius, zoom_radius)
    ax.set_aspect("equal")
    ax.set_facecolor("#e9ecef")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10, fontweight="bold")


def save_4view_renders(
    meshes: Dict[str, trimesh.Trimesh], m: Dict[str, float], out_path: Path, profile_name: str
):
    fig, axes = plt.subplots(2, 2, figsize=(12, 12), dpi=140)
    r_view = m["r_tire_outer"] * 1.15
    center = np.array([m["x_rim_mid"], 0.0, 0.0])
    cal_target = np.array([m["x_disc_out"], m["r_rotor"], 0.0])

    render_shaded_view(axes[0, 0], meshes, center + np.array([900, 520, 420]), center, r_view, "1. Front 3/4 (Outboard)")
    render_shaded_view(axes[0, 1], meshes, center + np.array([1000, 0, 0]), center, r_view, "2. Front Straight")
    render_shaded_view(axes[1, 0], meshes, center + np.array([-900, 520, 420]), center, r_view, "3. Back / Inboard (Brake Audit)")
    render_shaded_view(axes[1, 1], meshes, cal_target + np.array([260, 180, 260]), cal_target, 145.0, "4. Caliper & Barrel Zoom")

    fig.suptitle(f"Visual Inspection Pack: {profile_name}", fontsize=13, fontweight="bold")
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
        print(f"\n=== Building & Auditing {spec.profile_name} ===")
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
            "Tire": build_tire(spec, m),
            "Brake_Rotor": build_brake_rotor(spec, m),
            "Brake_Caliper": build_brake_caliper(spec, m),
        }

        physics = run_physics_audit(parts, spec)
        welded_meshes = export_meshes_and_glb(parts, prof_dir, spec.profile_name)

        mesh_stats = {
            k: {
                "triangles": int(len(v.faces)),
                "watertight": bool(v.is_watertight),
                "volume_cm3": round(float(abs(v.volume)) / 1000.0, 2),
            }
            for k, v in welded_meshes.items()
        }
        watertight_ok = all(s["watertight"] for s in mesh_stats.values())
        if not watertight_ok:
            physics["failures"].append("One or more exported STL/GLB meshes are not watertight")
            physics["physics_pass"] = False

        save_xray_cutaway(welded_meshes, m, prof_dir / f"{spec.profile_name}_cutaway_xy.png", spec.profile_name)
        save_4view_renders(welded_meshes, m, prof_dir / f"{spec.profile_name}_renders_4view.png", spec.profile_name)

        passed = solved["math_pass"] and physics["physics_pass"]
        if not passed:
            full_report["all_sizes_passed"] = False

        full_report["profiles"][spec.profile_name] = {
            "passed": passed,
            "spec": asdict(spec),
            "derived_mm": {k: round(v, 3) for k, v in m.items()},
            "physics_audit": physics,
            "mesh_stats": mesh_stats,
        }
        print(
            f"Status: {'PASS' if passed else 'FAIL'} | "
            f"Watertight: {watertight_ok} | "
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
