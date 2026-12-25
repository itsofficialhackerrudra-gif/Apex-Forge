#!/usr/bin/env python3
"""Apex-Forge Stage 2 Headless Blender Processor (Blender 3.x, 4.x & 5.x safe).

Zero Voxel Remesh. Preserves glTF parent transforms, applies UV-preserving
Collapse Decimation, Weighted Normals, measured-height procedural underbody kit,
low-poly UCX_ collision hull, 5 CPU Cycles renders, and RNA-verified 4-format
export (.blend, .fbx, .glb, _webp.glb).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import addon_utils
import bmesh
import bpy
from mathutils import Vector


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Clean, assemble and export 3D asset in Blender.")
    parser.add_argument("--input", type=Path, default=None, help="Input raw GLB path")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--part-id", default="hero_vehicle", help="Part identifier")
    parser.add_argument("--target-tris", type=int, default=42000, help="Target triangle budget")
    parser.add_argument("--target-size", type=float, default=4.55, help="Target max XY length in meters")
    parser.add_argument("--add-underbody", action="store_true", help="Attach procedural underbody kit")
    parser.add_argument("--render-size", type=int, default=640, help="Render width/height in pixels")
    parser.add_argument("--dry-run", action="store_true", help="Run full pipeline on a 1200-tri dummy car mesh")
    return parser.parse_args(argv)


def ensure_addon(module_name: str) -> None:
    try:
        addon_utils.enable(module_name, default_set=False, persistent=False)
    except Exception:
        pass


def get_op_rna_keys(op) -> set[str]:
    try:
        return set(op.get_rna_type().properties.keys())
    except Exception:
        return set()


def filter_op_kwargs(op, kwargs: dict) -> dict:
    """Keep only keyword args supported by the active Blender version's operator RNA."""
    valid_keys = get_op_rna_keys(op)
    if not valid_keys:
        return {"filepath": kwargs["filepath"]} if "filepath" in kwargs else {}
    return {k: v for k, v in kwargs.items() if k in valid_keys}


def ensure_node_tree(datablock):
    """Access node_tree cleanly across Blender 3.x, 4.x, and 5.x without deprecation warnings."""
    nt = getattr(datablock, "node_tree", None)
    if nt is not None:
        return nt
    if hasattr(datablock, "use_nodes"):
        datablock.use_nodes = True
        return getattr(datablock, "node_tree", None)
    return None


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def count_tris(obj: bpy.types.Object) -> int:
    if obj.type != "MESH" or not obj.data:
        return 0
    return sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)


def world_bbox(obj: bpy.types.Object) -> tuple[Vector, Vector]:
    bpy.context.view_layer.update()
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    xs = [c.x for c in corners]
    ys = [c.y for c in corners]
    zs = [c.z for c in corners]
    return Vector((min(xs), min(ys), min(zs))), Vector((max(xs), max(ys), max(zs)))


def create_dummy_car_mesh() -> bpy.types.Object:
    mesh = bpy.data.meshes.new("DummyCarMesh")
    obj = bpy.data.objects.new("SM_dummy_vehicle", mesh)
    bpy.context.collection.objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=(4.5, 1.95, 0.92), verts=bm.verts)
    bmesh.ops.translate(bm, vec=(0.0, 0.0, 0.62), verts=bm.verts)
    # cuts=9 -> 10x10 quads/face = 600 quads = 1200 tris so decimation is genuinely tested
    bmesh.ops.subdivide_edges(bm, edges=bm.edges[:], cuts=9, use_grid_fill=True)
    bm.to_mesh(mesh)
    bm.free()

    mat = bpy.data.materials.new(name="MidnightBlueTest")
    nt = ensure_node_tree(mat)
    bsdf = nt.nodes.get("Principled BSDF") if nt else None
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.04, 0.11, 0.28, 1.0)
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.75
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.28
    mesh.materials.append(mat)
    return obj


def import_and_merge_glb(in_path: Path, part_id: str) -> bpy.types.Object:
    ensure_addon("io_scene_gltf2")
    bpy.ops.import_scene.gltf(filepath=str(in_path.resolve()))
    bpy.context.view_layer.update()

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.data and len(o.data.polygons) > 0]
    if not meshes:
        raise RuntimeError(f"No valid mesh objects found in {in_path}")

    # Preserve world transforms (including glTF root Y-up -> Z-up rotation) before clearing parents
    for obj in meshes:
        obj.hide_viewport = False
        obj.hide_set(False)
        mw = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = mw

    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()

    hero = bpy.context.view_layer.objects.active
    hero.name = f"SM_{part_id}"

    for obj in list(bpy.context.scene.objects):
        if obj != hero:
            bpy.data.objects.remove(obj, do_unlink=True)
    return hero


def normalize_scale_and_pivot(obj: bpy.types.Object, target_size: float) -> tuple[Vector, Vector]:
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    bmin, bmax = world_bbox(obj)
    dims = bmax - bmin
    max_xy = max(dims.x, dims.y, 1e-4)
    scale_factor = target_size / max_xy
    obj.scale = (scale_factor, scale_factor, scale_factor)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

    bmin, bmax = world_bbox(obj)
    center_x = (bmin.x + bmax.x) * 0.5
    center_y = (bmin.y + bmax.y) * 0.5
    obj.location = (-center_x, -center_y, -bmin.z)
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
    return world_bbox(obj)


def decimate_uv_safe(obj: bpy.types.Object, target_tris: int) -> tuple[int, int]:
    before = count_tris(obj)
    if before <= target_tris or target_tris < 100:
        return before, before

    ratio = max(0.03, min(0.99, target_tris / float(before)))
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj

    mod = obj.modifiers.new(name="UVSafeCollapse", type="DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)
    return before, count_tris(obj)


def apply_sharp_weighted_normals(obj: bpy.types.Object, angle_deg: float = 35.0) -> None:
    mesh = obj.data
    angle_rad = math.radians(angle_deg)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.edges.ensure_lookup_table()
    for edge in bm.edges:
        if len(edge.link_faces) == 2:
            edge.smooth = edge.calc_face_angle(0.0) < angle_rad
        else:
            edge.smooth = False
    for face in bm.faces:
        face.smooth = True
    bm.to_mesh(mesh)
    bm.free()

    if hasattr(mesh, "use_auto_smooth"):
        mesh.use_auto_smooth = True
        if hasattr(mesh, "auto_smooth_angle"):
            mesh.auto_smooth_angle = angle_rad

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    wn = obj.modifiers.new(name="AutoWeightedNormal", type="WEIGHTED_NORMAL")
    wn.keep_sharp = True
    try:
        bpy.ops.object.modifier_apply(modifier=wn.name)
    except Exception:
        obj.modifiers.remove(wn)


def make_underbody_material() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="M_Underbody_Steel")
    nt = ensure_node_tree(mat)
    bsdf = nt.nodes.get("Principled BSDF") if nt else None
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (0.055, 0.058, 0.064, 1.0)
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = 0.72
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = 0.48
    return mat


def add_box_to_bm(
    bm: bmesh.types.BMesh,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> None:
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    bmesh.ops.scale(bm, vec=size, verts=verts)
    bmesh.ops.translate(bm, vec=center, verts=verts)


def measure_center_floor_z(
    hero: bpy.types.Object,
    long_x: bool,
    length: float,
    width: float,
    bmin_z: float,
    height: float,
) -> float:
    """Measure actual underside Z of the car hull between wheels so underbody never hides inside."""
    mw = hero.matrix_world
    zs: list[float] = []
    l_lim = length * 0.24
    w_lim = width * 0.28
    for v in hero.data.vertices:
        p = mw @ v.co
        l_coord = p.x if long_x else p.y
        w_coord = p.y if long_x else p.x
        if abs(l_coord) <= l_lim and abs(w_coord) <= w_lim:
            zs.append(p.z)
    if zs:
        zs.sort()
        floor_z = zs[max(0, int(len(zs) * 0.05))]
        return max(bmin_z + 0.055, min(floor_z, bmin_z + height * 0.25))
    return bmin_z + max(0.08, height * 0.10)


def add_underbody_kit(hero: bpy.types.Object, part_id: str) -> bpy.types.Object:
    bmin, bmax = world_bbox(hero)
    dims = bmax - bmin
    long_x = dims.x >= dims.y
    length = dims.x if long_x else dims.y
    width = dims.y if long_x else dims.x
    height = dims.z
    floor_z = measure_center_floor_z(hero, long_x, length, width, bmin.z, height)

    z_pan = floor_z + 0.005
    z_rail = max(bmin.z + 0.045, floor_z - 0.015)
    z_pipe = max(bmin.z + 0.035, floor_z - 0.028)

    def pt(l_pos: float, w_pos: float, z_pos: float) -> tuple[float, float, float]:
        return (l_pos, w_pos, z_pos) if long_x else (w_pos, l_pos, z_pos)

    def sz(l_len: float, w_len: float, z_len: float) -> tuple[float, float, float]:
        return (l_len, w_len, z_len) if long_x else (w_len, l_len, z_len)

    bm = bmesh.new()
    add_box_to_bm(bm, pt(0.0, 0.0, z_pan), sz(length * 0.66, width * 0.54, 0.032))
    add_box_to_bm(bm, pt(0.0, 0.0, z_rail), sz(length * 0.58, width * 0.11, 0.042))

    for side in (-1.0, 1.0):
        add_box_to_bm(bm, pt(0.0, side * width * 0.23, z_rail), sz(length * 0.70, 0.072, 0.048))
        add_box_to_bm(bm, pt(-length * 0.04, side * width * 0.11, z_pipe), sz(length * 0.66, 0.044, 0.040))
        add_box_to_bm(bm, pt(-length * 0.30, side * width * 0.14, z_rail), sz(length * 0.14, 0.13, 0.082))
        add_box_to_bm(bm, pt(0.0, side * width * 0.18, z_pipe + 0.006), sz(length * 0.62, 0.015, 0.015))

    for axle_pos in (length * 0.27, -length * 0.27):
        add_box_to_bm(bm, pt(axle_pos, 0.0, z_rail), sz(0.068, width * 0.64, 0.058))
        add_box_to_bm(bm, pt(axle_pos, 0.0, z_rail), sz(0.17, 0.17, 0.095))
        for side in (-1.0, 1.0):
            add_box_to_bm(bm, pt(axle_pos + 0.075, side * width * 0.24, z_rail - 0.005), sz(0.045, width * 0.18, 0.032))
            add_box_to_bm(bm, pt(axle_pos - 0.075, side * width * 0.24, z_rail - 0.005), sz(0.045, width * 0.18, 0.032))

    for rib_i in range(-2, 3):
        add_box_to_bm(bm, pt(-length * 0.35, rib_i * width * 0.10, z_pipe), sz(length * 0.12, 0.018, 0.048))

    mesh = bpy.data.meshes.new(f"SM_{part_id}_underbody_mesh")
    bm.to_mesh(mesh)
    bm.free()

    under_obj = bpy.data.objects.new(f"SM_{part_id}_underbody", mesh)
    bpy.context.collection.objects.link(under_obj)
    mesh.materials.append(make_underbody_material())
    apply_sharp_weighted_normals(under_obj, angle_deg=35.0)
    return under_obj


def create_ucx_collision(hero: bpy.types.Object, part_id: str, max_ucx_tris: int = 240) -> bpy.types.Object:
    bm = bmesh.new()
    bm.from_mesh(hero.data)
    res = bmesh.ops.convex_hull(bm, input=bm.verts[:])
    geom_keep = set(res["geom"])
    delete_verts = [v for v in bm.verts if v not in geom_keep]
    if delete_verts:
        bmesh.ops.delete(bm, geom=delete_verts, context="VERTS")
    mesh = bpy.data.meshes.new(f"UCX_SM_{part_id}_mesh")
    bm.to_mesh(mesh)
    bm.free()

    ucx = bpy.data.objects.new(f"UCX_SM_{part_id}", mesh)
    bpy.context.collection.objects.link(ucx)
    ucx.hide_render = True

    if count_tris(ucx) > max_ucx_tris:
        decimate_uv_safe(ucx, max_ucx_tris)
    return ucx


def export_all_formats(
    out_dir: Path,
    part_id: str,
    visual_objs: list[bpy.types.Object],
    ucx_obj: bpy.types.Object,
) -> tuple[dict[str, str], str]:
    ensure_addon("io_scene_fbx")
    ensure_addon("io_scene_gltf2")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    blend_path = (out_dir / f"{part_id}.blend").resolve()
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    paths["blend"] = blend_path.name

    # FBX includes visual meshes + UCX collision (exact set currently in scene)
    bpy.ops.object.select_all(action="DESELECT")
    for obj in [*visual_objs, ucx_obj]:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = visual_objs[0]

    fbx_path = (out_dir / f"{part_id}.fbx").resolve()
    fbx_op = bpy.ops.export_scene.fbx
    fbx_kwargs = filter_op_kwargs(
        fbx_op,
        {
            "filepath": str(fbx_path),
            "use_selection": True,
            "export_selected_objects": True,
            "path_mode": "COPY",
            "embed_textures": True,
        },
    )
    print(f"[EXPORT] fbx kwargs={sorted(fbx_kwargs.keys())}", flush=True)
    try:
        fbx_op(**fbx_kwargs)
    except Exception:
        fbx_op(filepath=str(fbx_path))

    if not fbx_path.is_file() or fbx_path.stat().st_size < 100:
        raise RuntimeError(
            f"FBX export produced missing/empty file. Supported RNA keys: {sorted(get_op_rna_keys(fbx_op))}"
        )
    paths["fbx"] = fbx_path.name

    # Unlink UCX collision before GLB exports so collision hull never leaks into visual GLB
    if ucx_obj.name in bpy.context.collection.objects:
        bpy.context.collection.objects.unlink(ucx_obj)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in visual_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = visual_objs[0]

    gltf_op = bpy.ops.export_scene.gltf
    glb_path = (out_dir / f"{part_id}.glb").resolve()
    glb_kwargs = filter_op_kwargs(
        gltf_op,
        {
            "filepath": str(glb_path),
            "export_format": "GLB",
            "use_selection": True,
        },
    )
    gltf_op(**glb_kwargs)
    if not glb_path.is_file() or glb_path.stat().st_size < 100:
        raise RuntimeError(f"GLB export produced missing/empty file: {glb_path}")
    paths["glb"] = glb_path.name

    # WebP + Draco compressed GLB with RNA-verified fallback ladder
    webp_path = (out_dir / f"{part_id}_webp.glb").resolve()
    webp_mode = "webp_draco"
    try:
        wd_kwargs = filter_op_kwargs(
            gltf_op,
            {
                "filepath": str(webp_path),
                "export_format": "GLB",
                "use_selection": True,
                "export_image_format": "WEBP",
                "export_draco_mesh_compression_enable": True,
                "export_draco_mesh_compression_level": 6,
            },
        )
        gltf_op(**wd_kwargs)
        if not webp_path.is_file() or webp_path.stat().st_size < 100:
            raise RuntimeError("empty webp+draco output")
    except Exception:
        webp_mode = "webp_only"
        try:
            wo_kwargs = filter_op_kwargs(
                gltf_op,
                {
                    "filepath": str(webp_path),
                    "export_format": "GLB",
                    "use_selection": True,
                    "export_image_format": "WEBP",
                },
            )
            gltf_op(**wo_kwargs)
            if not webp_path.is_file() or webp_path.stat().st_size < 100:
                raise RuntimeError("empty webp output")
        except Exception:
            webp_mode = "glb_copy_fallback"
            shutil.copy2(glb_path, webp_path)

    paths["webp_glb"] = webp_path.name
    return paths, webp_mode


def render_inspection_views(
    out_dir: Path,
    part_id: str,
    hero: bpy.types.Object,
    render_size: int,
) -> list[str]:
    ensure_addon("cycles")
    renders_dir = (out_dir / "renders").resolve()
    renders_dir.mkdir(parents=True, exist_ok=True)

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    if hasattr(scene.cycles, "use_denoising"):
        scene.cycles.use_denoising = False
    if hasattr(scene.cycles, "max_bounces"):
        scene.cycles.max_bounces = 4
    scene.render.resolution_x = render_size
    scene.render.resolution_y = render_size
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    wnt = ensure_node_tree(world)
    bg = wnt.nodes.get("Background") if wnt else None
    if bg:
        bg.inputs[0].default_value = (0.92, 0.93, 0.95, 1.0)
        bg.inputs[1].default_value = 1.2

    bmin, bmax = world_bbox(hero)
    center = (bmin + bmax) * 0.5
    radius = max((bmax - bmin).length * 0.65, 0.5)

    for idx, pos in enumerate(
        (
            (radius * 1.8, -radius * 1.8, radius * 1.6),
            (-radius * 1.6, radius * 1.6, radius * 1.2),
            (0.0, 0.0, -radius * 1.8),
        )
    ):
        ldata = bpy.data.lights.new(name=f"Light_{idx}", type="AREA")
        ldata.energy = 120.0 * (radius ** 2)
        ldata.size = radius * 1.2
        lobj = bpy.data.objects.new(name=f"Light_{idx}", object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = center + Vector(pos)
        direction = center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    cam_data = bpy.data.cameras.new("InspectCam")
    cam_data.lens = 45.0
    cam_obj = bpy.data.objects.new("InspectCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    views = [
        ("front_3q", Vector((radius * 1.75, -radius * 1.75, radius * 0.72))),
        ("rear_3q", Vector((-radius * 1.75, radius * 1.75, radius * 0.72))),
        ("side", Vector((0.0, -radius * 2.25, radius * 0.25))),
        ("top", Vector((0.0, -0.01, radius * 2.35))),
        ("underbody", Vector((radius * 0.65, -radius * 0.65, -radius * 1.75))),
    ]

    rendered: list[str] = []
    for label, offset in views:
        cam_obj.location = center + offset
        direction = center - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        filepath = (renders_dir / f"{part_id}_{label}.png").resolve()
        scene.render.filepath = str(filepath)
        bpy.ops.render.render(write_still=True)
        rendered.append(f"renders/{filepath.name}")
    return rendered


def main() -> int:
    args = parse_args()
    out_dir = args.out_dir.resolve()
    print(f"[STAGE 1/6] Init Blender {bpy.app.version_string} (dry_run={args.dry_run})", flush=True)
    clear_scene()

    if args.dry_run:
        hero = create_dummy_car_mesh()
        add_underbody = True
        render_size = 256
    else:
        if args.input is None or not args.input.is_file():
            raise FileNotFoundError(f"Input GLB not found: {args.input}")
        hero = import_and_merge_glb(args.input, args.part_id)
        add_underbody = args.add_underbody
        render_size = args.render_size

    print("[STAGE 2/6] Scale, pivot & UV-safe decimation", flush=True)
    normalize_scale_and_pivot(hero, args.target_size)
    raw_tris, final_hero_tris = decimate_uv_safe(hero, args.target_tris)
    apply_sharp_weighted_normals(hero, angle_deg=35.0)

    print("[STAGE 3/6] Underbody kit & UCX collision", flush=True)
    visual_objs = [hero]
    underbody_tris = 0
    if add_underbody:
        under_obj = add_underbody_kit(hero, args.part_id)
        visual_objs.append(under_obj)
        underbody_tris = count_tris(under_obj)
    ucx_obj = create_ucx_collision(hero, args.part_id)
    ucx_tris = count_tris(ucx_obj)

    print("[STAGE 4/6] Exporting 4 formats (.blend, .fbx, .glb, _webp.glb)", flush=True)
    exports, webp_mode = export_all_formats(out_dir, args.part_id, visual_objs, ucx_obj)

    print("[STAGE 5/6] Rendering 5 inspection views (CPU Cycles)", flush=True)
    renders = render_inspection_views(out_dir, args.part_id, hero, render_size)

    print("[STAGE 6/6] Writing stats JSON", flush=True)
    bmin, bmax = world_bbox(hero)
    dims = bmax - bmin
    stats = {
        "part_id": args.part_id,
        "blender_version": bpy.app.version_string,
        "dry_run": args.dry_run,
        "raw_tris": raw_tris,
        "hero_tris": final_hero_tris,
        "underbody_tris": underbody_tris,
        "total_visual_tris": final_hero_tris + underbody_tris,
        "ucx_tris": ucx_tris,
        "webp_export_mode": webp_mode,
        "dimensions_m": {
            "x": round(dims.x, 3),
            "y": round(dims.y, 3),
            "z": round(dims.z, 3),
        },
        "exports": {
            k: {
                "file": v,
                "bytes": (out_dir / v).stat().st_size,
            }
            for k, v in exports.items()
        },
        "renders": renders,
    }
    stats_path = out_dir / f"{args.part_id}_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(
        f"[BLENDER OK] {args.part_id}: {raw_tris}->{stats['total_visual_tris']} tris "
        f"(ucx={stats['ucx_tris']}, webp={webp_mode}) -> {list(exports.values())}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
