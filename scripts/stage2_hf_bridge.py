#!/usr/bin/env python3
"""Stage 2 Hugging Face ZeroGPU 3D Bridge + Local Blender 4.2.0 LTS Processor.

Hardened zero-guess client across live-verified MIT-licensed TRELLIS Spaces:
  1. trellis-community/TRELLIS    (/start_session -> /preprocess_image -> /generate_and_extract_glb)
  2. microsoft/TRELLIS.2          (/start_session -> /preprocess_image -> /generate_glb)
  3. gokaygokay/Flux-TRELLIS      (/start_session -> /image_to_3d -> /extract_glb)

Safety guarantees:
  - Runtime schema inspection without clobbering choice/radio params (fixed multiimage_algo bug).
  - Hard per-call timeout via client.submit() + job.result(timeout=...) so a hung Space
    always fails over to the next Space instead of blocking the runner.
  - Binary GLB magic-header check (b"glTF") before invoking Blender 4.2.0 LTS.
  - Preserves completed parts on disk even if a later part hits Free ZeroGPU quota.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from gradio_client import Client, handle_file

# Verified MIT-licensed RUNNING spaces (ordered for Free ZeroGPU compatibility)
SPACE_CHAIN: list[dict[str, Any]] = [
    {
        "id": "trellis-community/TRELLIS",
        "mode": "single",
        "endpoint": "/generate_and_extract_glb",
        "overrides": {
            "multiimage_algo": "stochastic",
            "mesh_simplify": 0.95,
            "texture_size": 1024,
        },
    },
    {
        "id": "microsoft/TRELLIS.2",
        "mode": "single",
        "endpoint": "/generate_glb",
        "overrides": {
            "resolution": "512",
            "texture_size": 1024,
        },
    },
    {
        "id": "gokaygokay/Flux-TRELLIS",
        "mode": "two_step",
        "endpoints": ("/image_to_3d", "/extract_glb"),
        "overrides": {
            "mesh_simplify": 0.95,
            "texture_size": 1024,
        },
    },
]


def find_manifest(stage1_dir: Path) -> Path:
    found = sorted(stage1_dir.rglob("manifest.json"))
    if not found:
        raise FileNotFoundError(f"No manifest.json found under {stage1_dir}")
    return found[0]


def is_valid_glb(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1024:
        return False
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"glTF"
    except OSError:
        return False


def connect_client(space_id: str, token: str | None) -> tuple[Client, dict[str, Any]]:
    init_params = set(inspect.signature(Client.__init__).parameters.keys())
    kwargs: dict[str, Any] = {}
    if token:
        if "token" in init_params:
            kwargs["token"] = token
        elif "hf_token" in init_params:
            kwargs["hf_token"] = token
    if "httpx_kwargs" in init_params:
        kwargs["httpx_kwargs"] = {"timeout": 120.0}
    if "verbose" in init_params:
        kwargs["verbose"] = False

    client = Client(space_id, **kwargs)
    vp = set(inspect.signature(client.view_api).parameters.keys())
    vkwargs: dict[str, Any] = {}
    if "all_endpoints" in vp:
        vkwargs["all_endpoints"] = True
    if "print_info" in vp:
        vkwargs["print_info"] = False
    if "return_format" in vp:
        vkwargs["return_format"] = "dict"

    schema = client.view_api(**vkwargs)
    named = (schema.get("named_endpoints") or {}) if isinstance(schema, dict) else {}
    return client, named


def run_with_timeout(client: Client, api_name: str, args: list[Any], timeout_s: int) -> Any:
    """Execute a Gradio endpoint with a real hard timeout so failover always triggers."""
    job = client.submit(*args, api_name=api_name)
    try:
        return job.result(timeout=timeout_s)
    except Exception:
        try:
            job.cancel()
        except Exception:
            pass
        raise


def collect_paths_and_urls(obj: Any) -> tuple[list[Path], list[str]]:
    local_paths: list[Path] = []
    urls: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, str):
            s = node.strip()
            if s.startswith("http://") or s.startswith("https://"):
                urls.append(s)
            elif s:
                p = Path(s)
                if p.is_file():
                    local_paths.append(p)
        elif isinstance(node, dict):
            for key in ("path", "value", "url"):
                if key in node:
                    walk(node[key])
            for k, v in node.items():
                if k not in ("path", "value", "url"):
                    walk(v)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(obj)
    return local_paths, urls


def download_url(url: str, dst: Path, token: str | None) -> Path:
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(dst, "wb") as fh:
        shutil.copyfileobj(resp, fh)
    return dst


def extract_file(obj: Any, tmp_dir: Path, token: str | None, prefer_ext: str | None = None) -> Path | None:
    local_paths, urls = collect_paths_and_urls(obj)

    if prefer_ext == ".glb":
        valid_glbs = [p for p in local_paths if is_valid_glb(p)]
        if valid_glbs:
            return sorted(valid_glbs, key=lambda p: p.stat().st_size, reverse=True)[0]
        ordered_urls = sorted(urls, key=lambda u: 0 if ".glb" in u.lower() else 1)
        for idx, url in enumerate(ordered_urls):
            dst = tmp_dir / f"dl_{int(time.time())}_{idx}.glb"
            try:
                download_url(url, dst, token)
                if is_valid_glb(dst):
                    return dst
                dst.unlink(missing_ok=True)
            except Exception:
                dst.unlink(missing_ok=True)
        return None

    valid_local = [p for p in local_paths if p.stat().st_size > 100]
    if valid_local:
        return valid_local[0]

    for idx, url in enumerate(urls):
        parsed_ext = Path(urllib.parse.urlparse(url).path).suffix or ".png"
        dst = tmp_dir / f"prep_{int(time.time())}_{idx}{parsed_ext}"
        try:
            download_url(url, dst, token)
            if dst.is_file() and dst.stat().st_size > 100:
                return dst
        except Exception:
            dst.unlink(missing_ok=True)
    return None


def build_args_from_schema(
    ep_schema: dict[str, Any],
    image_path: Path | None = None,
    seed: int = 42,
    overrides: dict[str, Any] | None = None,
) -> tuple[list[Any], list[str]]:
    """Construct exact positional args from live Gradio schema without clobbering choice/radio params."""
    params = ep_schema.get("parameters") or []
    overrides = overrides or {}
    args: list[Any] = []
    debug_log: list[str] = []
    used_image = False

    for idx, p in enumerate(params):
        pname = str(p.get("parameter_name") or f"arg_{idx}").strip()
        plower = pname.lower()
        comp = str(p.get("component") or "").lower()
        ptype_obj = p.get("python_type")
        ptype = str(ptype_obj.get("type") if isinstance(ptype_obj, dict) else p.get("type", "")).lower()

        if pname in overrides:
            val = overrides[pname]
        elif plower in overrides:
            val = overrides[plower]
        elif (
            image_path is not None
            and not used_image
            and (
                plower in ("image", "input", "image_prompt", "input_image")
                or (comp in ("image", "imageeditor") and "list[" not in ptype)
            )
        ):
            val = handle_file(str(image_path))
            used_image = True
        elif plower in ("multiimages", "images") or comp == "gallery":
            val = []
        elif plower == "is_multiimage":
            val = False
        elif plower == "randomize_seed":
            val = False
        elif plower == "seed":
            val = seed
        elif p.get("parameter_has_default") is True:
            val = p.get("parameter_default")
        elif "parameter_default" in p and p.get("parameter_default") is not None:
            val = p.get("parameter_default")
        elif "example_input" in p and p.get("example_input") is not None:
            val = p.get("example_input")
        elif "bool" in ptype or comp == "checkbox":
            val = False
        elif "list" in ptype:
            val = []
        elif "int" in ptype or "float" in ptype or comp in ("number", "slider"):
            val = 0
        else:
            val = None

        args.append(val)
        preview = (
            f"<file:{image_path.name}>"
            if (isinstance(val, dict) and "path" in val and image_path)
            else repr(val)[:60]
        )
        debug_log.append(f"{pname}={preview}")

    return args, debug_log


def generate_glb_on_space(
    space_cfg: dict[str, Any],
    img_path: Path,
    dst_glb: Path,
    token: str | None,
    seed: int = 42,
    call_timeout_s: int = 240,
) -> dict[str, Any]:
    space_id = space_cfg["id"]
    space_overrides = space_cfg.get("overrides") or {}
    print(f"[HF] Connecting to {space_id}...", flush=True)
    client, named = connect_client(space_id, token)

    if "/start_session" in named:
        try:
            run_with_timeout(client, "/start_session", [], timeout_s=30)
            print(f"[HF] {space_id}: /start_session OK", flush=True)
        except Exception as exc:
            print(f"[HF] {space_id}: /start_session skipped ({exc})", flush=True)

    work_img = img_path
    tmp_dir = dst_glb.parent
    if "/preprocess_image" in named:
        try:
            prep_args, prep_log = build_args_from_schema(named["/preprocess_image"], image_path=img_path, seed=seed)
            print(f"[HF] {space_id}: /preprocess_image({', '.join(prep_log)})", flush=True)
            prep_res = run_with_timeout(client, "/preprocess_image", prep_args, timeout_s=90)
            prep_file = extract_file(prep_res, tmp_dir, token, prefer_ext=None)
            if prep_file is not None:
                work_img = prep_file
                print(f"[HF] {space_id}: /preprocess_image OK -> {work_img.name}", flush=True)
        except Exception as exc:
            print(f"[HF] {space_id}: /preprocess_image fallback to raw image ({exc})", flush=True)

    if space_cfg["mode"] == "single":
        ep = space_cfg["endpoint"]
        if ep not in named:
            raise RuntimeError(f"Endpoint {ep} missing on {space_id}; available={sorted(named.keys())}")
        call_args, call_log = build_args_from_schema(
            named[ep],
            image_path=work_img,
            seed=seed,
            overrides=space_overrides,
        )
        print(f"[HF] {space_id}: {ep}({', '.join(call_log)})", flush=True)
        res = run_with_timeout(client, ep, call_args, timeout_s=call_timeout_s)
    else:
        ep1, ep2 = space_cfg["endpoints"]
        if ep1 not in named or ep2 not in named:
            raise RuntimeError(f"Endpoints {ep1}/{ep2} missing on {space_id}; available={sorted(named.keys())}")
        args1, log1 = build_args_from_schema(named[ep1], image_path=work_img, seed=seed)
        print(f"[HF] {space_id}: step 1 {ep1}({', '.join(log1)})", flush=True)
        run_with_timeout(client, ep1, args1, timeout_s=call_timeout_s)
        args2, log2 = build_args_from_schema(
            named[ep2],
            image_path=None,
            seed=seed,
            overrides=space_overrides,
        )
        print(f"[HF] {space_id}: step 2 {ep2}({', '.join(log2)})", flush=True)
        res = run_with_timeout(client, ep2, args2, timeout_s=call_timeout_s)

    glb_src = extract_file(res, tmp_dir, token, prefer_ext=".glb")
    if glb_src is None or not is_valid_glb(glb_src):
        raise RuntimeError(f"No valid binary GLB (b'glTF') returned by {space_id} (resp={type(res).__name__})")

    shutil.copy2(glb_src, dst_glb)
    size_kb = round(dst_glb.stat().st_size / 1024, 1)
    print(f"[HF OK] {space_id} -> {dst_glb.name} ({size_kb} KB, magic=glTF)", flush=True)
    return {"space_id": space_id, "raw_glb_kb": size_kb}


def run_local_blender(
    blender_script: Path,
    raw_glb: Path,
    part_out: Path,
    part_id: str,
    target_tris: int,
    target_size: float,
    add_underbody: bool,
) -> dict[str, Any]:
    blender_bin = shutil.which("blender")
    if not blender_bin:
        raise RuntimeError("blender binary not found on runner")

    cmd = [
        blender_bin,
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(blender_script),
        "--",
        "--input",
        str(raw_glb),
        "--out-dir",
        str(part_out),
        "--part-id",
        part_id,
        "--target-tris",
        str(target_tris),
        "--target-size",
        str(target_size),
    ]
    if add_underbody:
        cmd.append("--add-underbody")

    print(f"[BLENDER] Running {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.stdout:
        print(proc.stdout[-1500:], flush=True)
    if proc.stderr:
        print(proc.stderr[-1500:], flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Blender failed (exit={proc.returncode}): {proc.stderr[-600:]}")

    stats_path = part_out / f"{part_id}_stats.json"
    if not stats_path.is_file():
        raise RuntimeError(f"Missing stats JSON: {stats_path}")
    return json.loads(stats_path.read_text(encoding="utf-8"))


def write_github_summary(report: dict[str, Any]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = [
        f"## Apex-Forge Stage 2 — Hugging Face ZeroGPU + Blender 4.2.0 (`{report.get('status')}`)",
        "",
        f"- **Asset:** `{report.get('asset_slug', 'unknown')}` | **Completed Parts:** `{len(report.get('parts', []))}/{report.get('expected_parts', '?')}` | **Runtime:** `{report.get('elapsed_seconds', '?')}s`",
        "",
    ]
    if report.get("parts"):
        lines.extend([
            "| Part ID | HF Space Used | Hero Tris | Underbody | Total Tris | WebP Mode | .blend | .fbx | .glb | _webp.glb |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ])
        for p in report["parts"]:
            ex = p.get("exports", {})

            def kb(k: str) -> str:
                b = (ex.get(k) or {}).get("bytes", 0)
                return f"{b / 1024:.0f} KB" if b else "-"

            lines.append(
                f"| `{p.get('part_id')}` | `{p.get('hf_space_used', '-')}` | {p.get('hero_tris', '-')} "
                f"| {p.get('underbody_tris', 0)} | **{p.get('total_visual_tris', '-')}** "
                f"| `{p.get('webp_export_mode', '-')}` | {kb('blend')} | {kb('fbx')} | {kb('glb')} | {kb('webp_glb')} |"
            )
    if report.get("errors"):
        lines.extend(["", "### Errors / Failover Log"])
        for err in report["errors"]:
            lines.append(f"- `{err}`")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate 3D via HF MIT TRELLIS Spaces + local Blender 4.2.0.")
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--blender-script", type=Path, default=Path("scripts/blender_process.py"))
    parser.add_argument("--out-dir", type=Path, default=Path("output_3d"))
    parser.add_argument("--body-tris", type=int, default=42000)
    parser.add_argument("--wheel-tris", type=int, default=4500)
    parser.add_argument("--preferred-space", default="", help="Optional Space ID to try first")
    parser.add_argument("--call-timeout", type=int, default=240, help="Hard per-Space timeout in seconds")
    args = parser.parse_args()

    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    manifest_path = find_manifest(args.stage1_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    asset_slug = manifest["asset_slug"]

    chain = list(SPACE_CHAIN)
    if args.preferred_space:
        chain.sort(key=lambda c: 0 if c["id"] == args.preferred_space else 1)

    tmp_dir = Path(tempfile.mkdtemp(prefix="apex_hf_raw_"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    report: dict[str, Any] = {
        "backend": "huggingface_zerogpu_plus_local_blender",
        "asset_slug": asset_slug,
        "expected_parts": len(manifest["parts"]),
        "status": "started",
        "parts": [],
        "errors": [],
    }

    try:
        for part in manifest["parts"]:
            part_id = part["part_id"]
            is_wheel = "wheel" in part_id.lower()
            target_tris = args.wheel_tris if is_wheel else args.body_tris
            dims = part.get("dimensions_m") or {}
            target_size = float(dims.get("diameter" if is_wheel else "length", 0.68 if is_wheel else 4.55))

            img_rel = part["image_file"]
            img_path = manifest_path.parent / img_rel
            if not img_path.is_file():
                matches = list(args.stage1_dir.rglob(Path(img_rel).name))
                if not matches:
                    raise FileNotFoundError(f"Stage 1 concept image missing for {part_id}: {img_rel}")
                img_path = matches[0]

            raw_glb = tmp_dir / f"{part_id}_raw.glb"
            hf_meta: dict[str, Any] | None = None
            last_err = ""

            for space_cfg in chain:
                try:
                    hf_meta = generate_glb_on_space(
                        space_cfg,
                        img_path,
                        raw_glb,
                        token,
                        seed=42,
                        call_timeout_s=args.call_timeout,
                    )
                    break
                except Exception as exc:
                    last_err = f"{part_id} on {space_cfg['id']}: {type(exc).__name__}: {exc}"
                    print(f"[HF FAILOVER] {last_err}", flush=True)
                    report["errors"].append(last_err)

            if hf_meta is None:
                raise RuntimeError(f"All HF TRELLIS Spaces failed for {part_id}. Last error: {last_err}")

            part_out = args.out_dir / "apex_exports" / asset_slug / part_id
            part_out.mkdir(parents=True, exist_ok=True)
            stats = run_local_blender(
                args.blender_script,
                raw_glb,
                part_out,
                part_id,
                target_tris,
                target_size,
                add_underbody=(not is_wheel),
            )
            stats["hf_space_used"] = hf_meta["space_id"]
            stats["raw_glb_kb"] = hf_meta["raw_glb_kb"]
            report["parts"].append(stats)

        report["status"] = "success"
    except Exception as exc:
        report["status"] = "partial_success" if report["parts"] else "failed"
        report["errors"].append(f"FATAL: {type(exc).__name__}: {exc}")
        print(f"[FATAL] {exc}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        report["elapsed_seconds"] = round(time.time() - started, 2)
        (args.out_dir / "stage2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_github_summary(report)

    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
