#!/usr/bin/env python3
"""Stage 2 Kaggle Tesla T4 GPU Bridge for Apex-Forge.

Pushes Stage 1 concept images + verified scripts/blender_process.py + run_nonce
to a private Kaggle Dataset, runs TRELLIS-image-large + Headless Blender on
Kaggle T4 GPU (with CUDA dependency pre-flight checks), verifies nonce to avoid
stale outputs, and pulls all 4-format 3D exports + renders back to GitHub.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

DEFAULT_KAGGLE_USER = "rudrapratapsharma999"
DATASET_SLUG = "apex-forge-stage1-input"
KERNEL_SLUG = "apex-forge-stage2-gpu"


def clean_kaggle_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not (k.startswith("KAGGLE_") and not v.strip())}
    for alt in ("KAGGLE_API_KEY", "KAGGLE_KEY"):
        val = env.get(alt, "").strip()
        if val.startswith("KGAT_"):
            env.setdefault("KAGGLE_API_TOKEN", val)
            env.pop(alt, None)
    if env.get("KAGGLE_API_TOKEN", "").startswith("KGAT_"):
        env.pop("KAGGLE_KEY", None)
        env.pop("KAGGLE_API_KEY", None)
        env.pop("KAGGLE_USERNAME", None)
    if "KAGGLE_API_TOKEN" not in env and not (Path.home() / ".kaggle" / "kaggle.json").is_file():
        raise RuntimeError("KAGGLE_API_TOKEN / KAGGLE_API_KEY is not set")
    return env


def run_kaggle(args: list[str], env: dict[str, str], timeout: int = 180) -> subprocess.CompletedProcess[str]:
    cmd = ["kaggle", *args]
    print(f"$ {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False, env=env)


def find_manifest(stage1_dir: Path) -> Path:
    found = sorted(stage1_dir.rglob("manifest.json"))
    if not found:
        raise FileNotFoundError(f"No manifest.json found under {stage1_dir}")
    return found[0]


def build_kaggle_runner_code(body_tris: int, wheel_tris: int, run_nonce: str) -> str:
    return f'''#!/usr/bin/env python3
"""Runs inside Kaggle Tesla T4 GPU kernel: TRELLIS-image-large + Headless Blender."""

import gc
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

os.environ["ATTN_BACKEND"] = "xformers"
os.environ["SPCONV_ALGO"] = "native"
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

WORK_DIR = Path("/kaggle/working")
TMP_DIR = Path("/tmp/apex_tmp")
TMP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR = WORK_DIR / "apex_exports"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BODY_TRIS = {body_tris}
WHEEL_TRIS = {wheel_tris}
RUN_NONCE = "{run_nonce}"


def sh(cmd, check=True, cwd=None):
    print(f"[CMD] {{cmd}}", flush=True)
    res = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    if res.stdout:
        print(res.stdout[-1800:], flush=True)
    if res.stderr:
        print(res.stderr[-1800:], flush=True)
    if check and res.returncode != 0:
        raise RuntimeError(f"Command failed ({{res.returncode}}): {{cmd}} | {{res.stderr[-400:]}}")
    return res


def ensure_blender() -> str:
    existing = shutil.which("blender")
    if existing:
        return existing
    sh(
        "apt-get update -qq && apt-get install -y -qq "
        "libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 libsm6 xz-utils libglm-dev",
        check=False,
    )
    tar_url = "https://download.blender.org/release/Blender4.2/blender-4.2.0-linux-x64.tar.xz"
    bdir = Path("/tmp/blender42")
    res = sh(
        f"curl -fsSL {{tar_url}} -o /tmp/blender.tar.xz && mkdir -p {{bdir}} && "
        f"tar -xf /tmp/blender.tar.xz -C {{bdir}} --strip-components=1",
        check=False,
    )
    candidate = bdir / "blender"
    if res.returncode == 0 and candidate.is_file():
        return str(candidate)
    sh("apt-get install -y -qq blender", check=True)
    return shutil.which("blender") or "blender"


def ensure_trellis(report: dict) -> Path:
    import torch
    env_info = {{
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    }}
    report["gpu_env"] = env_info
    print(f"[GPU ENV] {{env_info}}", flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is not active!")

    repo = Path("/tmp/TRELLIS")
    if not repo.exists():
        sh("git clone --depth 1 --recurse-submodules https://github.com/microsoft/TRELLIS.git /tmp/TRELLIS")

    cuda_str = str(torch.version.cuda or "12.1")
    if cuda_str.startswith("12.4") or cuda_str.startswith("12.5") or cuda_str.startswith("12.6"):
        spconv_pkg = "spconv-cu124"
    elif cuda_str.startswith("12"):
        spconv_pkg = "spconv-cu121"
    else:
        spconv_pkg = "spconv-cu118"

    sh(
        "pip install -q --no-input ninja easydict rembg onnxruntime trimesh xatlas pymeshfix igraph "
        "open3d pillow imageio imageio-ffmpeg scipy " + spconv_pkg,
        check=False,
    )
    # TRELLIS requires EasternJournalist/utils3d (NOT PyPI utils3d)
    sh(
        "pip install -q --no-input git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8",
        check=True,
    )

    if sh("python -c 'import xformers'", check=False).returncode != 0:
        sh("pip install -q --no-input xformers --no-deps", check=False)

    # Compiled CUDA extensions required for TRELLIS mesh & PBR baking
    cuda_builds = [
        ("nvdiffrast", "pip install -q --no-input --no-build-isolation git+https://github.com/NVlabs/nvdiffrast.git"),
        ("vox2seq", "pip install -q --no-input --no-build-isolation /tmp/TRELLIS/extensions/vox2seq"),
        ("diffoctreerast", "pip install -q --no-input --no-build-isolation git+https://github.com/JeffreyXiang/diffoctreerast.git"),
        ("diff_gaussian_rasterization", "pip install -q --no-input --no-build-isolation git+https://github.com/autonomousvision/mip-splatting.git#subdirectory=submodules/diff-gaussian-rasterization"),
    ]
    build_status = {{}}
    for name, cmd in cuda_builds:
        r = sh(cmd, check=False)
        build_status[name] = "ok" if r.returncode == 0 else f"fail({{r.returncode}}): {{r.stderr[-200:]}}"
    report["cuda_builds"] = build_status

    # Pre-flight import check before downloading 5GB model weights
    required_mods = [
        "xformers",
        "spconv",
        "utils3d",
        "rembg",
        "trimesh",
        "xatlas",
        "nvdiffrast.torch",
        "diffoctreerast",
        "diff_gaussian_rasterization",
    ]
    preflight = {{}}
    missing = []
    for mod in required_mods:
        try:
            importlib.import_module(mod)
            preflight[mod] = "PASS"
        except Exception as exc:
            preflight[mod] = f"FAIL: {{exc}}"
            missing.append(mod)
    report["preflight_imports"] = preflight
    print(f"[PREFLIGHT] {{preflight}}", flush=True)
    if missing:
        raise RuntimeError(f"TRELLIS CUDA pre-flight failed for: {{missing}}")
    return repo


def run_pipeline():
    report = {{"run_nonce": RUN_NONCE, "status": "started", "parts": [], "errors": []}}
    started = time.time()
    try:
        manifest_matches = list(Path("/kaggle/input").rglob("manifest.json"))
        if not manifest_matches:
            raise FileNotFoundError("manifest.json not found anywhere under /kaggle/input")
        manifest_path = manifest_matches[0]
        input_root = manifest_path.parent
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        asset_slug = manifest["asset_slug"]

        blender_matches = list(Path("/kaggle/input").rglob("blender_process.py"))
        if not blender_matches:
            raise FileNotFoundError("blender_process.py not found under /kaggle/input")
        blender_script = blender_matches[0]

        blender_bin = ensure_blender()
        trellis_repo = ensure_trellis(report)
        sys.path.insert(0, str(trellis_repo))

        import torch
        from PIL import Image
        from trellis.pipelines import TrellisImageTo3DPipeline
        from trellis.utils import postprocessing_utils

        print("Loading microsoft/TRELLIS-image-large on T4...", flush=True)
        pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
        pipeline.cuda()

        for part in manifest["parts"]:
            part_id = part["part_id"]
            is_wheel = "wheel" in part_id.lower()
            target_tris = WHEEL_TRIS if is_wheel else BODY_TRIS
            dims = part.get("dimensions_m") or {{}}
            target_size = float(dims.get("diameter" if is_wheel else "length", 0.68 if is_wheel else 4.55))

            img_rel = part["image_file"]
            img_path = input_root / img_rel
            if not img_path.is_file():
                img_path = next(Path("/kaggle/input").rglob(Path(img_rel).name))

            print(f"\\n=== Generating 3D for {{part_id}} (target={{target_tris}} tris, size={{target_size}}m) ===", flush=True)
            image = Image.open(img_path).convert("RGBA")
            outputs = pipeline.run(
                image,
                seed=42,
                sparse_structure_sampler_params={{"steps": 12, "cfg_strength": 7.5}},
                slat_sampler_params={{"steps": 12, "cfg_strength": 3.0}},
            )

            # Save raw mesh in /tmp so Kaggle output only keeps clean game-ready exports
            raw_glb = TMP_DIR / f"{{part_id}}_raw.glb"
            glb = postprocessing_utils.to_glb(
                outputs["gaussian"][0],
                outputs["mesh"][0],
                simplify=0.88,
                texture_size=1024,
            )
            glb.export(str(raw_glb))
            del outputs, glb
            gc.collect()
            torch.cuda.empty_cache()

            part_out = OUT_DIR / asset_slug / part_id
            part_out.mkdir(parents=True, exist_ok=True)
            under_flag = "" if is_wheel else "--add-underbody"
            sh(
                f"{{blender_bin}} -b --factory-startup --python {{blender_script}} -- "
                f"--input {{raw_glb}} --out-dir {{part_out}} --part-id {{part_id}} "
                f"--target-tris {{target_tris}} --target-size {{target_size}} {{under_flag}}"
            )
            stats_file = part_out / f"{{part_id}}_stats.json"
            part_stats = json.loads(stats_file.read_text(encoding="utf-8")) if stats_file.is_file() else {{}}
            report["parts"].append(part_stats)

        report["status"] = "success"
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append(f"{{type(exc).__name__}}: {{exc}}")
        report["traceback"] = traceback.format_exc()[-3000:]
        print(report["traceback"], flush=True)
    finally:
        report["elapsed_seconds"] = round(time.time() - started, 2)
        (WORK_DIR / "stage2_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"STAGE 2 FINISHED: {{report['status']}} in {{report['elapsed_seconds']}}s", flush=True)


if __name__ == "__main__":
    run_pipeline()
'''


def push_dataset(
    username: str,
    manifest_path: Path,
    blender_script: Path,
    run_nonce: str,
    env: dict[str, str],
) -> str:
    dataset_ref = f"{username}/{DATASET_SLUG}"
    stage_dir = Path(tempfile.mkdtemp(prefix="kaggle_ds_"))
    shutil.copy2(manifest_path, stage_dir / "manifest.json")
    shutil.copy2(blender_script, stage_dir / "blender_process.py")
    (stage_dir / "run_nonce.txt").write_text(run_nonce, encoding="utf-8")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for part in manifest["parts"]:
        src = manifest_path.parent / part["image_file"]
        if not src.is_file():
            raise FileNotFoundError(f"Missing concept image: {src}")
        dst = stage_dir / part["image_file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    meta = {
        "title": "Apex-Forge Stage 1 Input",
        "id": dataset_ref,
        "licenses": [{"name": "CC0-1.0"}],
    }
    (stage_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    st = run_kaggle(["datasets", "status", dataset_ref], env)
    st_text = (st.stdout + " " + st.stderr).lower()
    exists = st.returncode == 0 and any(w in st_text for w in ("ready", "pending", "running"))

    if exists:
        res = run_kaggle(
            ["datasets", "version", "-p", str(stage_dir), "-m", f"Run {run_nonce}", "--dir-mode", "zip"],
            env,
        )
        if res.returncode != 0:
            res = run_kaggle(["datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"], env)
    else:
        res = run_kaggle(["datasets", "create", "-p", str(stage_dir), "--dir-mode", "zip"], env)

    shutil.rmtree(stage_dir, ignore_errors=True)
    if res.returncode != 0:
        raise RuntimeError(f"Dataset push failed: {res.stderr or res.stdout}")

    print("Waiting for Kaggle dataset to become READY...", flush=True)
    for _ in range(18):
        time.sleep(10)
        chk = run_kaggle(["datasets", "status", dataset_ref], env)
        if chk.returncode == 0 and "ready" in (chk.stdout + chk.stderr).lower():
            print("Dataset is READY.", flush=True)
            return dataset_ref
    return dataset_ref


def push_and_wait_kernel(
    username: str,
    dataset_ref: str,
    body_tris: int,
    wheel_tris: int,
    run_nonce: str,
    out_dir: Path,
    env: dict[str, str],
    max_wait_minutes: int,
) -> dict[str, Any]:
    kernel_ref = f"{username}/{KERNEL_SLUG}"
    kdir = Path(tempfile.mkdtemp(prefix="kaggle_kernel_"))
    (kdir / "stage2_kaggle_runner.py").write_text(
        build_kaggle_runner_code(body_tris, wheel_tris, run_nonce),
        encoding="utf-8",
    )
    kmeta = {
        "id": kernel_ref,
        "title": "Apex-Forge Stage 2 GPU",
        "code_file": "stage2_kaggle_runner.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": [dataset_ref],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(kmeta, indent=2), encoding="utf-8")

    push = run_kaggle(["kernels", "push", "-p", str(kdir)], env)
    shutil.rmtree(kdir, ignore_errors=True)
    if push.returncode != 0:
        raise RuntimeError(f"Kernel push failed: {push.stderr or push.stdout}")
    print(push.stdout.strip(), flush=True)

    print(f"Kernel pushed (nonce={run_nonce}). Waiting 30s before polling...", flush=True)
    time.sleep(30)

    deadline = time.monotonic() + max_wait_minutes * 60
    final_status = "timeout"
    saw_active = False
    report: dict[str, Any] = {}

    while time.monotonic() < deadline:
        st = run_kaggle(["kernels", "status", kernel_ref], env)
        combined = (st.stdout + " " + st.stderr).strip()
        print(f"[POLL] {combined}", flush=True)
        low = combined.lower()

        if "running" in low or "queued" in low:
            saw_active = True
            time.sleep(30)
            continue

        if "complete" in low or "error" in low or "cancel" in low:
            out_dir.mkdir(parents=True, exist_ok=True)
            run_kaggle(["kernels", "output", kernel_ref, "-p", str(out_dir)], env, timeout=300)
            rp = out_dir / "stage2_report.json"
            if rp.is_file():
                cand = json.loads(rp.read_text(encoding="utf-8"))
                if cand.get("run_nonce") == run_nonce:
                    report = cand
                    final_status = "complete" if "complete" in low else "error"
                    break
                if not saw_active:
                    print("[POLL] Stale output from older run detected; waiting for new kernel...", flush=True)
                    time.sleep(25)
                    continue
            final_status = "complete" if "complete" in low else "error"
            break

        time.sleep(30)

    if not report:
        report = {
            "run_nonce": run_nonce,
            "status": final_status,
            "parts": [],
            "errors": ["stage2_report.json matching run_nonce was not found in Kaggle output"],
        }
    report["kaggle_kernel"] = kernel_ref
    report["kaggle_poll_status"] = final_status
    return report


def write_github_summary(report: dict[str, Any]) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return
    lines = [
        f"## Apex-Forge Stage 2 — Kaggle T4 3D Output (`{report.get('status')}`)",
        "",
        f"- **Kaggle Kernel:** `{report.get('kaggle_kernel')}` | **Nonce:** `{report.get('run_nonce')}`",
        f"- **Runtime:** `{report.get('elapsed_seconds', '?')}s`",
        "",
    ]
    if report.get("gpu_env"):
        lines.append(f"- **GPU Env:** `{json.dumps(report['gpu_env'])}`")
    if report.get("preflight_imports"):
        lines.append(f"- **Pre-Flight Imports:** `{json.dumps(report['preflight_imports'])}`")
    lines.append("")

    if report.get("parts"):
        lines.extend([
            "| Part ID | Hero Tris | Underbody Tris | Total Tris | WebP Mode | .blend | .fbx | .glb | _webp.glb |",
            "|---|---|---|---|---|---|---|---|---|",
        ])
        for p in report["parts"]:
            ex = p.get("exports", {})
            def kb(k: str) -> str:
                b = (ex.get(k) or {}).get("bytes", 0)
                return f"{b / 1024:.0f} KB" if b else "-"
            lines.append(
                f"| `{p.get('part_id')}` | {p.get('hero_tris', '-')} | {p.get('underbody_tris', 0)} "
                f"| **{p.get('total_visual_tris', '-')}** | `{p.get('webp_export_mode', '-')}` "
                f"| {kb('blend')} | {kb('fbx')} | {kb('glb')} | {kb('webp_glb')} |"
            )
    if report.get("errors"):
        lines.extend(["", "### Errors / Diagnostics"])
        for err in report["errors"]:
            lines.append(f"- `{err}`")
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Push Stage 1 pack to Kaggle T4 GPU and pull 3D exports.")
    parser.add_argument("--stage1-dir", type=Path, required=True)
    parser.add_argument("--blender-script", type=Path, default=Path("scripts/blender_process.py"))
    parser.add_argument("--out-dir", type=Path, default=Path("output_3d"))
    parser.add_argument("--kaggle-user", default=DEFAULT_KAGGLE_USER)
    parser.add_argument("--body-tris", type=int, default=42000)
    parser.add_argument("--wheel-tris", type=int, default=4500)
    parser.add_argument("--max-wait-minutes", type=int, default=45)
    args = parser.parse_args()

    run_nonce = uuid.uuid4().hex[:10]
    env = clean_kaggle_env()
    manifest_path = find_manifest(args.stage1_dir)
    dataset_ref = push_dataset(args.kaggle_user, manifest_path, args.blender_script, run_nonce, env)
    report = push_and_wait_kernel(
        args.kaggle_user,
        dataset_ref,
        args.body_tris,
        args.wheel_tris,
        run_nonce,
        args.out_dir,
        env,
        args.max_wait_minutes,
    )
    write_github_summary(report)
    return 0 if report.get("status") == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
