"""搭建知意 C++ 引擎隔离构建（幂等）。

    evals/zhiyi/engine/src/        zhiyi_ime 固定 commit 的 checkout
    evals/zhiyi/engine/build/      cmake + ninja 产物（含我们自己的 harness）
    evals/zhiyi/manifests/engine.json   commit / ORT 版本 / DLL sha256 / 编译器

用法（仓库根目录）：
    uv run python scripts/eval/setup_zhiyi_engine.py            # clone + fetch_deps + configure + build
    uv run python scripts/eval/setup_zhiyi_engine.py --build-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENGINE_ROOT = REPO_ROOT / "evals" / "zhiyi" / "engine"
SRC = ENGINE_ROOT / "src"
BUILD = ENGINE_ROOT / "build"
MANIFEST = REPO_ROOT / "evals" / "zhiyi" / "manifests" / "engine.json"

ZHIYI_REPO = "https://github.com/dd1000001000/zhiyi_ime.git"
ZHIYI_COMMIT = "d2a93ebe22b482b19c8b58d8ecb4f04e1d79b012"
ZHIYI_COMMIT_DATE = "2026-12-27"

VSWHERE = (
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    / "Microsoft Visual Studio"
    / "Installer"
    / "vswhere.exe"
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], cwd: Path | None = None, env: dict | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _find_vs() -> Path:
    if not VSWHERE.is_file():
        raise SystemExit("vswhere.exe not found; install Visual Studio with C++ tools")
    out = subprocess.run(
        [
            str(VSWHERE),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not out:
        raise SystemExit("no Visual Studio with C++ x64 tools found")
    return Path(out)


def _msvc_env(vs: Path) -> dict[str, str]:
    """通过 vcvarsall.bat 拿到 x64 工具链环境变量。"""
    vcvars = vs / "VC" / "Auxiliary" / "Build" / "vcvarsall.bat"
    bat = ENGINE_ROOT / "_vcvars.bat"
    ENGINE_ROOT.mkdir(parents=True, exist_ok=True)
    bat.write_text(f'@echo off\r\ncall "{vcvars}" x64 >nul\r\nset\r\n', encoding="ascii")
    out = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, check=True).stdout
    env: dict[str, str] = {}
    for line in out.splitlines():
        if "=" in line and not line.startswith("="):
            k, v = line.split("=", 1)
            env[k] = v
    bat.unlink()
    base = dict(os.environ)
    base.update(env)
    cmake_bin = (
        vs / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "CMake" / "bin"
    )
    ninja_bin = vs / "Common7" / "IDE" / "CommonExtensions" / "Microsoft" / "CMake" / "Ninja"
    for p in (cmake_bin, ninja_bin):
        if p.is_dir():
            base["PATH"] = f"{p};{base['PATH']}"
    return base


def _clone() -> None:
    if (SRC / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        if head == ZHIYI_COMMIT:
            print(f"[src] already at {ZHIYI_COMMIT[:10]}")
            return
        raise SystemExit(f"{SRC} at {head}, expected {ZHIYI_COMMIT}; delete and rerun")
    if SRC.exists():
        shutil.rmtree(SRC)
    SRC.parent.mkdir(parents=True, exist_ok=True)
    print(f"[src] clone {ZHIYI_REPO}@{ZHIYI_COMMIT[:10]}")
    _run(["git", "clone", "--depth", "1", ZHIYI_REPO, str(SRC)])
    _run(["git", "-C", str(SRC), "checkout", ZHIYI_COMMIT])


def _fetch_deps() -> None:
    """ORT + DirectML + 模型 + 词典。用 fetch_deps.py 自己的锁文件与校验。"""
    groups = ["runtime", "model", "hant"]
    for g in groups:
        _run([sys.executable, str(SRC / "scripts" / "fetch_deps.py"), "--group", g], cwd=SRC)
    ort_dir = SRC / "third_party" / "onnxruntime"
    if not (ort_dir / "include" / "onnxruntime_cxx_api.h").is_file():
        raise SystemExit(f"ONNX Runtime not in {ort_dir}")


def _configure(env: dict[str, str]) -> None:
    _run(
        [
            "cmake",
            "-S",
            str(SRC),
            "-B",
            str(BUILD),
            "-G",
            "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DCXXIME_PRODUCTION_BUILD=OFF",
            "-DCXXIME_BUILD_TOOLS=OFF",
            "-DCXXIME_BUILD_TESTS=OFF",
        ],
        cwd=SRC,
        env=env,
    )


def _build(env: dict[str, str], targets: list[str] | None) -> None:
    cmd = ["cmake", "--build", str(BUILD), "--config", "Release"]
    if targets:
        cmd += ["--target", *targets]
    _run(cmd, cwd=BUILD, env=env)


def _write_manifest(vs: Path) -> None:
    ort_dir = SRC / "third_party" / "onnxruntime"
    dll = ort_dir / "lib" / "onnxruntime.dll"
    dml = ort_dir / "lib" / "DirectML.dll"
    ver_file = SRC / "VERSION"
    manifest = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "repo": ZHIYI_REPO,
        "commit": ZHIYI_COMMIT,
        "commit_date": ZHIYI_COMMIT_DATE,
        "version_file": ver_file.read_text(encoding="utf-8").strip()
        if ver_file.is_file()
        else None,
        "visual_studio": str(vs),
        "onnxruntime": {
            "dir": str(ort_dir),
            "dll_sha256": _sha256(dll) if dll.is_file() else None,
            "directml_sha256": _sha256(dml) if dml.is_file() else None,
        },
        "build_dir": str(BUILD),
        "targets_built": [],
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[manifest] {MANIFEST}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Zhiyi C++ engine in isolation")
    ap.add_argument(
        "--build-only", action="store_true", help="skip clone/fetch; just configure+build"
    )
    ap.add_argument("--configure-only", action="store_true", help="stop after cmake configure")
    ap.add_argument(
        "--target", nargs="*", default=None, help="只建这些 target（默认 cxxime-engine）"
    )
    args = ap.parse_args()

    vs = _find_vs()
    print(f"[vs] {vs}")
    env = _msvc_env(vs)
    if not args.build_only:
        _clone()
        _fetch_deps()
    _configure(env)
    if not args.configure_only:
        targets = args.target or ["cxxime-engine"]
        _build(env, targets)
        _write_manifest(vs)
        m2 = json.loads(MANIFEST.read_text(encoding="utf-8"))
        m2["targets_built"] = targets
        MANIFEST.write_text(json.dumps(m2, ensure_ascii=False, indent=2), encoding="utf-8")
    print("done.")


if __name__ == "__main__":
    sys.exit(main())
