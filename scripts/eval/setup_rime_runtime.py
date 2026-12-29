"""搭建隔离的 Rime 评测运行时目录（幂等，可重复执行）。

产物全部落在 evals/rime/ 下，不读取、不修改系统 Rime（%APPDATA%\\Rime），
也不启动 WeaselServer / WeaselDeployer。

    evals/rime/
    ├─ bin/rime.dll                  # 从 Weasel 安装目录复制（--weasel-dir）
    ├─ shared/                       # Weasel data/ 的副本（default.yaml / essay.txt / opencc 等）
    ├─ user/                         # 上游 gaboolic/rime-frost 固定 commit 的 checkout（git clone）
    │   └─ rime_frost.custom.yaml    # 评测补丁：禁用用户词库
    └─ manifests/runtime.json        # 来源路径、版本、sha256、commit、生成时间

用法（仓库根目录）：
    uv run python scripts/eval/setup_rime_runtime.py
    uv run python scripts/eval/setup_rime_runtime.py --weasel-dir "C:/Program Files/Rime/weasel-0.18.0"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = REPO_ROOT / "evals" / "rime"
BIN_DIR = RUNTIME_DIR / "bin"
SHARED_DIR = RUNTIME_DIR / "shared"
USER_DIR = RUNTIME_DIR / "user"
MANIFEST_DIR = RUNTIME_DIR / "manifests"

FROST_REPO = "https://github.com/gaboolic/rime-frost.git"
FROST_COMMIT = "b3155e53e5c4cfe61088b9d17dd9e24372ca6854"
FROST_COMMIT_DATE = "2026-12-29"

# 评测补丁：与 rime-schema-compare 默认口径一致，禁用用户词库、固定组句参数，
# 避免 userdb 学习效应与个人词频污染；不改动其他任何配置。
FROST_CUSTOM_YAML = """# 评测补丁（由 scripts/eval/setup_rime_runtime.py 生成，勿手改）
# 目的：禁用用户词库，保证逐句确定性；组句参数与 rime-schema-compare 默认一致。
patch:
  translator/enable_user_dict: false
  translator/max_sentences: 3
  translator/max_homophones: 8
"""

DEFAULT_WEASEL_DIRS = [
    Path(r"C:\Program Files\Rime\weasel-0.18.0"),
    Path(r"C:\Program Files\Rime\weasel-0.17.4"),
]


@dataclass
class RuntimeManifest:
    generated_at: str
    weasel_dir: str
    rime_dll: dict
    shared_dir: dict
    frost_repo: str
    frost_commit: str
    frost_commit_date: str
    user_dir: dict
    patch_file: str
    patch_sha256: str


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_summary(d: Path) -> dict:
    files = [p for p in d.rglob("*") if p.is_file()]
    return {
        "path": str(d),
        "files": len(files),
        "bytes": sum(p.stat().st_size for p in files),
    }


def _librime_version(dll: Path) -> str:
    """通过 RimeApi 结构体读 get_version()。只读，不创建会话。"""
    import ctypes

    lib = ctypes.CDLL(str(dll))
    lib.rime_get_api.restype = ctypes.c_void_p
    api = lib.rime_get_api()
    # RimeApi 布局：int data_size 后按 rime_api.h 顺序排列函数指针。
    # get_version 的位置由 data_size 之前的成员数决定；用 data_size 校验槽数。
    names = (
        "setup set_notification_handler initialize finalize start_maintenance "
        "is_maintenance_mode join_maintenance_thread deployer_initialize prebuild "
        "deploy deploy_schema deploy_config_file sync_user_data create_session "
        "find_session destroy_session cleanup_stale_sessions cleanup_all_sessions "
        "process_key commit_composition clear_composition get_commit free_commit "
        "get_context free_context get_status free_status set_option get_option "
        "set_property get_property get_schema_list free_schema_list "
        "get_current_schema select_schema schema_open config_open config_close "
        "config_get_bool config_get_int config_get_double config_get_string "
        "config_get_cstring config_update_signature config_begin_map config_next "
        "config_end simulate_key_sequence register_module find_module run_task "
        "get_shared_data_dir get_user_data_dir get_sync_dir get_user_id "
        "get_user_data_sync_dir config_init config_load_string config_set_bool "
        "config_set_int config_set_double config_set_string config_get_item "
        "config_set_item config_clear config_create_list config_create_map "
        "config_list_size config_begin_list get_input get_caret_pos "
        "select_candidate get_version"
    ).split()
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    get_version_ptr = ctypes.c_void_p.from_address(
        api + ptr_size + ptr_size * names.index("get_version")
    )
    if not get_version_ptr.value:
        return "unknown"
    fn = ctypes.CFUNCTYPE(ctypes.c_char_p)(get_version_ptr.value)
    return fn().decode("utf-8")


def _find_weasel(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not (p / "rime.dll").is_file():
            raise SystemExit(f"rime.dll not found under {p}")
        return p
    for cand in DEFAULT_WEASEL_DIRS:
        if (cand / "rime.dll").is_file():
            return cand
    raise SystemExit(
        "Weasel install dir not found. Pass --weasel-dir, e.g. "
        '"C:/Program Files/Rime/weasel-0.18.0"'
    )


def _copy_dll(weasel: Path) -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    src = weasel / "rime.dll"
    dst = BIN_DIR / "rime.dll"
    if dst.is_file() and _sha256(dst) == _sha256(src):
        print(f"[bin] rime.dll 已是最新 ({dst})")
    else:
        shutil.copy2(src, dst)
        print(f"[bin] 复制 {src} -> {dst}")
    # 同目录其它 dll（如插件）一并带上，librime 按可执行目录找依赖
    for extra in weasel.glob("*.dll"):
        if extra.name in {"weasel.dll", "weaselx64.dll", "WinSparkle.dll", "7z.dll"}:
            continue
        if extra.name != "rime.dll":
            target = BIN_DIR / extra.name
            if not target.is_file():
                shutil.copy2(extra, target)
                print(f"[bin] 复制 {extra.name}")


def _copy_shared(weasel: Path) -> None:
    src = weasel / "data"
    if not src.is_dir():
        raise SystemExit(f"Weasel data dir not found: {src}")
    if SHARED_DIR.exists():
        shutil.rmtree(SHARED_DIR)
    shutil.copytree(src, SHARED_DIR, ignore=shutil.ignore_patterns("preview"))
    print(f"[shared] 复制 {src} -> {SHARED_DIR}")


def _clone_frost() -> None:
    if (USER_DIR / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(USER_DIR), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        if head == FROST_COMMIT:
            print(f"[user] rime-frost 已在 {FROST_COMMIT[:10]}")
        else:
            raise SystemExit(
                f"{USER_DIR} is at {head}, expected {FROST_COMMIT}. "
                "Delete the directory and rerun to re-clone."
            )
    else:
        if USER_DIR.exists():
            shutil.rmtree(USER_DIR)
        USER_DIR.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"[user] clone {FROST_REPO}@{FROST_COMMIT[:10]} (sparse: 顶层文件 + cn_dicts* + en_dicts + lua + opencc)"
        )
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--no-checkout",
                FROST_REPO,
                str(USER_DIR),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(USER_DIR), "sparse-checkout", "init", "--no-cone"], check=True
        )
        subprocess.run(
            [
                "git",
                "-C",
                str(USER_DIR),
                "sparse-checkout",
                "set",
                "/*",
                "!/others/",
                "!/scripts/",
                "!/.github/",
                "!/*.md",
                "!/AGENTS.md",
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(USER_DIR), "checkout", FROST_COMMIT], check=True)
    # 清掉可能带入的编译产物与用户状态（上游正常不含，防御性处理）
    for p in USER_DIR.rglob("*.userdb"):
        if p.is_dir():
            shutil.rmtree(p)
        else:
            p.unlink()
    build = USER_DIR / "build"
    if build.exists():
        shutil.rmtree(build)
        print("[user] 清理 build/（在隔离区重新部署）")


def _write_patch() -> Path:
    patch = USER_DIR / "rime_frost.custom.yaml"
    patch.write_text(FROST_CUSTOM_YAML, encoding="utf-8")
    print(f"[user] 写入评测补丁 {patch}")
    return patch


def _write_manifest(weasel: Path, patch: Path) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    m = RuntimeManifest(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        weasel_dir=str(weasel),
        rime_dll={
            "path": str(BIN_DIR / "rime.dll"),
            "sha256": _sha256(BIN_DIR / "rime.dll"),
            "librime_version": _librime_version(BIN_DIR / "rime.dll"),
            "bytes": (BIN_DIR / "rime.dll").stat().st_size,
        },
        shared_dir=_dir_summary(SHARED_DIR),
        frost_repo=FROST_REPO,
        frost_commit=FROST_COMMIT,
        frost_commit_date=FROST_COMMIT_DATE,
        user_dir=_dir_summary(USER_DIR),
        patch_file=patch.name,
        patch_sha256=_sha256(patch),
    )
    out = MANIFEST_DIR / "runtime.json"
    out.write_text(json.dumps(asdict(m), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[manifest] {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Setup isolated Rime runtime for evaluation")
    ap.add_argument("--weasel-dir", default=None, help="Weasel 安装目录（含 rime.dll 与 data/）")
    args = ap.parse_args()

    weasel = _find_weasel(args.weasel_dir)
    print(f"[weasel] {weasel}")
    _copy_dll(weasel)
    _copy_shared(weasel)
    _clone_frost()
    patch = _write_patch()
    _write_manifest(weasel, patch)
    print("done.")


if __name__ == "__main__":
    sys.exit(main())
