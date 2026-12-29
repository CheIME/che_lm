"""从 Hugging Face 拉取知意各版 ONNX 模型到隔离目录（幂等）。

    evals/zhiyi/models/<name>/onnx/...     模型文件
    evals/zhiyi/manifests/models.json      来源 repo / revision / sha256 / 体积

用法（仓库根目录）：
    uv run python scripts/eval/fetch_zhiyi_models.py
    uv run python scripts/eval/fetch_zhiyi_models.py --only feather mini
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
RT = REPO_ROOT / "evals" / "zhiyi"
MODELS_DIR = RT / "models"
MANIFEST = RT / "manifests" / "models.json"

# HF 上维护中的 4 个选词/组句模型。int8 版优先（输入法实际用的），mini 用 w4。
MODELS: dict[str, dict] = {
    "feather": {
        "repo": "zhiyi-ime/zhiyi-zhen-feather-E25M",
        "subdir": "onnx",
        "graph": "laya.feather.onnx",
        "note": "zhen-feather-1225，输入法 1.8.2 起默认；8 层宽 256 + 4 层解码器",
    },
    "mini": {
        "repo": "zhiyi-ime/zhiyi-zhen-mini-E15M",
        "subdir": "onnx/w4",
        "graph": "laya.mini.w4.onnx",
        "note": "zhen-mini，手机用 4 位权重；输入法未接入",
    },
    "flash": {
        "repo": "zhiyi-ime/zhiyi-ml-flash-E73M",
        "subdir": "onnx/int8",
        "graph": "laya.one.next.w8.onnx",
        "note": "ML-Flash，8 层多语言；1.7.0 起默认（slim 版）",
    },
    "pumpkin": {
        "repo": "zhiyi-ime/zhiyi-ml-pumpkin-E92M",
        "subdir": "onnx/int8",
        "graph": "laya.one.next.w8.onnx",
        "note": "ML-pumpkin，12 层多语言；输入法未接入",
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _snapshot(repo: str, subdir: str, dest: Path) -> str:
    from huggingface_hub import snapshot_download

    local = snapshot_download(
        repo_id=repo,
        allow_patterns=[f"{subdir}/*", "example.py", "README.md"],
    )
    # 复制到隔离目录（HF cache 里的文件是 symlink，复制时解析）
    import shutil

    dest.mkdir(parents=True, exist_ok=True)
    src_dir = Path(local) / subdir
    if not src_dir.is_dir():
        raise SystemExit(f"{subdir} not found in {repo}")
    dst_sub = dest / "onnx"
    if dst_sub.exists():
        shutil.rmtree(dst_sub)
    shutil.copytree(src_dir, dst_sub)
    for extra in ("example.py", "README.md"):
        p = Path(local) / extra
        if p.is_file():
            shutil.copy2(p, dest / extra)
    # 读 revision（commit）
    ref_path = Path(local).parent.parent / "refs" / "main"
    rev = ref_path.read_text(encoding="utf-8").strip() if ref_path.is_file() else "unknown"
    return rev


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch Zhiyi ONNX models into evals/zhiyi/")
    ap.add_argument("--only", nargs="*", default=None, help="只拉指定模型：" + " ".join(MODELS))
    args = ap.parse_args()
    names = args.only or list(MODELS)
    unknown = set(names) - set(MODELS)
    if unknown:
        raise SystemExit(f"unknown model(s): {sorted(unknown)}")

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.is_file() else {}

    for name in names:
        spec = MODELS[name]
        dest = MODELS_DIR / name
        graph = dest / "onnx" / spec["graph"]
        print(f"[{name}] {spec['repo']} ({spec['subdir']})")
        rev = _snapshot(spec["repo"], spec["subdir"], dest)
        if not graph.is_file():
            raise SystemExit(f"graph missing after download: {graph}")
        files = sorted(p for p in (dest / "onnx").iterdir() if p.is_file())
        entry = {
            "repo": spec["repo"],
            "revision": rev,
            "subdir": spec["subdir"],
            "graph": spec["graph"],
            "note": spec["note"],
            "files": {
                p.name: {"bytes": p.stat().st_size, "sha256": _sha256(p)}
                for p in files
                if p.suffix in {".onnx", ".json"}
            },
            "total_bytes": sum(p.stat().st_size for p in files),
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        manifest[name] = entry
        print(
            f"  rev {rev[:10]}  graph {graph.name} {graph.stat().st_size / 1e6:.1f} MB  total {entry['total_bytes'] / 1e6:.1f} MB"
        )
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"manifest: {MANIFEST}")


if __name__ == "__main__":
    sys.exit(main())
