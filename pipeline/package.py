"""训练交付包：把一个 release 目录 + 训练配置/脚本打成 zip，交给下游 AI 直接训练。

产出 data/03_train/delivery/goldthread-<version>.zip，zip 内是一个平铺的 03_train/ 目录
（与 START_HERE.md 约定一致：解压到 /data/goldthread，yaml 的 dataset_dir 指向 /data/goldthread/03_train）：
    03_train/README.txt / MANIFEST.json
    03_train/START_HERE.md / handoff.md       训练交接文档（data/03_train 下的受控版本）
    03_train/train_*.yaml / eval_sft.yaml      数据集名为 gt_* 键（旧名打包时自动映射）
    03_train/train_lowmem.py / lowmem_dpo.py / train_monitor.py / check_env.py / check_data.py
    03_train/ds_z*_config.json                 DeepSpeed 配置（存在才打包）
    03_train/*.jsonl + dataset_info.json + manifest.json   release 的全部文件

数据只来自 release（已审核批准、契约通过、冻结版本）；stage3 不再打包。
"""
from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.common.config import load_config, stage_dirs
from pipeline.common.store import now_iso, read_json

ROOT_DIR = "03_train"

# data/03_train 下随包分发的训练配置与脚本（glob 模式；不存在的跳过）
META_PATTERNS = [
    "START_HERE.md",
    "handoff.md",
    "RESULT.md",
    "train_*.yaml",
    "eval_sft*.yaml",
    "train_lowmem.py",
    "lowmem_dpo.py",
    "train_monitor.py",
    "check_env.py",
    "check_data.py",
    "smoke_infer_merged.py",
    "verify_longctx.py",
    "reasoning_proxy.py",
    "serve_*.sh",
    "ds_z*_config.json",
]

# 受控 yaml 仍使用 v2 时代的数据集名；打包时映射到 release 的 dataset_info 键
_DATASET_RENAMES = [
    (re.compile(r"\bpi_dpo_preference_pairs_(train|eval)_v2w\b"), r"gt_dpo_w_\1"),
    (re.compile(r"\bpi_dpo_preference_pairs_(train|eval)(?:_v2)?\b"), r"gt_dpo_\1"),
    (re.compile(r"\bpi_sft_step_windows_(train|eval)(?:_v2)?\b"), r"gt_sft_\1"),
]


def patch_yaml(yaml_text: str) -> str:
    """dataset / eval_dataset 的旧数据集名映射到 gt_* 键；dataset_dir 不动。"""
    lines = []
    for line in yaml_text.splitlines():
        s = line.strip()
        if s.startswith(("dataset:", "eval_dataset:")):
            for pat, rep in _DATASET_RENAMES:
                line = pat.sub(rep, line)
        lines.append(line)
    return "\n".join(lines) + "\n"


def _meta_files(train_root: Path) -> List[Path]:
    seen: Dict[str, Path] = {}
    for pat in META_PATTERNS:
        for p in sorted(train_root.glob(pat)):
            if p.is_file():
                seen.setdefault(p.name, p)
    return list(seen.values())


def _readme(version: str, manifest: Dict[str, Any]) -> str:
    c = manifest.get("counts") or {}
    return f"""GoldThread 训练交付包 · 发布 {version}
=========================================================

数据来自已审核批准、契约校验通过的冻结发布（data/manifest.json 有逐文件 sha256 与排除明细）。

快速开始：
1. unzip goldthread-{version}.zip -d /data/goldthread && cd /data/goldthread/03_train
   （yaml 的 dataset_dir 是 /data/goldthread/03_train；放到别处就改 dataset_dir）
2. 先读 START_HERE.md，细节见 handoff.md
3. 27B 一律用 train_lowmem.py 启动（参数与 llamafactory-cli train 相同）

数据集（dataset_info.json，manifest.json 有逐文件 sha256 与排除明细）：
  gt_sft_train / gt_sft_eval       SFT 单步窗口
  gt_dpo_train / gt_dpo_eval       DPO 偏好对
  gt_dpo_w_train / gt_dpo_w_eval   DPO 窗口裁剪版（显存友好）

数据规模：SFT train {c.get('sft_train', 0)} / eval {c.get('sft_eval', 0)}，DPO train {c.get('dpo_train', 0)} / eval {c.get('dpo_eval', 0)}
发布时间：{manifest.get('created_at', '—')}
"""


def build_release_zip(release_dir: Path | str, cfg: Optional[Dict[str, Any]] = None, log=None) -> Dict[str, Any]:
    """基于 release 目录打包；同一发布已打过且比 manifest 新则直接复用。"""
    cfg = cfg or load_config()
    release_dir = Path(release_dir)
    manifest = read_json(release_dir / "manifest.json", default=None)
    if not isinstance(manifest, dict):
        raise FileNotFoundError(f"不是有效的发布目录（缺 manifest.json）: {release_dir}")
    version = str(manifest.get("version") or release_dir.name)
    train_root = stage_dirs(cfg)["train"]
    out_dir = train_root / "delivery"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"goldthread-{version}.zip"
    metas = _meta_files(train_root)
    newest_src = max([(release_dir / "manifest.json").stat().st_mtime] + [p.stat().st_mtime for p in metas])
    if zip_path.exists() and zip_path.stat().st_mtime >= newest_src:
        return {"zip_path": str(zip_path), "zip_name": zip_path.name, "version": version, "reused": True,
                "size_bytes": zip_path.stat().st_size}

    files: List[Dict[str, Any]] = []
    tmp = zip_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        readme = _readme(version, manifest)
        zf.writestr(f"{ROOT_DIR}/README.txt", readme)
        files.append({"path": "README.txt", "size": len(readme.encode("utf-8"))})
        for src in metas:
            if src.suffix == ".yaml":
                content = patch_yaml(src.read_text(encoding="utf-8"))
                zf.writestr(f"{ROOT_DIR}/{src.name}", content)
                files.append({"path": src.name, "size": len(content.encode("utf-8"))})
            else:
                zf.write(src, arcname=f"{ROOT_DIR}/{src.name}")
                files.append({"path": src.name, "size": src.stat().st_size})
        for src in sorted(release_dir.iterdir()):
            if src.is_file():
                zf.write(src, arcname=f"{ROOT_DIR}/{src.name}")
                files.append({"path": src.name, "size": src.stat().st_size})
        pkg_manifest = {"package": zip_path.name, "version": version, "generated_at": now_iso(),
                        "counts": manifest.get("counts") or {}, "files": files}
        zf.writestr(f"{ROOT_DIR}/MANIFEST.json", json.dumps(pkg_manifest, ensure_ascii=False, indent=2))
    tmp.replace(zip_path)
    res = {"zip_path": str(zip_path), "zip_name": zip_path.name, "version": version, "reused": False,
           "size_bytes": zip_path.stat().st_size, "file_count": len(files) + 1}
    if log:
        log(f"[package] 交付包已生成: {zip_path.name} ({res['size_bytes'] / 1048576:.1f} MB, {res['file_count']} 个文件)")
    return res


def build_package_from_release(cfg: Optional[Dict[str, Any]] = None, version: Optional[str] = None,
                               log=None) -> Path:
    """按版本号（默认 LATEST）打包，返回 zip 路径。"""
    from pipeline import release  # noqa: PLC0415

    cfg = cfg or load_config()
    if not version:
        latest = release.latest_release(cfg)
        if not latest:
            raise FileNotFoundError("还没有发布，请先运行 release")
        version = latest["version"]
    rel_dir = release.releases_dir(cfg) / version
    if not rel_dir.is_dir():
        raise FileNotFoundError(f"发布版本不存在: {version}")
    return Path(build_release_zip(rel_dir, cfg, log=log)["zip_path"])
