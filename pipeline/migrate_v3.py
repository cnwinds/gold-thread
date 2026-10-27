"""v2 -> v3 迁移：python -m pipeline.migrate_v3 [--config PATH] [--dry-run]

1. 有标注需要改动时，先备份 02_gold/annotations/ 到 00_state/backup_v2_annotations_<ts>/；
2. human_review.items 只保留人工 step(exclude|keep) 与 rewrite=edited+edited_text，模型改写的采纳/拒绝作废；
3. human_review.decision：rejected 保留（admission 视为 blocked_human_rejected），approved 改记为 legacy_decision，
   finalized 字段移除；review_rounds 原样保留为历史（不再被读取）；
4. config/pipeline.yaml 写入 v3 新键与默认值（ruamel 往返保留注释），synth.eval_projects 固定为当前切分。
幂等：重复运行不出错，结果不变。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .common.config import CONFIG_PATH, load_config, stage_dirs
from .common.store import load_index, now_iso, read_json, write_json_atomic

_DROP_HR_KEYS = ("finalized", "finalized_at")

# (路径, 值, 是否强制覆盖)
_CONFIG_SET: List[tuple] = [
    ("gold.fix_missing_thinking", False, True),
    ("review_sampling.rate", 0.15, False),
    ("review_sampling.min_per_session", 5, False),
    ("synth.max_target_thinking_chars", 4500, False),
    ("synth.chars_per_token", 1.8, False),
    ("synth.cutoff_tokens.sft", 16384, False),
    ("synth.cutoff_tokens.dpo", 8192, False),
    ("synth.dpo_window_tokens", 8000, False),
    ("synth.trajectories", False, False),
    ("synth.dpo.from_negative_steps", False, True),
    ("synth.dpo_review", True, False),
]
_CONFIG_DROP = [
    "judge.decisions.rewrite",
    "synth.weights",
    "synth.formats",
    "synth.eval_ratio",
    "synth.dpo.from_review_rewrites",
]


def migrate_items(items: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for mid, it in (items or {}).items():
        if not isinstance(it, dict):
            continue
        new: Dict[str, Any] = {}
        if it.get("step") in ("exclude", "keep"):
            new["step"] = it["step"]
        if it.get("rewrite") == "edited" and (it.get("edited_text") or "").strip():
            new["rewrite"] = "edited"
            new["edited_text"] = it["edited_text"]
        if (it.get("comment") or "").strip():
            new["comment"] = it["comment"]
        if new:
            out[mid] = new
    return out


def migrate_annotation(ann: Dict[str, Any]) -> Dict[str, Any]:
    """返回迁移后的标注（不修改入参）；已迁移的标注再跑结果不变。"""
    ann = json.loads(json.dumps(ann, ensure_ascii=False))
    hr = ann.get("human_review")
    if isinstance(hr, dict):
        hr["items"] = migrate_items(hr.get("items") or {})
        dec = hr.get("decision")
        if dec == "approved":
            hr["legacy_decision"] = "approved"
            hr["legacy_decided_at"] = hr.get("decided_at")
            hr["decision"] = None
        elif dec not in ("rejected", None):
            hr["decision"] = None
        for k in _DROP_HR_KEYS:
            hr.pop(k, None)
        hr.pop("ignore_model_review", None)
    ann.setdefault("migrated_v3", now_iso())
    return ann


def _legacy_eval_projects(cfg: Dict[str, Any]) -> List[str]:
    """复现 v2 的切分（eval_projects 显式值，否则按字母序取最后 ratio 比例的项目）。"""
    scfg = cfg.get("synth", {})
    explicit = list(scfg.get("eval_projects") or [])
    if explicit:
        return explicit
    idx = load_index(stage_dirs(cfg)["gold"] / "index.json")
    unique = sorted({e.get("project_group", "unknown") for e in (idx.get("sessions") or {}).values()})
    ratio = float(scfg.get("eval_ratio", 0.25) or 0.0)
    if ratio <= 0 or len(unique) < 2:
        return []
    n_eval = max(1, round(len(unique) * ratio))
    return unique[-n_eval:]


def _get(node: Any, parts: List[str]) -> Any:
    for p in parts:
        if not hasattr(node, "get"):
            return None
        node = node.get(p)
    return node


def patch_config(path: Path, eval_projects: List[str], log=print, dry_run: bool = False) -> List[str]:
    try:
        from ruamel.yaml import YAML  # noqa: PLC0415
    except ImportError:
        log("[migrate] 未安装 ruamel.yaml，跳过配置迁移（请手工按 redesign-spec 写入新键）")
        return []
    if not path.exists():
        log(f"[migrate] 配置文件不存在，跳过: {path}")
        return []
    yaml = YAML()
    yaml.preserve_quotes = True
    yaml.width = 4096
    data = yaml.load(path.read_text(encoding="utf-8"))
    changes: List[str] = []

    def _ensure_map(parts: List[str]):
        node = data
        for p in parts:
            if node.get(p) is None:
                node[p] = {}
            node = node[p]
        return node

    for key, val, force in _CONFIG_SET:
        parts = key.split(".")
        parent = _ensure_map(parts[:-1])
        cur = parent.get(parts[-1])
        if (cur is None and parts[-1] not in parent) or (force and cur != val):
            parent[parts[-1]] = val
            changes.append(f"set {key}={val}")
    for key in _CONFIG_DROP:
        parts = key.split(".")
        parent = _get(data, parts[:-1])
        if hasattr(parent, "pop") and parts[-1] in parent:
            parent.pop(parts[-1])
            changes.append(f"drop {key}")
    review = data.get("review")
    if hasattr(review, "keys") and set(review.keys()) - {"enabled"}:
        data.pop("review")
        changes.append("drop review.*（旧模型评审轮次）")
    synth = _ensure_map(["synth"])
    if list(synth.get("eval_projects") or []) != list(eval_projects) and eval_projects:
        synth["eval_projects"] = list(eval_projects)
        changes.append(f"set synth.eval_projects={eval_projects}")
    if changes and not dry_run:
        import io  # noqa: PLC0415

        buf = io.StringIO()
        yaml.dump(data, buf)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(buf.getvalue(), encoding="utf-8")
        tmp.replace(path)
    return changes


def run(cfg: Optional[Dict[str, Any]] = None, config_path: Optional[Path] = None, log=print,
        dry_run: bool = False) -> Dict[str, Any]:
    cfg = cfg or load_config(config_path)
    dirs = stage_dirs(cfg)
    ann_dir = dirs["gold"] / "annotations"
    ts = time.strftime("%Y%m%d-%H%M%S")
    backup = None
    pending: List[tuple] = []

    stats = {"files": 0, "changed": 0, "items_before": 0, "items_after": 0,
             "rewrite_dropped": 0, "edited_kept": 0, "step_kept": 0,
             "legacy_approved": 0, "rejected_kept": 0, "finalized_removed": 0}
    for p in sorted(ann_dir.glob("*.json")) if ann_dir.exists() else []:
        ann = read_json(p, default=None)
        if not isinstance(ann, dict):
            continue
        stats["files"] += 1
        hr = ann.get("human_review") or {}
        items = hr.get("items") or {}
        stats["items_before"] += len(items)
        stats["rewrite_dropped"] += sum(1 for it in items.values()
                                        if isinstance(it, dict) and it.get("rewrite") in ("accepted", "rejected"))
        if "finalized" in hr:
            stats["finalized_removed"] += 1
        new = migrate_annotation(ann)
        nhr = new.get("human_review") or {}
        nitems = nhr.get("items") or {}
        stats["items_after"] += len(nitems)
        stats["edited_kept"] += sum(1 for it in nitems.values() if it.get("rewrite") == "edited")
        stats["step_kept"] += sum(1 for it in nitems.values() if it.get("step"))
        stats["legacy_approved"] += int(nhr.get("legacy_decision") == "approved")
        stats["rejected_kept"] += int(nhr.get("decision") == "rejected")
        before = hashlib.sha1(json.dumps(ann, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        after = hashlib.sha1(json.dumps(new, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if before != after:
            stats["changed"] += 1
            pending.append((p, new))

    if pending and not dry_run:
        backup = dirs["state"] / f"backup_v2_annotations_{ts}"
        if backup.exists():
            backup = dirs["state"] / f"backup_v2_annotations_{ts}_{int(time.time() * 1000) % 1000:03d}"
        shutil.copytree(ann_dir, backup)
        log(f"[migrate] 已备份标注 -> {backup}")
        for p, new in pending:
            write_json_atomic(p, new)

    eval_projects = _legacy_eval_projects(cfg)
    cpath = Path(cfg.get("_config_path") or config_path or CONFIG_PATH)
    changes = patch_config(cpath, eval_projects, log=log, dry_run=dry_run)
    for c in changes:
        log(f"[migrate] config: {c}")
    log(f"[migrate] 标注 {stats['files']} 个，改动 {stats['changed']}；items {stats['items_before']}->{stats['items_after']}，"
        f"作废模型改写处置 {stats['rewrite_dropped']}，保留人工手改 {stats['edited_kept']} / 步骤处置 {stats['step_kept']}；"
        f"approved->legacy {stats['legacy_approved']}，驳回保留 {stats['rejected_kept']}")
    return {"backup": str(backup) if backup else None, "stats": stats, "config_changes": changes,
            "eval_projects": eval_projects}


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GoldThread v2 -> v3 标注与配置迁移")
    ap.add_argument("--config", help="配置文件路径")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    res = run(config_path=Path(args.config) if args.config else None, dry_run=args.dry_run)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
