"""发布：只收已批准且契约通过的候选样本，冻结为带版本号的 release 目录。

data/03_train/releases/<vYYYYMMDD-HHMM-content8>/
    sft.train.jsonl / sft.eval.jsonl / dpo.train.jsonl / dpo.eval.jsonl
    dpo_w.train.jsonl / dpo_w.eval.jsonl（DPO 窗口裁剪版）
    dataset_info.json / manifest.json
data/03_train/releases/LATEST 写入最新版本号。
"""
from __future__ import annotations

import copy
import hashlib
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import contract, sample_review
from . import steps as stepcat
from .common.config import config_hash, stage_dirs
from .common.store import now_iso, read_json, sha256_file, write_json_atomic, write_jsonl_atomic

FILES = ("sft.train.jsonl", "sft.eval.jsonl", "dpo.train.jsonl", "dpo.eval.jsonl",
         "dpo_w.train.jsonl", "dpo_w.eval.jsonl")

_SGPT_TAGS = {
    "role_tag": "from", "content_tag": "value", "user_tag": "human",
    "assistant_tag": "gpt", "system_tag": "system", "observation_tag": "observation",
}
_TRUNC_MARK = "\n…[truncated]…\n"


def releases_dir(cfg: Dict[str, Any]) -> Path:
    return stage_dirs(cfg)["train"] / "releases"


def dataset_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    for kind in ("sft", "dpo", "dpo_w"):
        for sp in ("train", "eval"):
            entry: Dict[str, Any] = {
                "file_name": f"{kind}.{sp}.jsonl",
                "formatting": "sharegpt",
                "columns": {"messages": "conversations", "tools": "tools"},
                "tags": dict(_SGPT_TAGS),
            }
            if kind != "sft":
                entry["ranking"] = True
                entry["columns"] = {"messages": "conversations", "chosen": "chosen",
                                    "rejected": "rejected", "tools": "tools"}
            info[f"gt_{kind}_{sp}"] = entry
    return info


# ---------------------------------------------------------------------------
# DPO 窗口裁剪（原 data/03_train/prep_dpo_window.py，改为截断而不丢样本）
# ---------------------------------------------------------------------------

def window_dpo(sample: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """从头部丢旧步（保留 system + 根任务），仍超预算则截断最旧的 observation 内容，不丢整条。"""
    budget = int((cfg.get("synth") or {}).get("dpo_window_tokens", 8000))
    conv = copy.deepcopy(sample.get("conversations") or [])
    head_n = 2 if conv and conv[0].get("from") == "system" else 1
    head, body = conv[:head_n], conv[head_n:]
    resp = max(len(str((sample.get("chosen") or {}).get("value", ""))),
               len(str((sample.get("rejected") or {}).get("value", ""))))
    tools_len = len(str(sample.get("tools") or ""))

    def _tok(c: List[Dict[str, Any]]) -> int:
        return contract.est_tokens(sum(len(str(x.get("value", ""))) for x in head + c) + resp + tools_len, cfg)

    orig_groups = len(body) // 2
    # body = gpt, obs, gpt, obs, ..., obs（成对丢弃以保持交替）
    while len(body) > 1 and _tok(body) > budget:
        body = body[2:]
    truncated = 0
    if _tok(body) > budget:
        cpt = float((cfg.get("synth") or {}).get("chars_per_token", 1.8) or 1.8)
        for i, c in enumerate(body):
            if _tok(body) <= budget:
                break
            if c.get("from") != "observation":
                continue
            over_chars = int((_tok(body) - budget) * cpt) + len(_TRUNC_MARK) + 1
            val = str(c.get("value", ""))
            keep = max(200, len(val) - over_chars)
            if keep >= len(val):
                continue
            body[i] = {**c, "value": val[: keep // 2] + _TRUNC_MARK + val[-(keep - keep // 2):]}
            truncated += 1
    out = copy.deepcopy(sample)
    out["conversations"] = head + body
    md = out.setdefault("metadata", {})
    md["window"] = {"kept_steps": len(body) // 2, "orig_steps": orig_groups, "truncated_observations": truncated,
                    "est_tokens": _tok(body), "budget": budget}
    return out


# ---------------------------------------------------------------------------
# 发布
# ---------------------------------------------------------------------------

def _apply_edit(sample: Dict[str, Any], edited: str) -> Dict[str, Any]:
    out = copy.deepcopy(sample)
    if (out.get("metadata") or {}).get("kind") == "dpo" or "chosen" in out:
        out["chosen"] = {**out["chosen"], "value": contract.replace_think(str(out["chosen"].get("value", "")), edited)}
    else:
        conv = out.get("conversations") or []
        if conv and conv[-1].get("from") == "gpt":
            conv[-1] = {**conv[-1], "value": contract.replace_think(str(conv[-1].get("value", "")), edited)}
    out.setdefault("metadata", {})["human_edited_thinking"] = True
    return out


def _export(sample: Dict[str, Any]) -> Dict[str, Any]:
    """发布行：sharegpt 列 + 精简 metadata。"""
    md = sample.get("metadata") or {}
    row: Dict[str, Any] = {"conversations": sample.get("conversations") or [], "tools": sample.get("tools") or ""}
    if md.get("kind") == "dpo":
        row["chosen"] = sample.get("chosen")
        row["rejected"] = sample.get("rejected")
    row["metadata"] = {k: md.get(k) for k in ("sample_id", "kind", "session_id", "project_group", "split",
                                              "tier", "content_hash") if k in md}
    if md.get("window"):
        row["metadata"]["window"] = md["window"]
    if md.get("human_edited_thinking"):
        row["metadata"]["human_edited_thinking"] = True
    return row


def build_release(cfg: Dict[str, Any], log=None) -> Dict[str, Any]:
    log = log or (lambda *_: None)
    candidates = sample_review.load_candidates(cfg)
    if not candidates:
        raise RuntimeError("没有候选样本，请先运行 stage3")
    store = sample_review.load(cfg)
    excluded: Counter = Counter()
    excluded_samples: List[Dict[str, Any]] = []
    approved: List[Dict[str, Any]] = []
    approved_by: Counter = Counter()

    for c in candidates:
        md = c.get("metadata") or {}
        sid = md.get("sample_id")
        st = sample_review.status(c, store)
        if st != "approved":
            excluded[f"status:{st}"] += 1
            continue
        rec = (store.get("items") or {}).get(sid) or {}
        s = _apply_edit(c, rec["edited_thinking"]) if (rec.get("edited_thinking") or "").strip() else copy.deepcopy(c)
        s["conversations"] = contract.normalize_conversation(s.get("conversations") or [])
        issues = (contract.validate_dpo(s, cfg, check_length=False) if md.get("kind") == "dpo"
                  else contract.validate_sft(s, cfg))
        bad = [i for i in issues if i.get("level") in ("error", "warn")]
        if bad:
            code = f"contract_{bad[0]['level']}:{bad[0]['code']}"
            excluded[code] += 1
            excluded_samples.append({"sample_id": sid, "reason": code, "issues": bad})
            continue
        approved.append(s)
        approved_by[rec.get("by", "human")] += 1

    split_issues = contract.validate_split(approved)
    drop_ids = {i.get("sample_id") for i in split_issues if i.get("level") == "error"}
    if drop_ids:
        for i in split_issues:
            if i.get("sample_id") in drop_ids:
                excluded[f"split_{i['code']}"] += 1
                excluded_samples.append({"sample_id": i.get("sample_id"), "reason": f"split:{i['code']}",
                                         "issues": [i]})
        approved = [s for s in approved if (s.get("metadata") or {}).get("sample_id") not in drop_ids]

    if not approved:
        raise RuntimeError("没有已批准且契约通过的样本，不生成空发布")

    buckets: Dict[str, List[Dict[str, Any]]] = {f: [] for f in FILES}
    window_stats = {"windowed": 0, "truncated": 0, "dpo_too_long_unwindowed": 0, "dpo_w_invalid": 0}
    for s in sorted(approved, key=lambda x: str((x.get("metadata") or {}).get("sample_id"))):
        md = s["metadata"]
        sp = "eval" if md.get("split") == "eval" else "train"
        if md.get("kind") == "dpo":
            # 未裁剪版只收不超 cutoff 的；裁剪版裁剪后再完整校验
            if contract.has_warn(contract.validate_dpo(s, cfg)):
                window_stats["dpo_too_long_unwindowed"] += 1
            else:
                buckets[f"dpo.{sp}.jsonl"].append(_export(s))
            w = window_dpo(s, cfg)
            wmd = w["metadata"]["window"]
            if wmd["kept_steps"] < wmd["orig_steps"]:
                window_stats["windowed"] += 1
            if wmd["truncated_observations"]:
                window_stats["truncated"] += 1
            w_issues = contract.validate_dpo(w, cfg)
            if contract.has_error(w_issues) or contract.has_warn(w_issues):
                window_stats["dpo_w_invalid"] += 1
                excluded_samples.append({"sample_id": md.get("sample_id"), "reason": "dpo_w_contract",
                                         "issues": w_issues})
                continue
            buckets[f"dpo_w.{sp}.jsonl"].append(_export(w))
        else:
            buckets[f"sft.{sp}.jsonl"].append(_export(s))

    content8 = hashlib.sha1("\n".join(sorted(str(s["metadata"].get("content_hash")) for s in approved))
                            .encode("utf-8")).hexdigest()[:8]
    ver = f"v{time.strftime('%Y%m%d-%H%M')}-{content8}"
    root = releases_dir(cfg)
    final = root / ver
    tmp = root / f".{ver}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    files_meta: Dict[str, Any] = {}
    for name in FILES:
        n = write_jsonl_atomic(tmp / name, buckets[name])
        files_meta[name] = {"count": n, "sha256": sha256_file(tmp / name)}
    write_json_atomic(tmp / "dataset_info.json", dataset_info())

    summary = read_json(sample_review.candidates_dir(cfg) / "summary.json", default={}) or {}
    manifest = {
        "version": ver,
        "created_at": now_iso(),
        "config_hash": config_hash(cfg),
        "candidates_generated_at": summary.get("generated_at"),
        "candidates_config_hash": summary.get("config_hash"),
        "files": files_meta,
        "counts": {
            "sft_train": files_meta["sft.train.jsonl"]["count"], "sft_eval": files_meta["sft.eval.jsonl"]["count"],
            "dpo_train": files_meta["dpo.train.jsonl"]["count"], "dpo_eval": files_meta["dpo.eval.jsonl"]["count"],
        },
        "excluded": dict(excluded),
        "excluded_samples": excluded_samples[:500],
        "review_snapshot": {"approved": len(approved), "approved_by": dict(approved_by),
                            "candidates": len(candidates),
                            "store_items": len(store.get("items") or {})},
        "contract": {"split_issues": split_issues, "excluded_by_contract": sum(
            v for k, v in excluded.items() if k.startswith("contract_"))},
        "dpo_window": window_stats,
        "sessions": sorted({str(s["metadata"].get("session_id")) for s in approved}),
        "dataset_info_keys": list(dataset_info().keys()),
    }
    write_json_atomic(tmp / "manifest.json", manifest)
    if final.exists():
        shutil.rmtree(final)
    tmp.rename(final)
    (root / "LATEST").write_text(ver + "\n", encoding="utf-8")
    stepcat.emit(log, "r.release", len(approved), len(approved), ver)
    log(f"[release] {ver}：SFT train {manifest['counts']['sft_train']} / eval {manifest['counts']['sft_eval']}，"
        f"DPO train {manifest['counts']['dpo_train']} / eval {manifest['counts']['dpo_eval']}；"
        f"排除 {sum(excluded.values())}（{dict(excluded)}）")
    return {"version": ver, "path": str(final), "manifest": manifest}


def list_releases(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    root = releases_dir(cfg)
    out: List[Dict[str, Any]] = []
    if not root.exists():
        return out
    for d in root.iterdir():
        if not d.is_dir() or d.name.startswith("."):
            continue
        m = read_json(d / "manifest.json", default=None)
        if not isinstance(m, dict):
            continue
        out.append({"version": m.get("version", d.name), "created_at": m.get("created_at"),
                    "counts": m.get("counts") or {}, "path": str(d),
                    "excluded": m.get("excluded") or {}, "review_snapshot": m.get("review_snapshot") or {}})
    out.sort(key=lambda r: (str(r.get("created_at") or ""), r["version"]), reverse=True)
    return out


def latest_release(cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    root = releases_dir(cfg)
    latest = root / "LATEST"
    rels = list_releases(cfg)
    if latest.exists():
        ver = latest.read_text(encoding="utf-8").strip()
        hit = next((r for r in rels if r["version"] == ver), None)
        if hit:
            return hit
    return rels[0] if rels else None


def run(force: bool = False, log=print, cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from .common.config import load_config  # noqa: PLC0415

    cfg = cfg or load_config()
    res = build_release(cfg, log=log)
    return {"stage": "release", "version": res["version"], "path": res["path"], "counts": res["manifest"]["counts"],
            "excluded": res["manifest"]["excluded"]}
