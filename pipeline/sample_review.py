"""样本审核：审最终候选样本。默认拒绝（未批准不进发布）；必审 + 抽样分层；线程安全原子写。

存储 data/02_gold/sample_reviews.json：
{"version":1,"items":{"<sample_id>":{"content_hash","decision","reason","note","by","at","edited_thinking"}}}
"""
from __future__ import annotations

import math
import threading
from typing import Any, Dict, List, Optional

from .common.config import stage_dirs
from .common.store import now_iso, read_json, write_json_atomic

_LOCK = threading.Lock()

REJECT_REASONS = ("hallucinated_result", "incoherent", "bad_action", "dpo_not_better", "format", "other")


def _path(cfg: Dict[str, Any]):
    return stage_dirs(cfg)["gold"] / "sample_reviews.json"


def load(cfg: Dict[str, Any]) -> Dict[str, Any]:
    store = read_json(_path(cfg), default=None)
    if not isinstance(store, dict) or "items" not in store:
        return {"version": 1, "items": {}}
    store.setdefault("version", 1)
    store.setdefault("items", {})
    return store


def _content_hash(sample: Dict[str, Any]) -> str:
    md = sample.get("metadata") or {}
    if md.get("content_hash"):
        return str(md["content_hash"])
    import hashlib  # noqa: PLC0415
    import json  # noqa: PLC0415

    blob = {k: sample.get(k) for k in ("conversations", "chosen", "rejected", "tools")}
    return hashlib.sha1(json.dumps(blob, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def _sid(sample: Dict[str, Any]) -> str:
    return str((sample.get("metadata") or {}).get("sample_id") or sample.get("sample_id") or "")


def status(sample: Dict[str, Any], store: Dict[str, Any]) -> str:
    """approved | rejected | pending | stale。未审即 pending（默认拒绝由发布层体现：只收 approved）。"""
    rec = (store.get("items") or {}).get(_sid(sample))
    if not rec:
        return "pending"
    if rec.get("content_hash") and rec["content_hash"] != _content_hash(sample):
        return "stale"
    return rec.get("decision") or "pending"


def decide(cfg: Dict[str, Any], sample: Dict[str, Any], decision: str, reason: str = "", note: str = "",
           edited_thinking: Optional[str] = None, by: str = "human") -> Dict[str, Any]:
    if decision not in ("approved", "rejected"):
        raise ValueError(f"decision 非法: {decision}")
    sid = _sid(sample)
    rec = {
        "content_hash": _content_hash(sample),
        "decision": decision,
        "reason": reason or "",
        "note": note or "",
        "by": by,
        "at": now_iso(),
    }
    if edited_thinking is not None:
        rec["edited_thinking"] = edited_thinking
    with _LOCK:
        store = load(cfg)
        store["items"][sid] = rec
        write_json_atomic(_path(cfg), store)
    return rec


def sample_quota(samples_of_session: List[Dict[str, Any]], cfg: Dict[str, Any]) -> List[str]:
    """sampled 档里需抽审的 sample_id，确定性：按 sha1(sample_id) 排序取前 max(min_per_session, ceil(rate*n))。"""
    import hashlib  # noqa: PLC0415

    rs = cfg.get("review_sampling") or {}
    rate = float(rs.get("rate", 0.15) or 0.0)
    min_per = int(rs.get("min_per_session", 5) or 0)
    sampled = [s for s in samples_of_session if (s.get("metadata") or {}).get("tier") == "sampled"]
    ids = sorted((_sid(s) for s in sampled), key=lambda x: hashlib.sha1(x.encode("utf-8")).hexdigest())
    if not ids:
        return []
    k = max(min_per, math.ceil(rate * len(ids)))
    return ids[:min(k, len(ids))]


def batch_approve_session(cfg: Dict[str, Any], session_id: str, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """仅 sampled 档：要求抽样配额全部已审且 approved，成功则把该会话 sampled 其余 pending 记为 approved/by=batch。"""
    sess = [c for c in reviewable(candidates) if (c.get("metadata") or {}).get("session_id") == session_id]
    sampled = [c for c in sess if (c.get("metadata") or {}).get("tier") == "sampled"]
    if not sampled:
        return {"ok": False, "reason": "no_sampled_candidates"}
    quota = set(sample_quota(sampled, cfg))
    with _LOCK:
        store = load(cfg)
        for c in sampled:
            if _sid(c) in quota and status(c, store) != "approved":
                return {"ok": False, "reason": "quota_not_fully_approved", "sample_id": _sid(c),
                        "status": status(c, store)}
        n = 0
        for c in sampled:
            if status(c, store) == "pending":
                store["items"][_sid(c)] = {
                    "content_hash": _content_hash(c), "decision": "approved",
                    "reason": "batch", "note": "", "by": "batch", "at": now_iso(),
                }
                n += 1
        write_json_atomic(_path(cfg), store)
    return {"ok": True, "approved": n, "session_id": session_id}


def _tier_rank(sample: Dict[str, Any], qids: set) -> int:
    md = sample.get("metadata") or {}
    if md.get("tier") == "must":
        return 0
    if _sid(sample) in qids:
        return 1
    return 2


def candidates_dir(cfg: Dict[str, Any]):
    return stage_dirs(cfg)["train"] / "candidates"


def load_candidates(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """读取 stage3 候选（SFT 在前，DPO 在后）。"""
    from .common.store import read_jsonl  # noqa: PLC0415

    d = candidates_dir(cfg)
    return read_jsonl(d / "sft.jsonl") + read_jsonl(d / "dpo.jsonl")


def find(candidates: List[Dict[str, Any]], sample_id: str) -> Optional[Dict[str, Any]]:
    return next((c for c in candidates if _sid(c) == sample_id), None)


def _cfg_or_default(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if cfg:
        return cfg
    from .common.config import load_config  # noqa: PLC0415

    return load_config()


def reviewable(candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """契约 error 的样本（contract_failed）不进可审队列。"""
    return [c for c in candidates if not (c.get("metadata") or {}).get("contract_failed")]


def quota_ids(candidates: List[Dict[str, Any]], cfg: Optional[Dict[str, Any]] = None) -> set:
    cfg = _cfg_or_default(cfg)
    by_session: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        by_session.setdefault((c.get("metadata") or {}).get("session_id"), []).append(c)
    ids: set = set()
    for sess in by_session.values():
        ids |= set(sample_quota(sess, cfg))
    return ids


def queue(candidates: List[Dict[str, Any]], store: Dict[str, Any], filters: Dict[str, Any],
          cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """过滤 + 排序：must 在前，抽样配额内的 sampled 次之，其余最后。

    filters.status 默认 pending（含 stale：内容已变需重审）；'all' 不过滤。
    """
    filters = filters or {}
    want_status = filters.get("status") or "pending"
    pool = reviewable(candidates)
    qids = quota_ids(pool, cfg)
    out: List[Dict[str, Any]] = []
    for c in pool:
        md = c.get("metadata") or {}
        st = status(c, store)
        if want_status != "all":
            if want_status == "pending" and st not in ("pending", "stale"):
                continue
            if want_status != "pending" and st != want_status:
                continue
        if any(filters.get(k) and md.get(k) != filters[k] for k in ("tier", "kind", "session_id", "split")):
            continue
        out.append(c)
    out.sort(key=lambda s: (_tier_rank(s, qids), str((s.get("metadata") or {}).get("session_id")), _sid(s)))
    return out


def stats(candidates: List[Dict[str, Any]], store: Dict[str, Any], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from collections import Counter  # noqa: PLC0415

    cfg = _cfg_or_default(cfg)
    failed = len(candidates) - len(reviewable(candidates))
    candidates = reviewable(candidates)
    by_tier, by_kind, by_status = Counter(), Counter(), Counter()
    by_session: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        md = c.get("metadata") or {}
        st = status(c, store)
        by_tier[md.get("tier")] += 1
        by_kind[md.get("kind")] += 1
        by_status[st] += 1
        by_session.setdefault(md.get("session_id"), []).append(c)
    sessions: Dict[str, Any] = {}
    must_pending = 0
    batchable = 0
    quota_pending = 0
    for sid, sess in by_session.items():
        quota = set(sample_quota(sess, cfg))
        sts = {_sid(c): status(c, store) for c in sess}
        quota_reviewed = sum(1 for q in quota if sts.get(q) in ("approved", "rejected"))
        quota_done = sum(1 for q in quota if sts.get(q) == "approved")
        must = [c for c in sess if (c.get("metadata") or {}).get("tier") == "must"]
        mp = sum(1 for c in must if sts[_sid(c)] in ("pending", "stale"))
        must_pending += mp
        quota_pending += len(quota) - quota_reviewed
        rest_pending = sum(1 for c in sess if (c.get("metadata") or {}).get("tier") == "sampled"
                           and _sid(c) not in quota and sts[_sid(c)] == "pending")
        can_batch = bool(quota) and quota_done == len(quota) and rest_pending > 0
        if can_batch:
            batchable += 1
        sessions[sid] = {
            "total": len(sess), "must": len(must), "must_pending": mp,
            "sampled": len(sess) - len(must),
            "quota": len(quota), "quota_reviewed": quota_reviewed, "quota_approved": quota_done,
            "batch_pending": rest_pending,
            "can_batch_approve": can_batch,
            "approved": sum(1 for v in sts.values() if v == "approved"),
            "pending": sum(1 for v in sts.values() if v == "pending"),
            "stale": sum(1 for v in sts.values() if v == "stale"),
            "rejected": sum(1 for v in sts.values() if v == "rejected"),
        }
    approved_by = Counter()
    for c in candidates:
        if status(c, store) == "approved":
            approved_by[((store.get("items") or {}).get(_sid(c)) or {}).get("by", "human")] += 1
    return {
        "total": len(candidates),
        "contract_failed": failed,
        "by_tier": dict(by_tier), "by_kind": dict(by_kind), "by_status": dict(by_status),
        "approved_by": dict(approved_by),
        "must_pending": must_pending, "quota_pending": quota_pending,
        "batchable_sessions": batchable,
        "sessions": sessions,
    }
