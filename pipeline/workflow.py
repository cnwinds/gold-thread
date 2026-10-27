"""工作流状态：采集 → 提纯 → 生成候选 → 审核 → 发布，给出每段状态、下一步与阻塞项。"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from . import admission, release, sample_review
from .common.config import stage_dirs
from .common.store import load_index, read_json

_STAGE_OF_JOB = {"stage1": "collect", "classify": "collect", "stage2": "purify", "stage3": "candidates",
                 "release": "release"}


def _mtime(p: Path) -> float:
    try:
        return p.stat().st_mtime
    except OSError:
        return 0.0


def _ann_mtime(ann_dir: Path) -> float:
    if not ann_dir.exists():
        return 0.0
    return max((_mtime(p) for p in ann_dir.glob("*.json")), default=0.0)


def workflow_state(cfg: Dict[str, Any], running_jobs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    dirs = stage_dirs(cfg)
    running_jobs = [j for j in (running_jobs or []) if j.get("status") in (None, "running", "queued")]
    running_stages = set()
    for j in running_jobs:
        st = j.get("stage")
        if st == "all":
            running_stages |= {"collect", "purify", "candidates"}
        elif st in _STAGE_OF_JOB:
            running_stages.add(_STAGE_OF_JOB[st])

    stages: List[Dict[str, Any]] = []
    blockers: List[Dict[str, Any]] = []

    # ---- 采集 ----
    raw_idx_p = dirs["raw"] / "index.json"
    raw_idx = load_index(raw_idx_p)
    n_raw = len(raw_idx.get("sessions") or {})
    labels: Dict[str, int] = {}
    for e in (raw_idx.get("sessions") or {}).values():
        labels[e.get("label", "pending")] = labels.get(e.get("label", "pending"), 0) + 1
    stages.append({"id": "collect", "name": "采集", "status": "done" if n_raw else "todo",
                   "summary": f"{n_raw} 条会话" if n_raw else "尚未采集",
                   "counts": {"sessions": n_raw, **labels}})

    # ---- 提纯 ----
    gold_idx_p = dirs["gold"] / "index.json"
    gold_idx = load_index(gold_idx_p)
    gold_sessions = gold_idx.get("sessions") or {}
    n_gold = len(gold_sessions)
    gate_states: Dict[str, int] = {}
    audit_missing: List[str] = []
    smap = admission.split_map([e.get("project_group", "unknown") for e in gold_sessions.values()], cfg)
    for sid, e in gold_sessions.items():
        ann = read_json(Path(e.get("annotation_file", "")), default={}) or {}
        g = admission.session_gate(e, ann, cfg, smap.get(e.get("project_group", "unknown"), "train"))
        gate_states[g["state"]] = gate_states.get(g["state"], 0) + 1
        if g["state"] == "blocked_audit_missing":
            audit_missing.append(sid)
    gold_stale = n_gold and _mtime(raw_idx_p) > _mtime(gold_idx_p)
    if not n_gold:
        p_status, p_sum = "todo", "尚未提纯"
    elif gold_stale:
        p_status, p_sum = "warn", "采集结果比提纯新，需重新提纯"
    elif audit_missing:
        p_status, p_sum = "warn", f"{n_gold} 条会话，{len(audit_missing)} 条质量审计缺失/失败"
    else:
        p_status, p_sum = "done", f"{n_gold} 条会话已提纯"
    stages.append({"id": "purify", "name": "提纯", "status": p_status, "summary": p_sum,
                   "counts": {"sessions": n_gold, "gate_states": gate_states}})
    if audit_missing:
        blockers.append({"level": "warn", "msg": f"{len(audit_missing)} 条会话质量审计缺失/失败，不会产出样本："
                                                 + ", ".join(s[:8] for s in audit_missing[:6]),
                         "action": {"type": "run", "stage": "stage2"}})

    # ---- 生成候选 ----
    cand_dir = sample_review.candidates_dir(cfg)
    summary_p = cand_dir / "summary.json"
    summary = read_json(summary_p, default=None) or {}
    cand = sample_review.load_candidates(cfg) if summary else []
    newest_input = max(_mtime(gold_idx_p), _ann_mtime(dirs["gold"] / "annotations"))
    cand_stale = bool(summary) and newest_input > _mtime(summary_p)
    counts = summary.get("counts") or {}
    if not summary:
        c_status, c_sum = ("todo", "尚未生成候选")
    elif cand_stale:
        c_status, c_sum = "warn", "提纯结果或人工标注比候选新，需重新生成"
    else:
        c_status = "done"
        c_sum = f"SFT {counts.get('sft', 0)} / DPO {counts.get('dpo', 0)} 条候选"
    stages.append({"id": "candidates", "name": "生成候选", "status": c_status, "summary": c_sum,
                   "counts": counts})
    if counts.get("contract_failed"):
        blockers.append({"level": "warn", "msg": f"{counts['contract_failed']} 条候选契约校验失败，已移出审核队列",
                         "action": {"type": "page", "page": "release", "params": {}}})

    # ---- 审核 ----
    store = sample_review.load(cfg)
    rst = sample_review.stats(cand, store, cfg) if cand else {}
    by_status = rst.get("by_status") or {}
    approved = int(by_status.get("approved", 0))
    if not cand:
        r_status, r_sum = "todo", "等待候选"
    elif rst.get("must_pending") or rst.get("quota_pending"):
        r_status = "warn"
        r_sum = f"必审待办 {rst.get('must_pending', 0)}，抽样待审 {rst.get('quota_pending', 0)}，已通过 {approved}"
    elif rst.get("batchable_sessions"):
        r_status, r_sum = "warn", f"{rst['batchable_sessions']} 个会话可批量通过，已通过 {approved}"
    else:
        r_status, r_sum = "done", f"已通过 {approved}，待审 {by_status.get('pending', 0)}"
    stages.append({"id": "review", "name": "审核", "status": r_status, "summary": r_sum,
                   "counts": {k: rst.get(k) for k in ("total", "must_pending", "quota_pending",
                                                      "batchable_sessions", "by_status", "contract_failed")}})

    # ---- 发布 ----
    latest = release.latest_release(cfg)
    review_m = _mtime(dirs["gold"] / "sample_reviews.json")
    rel_m = _mtime(Path(latest["path"]) / "manifest.json") if latest else 0.0
    rel_stale = bool(latest) and (review_m > rel_m or _mtime(summary_p) > rel_m)
    if not latest:
        l_status, l_sum = ("todo", "尚无发布")
    elif rel_stale:
        l_status, l_sum = "warn", f"最新 {latest['version']}，之后有新的审核/候选"
    else:
        l_status, l_sum = "done", f"最新 {latest['version']}"
    stages.append({"id": "release", "name": "发布", "status": l_status, "summary": l_sum,
                   "counts": (latest or {}).get("counts") or {}})

    for s in stages:
        if s["id"] in running_stages:
            s["status"] = "running"

    # ---- 下一步 ----
    if running_jobs:
        j = running_jobs[0]
        nxt = {"label": f"运行中：{j.get('stage')}", "reason": j.get("current_step") or "作业进行中",
               "action": {"type": "page", "page": "runs", "params": {"job_id": j.get("id")}}}
    elif not n_raw:
        nxt = {"label": "下一步：采集会话", "reason": "还没有原始数据", "action": {"type": "run", "stage": "stage1"}}
    elif not n_gold or gold_stale:
        nxt = {"label": "下一步：提纯", "reason": p_sum, "action": {"type": "run", "stage": "stage2"}}
    elif not summary or cand_stale:
        nxt = {"label": "下一步：生成候选", "reason": c_sum, "action": {"type": "run", "stage": "stage3"}}
    elif rst.get("must_pending"):
        nxt = {"label": f"下一步：审核必审样本（{rst['must_pending']}）", "reason": "必审样本未经确认不会发布",
               "action": {"type": "page", "page": "review", "params": {"tier": "must", "status": "pending"}}}
    elif rst.get("quota_pending"):
        nxt = {"label": f"下一步：抽样审核（{rst['quota_pending']}）", "reason": "抽样全部通过后可批量通过该会话其余样本",
               "action": {"type": "page", "page": "review", "params": {"tier": "sampled", "status": "pending"}}}
    elif rst.get("batchable_sessions"):
        sid = next((k for k, v in (rst.get("sessions") or {}).items() if v.get("can_batch_approve")), None)
        nxt = {"label": "下一步：批量通过已抽审会话", "reason": f"{rst['batchable_sessions']} 个会话抽样已全部通过",
               "action": {"type": "page", "page": "review", "params": {"session_id": sid, "tier": "sampled"}}}
    elif approved and (not latest or rel_stale):
        nxt = {"label": "下一步：生成发布", "reason": f"{approved} 条已批准样本尚未发布", "action": {"type": "release"}}
    elif not approved:
        nxt = {"label": "下一步：审核样本", "reason": "没有已批准样本，无法发布",
               "action": {"type": "page", "page": "review", "params": {"status": "pending"}}}
    else:
        nxt = {"label": "已是最新：查看发布", "reason": "所有阶段已完成",
               "action": {"type": "page", "page": "release", "params": {}}}
    if not approved and cand:
        blockers.append({"level": "warn", "msg": "尚无已批准样本（默认拒绝：未经确认不进发布）",
                         "action": {"type": "page", "page": "review", "params": {"status": "pending"}}})
    return {"stages": stages, "next": nxt, "blockers": blockers}
