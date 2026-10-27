"""统一准入：会话级门控 + 步级目标门控。SFT 窗口、DPO（所有来源）、eval 切分只调用这里。

原则：训练目标只删不写——目标 thinking 一律取 raw_thinking（人工 edited_text 例外，且必审）；
任何失败都是显式状态，绝不当作「通过」。
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

from .common.quality import analyze_step_quality

STATES = (
    "ok",
    "blocked_label",
    "blocked_model_discard",
    "blocked_audit_missing",
    "blocked_human_rejected",
    "blocked_stale",
)

STATE_ZH = {
    "ok": "可用",
    "blocked_label": "标签不进 SFT",
    "blocked_model_discard": "模型判定丢弃",
    "blocked_audit_missing": "质量审计缺失/失败",
    "blocked_human_rejected": "人工驳回",
    "blocked_stale": "源已变化，人工结论待确认",
}


# ---------------------------------------------------------------------------
# 切分
# ---------------------------------------------------------------------------

def split_for_project(project: str, cfg: Dict[str, Any]) -> str:
    explicit = list((cfg.get("synth") or {}).get("eval_projects") or [])
    if explicit:
        return "eval" if project in explicit else "train"
    h = int(hashlib.sha1(str(project).encode("utf-8")).hexdigest(), 16)
    return "eval" if h % 4 == 0 else "train"


def split_map(projects: List[str], cfg: Dict[str, Any]) -> Dict[str, str]:
    return {p: split_for_project(p, cfg) for p in sorted(set(projects))}


# ---------------------------------------------------------------------------
# 人工结论
# ---------------------------------------------------------------------------

def overrides_from_ann(ann: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{msg_id: {"step": exclude|keep, "edited_text": str}}；模型改写处置一律忽略。"""
    items = ((ann or {}).get("human_review") or {}).get("items") or {}
    out: Dict[str, Dict[str, Any]] = {}
    for mid, it in items.items():
        if not isinstance(it, dict):
            continue
        ov: Dict[str, Any] = {}
        if it.get("step") in ("exclude", "keep"):
            ov["step"] = it["step"]
        if it.get("rewrite") == "edited" and (it.get("edited_text") or "").strip():
            ov["edited_text"] = it["edited_text"].strip()
        if ov:
            out[mid] = ov
    return out


def _key_prefix(key: Any) -> str:
    return ":".join(str(key or "").split(":")[:3])


def has_human_conclusion(ann: Dict[str, Any]) -> bool:
    hr = (ann or {}).get("human_review") or {}
    return hr.get("decision") == "rejected" or bool(overrides_from_ann(ann))


def is_stale(ann: Dict[str, Any]) -> bool:
    """源（原始会话指纹 + 回合流签名）变了，且存在人工结论。"""
    hr = (ann or {}).get("human_review") or {}
    if not has_human_conclusion(ann):
        return False
    saved, cur = hr.get("review_key"), (ann or {}).get("review_key")
    if not saved or not cur:
        return False
    return _key_prefix(saved) != _key_prefix(cur)


def _subsegment(sid: str, cfg: Dict[str, Any]) -> Optional[List[int]]:
    for r in (cfg.get("synth") or {}).get("sft_allow_subsegments") or []:
        if not isinstance(r, dict):
            continue
        pat = str(r.get("session_id") or "").strip()
        if pat and (pat == sid or sid.startswith(pat)):
            return [int(r.get("start_step", 1)), int(r.get("end_step", 999999))]
    return None


def _judge_enabled(cfg: Dict[str, Any]) -> bool:
    return bool((cfg.get("judge") or {}).get("enabled", True))


def _audit_failed(mrep: Dict[str, Any]) -> bool:
    if not mrep:
        return True
    if mrep.get("failed"):
        return True
    chunks = int(mrep.get("chunks") or 0)
    return chunks > 0 and int(mrep.get("chunks_failed") or 0) >= chunks


# ---------------------------------------------------------------------------
# 会话级
# ---------------------------------------------------------------------------

def session_gate(entry: Dict[str, Any], ann: Dict[str, Any], cfg: Dict[str, Any], split: str) -> Dict[str, Any]:
    entry = entry or {}
    ann = ann or {}
    sid = entry.get("session_id") or ann.get("session_id") or ""
    label = entry.get("label") or ann.get("label") or "pending"
    sft_labels = set((cfg.get("synth") or {}).get("sft_labels") or ["positive"])
    mrep = ann.get("model_report") or entry.get("model_report") or {}
    hr = ann.get("human_review") or {}
    reasons: List[str] = []

    if hr.get("decision") == "rejected":
        state = "blocked_human_rejected"
        reasons.append("human_rejected")
    elif is_stale(ann):
        state = "blocked_stale"
        reasons.append("source_changed_with_human_review")
    elif mrep.get("verdict") == "discard" or mrep.get("needs_wholesale_rewrite"):
        state = "blocked_model_discard"
        reasons.append("model_discard:" + ("needs_wholesale_rewrite" if mrep.get("needs_wholesale_rewrite")
                                           else str(mrep.get("verdict"))))
    elif _judge_enabled(cfg) and _audit_failed(mrep):
        state = "blocked_audit_missing"
        reasons.append("model_report_failed" if mrep else "model_report_missing")
    elif label not in sft_labels:
        state = "blocked_label"
        reasons.append(f"label:{label}")
    else:
        state = "ok"

    subsegment = None
    sub = _subsegment(sid, cfg)
    sft_ok = state == "ok"
    if not sft_ok and sub and state in ("ok", "blocked_label"):
        if split == "train":
            subsegment = sub
            sft_ok = True
            reasons.append(f"whitelist_subsegment:{sub[0]}-{sub[1]}")
        else:
            reasons.append("whitelist_subsegment_ignored_in_eval")
    must_review = mrep.get("verdict") == "needs_human"
    if must_review:
        reasons.append("model_needs_human")
    return {
        "session_id": sid,
        "split": split,
        "label": label,
        "project_group": entry.get("project_group") or "unknown",
        "cwd": entry.get("cwd") or "",
        "sft_ok": sft_ok,
        "chosen_ok": sft_ok,
        "rejected_ok": state == "ok" or label == "negative",
        "subsegment": subsegment,
        "must_review": must_review,
        "state": state,
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# 步级
# ---------------------------------------------------------------------------

def raw_thinking(msg: Dict[str, Any]) -> str:
    raw = msg.get("raw_thinking")
    if raw is None:
        raw = msg.get("thinking")
    return raw or ""


def target_thinking(msg: Dict[str, Any], overrides: Dict[str, Dict[str, Any]]) -> str:
    """目标 thinking：人工手改优先，否则原始 thinking。绝不使用 msg['thinking'] 上的任何改写。"""
    ov = (overrides or {}).get(msg.get("id")) or {}
    return ov.get("edited_text") or raw_thinking(msg)


def in_context(msg: Dict[str, Any], overrides: Dict[str, Dict[str, Any]]) -> bool:
    """被人工/模型排除的步不进历史上下文；target_blocked 的步仍保留在上下文中。"""
    if msg.get("role") != "assistant":
        return True
    ov = (overrides or {}).get(msg.get("id")) or {}
    if ov.get("step") == "exclude":
        return False
    if ov.get("step") == "keep":
        return True
    return not msg.get("excluded")


def _raw_pathologies(msg: Dict[str, Any], gate: Dict[str, Any]) -> List[str]:
    rq = msg.get("raw_quality")
    if not isinstance(rq, dict):
        rq = analyze_step_quality(
            raw_thinking(msg),
            msg.get("raw_text") if msg.get("raw_text") is not None else msg.get("text", ""),
            msg.get("tool_calls") or [],
            msg.get("tool_results") or [],
            gate.get("cwd") or "",
            max_think_chars=4500,
        )
    return [p for p in (rq.get("pathologies") or []) if p != "missing_thinking_block"]


def step_target_gate(msg: Dict[str, Any], gate: Dict[str, Any], overrides: Dict[str, Dict[str, Any]],
                     cfg: Dict[str, Any], step_no: int) -> Tuple[bool, str]:
    """该步能否作为 SFT 目标 / DPO chosen。返回 (ok, reason)。"""
    ov = (overrides or {}).get(msg.get("id")) or {}
    keep = ov.get("step") == "keep"
    edited = bool(ov.get("edited_text"))
    max_chars = int((cfg.get("synth") or {}).get("max_target_thinking_chars", 4500))

    if ov.get("step") == "exclude":
        return False, "human_excluded"
    if not edited:
        if msg.get("excluded") and not keep:
            return False, "judge_excluded"
        tb = msg.get("target_blocked")
        if tb and tb != "empty_thinking":
            return False, f"target_blocked:{tb}"
        if tb == "empty_thinking" or not raw_thinking(msg).strip():
            return False, "empty_thinking"
        pathos = _raw_pathologies(msg, gate)
        if pathos and not keep:
            return False, "pathology:" + ",".join(pathos)
    if len(target_thinking(msg, overrides)) > max_chars:
        return False, "too_long"
    sub = gate.get("subsegment")
    if sub and not (int(sub[0]) <= int(step_no) <= int(sub[1])):
        return False, "outside_subsegment"
    if edited:
        return True, "human_edited"
    if keep:
        return True, "human_kept"
    return True, "whitelisted_subsegment" if sub else "clean_raw"
