"""会话级人工标注（02_gold/annotations/<sid>.json 的 human_review）。

v3 起模型改写/评审轮次已废弃，这里只剩人工结论：
    items     {msg_id: {step: exclude|keep, rewrite: edited, edited_text, comment}}
              —— 步骤级覆盖；edited_text 使该步可作目标（human_edited，样本必审）
    decision  rejected|None —— 会话驳回（admission 视为 blocked_human_rejected）
    legacy_decision  v2 的 approved，只作记录，不再门控（新流程审样本）
    history   结论变更记录
review_rounds / model_review 若存在只是历史，不再被读取。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from . import admission
from .common.store import now_iso

STEP_STATES = ("exclude", "keep")
ITEM_KEYS = ("step", "rewrite", "edited_text", "comment")


def human(ann: Dict[str, Any]) -> Dict[str, Any]:
    hr = ann.get("human_review")
    if not isinstance(hr, dict):
        hr = {}
        ann["human_review"] = hr
    hr.setdefault("items", {})
    hr.setdefault("decision", None)
    hr.setdefault("history", [])
    return hr


def overrides(ann: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{msg_id: {"step": exclude|keep, "edited_text": str}}，与 admission 同一口径。"""
    return admission.overrides_from_ann(ann)


def update_items(ann: Dict[str, Any], patch: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """步骤级人工覆盖：step=exclude|keep|None，rewrite=edited|None + edited_text，comment。"""
    hr = human(ann)
    for mid, p in (patch or {}).items():
        cur = dict(hr["items"].get(mid) or {})
        for k, v in (p or {}).items():
            if k == "step" and v not in (*STEP_STATES, None):
                raise ValueError(f"step 状态非法: {v}")
            if k == "rewrite" and v not in ("edited", None):
                raise ValueError("rewrite 只允许 edited（模型改写已废弃）")
            if k not in ITEM_KEYS:
                continue
            cur[k] = v
        if cur.get("rewrite") != "edited":
            cur.pop("edited_text", None)
        elif not str(cur.get("edited_text") or "").strip():
            raise ValueError("手改内容不能为空")
        cur = {k: v for k, v in cur.items() if v not in (None, "")}
        if cur:
            hr["items"][mid] = cur
        else:
            hr["items"].pop(mid, None)
    hr["updated_at"] = now_iso()
    return hr["items"]


def reject(ann: Dict[str, Any], note: str = "") -> None:
    _set_decision(ann, "rejected", note)


def unreject(ann: Dict[str, Any], note: str = "") -> None:
    _set_decision(ann, None, note)


def _set_decision(ann: Dict[str, Any], decision: Optional[str], note: str) -> None:
    hr = human(ann)
    hr["decision"] = decision
    hr["decided_at"] = now_iso() if decision else None
    hr["review_key"] = ann.get("review_key") if decision else None
    hr["history"].append({"decision": decision or "unrejected", "at": now_iso(), "note": note})


def is_rejected(ann: Dict[str, Any]) -> bool:
    return ((ann or {}).get("human_review") or {}).get("decision") == "rejected"


def legacy_decision(ann: Dict[str, Any]) -> Optional[str]:
    return ((ann or {}).get("human_review") or {}).get("legacy_decision")
