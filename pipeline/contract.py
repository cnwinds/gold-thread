"""样本规范化与契约校验（LLaMA-Factory sharegpt 格式）。

Issue = {"code", "level": "error"|"warn", "msg"}；error 级样本不进可审队列，warn 级在审核界面显示、发布时排除。
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set

OBS_SEP = "\n</tool_response>\n<tool_response>\n"
HUMAN_SEP = "\n\n"

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>")
_PROMPT_ROLES = ("human", "observation")


def _issue(code: str, level: str, msg: str) -> Dict[str, str]:
    return {"code": code, "level": level, "msg": msg}


def normalize_conversation(conv: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """合并相邻 observation 与相邻 human（v2 变换）；其余原样保留。"""
    out: List[Dict[str, Any]] = []
    for c in conv or []:
        role, val = c.get("from"), c.get("value", "")
        if out and role == out[-1].get("from") and role in ("observation", "human"):
            sep = OBS_SEP if role == "observation" else HUMAN_SEP
            out[-1] = {**out[-1], "value": f"{out[-1].get('value', '')}{sep}{val}"}
            continue
        out.append(dict(c))
    return out


def tool_names(tools: Any) -> Set[str]:
    if isinstance(tools, str):
        try:
            tools = json.loads(tools) if tools.strip() else []
        except json.JSONDecodeError:
            return set()
    names: Set[str] = set()
    for t in tools or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        if fn.get("name"):
            names.add(str(fn["name"]))
    return names


def _think_count(value: str) -> int:
    return min(value.count(_THINK_OPEN), value.count(_THINK_CLOSE)) if (
        value.count(_THINK_OPEN) == value.count(_THINK_CLOSE)) else -1


def _check_target(value: str, where: str, level: str = "error") -> List[Dict[str, str]]:
    n = _think_count(value)
    if n != 1:
        return [_issue("think_pair", level, f"{where} 必须恰好含一对 <think>…</think>（实际 {n if n >= 0 else '不配对'}）")]
    if not value.lstrip().startswith(_THINK_OPEN):
        return [_issue("think_position", level, f"{where} 的 <think> 不在开头")]
    inner = value.split(_THINK_OPEN, 1)[1].split(_THINK_CLOSE, 1)[0]
    if not inner.strip():
        return [_issue("think_empty", level, f"{where} 的 thinking 为空")]
    return []


def _check_tool_calls(value: str, names: Set[str], where: str, name_level: str = "error") -> List[Dict[str, str]]:
    issues: List[Dict[str, str]] = []
    if value.count("<tool_call>") != value.count("</tool_call>"):
        issues.append(_issue("tool_call_unbalanced", "error", f"{where} 的 <tool_call> 标签不配对"))
        return issues
    for raw in _TOOL_CALL_RE.findall(value):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            issues.append(_issue("tool_call_json", "error", f"{where} 的 tool_call JSON 无法解析: {exc}"))
            continue
        name = obj.get("name") if isinstance(obj, dict) else None
        if not name:
            issues.append(_issue("tool_call_name", "error", f"{where} 的 tool_call 缺少 name"))
        elif names and name not in names:
            issues.append(_issue("tool_call_unknown", name_level, f"{where} 调用了 tools 中不存在的工具 {name}"))
    return issues


def _chars(conv: List[Dict[str, Any]]) -> int:
    return sum(len(str(c.get("value", ""))) for c in conv or [])


def est_tokens(n_chars: int, cfg: Dict[str, Any]) -> int:
    cpt = float((cfg.get("synth") or {}).get("chars_per_token", 1.8) or 1.8)
    return int(n_chars / cpt)


def _cutoff(cfg: Dict[str, Any], kind: str) -> int:
    cut = (cfg.get("synth") or {}).get("cutoff_tokens") or {}
    return int(cut.get(kind, 16384 if kind == "sft" else 8192))


def _check_alternation(conv: List[Dict[str, Any]], ends_with: str) -> List[Dict[str, str]]:
    """可选 system；之后偶数位 human/observation、奇数位 gpt。ends_with: gpt|prompt。"""
    issues: List[Dict[str, str]] = []
    body = conv[1:] if conv and conv[0].get("from") == "system" else conv
    if any(c.get("from") == "system" for c in body):
        issues.append(_issue("system_position", "error", "system 只能出现在第一条"))
    if not body:
        return issues + [_issue("empty", "error", "对话为空")]
    if body[0].get("from") != "human":
        issues.append(_issue("first_not_human", "error", f"system 之后第一条必须是 human（实际 {body[0].get('from')}）"))
    for i, c in enumerate(body):
        role = c.get("from")
        want_prompt = i % 2 == 0
        if want_prompt and role not in _PROMPT_ROLES:
            issues.append(_issue("alternation", "error", f"第 {i} 位应为 human/observation，实际 {role}"))
            break
        if not want_prompt and role != "gpt":
            issues.append(_issue("alternation", "error", f"第 {i} 位应为 gpt，实际 {role}"))
            break
    if ends_with == "gpt" and len(body) % 2 != 0:
        issues.append(_issue("not_end_with_gpt", "error", "SFT 对话必须以 gpt 结尾"))
    if ends_with == "prompt" and len(body) % 2 != 1:
        issues.append(_issue("prompt_end", "error", "DPO prompt 必须以 human/observation 结尾"))
    return issues


def validate_sft(sample: Dict[str, Any], cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    conv = sample.get("conversations") or []
    names = tool_names(sample.get("tools"))
    issues = _check_alternation(conv, "gpt")
    gpts = [i for i, c in enumerate(conv) if c.get("from") == "gpt"]
    for i in gpts[:-1]:
        if _THINK_OPEN in str(conv[i].get("value", "")) or _THINK_CLOSE in str(conv[i].get("value", "")):
            issues.append(_issue("history_think", "error", f"历史 gpt（第 {i} 条）不得含 <think>"))
            break
    for i in gpts:
        issues += _check_tool_calls(str(conv[i].get("value", "")), names, f"gpt#{i}")
    if conv and conv[-1].get("from") == "gpt":
        issues += _check_target(str(conv[-1].get("value", "")), "目标")
    toks = est_tokens(_chars(conv) + len(str(sample.get("tools") or "")), cfg)
    if toks > _cutoff(cfg, "sft"):
        issues.append(_issue("too_long_tokens", "warn", f"估算 {toks} tokens > cutoff {_cutoff(cfg, 'sft')}"))
    return issues


def validate_dpo(sample: Dict[str, Any], cfg: Dict[str, Any], check_length: bool = True) -> List[Dict[str, str]]:
    """check_length=False：候选阶段不查长度（发布时窗口裁剪后再查）。
    rejected 缺 think 默认是 error（否则偏好对学到的是「有没有 think」这种格式捷径），
    synth.dpo.allow_rejected_without_think=true 时降为 warn。"""
    conv = sample.get("conversations") or []
    names = tool_names(sample.get("tools"))
    issues = _check_alternation(conv, "prompt")
    for i, c in enumerate(conv):
        if c.get("from") == "gpt" and (_THINK_OPEN in str(c.get("value", "")) or _THINK_CLOSE in str(c.get("value", ""))):
            issues.append(_issue("history_think", "error", f"历史 gpt（第 {i} 条）不得含 <think>"))
            break
        if c.get("from") == "gpt":
            issues += _check_tool_calls(str(c.get("value", "")), names, f"gpt#{i}")
    chosen = sample.get("chosen") or {}
    rejected = sample.get("rejected") or {}
    for side, obj in (("chosen", chosen), ("rejected", rejected)):
        if obj.get("from") != "gpt":
            issues.append(_issue(f"{side}_role", "error", f"{side} 必须是 gpt"))
    cv, rv = str(chosen.get("value", "")), str(rejected.get("value", ""))
    issues += _check_target(cv, "chosen")
    allow_no_think = bool(((cfg.get("synth") or {}).get("dpo") or {}).get("allow_rejected_without_think", False))
    issues += _check_target(rv, "rejected", level="warn" if allow_no_think else "error")
    issues += _check_tool_calls(cv, names, "chosen")
    issues += _check_tool_calls(rv, names, "rejected", name_level="warn")
    if cv.strip() == rv.strip():
        issues.append(_issue("chosen_eq_rejected", "error", "chosen 与 rejected 相同"))
    if not check_length:
        return issues
    toks = est_tokens(_chars(conv) + max(len(cv), len(rv)) + len(str(sample.get("tools") or "")), cfg)
    if toks > _cutoff(cfg, "dpo"):
        issues.append(_issue("too_long_tokens", "warn", f"估算 {toks} tokens > cutoff {_cutoff(cfg, 'dpo')}"))
    return issues


def prompt_key(sample: Dict[str, Any]) -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha1(json.dumps(sample.get("conversations") or [], ensure_ascii=False,
                                   sort_keys=True).encode("utf-8")).hexdigest()


def validate_split(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """跨样本检查：会话不得同时在 train/eval；eval 不含白名单子段；同一 prompt 的 DPO 只保留一对。"""
    issues: List[Dict[str, Any]] = []
    splits: Dict[str, Set[str]] = {}
    for s in samples:
        md = s.get("metadata") or {}
        splits.setdefault(str(md.get("session_id")), set()).add(str(md.get("split")))
    leaked = {sid for sid, sp in splits.items() if len(sp) > 1}
    seen_prompts: Dict[str, str] = {}
    for s in samples:
        md = s.get("metadata") or {}
        sid = md.get("sample_id") or s.get("sample_id")
        if str(md.get("session_id")) in leaked:
            issues.append({**_issue("split_leak", "error", f"会话 {md.get('session_id')} 同时出现在 train/eval"),
                           "sample_id": sid})
        if md.get("split") == "eval" and md.get("subsegment"):
            issues.append({**_issue("eval_subsegment", "error", "eval 不得含白名单子段样本"), "sample_id": sid})
        if md.get("kind") == "dpo" or ("chosen" in s and "rejected" in s):
            pk = prompt_key(s)
            if pk in seen_prompts:
                issues.append({**_issue("duplicate_prompt", "error", f"与 {seen_prompts[pk]} prompt 相同，只保留一对"),
                               "sample_id": sid})
            else:
                seen_prompts[pk] = str(sid)
    return issues


def has_error(issues: List[Dict[str, Any]]) -> bool:
    return any(i.get("level") == "error" for i in issues or [])


def has_warn(issues: List[Dict[str, Any]]) -> bool:
    return any(i.get("level") == "warn" for i in issues or [])


def summarize(issues_by_sample: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    from collections import Counter  # noqa: PLC0415

    codes = Counter()
    levels = Counter()
    for iss in issues_by_sample.values():
        for i in iss:
            codes[f"{i.get('level')}:{i.get('code')}"] += 1
            levels[i.get("level")] += 1
    return {"by_code": dict(codes), "by_level": dict(levels),
            "samples_with_error": sum(1 for v in issues_by_sample.values() if has_error(v)),
            "samples_with_warn": sum(1 for v in issues_by_sample.values() if has_warn(v) and not has_error(v))}


def replace_think(value: str, new_thinking: str) -> str:
    """替换目标 <think> 内容（人工 edited_thinking）；无 think 时在开头补一对。"""
    new_thinking = (new_thinking or "").strip()
    if _THINK_OPEN in value and _THINK_CLOSE in value:
        head, rest = value.split(_THINK_OPEN, 1)
        _, tail = rest.split(_THINK_CLOSE, 1)
        return f"{head}{_THINK_OPEN}\n{new_thinking}\n{_THINK_CLOSE}{tail}"
    return f"{_THINK_OPEN}\n{new_thinking}\n{_THINK_CLOSE}\n\n{value}".strip()


def think_of(value: str) -> Optional[str]:
    if _THINK_OPEN not in value or _THINK_CLOSE not in value:
        return None
    return value.split(_THINK_OPEN, 1)[1].split(_THINK_CLOSE, 1)[0].strip()
