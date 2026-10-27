"""Stage 3：黄金会话 -> 候选样本（data/03_train/candidates/{sft,dpo}.jsonl + summary.json）。

只经过统一准入（admission.session_gate / step_target_gate）、规范化与契约校验（contract），
不写任何旧版 03_train/*.jsonl、dataset_info.json、handoff 或交付包（这些只由 release 产出）。

训练目标只删不写：目标 thinking 一律取 raw_thinking（人工 edited_text 例外，且必审）；
02_gold 里遗留的模型改写 `thinking` 字段在这里一律不读。
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from . import admission, contract, judge
from . import steps as stepcat
from .common.config import config_hash, load_config, stage_dirs
from .common.format import to_sharegpt
from .common.store import load_index, now_iso, read_json, read_jsonl, write_json_atomic, write_jsonl_atomic

STAGE = "stage3"


def _tools_json() -> str:
    from .common.pilog import DEFAULT_TOOLS

    return json.dumps(DEFAULT_TOOLS, ensure_ascii=False)


def content_hash(sample: Dict[str, Any]) -> str:
    blob = {k: sample.get(k) for k in ("conversations", "chosen", "rejected", "tools")}
    return hashlib.sha1(json.dumps(blob, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# 上下文拼装
# ---------------------------------------------------------------------------

def _context_filter(msgs: List[Dict[str, Any]], overrides: Dict[str, Dict[str, Any]]):
    drop_calls = {
        tc.get("id")
        for m in msgs
        if m.get("role") == "assistant" and not admission.in_context(m, overrides)
        for tc in (m.get("tool_calls") or [])
        if tc.get("id")
    }

    def _kept(m: Dict[str, Any]) -> bool:
        if m.get("role") == "assistant":
            return admission.in_context(m, overrides)
        if m.get("role") == "tool" and m.get("tool_call_id") in drop_calls:
            return False
        return True

    return _kept


def _build_anchored_history(
    msgs: List[Dict[str, Any]],
    idx: int,
    window_turns: int,
    sys_msg: Optional[Dict[str, Any]],
    root_msg: Optional[Dict[str, Any]],
    kept_fn,
) -> List[Dict[str, Any]]:
    history = [h for h in msgs[max(0, idx - window_turns): idx] if kept_fn(h)]
    while history and history[0]["role"] == "tool":
        history = history[1:]

    anchored: List[Dict[str, Any]] = []
    if sys_msg and (not history or history[0]["role"] != "system"):
        anchored.append(sys_msg)
    if root_msg and not any(h.get("id") == root_msg.get("id") for h in history):
        anchored.append(root_msg)
    full_history = anchored + [h for h in history if h["role"] != "system"]
    if sys_msg and (not full_history or full_history[0].get("id") != sys_msg.get("id")):
        full_history.insert(0, sys_msg)

    cleaned: List[Dict[str, Any]] = []
    for h in full_history:
        if h["role"] == "tool" and (not cleaned or cleaned[-1]["role"] not in ("assistant", "tool")):
            continue
        cleaned.append(h)
    return cleaned


def _prompt(history: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for h in history:
        out.extend(to_sharegpt(h, strip_thinking=True))
    return contract.normalize_conversation(out)


def _target(msg: Dict[str, Any], overrides: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    return to_sharegpt(msg, override_thinking=admission.target_thinking(msg, overrides))[0]


# ---------------------------------------------------------------------------
# 剪枝 DPO 依赖检查
# ---------------------------------------------------------------------------

_HEX_RE = re.compile(r"\b(?:0x[0-9a-fA-F]{4,}|(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{4,})\b")
_NUM_RE = re.compile(r"(?<![\w.])\d{4,}(?![\w])")
_PATH_RE = re.compile(r"[^\s'\"`<>|,;()\[\]{}]*[/\\][^\s'\"`<>|,;()\[\]{}]+")
_TICK_RE = re.compile(r"`([^`\s]{6,})`")


def _norm_text(s: str) -> str:
    return str(s or "").replace("\\\\", "\\")


def _strings(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _strings(v)
    elif obj is not None:
        yield str(obj)


def dependency_tokens(text: str) -> Set[str]:
    """可追溯的「事实型」token：≥4 位 hex、≥4 位数字、含 / 或 \\ 的路径、≥6 字符的反引号标识符。"""
    text = _norm_text(text)
    toks: Set[str] = set()
    toks |= {m.group(0).lower() for m in _HEX_RE.finditer(text)}
    toks |= set(_NUM_RE.findall(text))
    for p in _PATH_RE.findall(text):
        p = p.strip(".:")
        if len(p) >= 4 and re.search(r"[A-Za-z0-9]", p):
            toks.add(p)
    toks |= set(_TICK_RE.findall(text))
    return toks


def _contains(haystack: str, tok: str) -> bool:
    return tok.lower() in haystack.lower()


def pruned_dependency(pruned_results: str, chosen_text: str, prompt_text: str, pruned_args: str = "") -> List[str]:
    """被删步工具输出里新出现、chosen 用到、prompt 里却没有的 token（chosen_depends_on_pruned 的证据）。
    被删步自己参数里的 token 不算：修正后的命令复用同一路径/参数是正常的，不是信息泄漏。"""
    chosen_n, prompt_n, args_n = _norm_text(chosen_text), _norm_text(prompt_text), _norm_text(pruned_args)
    hits = [t for t in dependency_tokens(pruned_results)
            if _contains(chosen_n, t) and not _contains(prompt_n, t) and not _contains(args_n, t)]
    return sorted(hits)[:20]


def _tool_calls_of_value(value: str) -> List[Dict[str, Any]]:
    out = []
    for raw in re.findall(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", value or ""):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append({"name": obj.get("name"), "arguments": obj.get("arguments", {})})
    return out


def _calls_key(calls: List[Dict[str, Any]]) -> str:
    return json.dumps([{"name": c.get("name"), "arguments": c.get("arguments", {})} for c in calls],
                      ensure_ascii=False, sort_keys=True)


# ---------------------------------------------------------------------------
# 样本构造
# ---------------------------------------------------------------------------

def _reason_key(why: str) -> str:
    """漏斗计数键：病态原因合并成 pathology（组合太多），其余保留完整原因。"""
    return "pathology" if why.startswith("pathology:") else why


def _finish(sample: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """规范化 + 契约 + tier + content_hash（DPO 复核 swap 之后需重新调用）。"""
    md = sample["metadata"]
    sample["conversations"] = contract.normalize_conversation(sample.get("conversations") or [])
    issues = (contract.validate_dpo(sample, cfg, check_length=False) if md["kind"] == "dpo"
              else contract.validate_sft(sample, cfg))
    md["contract"] = issues
    md["contract_failed"] = contract.has_error(issues)
    reasons = [r for r in md.get("must_reasons", []) if r != "contract_warn"]
    if contract.has_warn(issues):
        reasons.append("contract_warn")
    md["must_reasons"] = reasons
    md["tier"] = "must" if reasons else "sampled"
    md["content_hash"] = content_hash(sample)
    return sample


def _base_meta(kind: str, sample_id: str, gate: Dict[str, Any]) -> Dict[str, Any]:
    reasons = []
    if kind == "dpo":
        reasons.append("dpo")
    if gate.get("must_review"):
        reasons.append("needs_human")
    return {
        "sample_id": sample_id,
        "kind": kind,
        "session_id": gate["session_id"],
        "project_group": gate.get("project_group") or "unknown",
        "split": gate["split"],
        "label": gate.get("label"),
        "subsegment": gate.get("subsegment"),
        "tier": "must" if reasons else "sampled",
        "must_reasons": reasons,
    }


def build_sft(rec: Dict[str, Any], gate: Dict[str, Any], overrides: Dict[str, Dict[str, Any]],
              cfg: Dict[str, Any], tools: str) -> Tuple[List[Dict[str, Any]], Counter, List[Dict[str, Any]]]:
    """返回 (样本, 步级原因计数, 每步去向)。会话 sft_ok=False 时只记录去向，不产样本。"""
    window_turns = int(cfg["synth"].get("window_turns", 8))
    msgs: List[Dict[str, Any]] = rec.get("messages") or []
    sys_msg = next((m for m in msgs if m["role"] == "system"), None)
    root_msg = next((m for m in msgs if m["role"] == "user"), None)
    kept_fn = _context_filter(msgs, overrides)
    hl = {h.get("msg_id"): h for h in ((rec.get("model_report") or {}).get("highlights") or [])}
    asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]

    samples: List[Dict[str, Any]] = []
    reasons: Counter = Counter()
    fates: List[Dict[str, Any]] = []
    for rank, idx in enumerate(asst_idx):
        m = msgs[idx]
        step_no = rank + 1
        if not gate["sft_ok"]:
            ok, why = False, f"session:{gate['state']}"
        else:
            ok, why = admission.step_target_gate(m, gate, overrides, cfg, step_no)
        if ok:
            history, conv = _fit_sft(msgs, idx, m, window_turns, sys_msg, root_msg, kept_fn, overrides, cfg)
            if not history:
                ok, why = False, "empty_context_history"
        reasons[_reason_key(why)] += 1
        fates.append({"step": step_no, "msg_id": m.get("id"), "ok": ok, "reason": why})
        if not ok:
            continue
        sid = gate["session_id"]
        sample_id = f"sft::{sid}::{m['id']}"
        md = _base_meta("sft", sample_id, gate)
        if why == "human_edited":
            md["must_reasons"].append("human_edited")
        if "state_folded" in (m.get("flags") or []):
            md["must_reasons"].append("state_folded")
        md["origin"] = {
            "msg_id": m.get("id"),
            "step_rank": step_no,
            "total_steps": len(asst_idx),
            "admit_reason": why,
            "judge_reason": m.get("judge_reason") or m.get("exclude_reason") or "",
            "flags": m.get("flags") or [],
            "think_len": len(admission.target_thinking(m, overrides)),
            "raw_quality_score": (m.get("raw_quality") or {}).get("score"),
            "highlight": (hl.get(m.get("id")) or {}).get("why"),
            "gate_state": gate["state"],
        }
        md["origin"]["context_steps"] = sum(1 for h in history if h.get("role") == "assistant")
        sample = {
            "sample_id": sample_id,
            "conversations": conv,
            "tools": tools,
            "metadata": md,
        }
        samples.append(_finish(sample, cfg))
    return samples, reasons, fates


def _fit_sft(msgs, idx, target_msg, window_turns, sys_msg, root_msg, kept_fn, overrides, cfg):
    """超出 cutoff 时逐步缩小历史窗口（保留 system + 根任务），而不是把超长样本交给审核再在发布时丢弃。"""
    cutoff = contract._cutoff(cfg, "sft")
    tools_len = len(_tools_json())
    turns = window_turns
    while True:
        history = _build_anchored_history(msgs, idx, turns, sys_msg, root_msg, kept_fn)
        if not history:
            return history, []
        conv = _prompt(history) + [_target(target_msg, overrides)]
        if turns <= 2 or contract.est_tokens(contract._chars(conv) + tools_len, cfg) <= cutoff:
            return history, conv
        turns -= 2


def _pruned_info(pair: Dict[str, Any], reject_rows: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    md = pair.get("metadata") or {}
    ps = md.get("pruned_step")
    if isinstance(ps, dict):
        return ps
    rid = md.get("rejected_msg_id")
    row = reject_rows.get(str(rid)) or {}
    return {
        "msg_id": rid,
        "reason": md.get("reason"),
        "tool_calls": _tool_calls_of_value(str((pair.get("rejected") or {}).get("value", ""))),
        "results": row.get("error_output") or "",
    }


def build_pruned_dpo(rec: Dict[str, Any], gate: Dict[str, Any], overrides: Dict[str, Dict[str, Any]],
                     pairs: List[Dict[str, Any]], reject_rows: Dict[str, Dict[str, Any]],
                     cfg: Dict[str, Any], tools: str) -> Tuple[List[Dict[str, Any]], Counter]:
    msgs: List[Dict[str, Any]] = rec.get("messages") or []
    window_turns = int(cfg["synth"].get("window_turns", 8))
    sys_msg = next((m for m in msgs if m["role"] == "system"), None)
    root_msg = next((m for m in msgs if m["role"] == "user"), None)
    kept_fn = _context_filter(msgs, overrides)
    pos = {m.get("id"): i for i, m in enumerate(msgs)}
    asst = [m for m in msgs if m["role"] == "assistant"]
    by_id = {m.get("id"): (i + 1, m) for i, m in enumerate(asst)}
    out: List[Dict[str, Any]] = []
    drops: Counter = Counter()
    for pair in pairs:
        pmd = pair.get("metadata") or {}
        if not gate["chosen_ok"]:
            drops[f"session:{gate['state']}"] += 1
            continue
        hit = by_id.get(pmd.get("chosen_msg_id"))
        if not hit:
            drops["chosen_missing"] += 1
            continue
        step_no, cm = hit
        ok, why = admission.step_target_gate(cm, gate, overrides, cfg, step_no)
        if not ok:
            drops[f"chosen_gate:{_reason_key(why)}"] += 1
            continue
        rejected = dict(pair.get("rejected") or {})
        if not rejected.get("value"):
            drops["rejected_missing"] += 1
            continue
        chosen = _target(cm, overrides)
        # prompt 与 chosen 步的 SFT 窗口同源（gold 历史），不用 stage2 旧对里按原始轨迹拼的 prompt
        history = _build_anchored_history(msgs, pos[cm.get("id")], window_turns, sys_msg, root_msg, kept_fn)
        if not history:
            drops["empty_context_history"] += 1
            continue
        conv = _prompt(history)
        ps = _pruned_info(pair, reject_rows)
        rejected_calls = ps.get("tool_calls") or _tool_calls_of_value(str(rejected.get("value", "")))
        chosen_calls = [{"name": tc.get("name"), "arguments": tc.get("arguments", {})}
                        for tc in (cm.get("tool_calls") or [])]
        if chosen_calls and _calls_key(chosen_calls) == _calls_key(rejected_calls):
            drops["same_tool_calls"] += 1
            continue
        pruned_args = "\n".join(_strings([c.get("arguments") for c in rejected_calls]))
        chosen_text = "\n".join([admission.target_thinking(cm, overrides)] + list(_strings(
            [c.get("arguments") for c in chosen_calls])))
        prompt_text = "\n".join(str(c.get("value", "")) for c in conv)
        dep = pruned_dependency(str(ps.get("results") or ""), chosen_text, prompt_text, pruned_args)
        if dep:
            drops["chosen_depends_on_pruned"] += 1
            continue
        sid = gate["session_id"]
        sample_id = f"dpo::{sid}::pruned::{pmd.get('rejected_msg_id')}"
        md = _base_meta("dpo", sample_id, gate)
        if why == "human_edited":
            md["must_reasons"].append("human_edited")
        md["origin"] = {
            "dpo_source": "stage2_pruned",
            "dpo_reason": pmd.get("reason") or "",
            "msg_id": cm.get("id"),
            "chosen_msg_id": cm.get("id"),
            "rejected_msg_id": pmd.get("rejected_msg_id"),
            "admit_reason": why,
            "judge_reason": cm.get("judge_reason") or "",
            "pruned_step": {
                "msg_id": ps.get("msg_id"),
                "reason": ps.get("reason"),
                "tools": [{"name": c.get("name"),
                           "args": json.dumps(c.get("arguments", {}), ensure_ascii=False)[:400]}
                          for c in rejected_calls],
                "results": str(ps.get("results") or "")[:1500],
            },
            "gate_state": gate["state"],
        }
        sample = {"sample_id": sample_id, "conversations": conv, "chosen": chosen, "rejected": rejected,
                  "tools": tools, "metadata": md}
        out.append(_finish(sample, cfg))
    return out, drops


def build_negative_dpo(rec: Dict[str, Any], gate: Dict[str, Any], overrides: Dict[str, Dict[str, Any]],
                       cfg: Dict[str, Any], tools: str) -> List[Dict[str, Any]]:
    """反例会话病态步 -> DPO（默认关闭）。chosen 只能是人工手改的 thinking（绝不用脚本压缩文本），rejected 为原文。"""
    if not gate["rejected_ok"]:
        return []
    window_turns = int(cfg["synth"].get("window_turns", 8))
    min_chars = int((cfg["synth"].get("dpo") or {}).get("min_thinking_chars", 80))
    msgs: List[Dict[str, Any]] = rec.get("messages") or []
    sys_msg = next((m for m in msgs if m["role"] == "system"), None)
    root_msg = next((m for m in msgs if m["role"] == "user"), None)
    kept_fn = _context_filter(msgs, overrides)
    out: List[Dict[str, Any]] = []
    for idx, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        edited = ((overrides or {}).get(m.get("id")) or {}).get("edited_text")
        raw = admission.raw_thinking(m)
        bad = [p for p in ((m.get("raw_quality") or {}).get("pathologies") or [])
               if p in ("over_rumination_length", "over_rumination_doubt_loop", "mental_hex_checkmark")]
        if not edited or not bad or len(raw) < min_chars or edited.strip() == raw.strip():
            continue
        history = _build_anchored_history(msgs, idx, window_turns, sys_msg, root_msg, kept_fn)
        if not history:
            continue
        sample_id = f"dpo::{gate['session_id']}::negative::{m['id']}"
        md = _base_meta("dpo", sample_id, gate)
        md["must_reasons"].append("human_edited")
        md["origin"] = {"dpo_source": "negative_step", "dpo_reason": ",".join(bad), "msg_id": m.get("id"),
                        "admit_reason": "human_edited", "gate_state": gate["state"]}
        sample = {"sample_id": sample_id, "conversations": _prompt(history),
                  "chosen": to_sharegpt(m, override_thinking=edited)[0],
                  "rejected": to_sharegpt(m, override_thinking=raw)[0],
                  "tools": tools, "metadata": md}
        out.append(_finish(sample, cfg))
    return out


# ---------------------------------------------------------------------------
# DPO 复核（judge.review_dpo：good 保留 / swap 互换 / drop、review_failed 删除）
# ---------------------------------------------------------------------------

def review_dpo(dpo: List[Dict[str, Any]], cfg: Dict[str, Any], skip: bool, log=print
               ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    stats = {"enabled": not skip, "checked": 0, "good": 0, "swapped": 0, "dropped": 0, "review_failed": 0,
             "skipped": 0}
    reviewable = [s for s in dpo if not s["metadata"].get("contract_failed")]
    if skip:
        for s in dpo:
            s["metadata"]["origin"]["dpo_review"] = "skipped"
            if "dpo_unreviewed" not in s["metadata"]["must_reasons"]:
                s["metadata"]["must_reasons"].append("dpo_unreviewed")
            _finish(s, cfg)
        stats["skipped"] = len(dpo)
        return dpo, stats
    payload = [{"sample_id": s["metadata"]["sample_id"], "conversations": s["conversations"],
                "chosen": s["chosen"], "rejected": s["rejected"],
                "metadata": {"reason": s["metadata"]["origin"].get("dpo_reason")}} for s in reviewable]
    verdicts = judge.review_dpo(payload, cfg=cfg, log=log) if payload else {}
    stats["checked"] = len(payload)
    reviewed_ids = {p["sample_id"] for p in payload}
    kept: List[Dict[str, Any]] = []
    for s in dpo:
        sid = s["metadata"]["sample_id"]
        if sid not in reviewed_ids:
            kept.append(s)
            continue
        v = verdicts.get(sid) or {}
        kind = v.get("verdict") or "good"
        origin = s["metadata"]["origin"]
        origin["dpo_review"] = kind
        origin["dpo_review_reason"] = v.get("reason", "")
        if kind in ("drop", "review_failed"):
            stats["dropped" if kind == "drop" else "review_failed"] += 1
            continue
        if kind == "swap":
            s["chosen"], s["rejected"] = s["rejected"], s["chosen"]
            stats["swapped"] += 1
            _finish(s, cfg)
        else:
            stats["good"] += 1
        kept.append(s)
    return kept, stats


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------

def _apply_split_issues(samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    issues = contract.validate_split(samples)
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for i in issues:
        by_id.setdefault(str(i.get("sample_id")), []).append({k: i[k] for k in ("code", "level", "msg")})
    for s in samples:
        extra = by_id.get(s["metadata"]["sample_id"])
        if extra:
            s["metadata"]["contract"] = list(s["metadata"].get("contract") or []) + extra
            s["metadata"]["contract_failed"] = contract.has_error(s["metadata"]["contract"])
    return issues


def run(force: bool = False, log=print, cfg: Optional[Dict[str, Any]] = None,
        no_llm: Optional[bool] = None) -> Dict[str, Any]:
    """no_llm=True（或 synth.dpo_review=false / judge 关闭）时跳过 DPO 模型复核，不调用任何模型。"""
    cfg = cfg or load_config()
    dirs = stage_dirs(cfg)
    gold_index = load_index(dirs["gold"] / "index.json")
    if not gold_index["sessions"]:
        raise RuntimeError("stage2 未产出数据，请先运行 stage2")
    scfg = cfg["synth"]
    dcfg = scfg.get("dpo") or {}
    tools = _tools_json()
    records = gold_index["sessions"]
    split_map = admission.split_map([r.get("project_group", "unknown") for r in records.values()], cfg)

    sft: List[Dict[str, Any]] = []
    dpo: List[Dict[str, Any]] = []
    sessions_funnel: Dict[str, Any] = {}
    gate_states: Counter = Counter()
    step_reasons: Counter = Counter()
    dpo_drops: Counter = Counter()

    for sid, entry in sorted(records.items()):
        rows = read_jsonl(Path(entry["gold_file"]))
        if not rows:
            continue
        rec = rows[0]
        ann = read_json(Path(entry.get("annotation_file", "")), default={}) or {}
        split = split_map.get(entry.get("project_group", "unknown"), "train")
        gate = admission.session_gate(entry, ann, cfg, split)
        overrides = admission.overrides_from_ann(ann)
        gate_states[gate["state"]] += 1

        s_sft, reasons, fates = build_sft(rec, gate, overrides, cfg, tools)
        step_reasons.update(reasons)
        sft.extend(s_sft)

        s_dpo: List[Dict[str, Any]] = []
        drops: Counter = Counter()
        if dcfg.get("from_pruned_steps", True) and entry.get("dpo_file"):
            pairs = read_jsonl(Path(entry["dpo_file"]))
            reject_rows = {str(r.get("rejected_msg_id")): r
                           for r in (read_jsonl(Path(entry["reject_file"])) if entry.get("reject_file") else [])}
            got, drops = build_pruned_dpo(rec, gate, overrides, pairs, reject_rows, cfg, tools)
            s_dpo.extend(got)
        if dcfg.get("from_negative_steps", False):
            s_dpo.extend(build_negative_dpo(rec, gate, overrides, cfg, tools))
        dpo_drops.update(drops)
        dpo.extend(s_dpo)

        sessions_funnel[sid] = {
            "session_id": sid, "label": gate["label"], "project_group": gate["project_group"], "split": split,
            "state": gate["state"], "reasons": gate["reasons"], "sft_ok": gate["sft_ok"],
            "chosen_ok": gate["chosen_ok"], "rejected_ok": gate["rejected_ok"],
            "must_review": gate["must_review"], "subsegment": gate["subsegment"],
            "gold_steps": len(fates), "sft": len(s_sft), "dpo": len(s_dpo),
            "step_reasons": dict(reasons), "dpo_drops": dict(drops),
        }
        stepcat.emit(log, "s3.gate", None, None, f"{sid[:8]} {gate['state']}")
        log(f"[stage3] {sid[:8]} {gate['label']:<8} {gate['project_group']:<22} {split:<5} "
            f"{gate['state']:<22} SFT {len(s_sft)} / DPO {len(s_dpo)}")

    stepcat.emit(log, "s3.windows", len(sft), len(sft), f"SFT 候选 {len(sft)}")
    stepcat.emit(log, "s3.dpo_build", len(dpo), len(dpo), f"DPO 候选 {len(dpo)}")

    skip = bool(no_llm) or not scfg.get("dpo_review", True) or not judge.enabled(cfg)
    dpo, review_stats = review_dpo(dpo, cfg, skip=skip, log=log)
    stepcat.emit(log, "s3.dpo_review", len(dpo), review_stats["checked"] or len(dpo),
                 "已跳过（未调用模型）" if skip else
                 f"保留 {review_stats['good']} / 调换 {review_stats['swapped']} / "
                 f"丢弃 {review_stats['dropped']} / 失败删除 {review_stats['review_failed']}")
    log(f"[stage3] DPO 复核：{'跳过（候选保持必审并标记 dpo_unreviewed）' if skip else review_stats}")

    allc = sft + dpo
    split_issues = _apply_split_issues(allc)
    for s in allc:
        _finish_tier_only(s)
    issues_by_sample = {s["metadata"]["sample_id"]: s["metadata"]["contract"] for s in allc}
    contract_summary = contract.summarize(issues_by_sample)
    stepcat.emit(log, "s3.contract", len(allc), len(allc),
                 f"error {contract_summary['samples_with_error']} / warn {contract_summary['samples_with_warn']}")

    sft.sort(key=lambda s: s["metadata"]["sample_id"])
    dpo.sort(key=lambda s: s["metadata"]["sample_id"])
    out_dir = dirs["train"] / "candidates"
    n_sft = write_jsonl_atomic(out_dir / "sft.jsonl", sft)
    n_dpo = write_jsonl_atomic(out_dir / "dpo.jsonl", dpo)

    def _cnt(rows: List[Dict[str, Any]], key: str) -> Dict[str, int]:
        return dict(Counter(str(r["metadata"].get(key)) for r in rows))

    summary = {
        "stage": STAGE,
        "generated_at": now_iso(),
        "config_hash": config_hash(cfg),
        "counts": {
            "sft": n_sft, "dpo": n_dpo, "total": n_sft + n_dpo,
            "contract_failed": sum(1 for s in allc if s["metadata"].get("contract_failed")),
            "by_tier": _cnt(allc, "tier"),
            "sft_by_split": _cnt(sft, "split"), "dpo_by_split": _cnt(dpo, "split"),
            "sft_by_tier": _cnt(sft, "tier"), "dpo_by_tier": _cnt(dpo, "tier"),
        },
        "funnel": {
            "gate_states": dict(gate_states),
            "step_reasons": dict(step_reasons),
            "dpo_drops": dict(dpo_drops),
            "sessions": sessions_funnel,
        },
        "contract": {**contract_summary, "split_issues": len(split_issues)},
        "dpo_review": review_stats,
        "split": split_map,
        "must_reasons": dict(Counter(r for s in allc for r in s["metadata"]["must_reasons"])),
    }
    write_json_atomic(out_dir / "summary.json", summary)
    stepcat.emit(log, "s3.write", n_sft + n_dpo, n_sft + n_dpo, f"SFT {n_sft} / DPO {n_dpo}")
    log(f"[stage3] 完成：候选 SFT {n_sft} / DPO {n_dpo}，契约失败 {summary['counts']['contract_failed']}，"
        f"会话门控 {dict(gate_states)}")
    return {"stage": STAGE, "sft": n_sft, "dpo": n_dpo, "counts": summary["counts"],
            "gate_states": dict(gate_states), "dpo_review": review_stats}


def _finish_tier_only(sample: Dict[str, Any]) -> None:
    """跨样本检查追加问题后，只刷新 tier / must_reasons（内容不变，content_hash 不变）。"""
    md = sample["metadata"]
    reasons = [r for r in md.get("must_reasons", []) if r != "contract_warn"]
    if contract.has_warn(md.get("contract") or []):
        reasons.append("contract_warn")
    md["must_reasons"] = reasons
    md["tier"] = "must" if reasons else "sampled"
