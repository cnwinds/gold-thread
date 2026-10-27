from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.common.config import DEFAULTS  # noqa: E402

CLEAN_Q = {"pathologies": [], "is_clean": True, "score": 1.0}
OK_REPORT = {"verdict": "trainable", "confidence": 0.9, "chunks": 1, "chunks_failed": 0}


def asst(mid, thinking, text="", calls=None, raw_thinking=None, **extra):
    """gold 助手步；calls: [(call_id, command)]。"""
    m = {
        "id": mid,
        "role": "assistant",
        "thinking": thinking,
        "raw_thinking": thinking if raw_thinking is None else raw_thinking,
        "text": text,
        "tool_calls": [{"id": cid, "name": "bash", "arguments": {"command": cmd}} for cid, cmd in (calls or [])],
        "tool_results": [],
        "raw_quality": dict(CLEAN_Q),
    }
    m.update(extra)
    return m


def tool(mid, call_id, content):
    return {"id": mid, "role": "tool", "tool_call_id": call_id, "content": content}


def simple_messages(n_steps=4, prefix="a"):
    msgs = [{"id": "sys", "role": "system", "content": "system prompt"},
            {"id": "root", "role": "user", "content": "帮我分析 sample 项目"}]
    for i in range(1, n_steps + 1):
        msgs.append(asst(f"{prefix}{i}", f"第 {i} 步思考：先验证再行动。", calls=[(f"c{i}", f"ls step{i}")]))
        msgs.append(tool(f"t{i}", f"c{i}", f"output {i}"))
    return msgs


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(DEFAULTS)
    c["paths"]["data_dir"] = str(tmp_path / "data")
    c["synth"]["eval_projects"] = ["game::evalproj"]
    c["synth"]["sft_allow_subsegments"] = []
    c["judge"] = {"enabled": True}
    c["_config_path"] = str(tmp_path / "pipeline.yaml")
    return c


@pytest.fixture
def make_session(cfg):
    """在临时 data_dir 里写一条 gold 会话 + 标注 + 索引项；返回 index entry。"""
    root = Path(cfg["paths"]["data_dir"])
    gold = root / "02_gold"

    def _make(sid, messages, label="positive", project="game::sample", ann=None, model_report=OK_REPORT,
              dpo_pairs=None, reject_rows=None):
        (gold / "sessions").mkdir(parents=True, exist_ok=True)
        (gold / "annotations").mkdir(parents=True, exist_ok=True)
        (gold / "rejects").mkdir(parents=True, exist_ok=True)
        gold_file = gold / "sessions" / f"{sid}.gold.jsonl"
        rec = {"session_id": sid, "label": label, "project_group": project, "cwd": "D:/work/sample",
               "messages": messages}
        gold_file.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        a = copy.deepcopy(ann or {})
        a.setdefault("session_id", sid)
        if model_report is not None:
            a.setdefault("model_report", model_report)
        ann_file = gold / "annotations" / f"{sid}.json"
        ann_file.write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")
        entry = {"session_id": sid, "label": label, "project_group": project, "cwd": "D:/work/sample",
                 "gold_file": str(gold_file), "annotation_file": str(ann_file)}
        if dpo_pairs is not None:
            p = gold / "rejects" / f"{sid}.dpo.jsonl"
            p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in dpo_pairs), encoding="utf-8")
            entry["dpo_file"] = str(p)
        if reject_rows is not None:
            p = gold / "rejects" / f"{sid}.pruned.jsonl"
            p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in reject_rows), encoding="utf-8")
            entry["reject_file"] = str(p)
        idx_path = gold / "index.json"
        idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {"sessions": {}}
        idx["sessions"][sid] = entry
        idx_path.write_text(json.dumps(idx, ensure_ascii=False), encoding="utf-8")
        return entry

    return _make
