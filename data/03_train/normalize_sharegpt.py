#!/usr/bin/env python3
"""把 ab56c1d1 发布包的 sharegpt 数据规整成 LLaMA-Factory 可消费的格式。

背景（实测）：
    新包把「一次 assistant 消息里多个 <tool_call>」对应的多条 tool 结果拆成了
    多条连续的 observation 消息。LLaMA-Factory 的 SharegptDatasetConverter 要求
    严格 user/assistant 交替（odd=human|observation, even=gpt|function），因此
        sft.train 67/548、sft.eval 107/221 被静默丢弃（训练只跑了 363 步而不是 411），
        dpo 也有 22/100、18/143 结构不合法。
    另外新包 dpo 的 chosen/rejected 是 {"from":"gpt","value":...} 字典，
    LLaMA-Factory 期望字符串。

做法（不修改发布文件，产出 *.lf.jsonl）：
    1) 连续同角色消息合并为一条，内容用 "\\n\\n" 连接（旧包是用 "</tool_response>"
       字面量拼的，会在模板里套两层标签，这里不沿用）；
    2) dpo 的 chosen/rejected 取 ["value"]；
    3) 逐条按 LLaMA-Factory 规则校验，打印残余非法条数。

用法：python normalize_sharegpt.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEP = "\n\n"
ODD = ("human", "observation")
EVEN = ("gpt", "function")


def collapse(messages: list[dict]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if out and out[-1]["from"] == m["from"]:
            out[-1] = {"from": m["from"], "value": out[-1]["value"] + SEP + m["value"]}
        else:
            out.append({"from": m["from"], "value": m["value"]})
    return out


def check(messages: list[dict], ranking: bool) -> str | None:
    roles = [m["from"] for m in messages]
    if roles and roles[0] == "system":
        roles = roles[1:]
    if not roles:
        return "empty"
    for i, role in enumerate(roles):
        if role not in (ODD if i % 2 == 0 else EVEN):
            return f"role[{i}]={role}"
    if ranking:
        if len(roles) % 2 == 0:
            return "prompt ends with assistant"
    else:
        if len(roles) % 2 != 0:
            return "ends with user/observation"
    return None


def run(name: str, ranking: bool) -> None:
    src = HERE / f"{name}.jsonl"
    dst = HERE / f"{name}.lf.jsonl"
    rows = [json.loads(line) for line in src.open(encoding="utf-8")]
    out, bad, collapsed = [], 0, 0
    for row in rows:
        before = row["conversations"]
        row["conversations"] = collapse(before)
        collapsed += sum(1 for a, b in zip(before, before[1:]) if a["from"] == b["from"])
        if ranking:
            row["chosen"] = row["chosen"]["value"] if isinstance(row["chosen"], dict) else row["chosen"]
            row["rejected"] = row["rejected"]["value"] if isinstance(row["rejected"], dict) else row["rejected"]
        reason = check(row["conversations"], ranking)
        if reason:
            bad += 1
            print(f"  [drop] {row.get('sample_id')}: {reason}")
            continue
        out.append(row)
    with dst.open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{name}: in={len(rows)} merged_runs={collapsed} drop={bad} out={len(out)} -> {dst.name}")


if __name__ == "__main__":
    run("sft.train", ranking=False)
    run("sft.eval", ranking=False)
    run("dpo.train", ranking=True)
    run("dpo.eval", ranking=True)