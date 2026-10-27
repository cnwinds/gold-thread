from __future__ import annotations

import json

from pipeline import contract

TOOLS = json.dumps([{"name": "bash", "description": "", "parameters": {}}])


def _call(name="bash", cmd="ls"):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": {"command": cmd}}) + "\n</tool_call>"


def _target(thinking="先验证再行动", call=None):
    return f"<think>\n{thinking}\n</think>\n\n" + (call or _call())


def _sft(target, history=None):
    conv = [{"from": "system", "value": "s"}, {"from": "human", "value": "task"}]
    conv += history or []
    conv.append({"from": "gpt", "value": target})
    return {"conversations": conv, "tools": TOOLS}


def _dpo(chosen, rejected, conv=None):
    return {"conversations": conv or [{"from": "system", "value": "s"}, {"from": "human", "value": "task"}],
            "chosen": {"from": "gpt", "value": chosen}, "rejected": {"from": "gpt", "value": rejected},
            "tools": TOOLS}


def _codes(issues):
    return {i["code"] for i in issues}


def test_normalize_merges_adjacent_observation_and_human():
    conv = [{"from": "human", "value": "a"}, {"from": "human", "value": "b"},
            {"from": "gpt", "value": "x"},
            {"from": "observation", "value": "o1"}, {"from": "observation", "value": "o2"}]
    out = contract.normalize_conversation(conv)
    assert [c["from"] for c in out] == ["human", "gpt", "observation"]
    assert out[0]["value"] == "a\n\nb"
    assert out[2]["value"] == "o1" + contract.OBS_SEP + "o2"
    assert conv[0]["value"] == "a", "不得修改入参"


def test_valid_sft_has_no_issues(cfg):
    hist = [{"from": "gpt", "value": _call()}, {"from": "observation", "value": "out"}]
    assert contract.validate_sft(_sft(_target(), hist), cfg) == []


def test_alternation_violation(cfg):
    hist = [{"from": "gpt", "value": _call()}, {"from": "gpt", "value": _call()},
            {"from": "observation", "value": "out"}]
    assert "alternation" in _codes(contract.validate_sft(_sft(_target(), hist), cfg))


def test_think_rules(cfg):
    assert "think_pair" in _codes(contract.validate_sft(_sft(_call()), cfg))
    assert "think_empty" in _codes(contract.validate_sft(_sft(_target("  ")), cfg))
    hist = [{"from": "gpt", "value": _target()}, {"from": "observation", "value": "out"}]
    assert "history_think" in _codes(contract.validate_sft(_sft(_target(), hist), cfg))


def test_tool_call_json_and_name(cfg):
    bad_json = "<think>\nx\n</think>\n<tool_call>\n{not json}\n</tool_call>"
    assert "tool_call_json" in _codes(contract.validate_sft(_sft(bad_json), cfg))
    unknown = _target(call=_call(name="nope"))
    assert "tool_call_unknown" in _codes(contract.validate_sft(_sft(unknown), cfg))


def test_length_is_warn(cfg):
    cfg["synth"]["cutoff_tokens"] = {"sft": 100, "dpo": 100}
    issues = contract.validate_sft(_sft(_target("长" * 1000)), cfg)
    assert [i["level"] for i in issues if i["code"] == "too_long_tokens"] == ["warn"]
    d = _dpo(_target("长" * 1000), _target("短", _call(cmd="pwd")))
    assert "too_long_tokens" in _codes(contract.validate_dpo(d, cfg))
    assert "too_long_tokens" not in _codes(contract.validate_dpo(d, cfg, check_length=False))


def test_dpo_rules(cfg):
    good = _dpo(_target(), _target("另一个思路", _call(cmd="pwd")))
    assert contract.validate_dpo(good, cfg) == []
    same = _dpo(_target(), _target())
    assert "chosen_eq_rejected" in _codes(contract.validate_dpo(same, cfg))
    ends_gpt = _dpo(_target(), _target("y"), conv=[{"from": "human", "value": "t"}, {"from": "gpt", "value": "x"}])
    assert "prompt_end" in _codes(contract.validate_dpo(ends_gpt, cfg))


def test_rejected_without_think_is_error_by_default(cfg):
    d = _dpo(_target(), _call(cmd="pwd"))
    lv = {i["level"] for i in contract.validate_dpo(d, cfg) if i["code"] == "think_pair"}
    assert lv == {"error"}
    cfg["synth"]["dpo"]["allow_rejected_without_think"] = True
    lv = {i["level"] for i in contract.validate_dpo(d, cfg) if i["code"] == "think_pair"}
    assert lv == {"warn"}


def test_validate_split():
    def s(sid, sess, split, kind="sft", sub=None, prompt="p"):
        smp = {"conversations": [{"from": "human", "value": prompt}],
               "metadata": {"sample_id": sid, "session_id": sess, "split": split, "kind": kind, "subsegment": sub}}
        if kind == "dpo":
            smp["chosen"], smp["rejected"] = {"from": "gpt", "value": "a"}, {"from": "gpt", "value": "b"}
        return smp

    issues = contract.validate_split([
        s("1", "A", "train"), s("2", "A", "eval"),
        s("3", "B", "eval", sub=[1, 5]),
        s("4", "C", "train", "dpo"), s("5", "C", "train", "dpo"),
    ])
    by = {(i["sample_id"], i["code"]) for i in issues}
    assert ("1", "split_leak") in by and ("2", "split_leak") in by
    assert ("3", "eval_subsegment") in by
    assert ("5", "duplicate_prompt") in by and ("4", "duplicate_prompt") not in by


def test_replace_think():
    v = _target("旧")
    out = contract.replace_think(v, "新的思考")
    assert contract.think_of(out) == "新的思考"
    assert out.endswith(_call())
