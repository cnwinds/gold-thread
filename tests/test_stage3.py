from __future__ import annotations

import json
from pathlib import Path

from conftest import asst, simple_messages, tool
from pipeline import contract, stage3_synth
from pipeline.common.store import read_json, read_jsonl


def _run(cfg):
    stage3_synth.run(cfg=cfg, no_llm=True, log=lambda *_: None)
    d = Path(cfg["paths"]["data_dir"]) / "03_train" / "candidates"
    return read_jsonl(d / "sft.jsonl"), read_jsonl(d / "dpo.jsonl"), read_json(d / "summary.json")


def _target_think(sample):
    tgt = sample["chosen"] if sample["metadata"]["kind"] == "dpo" else sample["conversations"][-1]
    return contract.think_of(tgt["value"])


def test_targets_use_raw_thinking_never_model_rewrite(cfg, make_session):
    msgs = simple_messages(3)
    msgs[2]["thinking"] = "模型改写过的版本"  # 遗留 v2 gold：thinking 被改写，raw_thinking 是原文
    make_session("s1", msgs)
    sft, _, summary = _run(cfg)
    assert len(sft) == 3
    by_msg = {s["metadata"]["origin"]["msg_id"]: s for s in sft}
    assert _target_think(by_msg["a1"]) == "第 1 步思考：先验证再行动。"
    for s in sft:
        assert s["metadata"]["contract"] == []
        assert s["metadata"]["content_hash"] == stage3_synth.content_hash(s)
    assert summary["funnel"]["gate_states"] == {"ok": 1}
    assert not (Path(cfg["paths"]["data_dir"]) / "03_train" / "dataset_info.json").exists()


def test_blocked_session_and_steps_produce_no_targets(cfg, make_session):
    msgs = simple_messages(3)
    msgs[4]["target_blocked"] = "judge_rewrite_needed"
    make_session("ok1", msgs)
    make_session("neg", simple_messages(3, prefix="n"), label="negative")
    make_session("bad", simple_messages(3, prefix="b"), model_report={"verdict": "discard"})
    sft, _, summary = _run(cfg)
    assert {s["metadata"]["session_id"] for s in sft} == {"ok1"}
    assert {s["metadata"]["origin"]["msg_id"] for s in sft} == {"a1", "a3"}
    assert summary["funnel"]["step_reasons"]["target_blocked:judge_rewrite_needed"] == 1
    assert summary["funnel"]["gate_states"] == {"ok": 1, "blocked_label": 1, "blocked_model_discard": 1}


def test_human_edit_is_must_review_and_eval_split(cfg, make_session):
    ann = {"human_review": {"items": {"e2": {"rewrite": "edited", "edited_text": "人工改写的思考"}}}}
    make_session("ev", simple_messages(2, prefix="e"), project="game::evalproj", ann=ann)
    sft, _, _ = _run(cfg)
    by_msg = {s["metadata"]["origin"]["msg_id"]: s for s in sft}
    assert all(s["metadata"]["split"] == "eval" for s in sft)
    assert _target_think(by_msg["e2"]) == "人工改写的思考"
    assert "human_edited" in by_msg["e2"]["metadata"]["must_reasons"]
    assert by_msg["e2"]["metadata"]["tier"] == "must"
    assert by_msg["e1"]["metadata"]["tier"] == "sampled"


def test_sft_window_shrinks_to_fit_cutoff(cfg, make_session):
    msgs = simple_messages(6)
    for m in msgs:
        if m["role"] == "tool":
            m["content"] = "x" * 3000
    make_session("s1", msgs)
    cfg["synth"]["cutoff_tokens"] = {"sft": 4000, "dpo": 8192}
    sft, _, _ = _run(cfg)
    last = next(s for s in sft if s["metadata"]["origin"]["msg_id"] == "a6")
    assert not contract.has_warn(last["metadata"]["contract"])
    assert last["metadata"]["origin"]["context_steps"] < 5


def _pair(chosen_id, rejected_cmd, rejected_think="手滑写错命令", results="error: no such file"):
    rej = asst("r1", rejected_think, calls=[("cr", rejected_cmd)])
    from pipeline.common.format import to_sharegpt
    return {
        "rejected": to_sharegpt(rej)[0],
        "metadata": {"chosen_msg_id": chosen_id, "rejected_msg_id": "r1", "reason": "typo",
                     "pruned_step": {"msg_id": "r1", "reason": "typo",
                                     "tool_calls": [{"name": "bash", "arguments": {"command": rejected_cmd}}],
                                     "results": results}},
    }


def test_pruned_dpo_built_and_must_review(cfg, make_session):
    make_session("s1", simple_messages(3), dpo_pairs=[_pair("a2", "lss step2")])
    _, dpo, summary = _run(cfg)
    assert len(dpo) == 1
    s = dpo[0]
    assert s["metadata"]["tier"] == "must" and "dpo" in s["metadata"]["must_reasons"]
    assert "dpo_unreviewed" in s["metadata"]["must_reasons"]
    assert _target_think(s) == "第 2 步思考：先验证再行动。"
    assert contract.validate_dpo(s, cfg) == []


def test_pruned_dpo_dependency_filter(cfg, make_session):
    msgs = simple_messages(3)
    msgs[4] = asst("a2", "根据输出改用 /data/app/base.apk 和偏移 0x1f3a2b", calls=[("c2", "ls /data/app/base.apk")])
    make_session("s1", msgs, dpo_pairs=[_pair("a2", "find / -name '*.apk'",
                                              results="/data/app/base.apk\noffset 0x1f3a2b")])
    _, dpo, summary = _run(cfg)
    assert dpo == []
    assert summary["funnel"]["dpo_drops"] == {"chosen_depends_on_pruned": 1}


def test_dependency_tokens_ignore_pruned_args():
    hits = stage3_synth.pruned_dependency("/tmp/out.bin written", "cat /tmp/out.bin", "", "dd of=/tmp/out.bin")
    assert hits == []
    hits = stage3_synth.pruned_dependency("magic 0xdeadbeef", "检查 0xdeadbeef", "", "")
    assert hits == ["0xdeadbeef"]


def test_rejected_without_think_not_reviewable(cfg, make_session):
    make_session("s1", simple_messages(3), dpo_pairs=[_pair("a2", "lss step2", rejected_think="")])
    _, dpo, _ = _run(cfg)
    assert len(dpo) == 1 and dpo[0]["metadata"]["contract_failed"]


def test_folded_step_is_must_review(cfg, make_session):
    msgs = simple_messages(2)
    msgs[2]["flags"] = ["state_folded"]
    make_session("s1", msgs)
    sft, _, _ = _run(cfg)
    by_msg = {s["metadata"]["origin"]["msg_id"]: s for s in sft}
    assert "state_folded" in by_msg["a1"]["metadata"]["must_reasons"]
    assert by_msg["a2"]["metadata"]["tier"] == "sampled"
