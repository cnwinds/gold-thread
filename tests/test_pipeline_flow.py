from __future__ import annotations

import copy
import unittest

from pipeline import judge, stage2_gold
from pipeline.common.config import DEFAULTS
from pipeline.common.format import to_openai, to_sharegpt
from pipeline.common.pilog import build_flow
from pipeline.stage2_gold import purify, purify_by_judge, thinking_invariant_violations


def assistant(mid: str, thinking: str, text: str = "", tool_calls=None, tool_results=None):
    return {
        "id": mid,
        "role": "assistant",
        "model": "deepseek-v4.1-flash-1017",
        "provider": "test",
        "thinking": thinking,
        "text": text,
        "tool_calls": tool_calls or [],
        "tool_results": tool_results or [],
        "timestamp": "2026-01-01T00:00:00Z",
    }


def call(cid: str, cmd: str):
    return [{"id": cid, "name": "bash", "arguments": {"command": cmd}}]


def tool_msg(mid: str, cid: str, content: str, is_error: bool = False):
    return {"id": mid, "role": "tool", "tool_call_id": cid, "content": content, "isError": is_error}


class FormatTests(unittest.TestCase):
    def test_thinking_tags_are_well_formed(self):
        msg = assistant("a1", "先验证字节头", "继续分析")
        oai = to_openai(msg)
        sgpt = to_sharegpt(msg)[0]
        self.assertIn("<think>\n先验证字节头\n</think>", oai["content"])
        self.assertIn("<think>\n先验证字节头\n</think>", sgpt["value"])
        self.assertNotIn("<think\n", oai["content"])


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.cfg = copy.deepcopy(DEFAULTS)
        self.cfg["turns"]["root_task_patterns"] = [r"\.xapk", "分析"]
        self.cfg["turns"]["continuation_patterns"] = [r"^继续$"]
        self.cfg["turns"]["correction_patterns"] = ["不要参考其他的目录"]

    def test_root_normalization_continuation_and_correction(self):
        session = {
            "session_id": "s1",
            "cwd": r"D:\work\jigsawcard",
            "timestamp": "2026-01-01T00:00:00Z",
            "messages": [
                {"id": "u0", "role": "user", "content": "hi", "timestamp": ""},
                assistant("a0", "你好"),
                {"id": "u1", "role": "user", "content": r"帮我分析 D:\x\jigsawcard.xapk", "timestamp": ""},
                assistant("a1", "先看文件"),
                {"id": "u2", "role": "user", "content": "继续", "timestamp": ""},
                assistant("a2", "继续执行"),
                {"id": "u3", "role": "user", "content": "不要参考其他的目录，自己研究", "timestamp": ""},
                assistant("a3", "遵守隔离约束"),
            ],
        }
        flow, marks, stats = build_flow(session, self.cfg)
        users = [m for m in flow if m["role"] == "user"]
        self.assertEqual(1, len(users))
        self.assertEqual("dropped", marks[0]["action"])
        self.assertEqual("folded", marks[2]["action"])
        self.assertEqual("internalized", marks[3]["action"])
        self.assertEqual(2, stats["turns_folded"])
        self.assertIn("不要参考其他的目录", flow[0]["content"])

    def test_manual_override_has_highest_priority(self):
        session = {
            "session_id": "s2",
            "cwd": r"D:\work\sample",
            "timestamp": "",
            "messages": [
                {"id": "u0", "role": "user", "content": "处理这个任务", "timestamp": ""},
                assistant("a0", "执行"),
                {"id": "u1", "role": "user", "content": "继续", "timestamp": ""},
                assistant("a1", "执行第二段"),
            ],
        }
        _, marks, _ = build_flow(
            session,
            self.cfg,
            annotations={"root_turn": 0, "turns": [{"index": 1, "kind": "continuation", "drop": False}]},
            manual_overrides={"turns": {"1": {"kind": "task"}}},
        )
        self.assertEqual("manual", marks[1]["source"])
        self.assertEqual("task", marks[1]["kind"])
        self.assertEqual("kept", marks[1]["action"])


class Stage2InvariantTests(unittest.TestCase):
    """训练目标只删不写：gold 的 thinking 恒等于 raw_thinking。"""

    def setUp(self):
        self.cfg = copy.deepcopy(DEFAULTS)
        self.cfg["judge"] = {"enabled": True}

    def test_script_purify_never_rewrites_thinking(self):
        long_thinking = "事实观察。\n\n" + ("Wait，重新考虑。" * 500) + "\n\n下一步用脚本验证。"
        flow = [
            {"id": "sys", "role": "system", "content": "system"},
            {"id": "root", "role": "user", "content": "分析 a.apk"},
            assistant("a1", long_thinking, tool_calls=call("c1", "ls")),
            tool_msg("t1", "c1", "ok"),
            assistant("a2", "", tool_calls=call("c2", "pwd")),
            tool_msg("t2", "c2", "/work"),
        ]
        cfg = copy.deepcopy(self.cfg["gold"])
        cfg["fix_missing_thinking"] = True
        gold, _, stats = purify(flow, cfg)
        a1 = next(m for m in gold if m.get("id") == "a1")
        a2 = next(m for m in gold if m.get("id") == "a2")
        self.assertEqual(long_thinking, a1["thinking"])
        self.assertLess(len(a1["script_thinking"]), len(long_thinking))
        self.assertEqual("", a2["thinking"])
        self.assertEqual("empty_thinking", a2["target_blocked"])
        self.assertTrue(a2.get("script_thinking"))
        self.assertEqual([], thinking_invariant_violations(gold))

    def test_judge_rewrite_and_seam_only_block_targets(self):
        flow = [
            {"id": "sys", "role": "system", "content": "system"},
            {"id": "root", "role": "user", "content": "分析 a.apk"},
            assistant("a1", "原始思考一", tool_calls=call("c1", "ls")),
            tool_msg("t1", "c1", "ok"),
            assistant("a2", "原始思考二", tool_calls=call("c2", "pwd")),
            tool_msg("t2", "c2", "/work"),
            assistant("a3", "原始思考三", tool_calls=call("c3", "cat x")),
            tool_msg("t3", "c3", "data"),
        ]
        orig = {
            "decide_steps": judge.decide_steps,
            "extract_seams": judge.extract_seams,
            "audit_seams": judge.audit_seams,
        }
        judge.decide_steps = lambda *a, **k: {"a1": {"action": "rewrite", "reason": "啰嗦",
                                                    "rewritten": "模型想写的新文本"}}
        judge.extract_seams = lambda *a, **k: [{"seam_id": "s1", "after": {"msg_id": "a3"}}]
        judge.audit_seams = lambda *a, **k: {"s1": {"smooth": False, "issue": "悬空指代",
                                                    "patched_thinking": "补丁"}}
        try:
            gold, _, stats, audit = purify_by_judge(copy.deepcopy(flow), self.cfg, log=lambda *_: None)
        finally:
            for k, v in orig.items():
                setattr(judge, k, v)
        by = {m["id"]: m for m in gold if m.get("role") == "assistant"}
        self.assertEqual("judge_rewrite_needed", by["a1"]["target_blocked"])
        self.assertEqual("seam_unsmooth", by["a3"]["target_blocked"])
        self.assertNotIn("target_blocked", by["a2"])
        self.assertEqual("原始思考一", by["a1"]["thinking"])
        self.assertEqual("原始思考三", by["a3"]["thinking"])
        self.assertEqual([], thinking_invariant_violations(gold))
        self.assertEqual(1, stats["rewrite_blocked"])
        self.assertEqual(1, audit["seams_blocked"])

    def test_step_payload_for_generation_has_no_results(self):
        m = assistant("a1", "x", tool_calls=call("c1", "ls"), tool_results=[{"content": "secret output"}])
        self.assertIn("results", judge._step_payload(m, 1))
        self.assertNotIn("results", judge._step_payload(m, 1, for_generation=True))

    def test_stage2_version_in_config_hash(self):
        self.assertEqual("v3", stage2_gold.STAGE2_VERSION)


if __name__ == "__main__":
    unittest.main()
