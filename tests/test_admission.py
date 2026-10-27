from __future__ import annotations

import pytest

from conftest import OK_REPORT, asst
from pipeline import admission


def _entry(label="positive", project="game::sample"):
    return {"session_id": "s1", "label": label, "project_group": project, "cwd": ""}


def _gate(cfg, ann=None, label="positive", split="train"):
    return admission.session_gate(_entry(label), {"model_report": OK_REPORT, **(ann or {})}, cfg, split)


@pytest.mark.parametrize("ann,label,state", [
    ({}, "positive", "ok"),
    ({}, "negative", "blocked_label"),
    ({"model_report": {"verdict": "discard"}}, "positive", "blocked_model_discard"),
    ({"model_report": {"verdict": "trainable", "needs_wholesale_rewrite": True}}, "positive", "blocked_model_discard"),
    ({"model_report": {}}, "positive", "blocked_audit_missing"),
    ({"model_report": {"verdict": None, "failed": True}}, "positive", "blocked_audit_missing"),
    ({"model_report": {"verdict": "trainable", "chunks": 2, "chunks_failed": 2}}, "positive", "blocked_audit_missing"),
    ({"human_review": {"decision": "rejected"}}, "positive", "blocked_human_rejected"),
])
def test_session_states(cfg, ann, label, state):
    assert _gate(cfg, ann, label)["state"] == state


def test_stale_when_source_changed_with_human_conclusion(cfg):
    ann = {"review_key": "1:new:flow:6",
           "human_review": {"review_key": "1:old:flow:6", "items": {"a1": {"step": "exclude"}}}}
    assert _gate(cfg, ann)["state"] == "blocked_stale"
    ann["human_review"]["items"] = {}
    assert _gate(cfg, ann)["state"] == "ok", "无人工结论时源变化不算 stale"


def test_audit_missing_not_blocking_when_judge_disabled(cfg):
    cfg["judge"]["enabled"] = False
    assert _gate(cfg, {"model_report": {}})["state"] == "ok"


def test_needs_human_marks_must_review(cfg):
    g = _gate(cfg, {"model_report": {**OK_REPORT, "verdict": "needs_human"}})
    assert g["state"] == "ok" and g["must_review"]


def test_subsegment_only_in_train(cfg):
    cfg["synth"]["sft_allow_subsegments"] = [{"session_id": "s1", "start_step": 2, "end_step": 3}]
    tr = _gate(cfg, label="negative", split="train")
    ev = _gate(cfg, label="negative", split="eval")
    assert tr["sft_ok"] and tr["subsegment"] == [2, 3]
    assert not ev["sft_ok"] and ev["subsegment"] is None


def test_split_explicit_and_hash(cfg):
    assert admission.split_for_project("game::evalproj", cfg) == "eval"
    assert admission.split_for_project("game::other", cfg) == "train"
    cfg["synth"]["eval_projects"] = []
    a = admission.split_for_project("game::x", cfg)
    assert a == admission.split_for_project("game::x", cfg) and a in ("train", "eval")


def test_step_gate_order_and_overrides(cfg):
    gate = _gate(cfg)
    ok = asst("a1", "清晰的推理")
    assert admission.step_target_gate(ok, gate, {}, cfg, 1) == (True, "clean_raw")
    assert admission.step_target_gate(ok, gate, {"a1": {"step": "exclude"}}, cfg, 1) == (False, "human_excluded")

    judged = asst("a1", "x", excluded=True, target_blocked="seam_unsmooth")
    assert admission.step_target_gate(judged, gate, {}, cfg, 1) == (False, "judge_excluded")
    assert admission.step_target_gate(judged, gate, {"a1": {"step": "keep"}}, cfg, 1) == (
        False, "target_blocked:seam_unsmooth"), "keep 不能绕过 target_blocked"

    empty = asst("a1", "", raw_thinking="")
    assert admission.step_target_gate(empty, gate, {}, cfg, 1) == (False, "empty_thinking")
    assert admission.step_target_gate(empty, gate, {"a1": {"edited_text": "人工补写"}}, cfg, 1) == (
        True, "human_edited")

    patho = asst("a1", "反刍", raw_quality={"pathologies": ["over_rumination_length"]})
    assert admission.step_target_gate(patho, gate, {}, cfg, 1)[1].startswith("pathology:")
    assert admission.step_target_gate(patho, gate, {"a1": {"step": "keep"}}, cfg, 1) == (True, "human_kept")

    long = asst("a1", "长" * 5000)
    assert admission.step_target_gate(long, gate, {}, cfg, 1) == (False, "too_long")


def test_target_thinking_ignores_rewritten_field():
    m = asst("a1", "模型改写版", raw_thinking="原始思考")
    assert admission.target_thinking(m, {}) == "原始思考"
    assert admission.target_thinking(m, {"a1": {"edited_text": "人工版"}}) == "人工版"


def test_overrides_ignore_model_rewrite_dispositions():
    ann = {"human_review": {"items": {
        "a1": {"rewrite": "accepted"},
        "a2": {"rewrite": "edited", "edited_text": " 手改 "},
        "a3": {"step": "exclude", "rewrite": "rejected"},
    }}}
    assert admission.overrides_from_ann(ann) == {"a2": {"edited_text": "手改"}, "a3": {"step": "exclude"}}
