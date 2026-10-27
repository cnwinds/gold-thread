from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import simple_messages
from pipeline import contract, release, sample_review, stage3_synth
from pipeline.common.store import read_jsonl


def _candidates(cfg, make_session, n_sessions=1, steps=8):
    for i in range(n_sessions):
        make_session(f"s{i}", simple_messages(steps, prefix=f"m{i}_"))
    stage3_synth.run(cfg=cfg, no_llm=True, log=lambda *_: None)
    return sample_review.load_candidates(cfg)


def test_status_pending_approved_stale(cfg, make_session):
    cands = _candidates(cfg, make_session)
    c = cands[0]
    assert sample_review.status(c, sample_review.load(cfg)) == "pending"
    sample_review.decide(cfg, c, "approved")
    assert sample_review.status(c, sample_review.load(cfg)) == "approved"
    changed = json.loads(json.dumps(c))
    changed["metadata"]["content_hash"] = "different"
    assert sample_review.status(changed, sample_review.load(cfg)) == "stale"
    with pytest.raises(ValueError):
        sample_review.decide(cfg, c, "maybe")


def test_quota_deterministic(cfg, make_session):
    cands = _candidates(cfg, make_session, steps=10)
    cfg["review_sampling"] = {"rate": 0.15, "min_per_session": 3}
    q1 = sample_review.sample_quota(cands, cfg)
    q2 = sample_review.sample_quota(list(reversed(cands)), cfg)
    assert q1 == q2 and len(q1) == 3


def test_batch_approve_requires_quota(cfg, make_session):
    cfg["review_sampling"] = {"rate": 0.1, "min_per_session": 2}
    cands = _candidates(cfg, make_session, steps=6)
    res = sample_review.batch_approve_session(cfg, "s0", cands)
    assert not res["ok"] and res["reason"] == "quota_not_fully_approved"
    quota = sample_review.sample_quota(cands, cfg)
    for sid in quota:
        sample_review.decide(cfg, sample_review.find(cands, sid), "approved")
    st = sample_review.stats(cands, sample_review.load(cfg), cfg)
    assert st["sessions"]["s0"]["can_batch_approve"]
    res = sample_review.batch_approve_session(cfg, "s0", cands)
    assert res["ok"] and res["approved"] == 6 - len(quota)
    store = sample_review.load(cfg)
    assert all(sample_review.status(c, store) == "approved" for c in cands)


def test_batch_approve_blocked_by_rejection_in_quota(cfg, make_session):
    cfg["review_sampling"] = {"rate": 0.1, "min_per_session": 2}
    cands = _candidates(cfg, make_session, steps=6)
    quota = sample_review.sample_quota(cands, cfg)
    sample_review.decide(cfg, sample_review.find(cands, quota[0]), "approved")
    sample_review.decide(cfg, sample_review.find(cands, quota[1]), "rejected", reason="incoherent")
    assert not sample_review.batch_approve_session(cfg, "s0", cands)["ok"]


def test_queue_orders_quota_first(cfg, make_session):
    cfg["review_sampling"] = {"rate": 0.1, "min_per_session": 2}
    cands = _candidates(cfg, make_session, steps=6)
    q = sample_review.queue(cands, sample_review.load(cfg), {}, cfg)
    quota = set(sample_review.sample_quota(cands, cfg))
    assert {x["metadata"]["sample_id"] for x in q[:2]} == quota


def test_release_only_approved_and_applies_edit(cfg, make_session):
    cands = _candidates(cfg, make_session, steps=4)
    with pytest.raises(RuntimeError):
        release.build_release(cfg)
    sample_review.decide(cfg, cands[0], "approved", edited_thinking="人工修订后的思考")
    sample_review.decide(cfg, cands[1], "approved")
    sample_review.decide(cfg, cands[2], "rejected", reason="bad_action")
    res = release.build_release(cfg)
    root = Path(res["path"])
    rows = read_jsonl(root / "sft.train.jsonl")
    assert len(rows) == 2
    ids = {r["metadata"]["sample_id"] for r in rows}
    assert ids == {cands[0]["metadata"]["sample_id"], cands[1]["metadata"]["sample_id"]}
    edited = next(r for r in rows if r["metadata"]["sample_id"] == cands[0]["metadata"]["sample_id"])
    assert contract.think_of(edited["conversations"][-1]["value"]) == "人工修订后的思考"
    for r in rows:
        assert contract.validate_sft(r, cfg) == []
    info = json.loads((root / "dataset_info.json").read_text(encoding="utf-8"))
    assert set(info) == {"gt_sft_train", "gt_sft_eval", "gt_dpo_train", "gt_dpo_eval",
                         "gt_dpo_w_train", "gt_dpo_w_eval"}
    for v in info.values():
        assert (root / v["file_name"]).exists()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["excluded"] == {"status:pending": 1, "status:rejected": 1}
    assert release.latest_release(cfg)["version"] == res["version"]
    assert res["version"].endswith(release.build_release(cfg)["version"][-8:]), "相同内容版本后缀一致"


def test_window_dpo_keeps_alternation_and_truncates(cfg):
    conv = [{"from": "system", "value": "s"}, {"from": "human", "value": "root"}]
    for i in range(10):
        conv += [{"from": "gpt", "value": f"call {i}"}, {"from": "observation", "value": "o" * 4000}]
    s = {"conversations": conv, "chosen": {"from": "gpt", "value": "<think>\na\n</think>\nx"},
         "rejected": {"from": "gpt", "value": "<think>\nb\n</think>\ny"}, "tools": "[]", "metadata": {}}
    cfg["synth"]["dpo_window_tokens"] = 3000
    w = release.window_dpo(s, cfg)
    assert w["conversations"][:2] == conv[:2]
    assert w["metadata"]["window"]["est_tokens"] <= 3000
    assert not any(i["level"] == "error" for i in contract.validate_dpo(w, cfg))
