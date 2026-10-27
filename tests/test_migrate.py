from __future__ import annotations

import json
from pathlib import Path

from pipeline import admission, migrate_v3

V2_ANN = {
    "session_id": "s1",
    "review_key": "1:abc:flow:6",
    "review_rounds": [{"round": 1, "thinking_rewrites": [{"msg_id": "a1", "rewritten": "模型版"}]}],
    "human_review": {
        "decision": "approved",
        "decided_at": "2026-01-01",
        "finalized": True,
        "review_key": "1:abc:flow:6",
        "items": {
            "a1": {"rewrite": "accepted"},
            "a2": {"rewrite": "rejected", "step": "exclude"},
            "a3": {"rewrite": "edited", "edited_text": "人工手改"},
            "a4": {"step": "keep"},
        },
    },
}


def test_migrate_annotation_rules():
    out = migrate_v3.migrate_annotation(V2_ANN)
    hr = out["human_review"]
    assert hr["items"] == {"a2": {"step": "exclude"}, "a3": {"rewrite": "edited", "edited_text": "人工手改"},
                           "a4": {"step": "keep"}}
    assert hr["decision"] is None and hr["legacy_decision"] == "approved"
    assert "finalized" not in hr
    assert out["review_rounds"] == V2_ANN["review_rounds"]
    assert admission.overrides_from_ann(out) == {"a2": {"step": "exclude"}, "a3": {"edited_text": "人工手改"},
                                                 "a4": {"step": "keep"}}
    again = migrate_v3.migrate_annotation(out)
    assert again == out


def test_rejected_decision_kept():
    ann = json.loads(json.dumps(V2_ANN))
    ann["human_review"]["decision"] = "rejected"
    out = migrate_v3.migrate_annotation(ann)
    assert out["human_review"]["decision"] == "rejected"


def test_run_backs_up_and_is_idempotent(cfg, tmp_path):
    ann_dir = Path(cfg["paths"]["data_dir"]) / "02_gold" / "annotations"
    ann_dir.mkdir(parents=True)
    (ann_dir / "s1.json").write_text(json.dumps(V2_ANN, ensure_ascii=False), encoding="utf-8")
    cfg["_config_path"] = str(tmp_path / "missing.yaml")
    r1 = migrate_v3.run(cfg=cfg, log=lambda *_: None)
    assert r1["backup"] and Path(r1["backup"], "s1.json").exists()
    assert r1["stats"]["changed"] == 1 and r1["stats"]["rewrite_dropped"] == 2
    first = (ann_dir / "s1.json").read_text(encoding="utf-8")
    r2 = migrate_v3.run(cfg=cfg, log=lambda *_: None)
    assert r2["stats"]["changed"] == 0 and r2["backup"] is None
    assert (ann_dir / "s1.json").read_text(encoding="utf-8") == first
