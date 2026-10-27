from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.common import llm


@pytest.fixture
def fake_llm(cfg, monkeypatch):
    cfg["llm"] = {"model": "m1", "cache": True, "timeout_seconds": 5}
    monkeypatch.setattr(llm, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(llm, "resolve_model", lambda mid, *a, **k: {
        "provider": "p", "model": mid, "base_url": "http://h/v1", "api_key": "", "max_tokens": None})
    monkeypatch.setattr(llm.time, "sleep", lambda *_: None)
    calls = {"n": 0, "replies": []}

    def _post(url, headers, payload, timeout):
        calls["n"] += 1
        r = calls["replies"].pop(0) if calls["replies"] else {"content": "{}", "finish_reason": "stop"}
        if isinstance(r, Exception):
            raise r
        return {"choices": [{"message": {"content": r["content"]}, "finish_reason": r["finish_reason"]}]}

    monkeypatch.setattr(llm, "_post", _post)
    return calls, Path(cfg["paths"]["data_dir"]) / "00_state" / "llm_cache"


def _cache_files(d):
    return list(d.glob("*.json")) if d.exists() else []


def test_unparseable_result_not_cached(fake_llm):
    calls, cache = fake_llm
    calls["replies"] = [{"content": "not json", "finish_reason": "stop"}] * 5
    with pytest.raises(Exception):
        llm.chat_json("sys", "user")
    assert _cache_files(cache) == []


def test_truncated_result_not_cached(fake_llm):
    calls, cache = fake_llm
    calls["replies"] = [{"content": '{"a": 1', "finish_reason": "length"}] * 5
    with pytest.raises(Exception):
        llm.chat_json("sys", "user")
    assert _cache_files(cache) == []


def test_parsed_result_cached_and_reused(fake_llm):
    calls, cache = fake_llm
    calls["replies"] = [{"content": '{"ok": true}', "finish_reason": "stop"}]
    assert llm.chat_json("sys", "user") == {"ok": True}
    assert len(_cache_files(cache)) == 1
    n = calls["n"]
    assert llm.chat_json("sys", "user") == {"ok": True}
    assert calls["n"] == n, "第二次应命中缓存"


def test_transient_errors_retried(fake_llm):
    calls, _ = fake_llm
    calls["replies"] = [llm.TransientLLMError("503"), llm.TransientLLMError("429"),
                        {"content": '{"x": 1}', "finish_reason": "stop"}]
    assert llm.chat_json("sys", "user") == {"x": 1}
    assert calls["n"] == 3


def test_cache_key_includes_base_url():
    a = llm.cache_key("v", "m", "http://a", [], 0, None)
    b = llm.cache_key("v", "m", "http://b", [], 0, None)
    assert a != b
