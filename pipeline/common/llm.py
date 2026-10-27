"""通过 pi 的 models.json 配置调用模型（OpenAI 兼容接口）+ 结果缓存。

缓存只写「可用结果」：chat_json 解析成功后才落盘；空 content、finish_reason == "length" 一律不缓存。
429 / 5xx / 超时 / 连接错误按指数退避重试 RETRIES 次。缓存 key 含 base_url。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from .config import data_root, load_config, resolve_path
from .store import read_json, sha256_text, write_json_atomic

PROMPT_VERSION = "v1"
RETRIES = 3
BACKOFF_BASE = 2.0
_TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524}


class LLMError(RuntimeError):
    pass


class TransientLLMError(LLMError):
    """可重试的失败（限流 / 5xx / 超时 / 连接错误）。"""


def _resolve_api_key(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    value = raw.strip()
    if value.startswith("!") and len(value) > 1:
        try:
            return subprocess.run(
                value[1:], shell=True, capture_output=True, text=True, timeout=30
            ).stdout.strip()
        except Exception:
            return ""
    m = re.fullmatch(r"\$\{([A-Za-z0-9_]+)\}|\$([A-Za-z0-9_]+)", value)
    if m:
        return os.environ.get(m.group(1) or m.group(2), "")
    return value


def load_pi_models(path: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_config()
    p = resolve_path(path or cfg["paths"]["pi_models_json"])
    data = read_json(p, default={}) or {}
    return data.get("providers", {}) or {}


def resolve_model(model_id: str, models_path: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_config()
    providers = load_pi_models(models_path)
    for provider_name, provider in providers.items():
        for entry in provider.get("models", []) or []:
            if entry.get("id") == model_id:
                api = provider.get("api", "openai-completions")
                if api != "openai-completions":
                    raise LLMError(f"模型 {model_id} 使用非 OpenAI 兼容协议: {api}")
                return {
                    "provider": provider_name,
                    "model": model_id,
                    "base_url": (provider.get("baseUrl") or "").rstrip("/"),
                    "api_key": _resolve_api_key(provider.get("apiKey")),
                    "context_window": entry.get("contextWindow"),
                    "max_tokens": entry.get("maxTokens"),
                    "reasoning": bool(entry.get("reasoning")),
                    "source": str(models_path or cfg["paths"]["pi_models_json"]),
                }
    raise LLMError(f"在 pi models.json 中找不到模型: {model_id}")


def _cache_dir() -> Path:
    return data_root(load_config()) / "00_state" / "llm_cache"


def _cache_get(key: str) -> Optional[Dict[str, Any]]:
    p = _cache_dir() / f"{key}.json"
    if p.exists():
        return read_json(p)
    return None


def _cache_put(key: str, value: Dict[str, Any]) -> None:
    write_json_atomic(_cache_dir() / f"{key}.json", value)


def cache_key(prompt_version: str, model_id: str, base_url: str, messages: List[Dict[str, str]],
              temperature: Any, max_tokens: Any) -> str:
    return sha256_text(
        json.dumps(
            {
                "v": prompt_version,
                "model": model_id,
                "base_url": base_url,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )[:32]


def _cacheable(out: Dict[str, Any]) -> bool:
    return bool((out.get("content") or "").strip()) and out.get("finish_reason") != "length"


def _post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float) -> Dict[str, Any]:
    """单次请求；可重试的失败抛 TransientLLMError。"""
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
    except (requests.Timeout, requests.ConnectionError) as exc:
        raise TransientLLMError(f"请求失败 {url}: {exc}") from exc
    except requests.RequestException as exc:
        raise LLMError(f"请求失败 {url}: {exc}") from exc
    if resp.status_code in _TRANSIENT_STATUS or resp.status_code >= 500:
        raise TransientLLMError(f"HTTP {resp.status_code} {url}: {resp.text[:500]}")
    if resp.status_code >= 400:
        raise LLMError(f"HTTP {resp.status_code} {url}: {resp.text[:500]}")
    try:
        return resp.json()
    except ValueError as exc:
        raise TransientLLMError(f"响应不是 JSON {url}: {resp.text[:300]}") from exc


def _post_with_retry(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: float,
                     retries: int = RETRIES) -> Dict[str, Any]:
    last: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return _post(url, headers, payload, timeout)
        except TransientLLMError as exc:
            last = exc
            if attempt >= retries:
                break
            time.sleep(BACKOFF_BASE ** attempt)
    raise LLMError(f"重试 {retries} 次后仍失败: {last}")


def chat(
    messages: List[Dict[str, str]],
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    max_tokens: Optional[int] = None,
    use_cache: Optional[bool] = None,
    prompt_version: str = PROMPT_VERSION,
    write_cache: bool = True,
) -> Dict[str, Any]:
    """write_cache=False 时只读缓存、不写（由调用方在结果可用后自行 _cache_put(out['cache_key'], out)）。"""
    cfg = load_config()
    lcfg = cfg.get("llm", {})
    model_id = model or lcfg.get("model", "deepseek-v4.1-flash-1017")
    temperature = lcfg.get("temperature", 0.2) if temperature is None else temperature
    max_tokens = lcfg.get("max_tokens", 4096) if max_tokens is None else max_tokens
    use_cache = lcfg.get("cache", True) if use_cache is None else use_cache

    resolved = resolve_model(model_id)
    key = cache_key(prompt_version, model_id, resolved.get("base_url", ""), messages, temperature, max_tokens)

    if use_cache:
        cached = _cache_get(key)
        if cached and _cacheable(cached):
            cached["cached"] = True
            cached["cache_key"] = key
            return cached

    payload = {
        "model": model_id,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    headers = {"Content-Type": "application/json"}
    if resolved["api_key"]:
        headers["Authorization"] = f"Bearer {resolved['api_key']}"

    url = f"{resolved['base_url']}/chat/completions"
    data = _post_with_retry(url, headers, payload, float(lcfg.get("timeout_seconds", 180)))
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"响应格式异常: {json.dumps(data, ensure_ascii=False)[:500]}") from exc

    out = {
        "model": model_id,
        "provider": resolved["provider"],
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "usage": data.get("usage", {}),
        "cached": False,
        "cache_key": key,
    }
    if use_cache and write_cache and _cacheable(out):
        _cache_put(key, out)
    return out


def chat_json(
    system: str,
    user: str,
    model: Optional[str] = None,
    temperature: Optional[float] = None,
    prompt_version: str = PROMPT_VERSION,
) -> Any:
    """要求模型输出 JSON；自动剥离 ``` 围栏并解析。只有解析成功的结果才写缓存。"""
    use_cache = bool(load_config().get("llm", {}).get("cache", True))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    last_err: Optional[Exception] = None
    for attempt in range(2):
        resp = chat(
            messages,
            model=model,
            temperature=temperature,
            prompt_version=f"{prompt_version}.try{attempt}",
            write_cache=False,
        )
        if resp.get("finish_reason") == "length":
            last_err = LLMError("输出被截断（finish_reason=length）")
            continue
        text = (resp.get("content") or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text)
            if use_cache and not resp.get("cached") and resp.get("cache_key") and _cacheable(resp):
                _cache_put(resp["cache_key"], {k: v for k, v in resp.items() if k != "cache_key"})
            return parsed
        except json.JSONDecodeError as exc:
            last_err = exc
            messages = messages + [
                {"role": "assistant", "content": text[:2000]},
                {"role": "user", "content": "上面的输出不是合法 JSON。请只输出合法 JSON，不要任何解释。"},
            ]
    raise LLMError(f"模型未返回可解析 JSON: {last_err}")


def test_model(model: Optional[str] = None) -> Dict[str, Any]:
    cfg = load_config()
    model_id = model or cfg["llm"]["model"]
    resolved = resolve_model(model_id)
    resp = chat(
        [{"role": "user", "content": "只回复两个字：可用"}],
        model=model_id,
        max_tokens=512,
        use_cache=False,
    )
    return {
        "model": model_id,
        "provider": resolved["provider"],
        "base_url": resolved["base_url"],
        "reply": (resp.get("content") or "").strip(),
        "usage": resp.get("usage", {}),
    }