"""GoldThread 本地 Web 控制台：FastAPI + 单文件前端（无构建步骤）。

启动： python serve.py  ->  http://127.0.0.1:8765

安全模型：
- 只接受 Host 为 127.0.0.1 / localhost 的请求（防 DNS rebinding），可用 GT_ALLOWED_HOSTS 扩展；
- 进程启动时生成随机令牌，注入到 GET / 返回的 index.html（window.__GT_TOKEN__）；
  所有 /api/* 请求必须带 X-GT-Token 头（下载链接可用 ?token=）；
- Web 端禁止修改 paths.pi_models_json（models.json 的 apiKey 支持 "!cmd"，改路径等于远程执行）。
"""
from __future__ import annotations

import hashlib
import importlib
import io
import json
import os
import re
import secrets
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from pipeline.common import pilog
from pipeline.common.config import CONFIG_PATH, config_hash, load_config, stage_dirs
from pipeline.common.store import load_index, now_iso, read_json, read_jsonl, write_json_atomic

try:
    from ruamel.yaml import YAML as _RuamelYAML
    _HAS_RUAMEL = True
except ImportError:  # noqa: BLE001
    _HAS_RUAMEL = False

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"

TOKEN = os.environ.get("GT_TOKEN") or secrets.token_urlsafe(24)
ALLOWED_HOSTS = ["127.0.0.1", "localhost"] + [
    h.strip() for h in os.environ.get("GT_ALLOWED_HOSTS", "").split(",") if h.strip()
]
LOCKED_CONFIG_PATHS = ("paths.pi_models_json",)

app = FastAPI(title="GoldThread 数据集控制台", version="3.0", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def _token_guard(request: Request, call_next):
    path = request.url.path
    if path.startswith("/api/"):
        got = request.headers.get("x-gt-token") or ""
        if not got and path.endswith("/download"):
            got = request.query_params.get("token") or ""
        if not secrets.compare_digest(got.encode(), TOKEN.encode()):
            return JSONResponse({"detail": "缺少或错误的访问令牌（X-GT-Token），请刷新页面"}, status_code=401)
    return await call_next(request)


# 后添加的中间件在外层：先校验 Host，再校验令牌
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


def _load(name: str):
    """按需导入 pipeline 模块（作业线程内用：失败抛 RuntimeError）。"""
    try:
        return importlib.import_module(f"pipeline.{name}")
    except ImportError as exc:
        raise RuntimeError(f"后端模块 pipeline.{name} 不可用：{exc}") from exc


def _mod(name: str):
    """按需导入 pipeline 模块（请求处理内用：失败返回 503）。"""
    try:
        return _load(name)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc


def _plain(obj: Any) -> Any:
    try:
        return json.loads(json.dumps(obj, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        return str(obj)


# ---------------------------------------------------------------------------
# 作业：单写者，全局同时只允许一个流水线作业
# ---------------------------------------------------------------------------

STAGE_ZH = {
    "stage1": "采集", "stage2": "提纯", "stage3": "生成候选", "all": "全流程（采集→提纯→生成候选）",
    "release": "发布", "classify": "回合分类",
}
JOB_PHASES = {
    "stage1": ["stage1"], "stage2": ["stage2"], "stage3": ["stage3"],
    "all": ["stage1", "stage2", "stage3"], "release": ["release"], "classify": ["stage1"],
}
MAX_JOBS = 50
_ERR_RE = re.compile(r"(\[err(or)?\]|^Traceback|^\s*[A-Za-z_.]*(Error|Exception):|^ERROR\b)")


def _catalog() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    try:
        sc = _load("steps")
        return dict(getattr(sc, "STEP_BY_ID", {})), dict(getattr(sc, "STEPS_BY_PHASE", {}))
    except Exception:  # noqa: BLE001
        return {}, {}


class Job:
    MAX_LOG = 5000
    DROP = 1000

    def __init__(self, stage: str, force: bool, extra: Optional[Dict[str, Any]] = None):
        self.id = uuid.uuid4().hex[:12]
        self.stage = stage
        self.force = force
        self.extra = extra or {}
        self.status = "running"
        self.logs: List[str] = []
        self.log_base = 0
        self.errors: List[Dict[str, Any]] = []
        self.result: Any = None
        self.error: Optional[str] = None
        self.traceback: Optional[str] = None
        self.created_at = now_iso()
        self.finished_at: Optional[str] = None
        self.current_step: Optional[Dict[str, Any]] = None
        self.step_state: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    # ---- 日志与进度 ----
    def log(self, msg: Any, count_errors: bool = True) -> None:
        for line in str(msg).splitlines() or [""]:
            if line.startswith("@@STEP "):
                self._step(line[7:])
                continue
            with self._lock:
                self.logs.append(f"{time.strftime('%H:%M:%S')} {line}")
                if count_errors and _ERR_RE.search(line) and len(self.errors) < 100:
                    self.errors.append({"at": now_iso(), "msg": line[:800],
                                        "offset": self.log_base + len(self.logs) - 1})
                if len(self.logs) > self.MAX_LOG:
                    del self.logs[: self.DROP]
                    self.log_base += self.DROP

    def _step(self, raw: str) -> None:
        try:
            p = json.loads(raw)
        except Exception:  # noqa: BLE001
            return
        sid = p.get("id")
        if not sid:
            return
        by_id, _ = _catalog()
        with self._lock:
            cur = self.current_step
            if cur and cur.get("id") != sid and cur["id"] in self.step_state:
                self.step_state[cur["id"]]["status"] = "done"
            st = self.step_state.setdefault(sid, {"status": "running"})
            st.update({k: p.get(k) for k in ("done", "total", "msg") if p.get(k) is not None})
            st["at"] = now_iso()
            d, t = p.get("done"), p.get("total")
            st["status"] = "done" if (d is not None and t and d >= t) else "running"
            self.current_step = {"id": sid, "label": (by_id.get(sid) or {}).get("label", sid),
                                 "done": st.get("done"), "total": st.get("total"), "msg": st.get("msg", "")}

    def finish_steps(self) -> None:
        with self._lock:
            for st in self.step_state.values():
                st["status"] = "done"

    def checklist(self) -> List[Dict[str, Any]]:
        by_id, by_phase = _catalog()
        out: List[Dict[str, Any]] = []
        seen = set()
        cur_id = (self.current_step or {}).get("id")
        for phase in JOB_PHASES.get(self.stage, []):
            for s in by_phase.get(phase, []):
                out.append(self._check_item(s["id"], s.get("label", s["id"]), s.get("owner", ""), cur_id))
                seen.add(s["id"])
        for sid in self.step_state:
            if sid not in seen:
                out.append(self._check_item(sid, (by_id.get(sid) or {}).get("label", sid), "", cur_id))
        return out

    def _check_item(self, sid: str, label: str, owner: str, cur_id: Optional[str]) -> Dict[str, Any]:
        st = self.step_state.get(sid) or {}
        status = st.get("status") or "pending"
        if self.status == "failed" and sid == cur_id:
            status = "failed"
        elif self.status == "done" and status == "pending":
            status = "skipped"
        return {"id": sid, "label": label, "owner": owner, "status": status,
                "done": st.get("done"), "total": st.get("total"), "msg": st.get("msg", "")}

    def as_dict(self, with_logs: bool = True, offset: int = 0, limit: int = 2000) -> Dict[str, Any]:
        with self._lock:
            total = self.log_base + len(self.logs)
            d: Dict[str, Any] = {
                "id": self.id, "stage": self.stage, "stage_name": STAGE_ZH.get(self.stage, self.stage),
                "force": self.force, "status": self.status, "created_at": self.created_at,
                "finished_at": self.finished_at, "error": self.error, "errors": list(self.errors),
                "current_step": dict(self.current_step) if self.current_step else None,
                "log_count": total,
                "result": self.result if self.status != "running" else None,
            }
            if with_logs:
                start = max(0, offset - self.log_base)
                lines = self.logs[start: start + limit]
                d["lines"] = lines
                d["offset"] = self.log_base + start
                d["next_offset"] = self.log_base + start + len(lines)
                d["truncated"] = offset < self.log_base
                d["traceback"] = self.traceback
        d["steps"] = self.checklist()
        return d


JOBS: Dict[str, Job] = {}
JOBS_LOCK = threading.Lock()
PIPELINE_LOCK = threading.Lock()


def _running_jobs() -> List[Job]:
    with JOBS_LOCK:
        return [j for j in JOBS.values() if j.status == "running"]


def _dispatch(job: Job, cfg: Dict[str, Any]) -> Any:
    log = job.log
    if job.stage in ("stage1", "stage2", "stage3"):
        mod = {"stage1": "stage1_extract", "stage2": "stage2_gold", "stage3": "stage3_synth"}[job.stage]
        return _load(mod).run(force=job.force, log=log, cfg=cfg)
    if job.stage == "all":
        r1 = _load("stage1_extract").run(force=job.force, log=log, cfg=cfg)
        r2 = _load("stage2_gold").run(force=job.force, log=log, cfg=cfg)
        r3 = _load("stage3_synth").run(force=job.force, log=log, cfg=cfg)
        return {"stage1": r1, "stage2": r2, "stage3": r3}
    if job.stage == "release":
        return _load("release").build_release(cfg, log=log)
    if job.stage == "classify":
        sid = (job.extra.get("sessions") or [None])[0]
        entry = load_index(stage_dirs(cfg)["raw"] / "index.json")["sessions"].get(sid)
        if not entry:
            raise RuntimeError(f"会话不存在: {sid}")
        session = pilog.parse_session(Path(entry["raw_file"]), max_tool_output_chars=12000)
        ann = _load("turnclassify").classify_session(session, cfg=cfg, log=log)
        meta_path = Path(entry["meta_file"])
        meta = read_json(meta_path, default={}) or {}
        meta["turn_annotations"] = ann
        write_json_atomic(meta_path, meta)
        _load("stage1_extract").update_turn_overrides(sid, cfg=cfg)
        _load("stage2_gold").run(force=False, log=log, cfg=cfg)
        return {"session_id": sid, "turns": len(ann or [])}
    raise RuntimeError(f"未知作业类型: {job.stage}")


def _run_job(job: Job) -> None:
    if not PIPELINE_LOCK.acquire(blocking=False):
        job.status = "failed"
        job.error = "另一个流水线作业正在运行"
        job.errors.append({"at": now_iso(), "msg": job.error, "offset": 0})
        job.finished_at = now_iso()
        return
    try:
        cfg = load_config()
        job.log(f"[{job.stage}] 开始（force={job.force}）")
        job.result = _plain(_dispatch(job, cfg))
        job.finish_steps()
        job.status = "done"
        job.log(f"[{job.stage}] 完成")
    except Exception as exc:  # noqa: BLE001
        job.error = f"{type(exc).__name__}: {exc}"
        job.traceback = traceback.format_exc()[-6000:]
        with job._lock:
            job.errors.append({"at": now_iso(), "msg": job.error, "offset": job.log_base + len(job.logs)})
        job.log(f"[{job.stage}] 失败: {job.error}", count_errors=False)
        job.log(job.traceback, count_errors=False)
        job.status = "failed"
    finally:
        job.finished_at = now_iso()
        PIPELINE_LOCK.release()
        try:
            _persist_job(job)
        except Exception:  # noqa: BLE001
            pass


def _persist_job(job: Job) -> None:
    path = stage_dirs(load_config())["state"] / "runs.json"
    hist = read_json(path, default=[]) or []
    hist.insert(0, {
        "id": job.id, "stage": job.stage, "force": job.force, "status": job.status,
        "created_at": job.created_at, "finished_at": job.finished_at, "error": job.error,
        "errors": job.errors[:20], "result": job.result,
    })
    write_json_atomic(path, hist[:100])


def _trim_jobs() -> None:
    if len(JOBS) <= MAX_JOBS:
        return
    done = sorted((j for j in JOBS.values() if j.status != "running"), key=lambda j: j.created_at)
    for j in done[: len(JOBS) - MAX_JOBS]:
        JOBS.pop(j.id, None)


def _start(stage: str, force: bool = False, extra: Optional[Dict[str, Any]] = None) -> Job:
    with JOBS_LOCK:
        busy = next((j for j in JOBS.values() if j.status == "running"), None)
        if busy:
            raise HTTPException(409, f"已有作业在运行：{STAGE_ZH.get(busy.stage, busy.stage)}（{busy.id}）。"
                                     "同一时间只允许一个流水线作业，请等它结束后再试。")
        job = Job(stage, force, extra)
        JOBS[job.id] = job
        _trim_jobs()
    threading.Thread(target=_run_job, args=(job,), daemon=True).start()
    return job


def _ensure_idle(what: str = "修改会话") -> None:
    busy = _running_jobs()
    if busy:
        raise HTTPException(409, f"作业「{STAGE_ZH.get(busy[0].stage, busy[0].stage)}」正在运行，暂不能{what}"
                                 "（避免与流水线同时写入）。请等作业结束后再试。")


class RunBody(BaseModel):
    stage: str
    force: bool = False
    sessions: Optional[List[str]] = None


@app.post("/api/run")
def run_stage(body: RunBody) -> Dict[str, Any]:
    if body.stage not in ("stage1", "stage2", "stage3", "all"):
        raise HTTPException(400, "stage 必须是 stage1|stage2|stage3|all（发布请用 POST /api/release）")
    job = _start(body.stage, body.force, {"sessions": body.sessions})
    return {"job_id": job.id}


@app.get("/api/jobs")
def list_jobs() -> Dict[str, Any]:
    with JOBS_LOCK:
        jobs = sorted(JOBS.values(), key=lambda j: j.created_at, reverse=True)
    return {"jobs": [j.as_dict(with_logs=False) for j in jobs]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, offset: int = Query(0, ge=0)) -> Dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "作业不存在（服务重启后只保留运行历史，不保留日志）")
    return job.as_dict(with_logs=True, offset=offset)


@app.get("/api/runs")
def run_history() -> Dict[str, Any]:
    cfg = load_config()
    return {"runs": read_json(stage_dirs(cfg)["state"] / "runs.json", default=[]) or []}


# ---------------------------------------------------------------------------
# 配置（原子写入；禁止 Web 端修改 paths.pi_models_json）
# ---------------------------------------------------------------------------

class ConfigBody(BaseModel):
    yaml: str


class ConfigPatchBody(BaseModel):
    values: List[Dict[str, Any]] = []


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _get_path(data: Any, path: str) -> Any:
    cur = data
    for k in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _check_locked(new_parsed: Dict[str, Any]) -> None:
    import yaml as yaml_lib  # noqa: PLC0415

    old_text = CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else ""
    old = yaml_lib.safe_load(old_text) or {}
    for p in LOCKED_CONFIG_PATHS:
        if _get_path(old, p) != _get_path(new_parsed, p):
            raise HTTPException(400, f"{p} 不允许在 Web 端修改（它指向的 models.json 可执行命令）。"
                                     "如确需修改，请直接在服务器上编辑 config/pipeline.yaml。")


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    cfg = load_config()
    text = CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else ""
    return {"path": str(CONFIG_PATH), "yaml": text, "locked": list(LOCKED_CONFIG_PATHS),
            "parsed": {k: v for k, v in cfg.items() if not k.startswith("_")}, "hash": config_hash(cfg)}


@app.post("/api/config/validate")
def validate_config(body: ConfigBody) -> Dict[str, Any]:
    import yaml as yaml_lib  # noqa: PLC0415

    try:
        parsed = yaml_lib.safe_load(body.yaml) or {}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    if not isinstance(parsed, dict):
        return {"ok": False, "error": "配置根节点必须是对象"}
    return {"ok": True, "keys": sorted(parsed.keys())}


@app.put("/api/config")
def put_config(body: ConfigBody) -> Dict[str, Any]:
    import yaml as yaml_lib  # noqa: PLC0415

    try:
        parsed = yaml_lib.safe_load(body.yaml) or {}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"YAML 解析失败: {exc}") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(400, "配置根节点必须是对象")
    _check_locked(parsed)
    _atomic_write_text(CONFIG_PATH, body.yaml)
    return {"ok": True, "path": str(CONFIG_PATH), "config_hash": config_hash(load_config())}


_PATH_RE = re.compile(r"^[A-Za-z0-9_]+(\.[A-Za-z0-9_]+)*$")


def _set_path(data: Dict[str, Any], path: str, value: Any) -> None:
    keys = path.split(".")
    cur = data
    for k in keys[:-1]:
        if not isinstance(cur.get(k), dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


@app.post("/api/config/structured")
def config_structured(body: ConfigPatchBody) -> Dict[str, Any]:
    """按 path->value 深度合并进当前配置；ruamel 往返保留注释与顺序。"""
    import yaml as yaml_lib  # noqa: PLC0415

    for v in body.values:
        p = str(v.get("path", ""))
        if not _PATH_RE.match(p):
            raise HTTPException(400, f"非法配置路径: {p!r}")
        if any(p == lp or lp.startswith(p + ".") or p.startswith(lp + ".") for lp in LOCKED_CONFIG_PATHS):
            raise HTTPException(400, f"{p} 不允许在 Web 端修改")
    text = CONFIG_PATH.read_text(encoding="utf-8") if CONFIG_PATH.exists() else ""
    if _HAS_RUAMEL:
        engine = "ruamel"
        yml = _RuamelYAML()
        yml.preserve_quotes = True
        data = yml.load(text) or {}
        for v in body.values:
            _set_path(data, v["path"], v.get("value"))
        buf = io.StringIO()
        yml.dump(data, buf)
        new_text = buf.getvalue()
    else:
        engine = "pyyaml"
        data = yaml_lib.safe_load(text) or {}
        for v in body.values:
            _set_path(data, v["path"], v.get("value"))
        new_text = yaml_lib.safe_dump(data, allow_unicode=True, sort_keys=False)
    parsed = yaml_lib.safe_load(new_text)
    if not isinstance(parsed, dict):
        raise HTTPException(400, "配置根节点必须是对象")
    _check_locked(parsed)
    _atomic_write_text(CONFIG_PATH, new_text)
    return {"ok": True, "engine": engine, "config_hash": config_hash(load_config()),
            "yaml": new_text, "applied": len(body.values)}


@app.post("/api/llm/test")
def llm_test(body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    model = (body or {}).get("model")
    try:
        return {"ok": True, **_mod("common.llm").test_model(model)}
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


@app.get("/api/llm/models")
def llm_models() -> Dict[str, Any]:
    try:
        providers = _mod("common.llm").load_pi_models()
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"读取 pi models.json 失败: {exc}") from exc
    out = []
    for pname, pv in providers.items():
        for entry in pv.get("models", []) or []:
            mid = entry.get("id") if isinstance(entry, dict) else entry
            if mid:
                out.append({"id": mid, "provider": pname,
                            "reasoning": bool(entry.get("reasoning")) if isinstance(entry, dict) else False})
    return {"models": out, "ruamel": _HAS_RUAMEL}


# ---------------------------------------------------------------------------
# 工作流状态
# ---------------------------------------------------------------------------

@app.get("/api/workflow")
def workflow() -> Dict[str, Any]:
    cfg = load_config()
    running = _running_jobs()
    state = _mod("workflow").workflow_state(cfg, running_jobs=[j.as_dict(with_logs=False) for j in running])
    state = dict(state or {})
    state["job"] = running[0].as_dict(with_logs=False) if running else None
    return state


# ---------------------------------------------------------------------------
# 候选样本与审核
# ---------------------------------------------------------------------------

REJECT_REASONS = ["hallucinated_result", "incoherent", "bad_action", "dpo_not_better", "format", "other"]
_CAND_LOCK = threading.Lock()
_CAND_CACHE: Dict[str, Any] = {"key": None, "items": [], "by_id": {}}
_THINK_RE = re.compile(r"^\s*(?:<think>)?\s*([\s\S]*?)\s*</think>\s*", re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([\s\S]*?)\s*</tool_call>", re.IGNORECASE)


def _cand_dir(cfg: Dict[str, Any]) -> Path:
    return stage_dirs(cfg)["train"] / "candidates"


def _candidates(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    d = _cand_dir(cfg)
    files = [d / "sft.jsonl", d / "dpo.jsonl"]
    key = tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else (str(p), 0, 0) for p in files)
    with _CAND_LOCK:
        if _CAND_CACHE["key"] != key:
            items: List[Dict[str, Any]] = []
            for p in files:
                items.extend(read_jsonl(p))
            _CAND_CACHE.update(key=key, items=items,
                               by_id={_meta(s).get("sample_id"): s for s in items if _meta(s).get("sample_id")})
        return _CAND_CACHE["items"], _CAND_CACHE["by_id"]


def _meta(sample: Dict[str, Any]) -> Dict[str, Any]:
    return sample.get("metadata") or {}


def _kind(sample: Dict[str, Any]) -> str:
    return _meta(sample).get("kind") or ("dpo" if "chosen" in sample else "sft")


def _parse_gpt(value: Any) -> Dict[str, Any]:
    if isinstance(value, dict):
        value = value.get("value", "")
    text = str(value or "")
    think, body = "", text
    m = _THINK_RE.match(text)
    if m:
        think, body = m.group(1), text[m.end():]
    calls: List[Any] = []
    for raw in _TOOL_CALL_RE.findall(body):
        try:
            calls.append(json.loads(raw))
        except json.JSONDecodeError:
            calls.append({"raw": raw})
    return {"raw": text, "think": think, "body": _TOOL_CALL_RE.sub("", body).strip(), "tool_calls": calls}


def _first_line(s: str, n: int = 90) -> str:
    for line in str(s or "").splitlines():
        if line.strip():
            line = line.strip()
            return line if len(line) <= n else line[:n] + "…"
    return ""


def _title(sample: Dict[str, Any]) -> str:
    if _kind(sample) == "dpo":
        tgt = _parse_gpt(sample.get("chosen"))
    else:
        conv = sample.get("conversations") or []
        tgt = _parse_gpt(conv[-1] if conv else "")
    if tgt["think"]:
        return _first_line(tgt["think"])
    c = tgt["tool_calls"][0] if tgt["tool_calls"] else None
    if isinstance(c, dict) and c.get("name"):
        return f"{c['name']}: {_first_line(json.dumps(c.get('arguments', ''), ensure_ascii=False), 70)}"
    return _first_line(tgt["body"]) or "（空目标）"


def _flags(sample: Dict[str, Any], review: Optional[Dict[str, Any]]) -> List[str]:
    m = _meta(sample)
    out = [str(x) for x in (m.get("must_reasons") or [])]
    for iss in m.get("contract") or []:
        if isinstance(iss, dict) and iss.get("code"):
            out.append(f"{iss.get('level', 'warn')}:{iss['code']}")
    if review and review.get("edited_thinking"):
        out.append("edited")
    return out


def _brief(sample: Dict[str, Any], store: Dict[str, Any], sr, qids: Optional[set] = None) -> Dict[str, Any]:
    m = _meta(sample)
    sid = m.get("sample_id")
    review = ((store or {}).get("items") or {}).get(sid)
    return {
        "sample_id": sid, "kind": _kind(sample), "tier": m.get("tier"), "session_id": m.get("session_id"),
        "project_group": m.get("project_group"), "split": m.get("split"),
        "status": sr.status(sample, store), "title": _title(sample), "flags": _flags(sample, review),
        "in_quota": None if qids is None else sid in qids,
    }


def _quota_ids(sr, cands, cfg) -> Optional[set]:
    if not hasattr(sr, "quota_ids"):
        return None
    pool = sr.reviewable(cands) if hasattr(sr, "reviewable") else cands
    return set(sr.quota_ids(pool, cfg))


def _filters(status: str, tier: str, kind: str, session_id: str, split: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    for k, v in (("status", status), ("tier", tier), ("kind", kind), ("session_id", session_id), ("split", split)):
        if v:
            f[k] = v
    return f


def _queue(sr, cands, store, filters: Dict[str, Any], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list(sr.queue(cands, store, filters, cfg))


BATCH_REASON_ZH = {
    "no_sampled_candidates": "该会话没有抽样档样本",
    "quota_not_fully_approved": "该会话的抽样配额还没有全部审完并通过",
}


def _stats(sr, cands, store, cfg) -> Dict[str, Any]:
    st = _plain(sr.stats(cands, store, cfg) or {})
    proj = {}
    for s in cands:
        m = _meta(s)
        proj.setdefault(m.get("session_id"), m.get("project_group"))
    for sid, v in (st.get("sessions") or {}).items():
        if isinstance(v, dict):
            v.setdefault("project_group", proj.get(sid))
    return st


@app.get("/api/review/stats")
def review_stats() -> Dict[str, Any]:
    cfg = load_config()
    sr = _mod("sample_review")
    cands, _ = _candidates(cfg)
    return {"has_candidates": bool(cands), **_stats(sr, cands, sr.load(cfg), cfg)}


@app.get("/api/review/queue")
def review_queue(status: str = "pending", tier: str = "", kind: str = "", session_id: str = "",
                 split: str = "", offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=1000)) -> Dict[str, Any]:
    cfg = load_config()
    sr = _mod("sample_review")
    cands, _ = _candidates(cfg)
    store = sr.load(cfg)
    rows = _queue(sr, cands, store, _filters(status, tier, kind, session_id, split), cfg)
    qids = _quota_ids(sr, cands, cfg)
    return {"items": [_brief(s, store, sr, qids) for s in rows[offset: offset + limit]],
            "total": len(rows), "offset": offset, "has_candidates": bool(cands)}


def _context_summary(conv: List[Dict[str, Any]]) -> Dict[str, Any]:
    humans = [c for c in conv if c.get("from") == "human"]
    obs = [c for c in conv if c.get("from") in ("observation", "tool")]
    gpts = [c for c in conv if c.get("from") == "gpt"]
    names: Dict[str, int] = {}
    for g in gpts:
        for call in _parse_gpt(g)["tool_calls"]:
            if isinstance(call, dict) and call.get("name"):
                names[call["name"]] = names.get(call["name"], 0) + 1
    return {"messages": len(conv), "human": len(humans), "gpt": len(gpts), "observation": len(obs),
            "chars": sum(len(str(c.get("value", ""))) for c in conv),
            "root": str(humans[0].get("value", ""))[:600] if humans else "",
            "tools": sorted(names.items(), key=lambda x: -x[1])[:8]}


def _view(sample: Dict[str, Any], review: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    conv = list(sample.get("conversations") or [])
    system = sample.get("system") or ""
    if conv and conv[0].get("from") == "system":
        system = system or conv[0].get("value", "")
        conv = conv[1:]
    kind = _kind(sample)
    v: Dict[str, Any] = {"kind": kind, "system": system, "tools": sample.get("tools")}
    if kind == "dpo":
        v["context"] = conv
        v["chosen"] = _parse_gpt(sample.get("chosen"))
        v["rejected"] = _parse_gpt(sample.get("rejected"))
    else:
        v["context"] = conv[:-1]
        v["target"] = _parse_gpt(conv[-1] if conv else "")
    v["summary"] = _context_summary(v["context"])
    if review and review.get("edited_thinking"):
        v["edited_thinking"] = review["edited_thinking"]
    return v


@app.get("/api/review/sample/{sample_id}")
def review_sample(sample_id: str, status: str = "pending", tier: str = "", kind: str = "",
                  session_id: str = "", split: str = "") -> Dict[str, Any]:
    cfg = load_config()
    sr = _mod("sample_review")
    cands, by_id = _candidates(cfg)
    sample = by_id.get(sample_id)
    if not sample:
        raise HTTPException(404, "样本不存在（候选可能已重新生成）")
    store = sr.load(cfg)
    review = (store.get("items") or {}).get(sample_id)
    ids = [_meta(s).get("sample_id") for s in _queue(sr, cands, store, _filters(status, tier, kind, session_id, split), cfg)]
    prev_id = next_id = None
    if sample_id in ids:
        i = ids.index(sample_id)
        prev_id = ids[i - 1] if i > 0 else None
        next_id = ids[i + 1] if i + 1 < len(ids) else None
    m = _meta(sample)
    sess = None
    try:
        sess = (_stats(sr, cands, store, cfg).get("sessions") or {}).get(m.get("session_id"))
    except Exception:  # noqa: BLE001
        sess = None
    return _plain({
        "sample": sample, "brief": _brief(sample, store, sr, _quota_ids(sr, cands, cfg)),
        "status": sr.status(sample, store),
        "review": review, "origin": m.get("origin") or {}, "contract": m.get("contract") or [],
        "neighbors": {"prev": prev_id, "next": next_id}, "view": _view(sample, review),
        "session_progress": sess, "reject_reasons": REJECT_REASONS,
    })


class DecisionBody(BaseModel):
    decision: str
    reason: str = ""
    note: str = ""
    edited_thinking: Optional[str] = None


@app.post("/api/review/sample/{sample_id}")
def review_decide(sample_id: str, body: DecisionBody) -> Dict[str, Any]:
    if body.decision not in ("approved", "rejected"):
        raise HTTPException(400, "decision 必须是 approved 或 rejected")
    if body.decision == "rejected" and body.reason not in REJECT_REASONS:
        raise HTTPException(400, f"拒绝必须给出理由码：{'/'.join(REJECT_REASONS)}")
    if body.edited_thinking is not None and body.decision != "approved":
        raise HTTPException(400, "编辑目标 thinking 只能随「通过」一起提交")
    if body.edited_thinking is not None and not body.edited_thinking.strip():
        raise HTTPException(400, "编辑后的 thinking 不能为空")
    cfg = load_config()
    sr = _mod("sample_review")
    _, by_id = _candidates(cfg)
    sample = by_id.get(sample_id)
    if not sample:
        raise HTTPException(404, "样本不存在（候选可能已重新生成）")
    try:
        rec = sr.decide(cfg, sample, body.decision, reason=body.reason, note=body.note,
                        edited_thinking=body.edited_thinking)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    store = sr.load(cfg)
    return _plain({"ok": True, "review": rec, "status": sr.status(sample, store)})


@app.post("/api/review/session/{sid}/batch-approve")
def review_batch_approve(sid: str) -> Dict[str, Any]:
    cfg = load_config()
    sr = _mod("sample_review")
    cands, _ = _candidates(cfg)
    res = _plain(sr.batch_approve_session(cfg, sid, cands) or {})
    if not res.get("ok"):
        reason = res.get("reason") or ""
        raise HTTPException(409, BATCH_REASON_ZH.get(reason, reason or "该会话暂不满足批量通过条件"))
    return res


@app.get("/api/candidates/summary")
def candidates_summary() -> Dict[str, Any]:
    cfg = load_config()
    p = _cand_dir(cfg) / "summary.json"
    s = read_json(p, default=None)
    return {"exists": s is not None, "summary": s or {}}


# ---------------------------------------------------------------------------
# 发布
# ---------------------------------------------------------------------------

_VER_RE = re.compile(r"^v[0-9A-Za-z][0-9A-Za-z._-]{0,80}$")


def _release_dir(cfg: Dict[str, Any], ver: str) -> Path:
    if not _VER_RE.match(ver or ""):
        raise HTTPException(400, "非法版本号")
    root = (stage_dirs(cfg)["train"] / "releases").resolve()
    d = (root / ver).resolve()
    if d.parent != root or not d.is_dir():
        raise HTTPException(404, "发布版本不存在")
    return d


@app.post("/api/release")
def start_release() -> Dict[str, Any]:
    _mod("release")
    job = _start("release", False)
    return {"job_id": job.id}


@app.get("/api/releases")
def releases() -> Dict[str, Any]:
    cfg = load_config()
    rel = _mod("release")
    items = _plain(rel.list_releases(cfg) or [])
    latest = _plain(rel.latest_release(cfg))
    return {"releases": items, "latest": latest}


@app.get("/api/releases/{ver}/manifest")
def release_manifest(ver: str) -> Dict[str, Any]:
    d = _release_dir(load_config(), ver)
    m = read_json(d / "manifest.json", default=None)
    if m is None:
        raise HTTPException(404, "manifest.json 不存在")
    return m


@app.get("/api/releases/{ver}/download")
def release_download(ver: str):
    cfg = load_config()
    d = _release_dir(cfg, ver)
    pkg = _load_optional("package")
    builder = getattr(pkg, "build_release_zip", None) if pkg else None
    if callable(builder):
        try:
            res = builder(d, cfg)
            zp = Path(res["zip_path"] if isinstance(res, dict) else res)
            if zp.exists():
                return FileResponse(str(zp), filename=zp.name, media_type="application/zip")
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(500, f"打包失败: {exc}") from exc
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(d.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=f"{ver}/{p.relative_to(d).as_posix()}")
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="goldthread-{ver}.zip"'})


def _load_optional(name: str):
    try:
        return importlib.import_module(f"pipeline.{name}")
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# 会话
# ---------------------------------------------------------------------------

def _gold_entry(cfg: Dict[str, Any], sid: str) -> Dict[str, Any]:
    e = load_index(stage_dirs(cfg)["gold"] / "index.json")["sessions"].get(sid)
    if not e:
        raise HTTPException(404, "黄金数据不存在，请先运行提纯（stage2）")
    return e


def _split_of(cfg: Dict[str, Any], project: str) -> str:
    adm = _load_optional("admission")
    if adm and hasattr(adm, "split_for_project"):
        return adm.split_for_project(project, cfg)
    evp = (cfg.get("synth") or {}).get("eval_projects") or []
    if evp:
        return "eval" if project in evp else "train"
    return "eval" if int(hashlib.sha1(str(project).encode("utf-8")).hexdigest(), 16) % 4 == 0 else "train"


def _gate(cfg: Dict[str, Any], entry: Dict[str, Any], ann: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    adm = _load_optional("admission")
    if not adm or not hasattr(adm, "session_gate"):
        return None
    try:
        return _plain(adm.session_gate(entry, ann, cfg, _split_of(cfg, entry.get("project_group", ""))))
    except Exception as exc:  # noqa: BLE001
        return {"state": "error", "reasons": [f"准入计算失败: {exc}"]}


def _session_funnels(cfg: Dict[str, Any]) -> Dict[str, Any]:
    s = read_json(_cand_dir(cfg) / "summary.json", default={}) or {}
    f = s.get("funnel") or {}
    if isinstance(f, dict) and isinstance(f.get("sessions"), dict):
        return f["sessions"]
    if isinstance(s.get("sessions"), dict):
        return s["sessions"]
    return f if isinstance(f, dict) else {}


def _sample_counts(cfg: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    sr = _load_optional("sample_review")
    try:
        cands, _ = _candidates(cfg)
        store = sr.load(cfg) if sr else {}
    except Exception:  # noqa: BLE001
        return out
    for s in cands:
        m = _meta(s)
        c = out.setdefault(m.get("session_id") or "?", {"sft": 0, "dpo": 0, "approved": 0, "rejected": 0,
                                                         "pending": 0, "stale": 0})
        c[_kind(s)] = c.get(_kind(s), 0) + 1
        if sr:
            try:
                st = sr.status(s, store)
                c[st] = c.get(st, 0) + 1
            except Exception:  # noqa: BLE001
                pass
    return out


def _human(ann: Dict[str, Any]) -> Dict[str, Any]:
    hr = ann.get("human_review")
    if not isinstance(hr, dict):
        hr = {}
        ann["human_review"] = hr
    hr.setdefault("items", {})
    hr.setdefault("history", [])
    return hr


@app.get("/api/sessions")
def sessions(q: str = "", label: str = "") -> Dict[str, Any]:
    cfg = load_config()
    dirs = stage_dirs(cfg)
    raw = load_index(dirs["raw"] / "index.json")["sessions"]
    gold = load_index(dirs["gold"] / "index.json")["sessions"]
    funnels = _session_funnels(cfg)
    counts = _sample_counts(cfg)
    rows = []
    for sid in list(dict.fromkeys(list(gold) + list(raw))):
        g, r = gold.get(sid), raw.get(sid) or {}
        e = g or r
        lab = e.get("label") or r.get("label")
        if label and lab != label:
            continue
        if q and q.lower() not in json.dumps([sid, e.get("project_group"), e.get("cwd")], ensure_ascii=False).lower():
            continue
        ann = read_json(Path(g["annotation_file"]), default={}) if g and g.get("annotation_file") else {}
        ann = ann or {}
        hr = ann.get("human_review") or {}
        rep = ann.get("model_report") or {}
        items = hr.get("items") or {}
        gst = (g or {}).get("stats") or {}
        rows.append({
            "session_id": sid, "label": lab, "project_group": e.get("project_group"),
            "split": _split_of(cfg, e.get("project_group", "")), "has_gold": bool(g),
            "raw_steps": ((r.get("stats") or {}).get("assistant_steps")), "gold_steps": gst.get("gold_steps"),
            "pruned": gst.get("pruned_detours"), "folded": gst.get("folded"),
            "verdict": rep.get("verdict"), "audit_failed": bool(rep.get("failed")),
            "human_rejected": hr.get("decision") == "rejected",
            "human_edits": sum(1 for it in items.values() if it.get("rewrite") == "edited"),
            "human_steps": sum(1 for it in items.values() if it.get("step")),
            "gate": _gate(cfg, g, ann) if g else None,
            "funnel": funnels.get(sid), "samples": counts.get(sid),
        })
    rows.sort(key=lambda x: (not x["has_gold"], x.get("label") or "", x.get("project_group") or "", x["session_id"]))
    return {"total": len(rows), "sessions": rows}


def _slim_msg(m: Dict[str, Any], cap: int = 6000) -> Dict[str, Any]:
    out = {k: v for k, v in m.items() if k not in ("raw_quality", "tool_results", "content")}
    if "content" in m:
        c = str(m.get("content") or "")
        out["content"] = c if len(c) <= cap else c[:cap] + f"\n…（截断，原长 {len(c)} 字符）"
    if m.get("tool_results"):
        res = []
        for r in m["tool_results"]:
            c = str(r.get("content") or "")
            res.append({"tool_call_id": r.get("tool_call_id"), "name": r.get("name"), "isError": r.get("isError"),
                        "raw_len": r.get("raw_len", len(c)),
                        "content": c if len(c) <= cap else c[:cap] + f"\n…（截断，原长 {len(c)} 字符）"})
        out["tool_results"] = res
    return out


@app.get("/api/session/{sid}")
def session_detail(sid: str) -> Dict[str, Any]:
    cfg = load_config()
    e = _gold_entry(cfg, sid)
    rows = read_jsonl(Path(e["gold_file"]))
    if not rows:
        raise HTTPException(404, "黄金文件为空")
    rec = rows[0]
    ann = read_json(Path(e["annotation_file"]), default={}) or {}
    hr = ann.get("human_review") or {}
    msgs = [_slim_msg(m) for m in rec.get("messages") or [] if m.get("role") != "tool"]
    pruned = read_jsonl(Path(e["reject_file"])) if e.get("reject_file") else []
    samples = []
    sr = _load_optional("sample_review")
    if sr:
        try:
            cands, _ = _candidates(cfg)
            store = sr.load(cfg)
            samples = [_brief(s, store, sr) for s in cands if _meta(s).get("session_id") == sid]
        except Exception:  # noqa: BLE001
            samples = []
    return _plain({
        "session": {k: v for k, v in e.items() if not k.endswith("_file")},
        "split": _split_of(cfg, e.get("project_group", "")),
        "messages": msgs,
        "human": {"items": hr.get("items") or {}, "decision": hr.get("decision"),
                  "history": (hr.get("history") or [])[-20:], "legacy_decision": hr.get("legacy_decision")},
        "model_report": ann.get("model_report") or rec.get("model_report") or {},
        "gate": _gate(cfg, e, ann),
        "funnel": _session_funnels(cfg).get(sid),
        "pruned": pruned,
        "samples": samples,
    })


class ItemsBody(BaseModel):
    items: Dict[str, Dict[str, Any]] = {}


@app.put("/api/session/{sid}/items")
def session_items(sid: str, body: ItemsBody) -> Dict[str, Any]:
    """步骤级人工结论：step=exclude|keep|None，rewrite=edited|None + edited_text。"""
    _ensure_idle()
    cfg = load_config()
    e = _gold_entry(cfg, sid)
    path = Path(e["annotation_file"])
    ann = read_json(path, default={}) or {}
    hr = _human(ann)
    for mid, patch in (body.items or {}).items():
        cur = dict(hr["items"].get(mid) or {})
        for k, v in (patch or {}).items():
            if k == "step" and v not in ("exclude", "keep", None):
                raise HTTPException(400, f"step 取值非法: {v}")
            if k == "rewrite" and v not in ("edited", None):
                raise HTTPException(400, "rewrite 只允许 edited（模型改写已废弃）")
            if k not in ("step", "rewrite", "edited_text", "comment"):
                continue
            cur[k] = v
        if cur.get("rewrite") != "edited":
            cur.pop("edited_text", None)
        elif not str(cur.get("edited_text") or "").strip():
            raise HTTPException(400, "手改内容不能为空")
        cur = {k: v for k, v in cur.items() if v not in (None, "")}
        if cur:
            hr["items"][mid] = cur
        else:
            hr["items"].pop(mid, None)
    hr["updated_at"] = now_iso()
    write_json_atomic(path, ann)
    return {"ok": True, "items": hr["items"], "needs_regen": True, "regen_stage": "stage3"}


class NoteBody(BaseModel):
    note: str = ""


def _set_session_decision(sid: str, decision: Optional[str], note: str) -> Dict[str, Any]:
    _ensure_idle()
    cfg = load_config()
    e = _gold_entry(cfg, sid)
    path = Path(e["annotation_file"])
    ann = read_json(path, default={}) or {}
    hr = _human(ann)
    hr["decision"] = decision
    hr["decided_at"] = now_iso() if decision else None
    hr["review_key"] = ann.get("review_key") if decision else None
    hr["history"].append({"decision": decision or "unrejected", "at": now_iso(), "note": note})
    write_json_atomic(path, ann)
    return {"ok": True, "decision": decision, "needs_regen": True, "regen_stage": "stage3"}


@app.post("/api/session/{sid}/reject")
def session_reject(sid: str, body: Optional[NoteBody] = None) -> Dict[str, Any]:
    return _set_session_decision(sid, "rejected", (body.note if body else ""))


@app.post("/api/session/{sid}/unreject")
def session_unreject(sid: str, body: Optional[NoteBody] = None) -> Dict[str, Any]:
    return _set_session_decision(sid, None, (body.note if body else ""))


# ---- 原始会话（stage1）：回合、根任务、标签 ----

@app.get("/api/raw/session/{sid}")
def raw_session(sid: str) -> Dict[str, Any]:
    cfg = load_config()
    e = load_index(stage_dirs(cfg)["raw"] / "index.json")["sessions"].get(sid)
    if not e:
        raise HTTPException(404, "会话不存在")
    meta = read_json(Path(e["meta_file"]), default={}) or {}
    session = pilog.parse_session(Path(e["raw_file"]), max_tool_output_chars=12000)
    ann = meta.get("turn_annotations")
    manual_ov = meta.get("manual_turn_overrides") or {}
    _, marks, stats = pilog.build_flow(session, cfg, ann, manual_ov)
    return _plain({
        "meta": {k: v for k, v in meta.items() if k not in ("turn_annotations",)},
        "manual_turn_overrides": manual_ov, "flow_stats": stats, "turns": marks,
    })


class RelabelBody(BaseModel):
    label: str


@app.post("/api/raw/session/{sid}/relabel")
def relabel(sid: str, body: RelabelBody) -> Dict[str, Any]:
    if body.label not in ("positive", "negative", "pending"):
        raise HTTPException(400, "label 必须是 positive|negative|pending")
    _ensure_idle()
    cfg = load_config()
    try:
        res = _mod("stage1_extract").relabel_session(sid, body.label, cfg=cfg)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {**_plain(res or {}), "needs_regen": True, "regen_stage": "stage3"}


class TurnOverridesBody(BaseModel):
    turns: Optional[Dict[str, Any]] = None
    root_prompt: Optional[str] = None
    reset: bool = False


@app.put("/api/raw/session/{sid}/turns")
def save_turn_overrides(sid: str, body: TurnOverridesBody) -> Dict[str, Any]:
    _ensure_idle()
    cfg = load_config()
    try:
        res = _mod("stage1_extract").update_turn_overrides(
            sid=sid, turns_patch=body.turns, root_prompt=body.root_prompt, reset=body.reset, cfg=cfg)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc
    return {**_plain(res or {}), "needs_regen": True, "regen_stage": "all"}


@app.post("/api/raw/session/{sid}/classify")
def classify_one(sid: str) -> Dict[str, Any]:
    job = _start("classify", True, {"sessions": [sid]})
    return {"job_id": job.id}


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@app.get("/")
def index(request: Request) -> HTMLResponse:
    client = request.client.host if request.client else ""
    if client not in _LOOPBACK:
        got = request.query_params.get("token") or ""
        if not secrets.compare_digest(got.encode(), TOKEN.encode()):
            return HTMLResponse("<h3>远程访问需要在地址后附加 ?token=…（见服务端启动输出）</h3>", status_code=401)
    html = (WEB / "index.html").read_text(encoding="utf-8")
    inject = f"<script>window.__GT_TOKEN__={json.dumps(TOKEN)};</script>"
    html = html.replace("</head>", inject + "\n</head>", 1)
    return HTMLResponse(html, headers={
        "Cache-Control": "no-store",
        "X-Frame-Options": "DENY",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
    })


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "time": now_iso()}
