"""流水线步骤目录：运行界面与实际执行的一一对应关系（唯一事实源）。

每个步骤都对应代码里真实做的一件事，顺序即执行顺序。
- phase  ：所属阶段（stage1 / stage2 / stage3 / human / release）
- owner  ：谁在执行（程序 / 模型 / 人工）
- label  ：界面上显示的名字
- detail ：这一步到底做什么（可对到代码位置）
- output ：产出物（用于界面显示"做完了有什么"）

pipeline 各 stage 通过 `emit()` 上报实时进度（`@@STEP {json}` 行），
server 解析后挂到 job.progress，运行界面据此显示"正在做什么"。
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

PHASES: List[Dict[str, Any]] = [
    {"id": "stage1", "name": "采集", "desc": "把 pi 会话变成 01_raw 里带回合标注的不可变副本"},
    {"id": "stage2", "name": "提纯", "desc": "模型只给 keep/prune/fold/exclude 判断 + 质量报告，程序执行；不写任何 thinking"},
    {"id": "stage3", "name": "生成候选", "desc": "统一准入 → SFT 窗口 / DPO 对 → 规范化 → 契约校验 → candidates"},
    {"id": "human", "name": "审核", "desc": "人工审最终候选样本：必审 + 抽样，默认拒绝"},
    {"id": "release", "name": "发布", "desc": "只收已批准且契约通过的样本，冻结为带版本号的 release 目录"},
]

STEPS: List[Dict[str, Any]] = [
    # ---------------- stage1 ----------------
    {"id": "s1.scan", "phase": "stage1", "owner": "程序", "label": "扫描会话目录",
     "detail": "递归扫描 ~/.pi/agent/sessions 下的 .jsonl，统计文件数与所属文件夹",
     "output": "扫描计数"},
    {"id": "s1.admit", "phase": "stage1", "owner": "程序", "label": "目录准入过滤",
     "detail": "只保留 admission.workspace_prefixes（如 --d--crack-），排除 exclude_folders",
     "output": "准入会话清单"},
    {"id": "s1.dedupe", "phase": "stage1", "owner": "程序", "label": "同源副本去重",
     "detail": "同 cwd + 同首条用户消息的迁移/复制副本只留最长一份",
     "output": "重复清单"},
    {"id": "s1.classify", "phase": "stage1", "owner": "模型", "label": "回合语义分类",
     "detail": "逐回合判定 root/task/setup/noise/continuation/correction（turns.use_model）",
     "output": "turn_annotations"},
    {"id": "s1.flow", "phase": "stage1", "owner": "程序", "label": "回合成流并落盘",
     "detail": "按分类剥噪音、折叠催促、纠偏转 system、根任务标准化；写不可变副本 + meta.json",
     "output": "01_raw/{positive,negative,pending} + index.json"},

    # ---------------- stage2 ----------------
    {"id": "s2.normalize", "phase": "stage2", "owner": "程序", "label": "机械规整",
     "detail": "中间步静默执行（手册强制）、nohup+sleep+tail 轮询命令改写",
     "output": "规范化后的消息流"},
    {"id": "s2.judge_steps", "phase": "stage2", "owner": "模型", "label": "模型步级判断",
     "detail": "按批送判，逐条给 keep/prune/fold/exclude 与理由（judge.decide_model）；模型不写任何文本",
     "output": "步级决定 + 理由"},
    {"id": "s2.apply", "phase": "stage2", "owner": "程序", "label": "执行决定 + 留血缘",
     "detail": "确定性执行删除/折叠/排除；改写请求→target_blocked:judge_rewrite_needed，空 thinking→empty_thinking；"
               "守不变量（首步不可删、剪除≤60%、thinking == raw_thinking）",
     "output": "gold 消息流 + pruned 记录"},
    {"id": "s2.seams_extract", "phase": "stage2", "owner": "程序", "label": "提取接缝",
     "detail": "机械找出被删改切断的位置：被移除内容摘要 + 前后相邻步",
     "output": "接缝清单"},
    {"id": "s2.judge_seams", "phase": "stage2", "owner": "模型", "label": "接缝判定",
     "detail": "只判断接缝是否平滑；不平滑时接缝后那步标记 target_blocked:seam_unsmooth（不打补丁）",
     "output": "seam 审计"},
    {"id": "s2.judge_quality", "phase": "stage2", "owner": "模型", "label": "质量报告 + 高光",
     "detail": "分块审计整条会话：可用/需人工/不建议训练 + 是否需整条重写；全部失败记 failed:true",
     "output": "model_report"},
    {"id": "s2.dpo_build", "phase": "stage2", "owner": "程序", "label": "构造剪枝 DPO 对",
     "detail": "剪掉的弯路作 rejected，之后第一个保留步的原始内容作 chosen；附被删步工具调用与输出供依赖检查",
     "output": "dpo_pairs.jsonl"},

    # ---------------- stage3 ----------------
    {"id": "s3.gate", "phase": "stage3", "owner": "程序", "label": "统一准入",
     "detail": "admission.session_gate：标签/模型否决/审计缺失/人工驳回/源变化 → ok 或显式 blocked_* 状态",
     "output": "会话门控 + 漏斗"},
    {"id": "s3.windows", "phase": "stage3", "owner": "程序", "label": "SFT 窗口",
     "detail": "step_target_gate 逐步过滤；根任务锚定 + 历史 thinking 剥离；目标 thinking 取原文（人工手改除外）",
     "output": "SFT 候选"},
    {"id": "s3.dpo_build", "phase": "stage3", "owner": "程序", "label": "DPO 对",
     "detail": "剪枝 DPO：chosen 过准入、chosen 不依赖被删内容、工具调用不同；全部必审",
     "output": "DPO 候选"},
    {"id": "s3.dpo_review", "phase": "stage3", "owner": "模型", "label": "DPO 逐对复核",
     "detail": "good 保留 / swap 互换 / drop 与复核失败删除；可用 synth.dpo_review=false 或 --no-llm 跳过",
     "output": "DPO 复核结果（含缓存）"},
    {"id": "s3.contract", "phase": "stage3", "owner": "程序", "label": "规范化与契约校验",
     "detail": "合并相邻 observation/human；sharegpt 交替、<think> 唯一、tool_call 可解析、长度、切分泄漏",
     "output": "契约问题（error 移出审核队列，warn 必审）"},
    {"id": "s3.write", "phase": "stage3", "owner": "程序", "label": "写候选",
     "detail": "candidates/sft.jsonl、dpo.jsonl、summary.json（不写旧版 03_train/*.jsonl 与 dataset_info.json）",
     "output": "03_train/candidates/"},

    # ---------------- human ----------------
    {"id": "h.review", "phase": "human", "owner": "人工", "label": "审核候选样本",
     "detail": "按最终训练样本的样子审：必审全审，抽样档按配额抽审，全部通过后可批量通过该会话其余样本",
     "output": "02_gold/sample_reviews.json"},

    # ---------------- release ----------------
    {"id": "r.release", "phase": "release", "owner": "程序", "label": "冻结发布",
     "detail": "只收 approved 样本，应用人工 edited_thinking 后重新规范化 + 契约校验，DPO 窗口裁剪",
     "output": "03_train/releases/<ver>/ + LATEST"},
]

STEP_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in STEPS}
STEPS_BY_PHASE: Dict[str, List[Dict[str, Any]]] = {}
for _s in STEPS:
    STEPS_BY_PHASE.setdefault(_s["phase"], []).append(_s)


def emit(log, step_id: str, done: Optional[int] = None, total: Optional[int] = None,
         msg: str = "") -> None:
    """上报实时进度。server 会解析 `@@STEP` 行并挂到 job.progress（不进可见日志）。"""
    payload: Dict[str, Any] = {"id": step_id}
    if done is not None:
        payload["done"] = done
    if total is not None:
        payload["total"] = total
    if msg:
        payload["msg"] = msg
    try:
        log("@@STEP " + json.dumps(payload, ensure_ascii=False))
    except Exception:  # noqa: BLE001
        pass
