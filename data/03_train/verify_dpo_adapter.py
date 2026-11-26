#!/usr/bin/env python3
"""验证 DPO adapter 是否真的起作用：在训练对/评测对上直接算 DPO margin。

margin = (logp_chosen - logp_rejected)，adapter 关闭（SFT）vs 打开（SFT+DPO）。
低显存：复用 lowmem_dpo 的切片 logps（只算 response 位置）。
"""
from __future__ import annotations

import importlib.util
import json

import torch
from peft import PeftModel
from transformers import AutoConfig, AutoTokenizer

BASE = "/data/models/Qwen3.8-27B-merged"
ADAPTER = "/data/saves/qwen38-27b-goldthread-dpo-lf"
spec = importlib.util.spec_from_file_location("ld", "/data/goldthread/03_train/lowmem_dpo.py")
ld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ld)

tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(BASE, trust_remote_code=True)
arch = (cfg.architectures or ["Qwen3_5ForConditionalGeneration"])[0]
import transformers  # noqa: E402

cls = getattr(transformers, arch, None) or getattr(
    __import__("transformers.models.qwen3_5.modeling_qwen3_5", fromlist=["x"]), arch
)
print(f"[info] 加载 {cls.__name__}")
model = cls.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()
model = PeftModel.from_pretrained(model, ADAPTER).eval()

ROLE = {"system": "system", "human": "user", "gpt": "assistant", "observation": "tool"}
IGNORE = -100


def build(row):
    conv = row["conversations"]
    tools = row["tools"] if isinstance(row.get("tools"), str) else json.dumps(row.get("tools") or [])
    prompt_msgs = [{"role": ROLE[c["from"]], "content": c["value"]} for c in conv]

    def enc(resp):
        txt = tok.apply_chat_template(
            prompt_msgs, tools=json.loads(tools), tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        p = tok(txt, add_special_tokens=False)["input_ids"]
        r = tok(resp + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = (p + r)[:8192]
        labels = ([IGNORE] * len(p) + r)[: len(ids)]
        if i_am_debug := False:
            pass
        assert len(labels) == len(ids), (len(ids), len(labels))
        return ids, labels

    out = [enc(row["chosen"]["value"]), enc(row["rejected"]["value"])]
    print(f"    prompt={sum(1 for t in out[0][1] if t == IGNORE)} chosen={sum(1 for t in out[0][1] if t != IGNORE)}"
          f" rejected={sum(1 for t in out[1][1] if t != IGNORE)}")
    return out


@torch.no_grad()
def logps(pairs):
    pad = tok.pad_token_id or tok.eos_token_id
    L = max(len(p[0]) for p in pairs)
    ids = torch.tensor([p[0] + [pad] * (L - len(p[0])) for p in pairs], device="cuda")
    labels = torch.tensor([p[1] + [IGNORE] * (L - len(p[1])) for p in pairs], device="cuda")
    attn = torch.tensor([[1] * len(p[0]) + [0] * (L - len(p[0])) for p in pairs], device="cuda")
    pos = ld.select_positions(labels)
    out = model(input_ids=ids, attention_mask=attn, use_cache=False, logits_to_keep=pos)
    logits = out.logits
    lp, _ = ld.sliced_batch_logps(logits, labels, pos)
    return lp


def margins(rows, tag):
    res = []
    for i, row in enumerate(rows):
        pairs = build(row)
        with model.disable_adapter():
            base = logps(pairs)
        dpo = logps(pairs)
        m_base = float(base[0] - base[1])
        m_dpo = float(dpo[0] - dpo[1])
        res.append((m_base, m_dpo))
        print(f"  {tag}[{i}] margin: SFT {m_base:+.3f} → SFT+DPO {m_dpo:+.3f}  (Δ {m_dpo - m_base:+.3f})")
    return res


train = [json.loads(l) for l in open("/data/goldthread/03_train/dpo.train.lf.jsonl")][:3]
evals = [json.loads(l) for l in open("/data/goldthread/03_train/dpo.eval.lf.jsonl")][:3]
print("\n== 训练对（DPO 见过） ==")
tr = margins(train, "train")
print("\n== 评测对（DPO 没见过） ==")
ev = margins(evals, "eval")
import statistics as st

for name, r in (("train", tr), ("eval", ev)):
    print(f"{name}: 平均 margin SFT {st.mean(x[0] for x in r):+.3f} → DPO {st.mean(x[1] for x in r):+.3f}"
          f" | 改善 {sum(1 for x in r if x[1] > x[0])}/{len(r)} 条")