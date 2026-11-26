#!/usr/bin/env python3
"""校验 DPO 合并是否等价于 SFT-merged + DPO adapter（对拍 margin）。

参考值（SFT+DPO adapter，来自 logs/verify_dpo_adapter.log）：
    train[1] +1405.099 | train[2] +41.071 | eval[1] +273.204
合并后模型应给出相同（fp 噪声内）数字。
"""
from __future__ import annotations

import importlib.util
import json

import torch
from transformers import AutoConfig, AutoTokenizer

MODEL = "/data/models/Qwen3.8-27B-dpo-merged"
spec = importlib.util.spec_from_file_location("ld", "/data/goldthread/03_train/lowmem_dpo.py")
ld = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ld)

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
arch = cfg.architectures[0]
import transformers  # noqa: E402

cls = getattr(transformers, arch, None)
print(f"[info] 加载 {cls.__name__} (no adapter)")
model = cls.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()

ROLE = {"system": "system", "human": "user", "gpt": "assistant", "observation": "tool"}
IGNORE = -100


def build(row):
    conv = row["conversations"]
    tools = json.loads(row["tools"])
    msgs = [{"role": ROLE[c["from"]], "content": c["value"]} for c in conv]

    def enc(resp):
        txt = tok.apply_chat_template(
            msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        p = tok(txt, add_special_tokens=False)["input_ids"]
        r = tok(resp + "<|im_end|>", add_special_tokens=False)["input_ids"]
        ids = (p + r)[:8192]
        labels = ([IGNORE] * len(p) + r)[: len(ids)]
        return ids, labels

    return [enc(row["chosen"]["value"]), enc(row["rejected"]["value"])]


@torch.no_grad()
def margin(pairs):
    pad = tok.pad_token_id or tok.eos_token_id
    L = max(len(p[0]) for p in pairs)
    ids = torch.tensor([p[0] + [pad] * (L - len(p[0])) for p in pairs], device="cuda")
    labels = torch.tensor([p[1] + [IGNORE] * (L - len(p[1])) for p in pairs], device="cuda")
    attn = torch.tensor([[1] * len(p[0]) + [0] * (L - len(p[0])) for p in pairs], device="cuda")
    pos = ld.select_positions(labels)
    out = model(input_ids=ids, attention_mask=attn, use_cache=False, logits_to_keep=pos)
    lp, _ = ld.sliced_batch_logps(out.logits, labels, pos)
    return float(lp[0] - lp[1])


train = [json.loads(l) for l in open("/data/goldthread/03_train/dpo.train.lf.jsonl")]
evals = [json.loads(l) for l in open("/data/goldthread/03_train/dpo.eval.lf.jsonl")]
ref = {("train", 1): 1405.099, ("train", 2): 41.071, ("eval", 1): 273.204}
for split, rows, idx in (("train", train, 1), ("train", train, 2), ("eval", evals, 1)):
    m = margin(build(rows[idx]))
    print(f"{split}[{idx}] merged margin = {m:+.3f}   (SFT+adapter 参考 {ref[(split, idx)]:+.3f}, "
          f"Δ {m - ref[(split, idx)]:+.3f})")