#!/usr/bin/env python3
"""A/B 冒烟：同一份权重，adapter 关闭（=SFT）vs 打开（=SFT+DPO），贪心解码对比。

用法：CUDA_VISIBLE_DEVICES=0 python smoke_ab_dpo.py --n 2
"""
from __future__ import annotations

import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoTokenizer

BASE = "/data/models/Qwen3.8-27B-merged"
ADAPTER = "/data/saves/qwen38-27b-goldthread-dpo-lf"
DATA = "/data/goldthread/03_train/sft.eval.lf.jsonl"
ROLE = {"system": "system", "human": "user", "gpt": "assistant", "observation": "tool", "tool": "tool"}


def load_model(path):
    """qwen3_5 是多模态架构（Qwen3_5ForConditionalGeneration），CausalLM 的 auto 映射里没有它。"""
    import transformers
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    arch = (cfg.architectures or ["Qwen3_5ForConditionalGeneration"])[0]
    cls = getattr(transformers, arch, None)
    if cls is None:  # 类不在顶层命名空间时直接从模块里取
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m

        cls = getattr(m, arch)
    print(f"[info] 用 {cls.__name__} 加载")
    return cls.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()


def check(gen: str) -> dict:
    import re

    calls = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", gen, re.S)
    bad = 0
    for c in calls:
        try:
            json.loads(c)
        except Exception:  # noqa: BLE001
            bad += 1
    return {
        "len": len(gen),
        "think": "<" + "think>" in gen,
        "tool_call": len(calls),
        "bad_json": bad,
        "latin_garbage": sum(1 for ch in gen if 0xE000 <= ord(ch) <= 0xF8FF),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--adapter", default=ADAPTER)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--n", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    model = load_model(args.base)
    model = PeftModel.from_pretrained(model, args.adapter).eval()
    print(f"[info] 已挂 DPO adapter: {args.adapter}")

    rows = [json.loads(line) for line in open(args.data)][: args.n]
    for i, row in enumerate(rows, 1):
        conv = row["conversations"]
        msgs = [{"role": ROLE.get(c["from"], "user"), "content": c["value"]} for c in conv[:-1]]
        tools = json.loads(row["tools"]) if isinstance(row.get("tools"), str) else row.get("tools")
        text = tok.apply_chat_template(
            msgs, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
        print("\n" + "=" * 100)
        print(f"样本 {i}: 提示 {len(ids['input_ids'][0])} token, 末条角色={conv[-2]['from']}")
        for tag, ctx in (("SFT", model.disable_adapter()), ("SFT+DPO", torch.no_grad())):
            with torch.no_grad(), ctx:
                out = model.generate(
                    **ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id, eos_token_id=tok.eos_token_id,
                )
            gen = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=False)
            print(f"\n--- {tag} --- {check(gen)}")
            print(gen[:700].replace("\n", "\n  "))


if __name__ == "__main__":
    main()