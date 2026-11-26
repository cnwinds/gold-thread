"""分块计算 LM head + 交叉熵，避免 16K 序列在大词表（248320）上一次性实体化 fp32 logits。

背景
----
Qwen3.8-27B 词表 248320，`ForCausalLMLoss` 会把 logits 上转 fp32：
  16384 × 248320 × 4B ≈ 16.3 GB（外加同尺寸的 bf16 logits ≈ 8.2 GB）
单卡 80G 上 27B bf16 权重已占 ~52G，长样本（14K token）直接 OOM（实测 71G 后爆）。

做法
----
把 `lm_head + cross_entropy` 按位置分块（默认 1024 位置/块），
每块只算 [1024, 248320] 的 fp32 logits（≈1 GB），累加 sum-loss，
最后按 transformers 的约定归一化：
  - 传入 num_items_in_batch → sum / num_items_in_batch（梯度累积正确）
  - 未传入               → sum / 有效 token 数（等价于 reduction="mean"）
数值上与 `ForCausalLMLoss` 等价（fp32 分块求和），只是不再整块实体化。

启用方式
--------
    python run_train.py train <yaml>      # run_train.py 里 import 了本模块
或
    GT_CHUNKED_CE=1 python -c "import chunked_ce_patch"   # 自行控制导入时机
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import transformers.models.qwen3_5.modeling_qwen3_5 as _qwen35
from transformers.utils.generic import can_return_tuple

CHUNK = 1024          # 每次上 LM head 的位置数
_IGNORE = -100


def _chunked_ce(hidden_states, labels, lm_head, num_items_in_batch=None, ignore_index=_IGNORE, chunk=CHUNK):
    labels = labels.to(hidden_states.device)
    labels = F.pad(labels, (0, 1), value=ignore_index)
    shift_labels = labels[..., 1:].contiguous()

    flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_lab = shift_labels.reshape(-1)

    total = None
    n_valid = 0
    for start in range(0, flat_h.shape[0], chunk):
        h = flat_h[start : start + chunk]
        lab = flat_lab[start : start + chunk]
        logits = lm_head(h).float()
        part = F.cross_entropy(logits, lab, ignore_index=ignore_index, reduction="sum")
        total = part if total is None else total + part
        n_valid += int((lab != ignore_index).sum().item())
        del logits, part

    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(total.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        return total / denom
    return total / max(n_valid, 1)


def _make_forward(orig_cls, is_conditional: bool):
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        logits_to_keep=0,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        use_cache=None,
        **kwargs,
    ):
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        model_kwargs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        if is_conditional:
            model_kwargs.update(
                pixel_values=pixel_values,
                pixel_values_videos=pixel_values_videos,
                image_grid_thw=image_grid_thw,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
            )
        else:
            model_kwargs["use_cache"] = use_cache

        outputs = self.model(**model_kwargs)
        hidden_states = outputs[0]

        loss = None
        logits = None
        if labels is not None and logits_to_keep in (0, None):
            vocab_size = getattr(self.config, "vocab_size", None) or self.config.text_config.vocab_size
            loss = _chunked_ce(hidden_states, labels, self.lm_head, num_items_in_batch=num_items_in_batch)
        else:
            slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            logits = self.lm_head(hidden_states[:, slice_indices, :])
            if labels is not None:
                vocab_size = getattr(self.config, "vocab_size", None) or self.config.text_config.vocab_size
                loss = self.loss_function(logits=logits, labels=labels, vocab_size=vocab_size,
                                          num_items_in_batch=num_items_in_batch)
        del hidden_states

        if is_conditional:
            return _qwen35.Qwen3_5CausalLMOutputWithPast(
                loss=loss,
                logits=logits,
                past_key_values=outputs.past_key_values,
                hidden_states=outputs.hidden_states,
                attentions=outputs.attentions,
                rope_deltas=getattr(outputs, "rope_deltas", None),
            )
        return _qwen35.CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    forward.__doc__ = orig_cls.forward.__doc__
    forward.__name__ = "forward"
    return forward


def apply() -> None:
    if getattr(_qwen35, "_GT_CHUNKED_CE_APPLIED", False):
        return
    _qwen35.Qwen3_5ForConditionalGeneration.forward = _make_forward(
        _qwen35.Qwen3_5ForConditionalGeneration, is_conditional=True
    )
    _qwen35.Qwen3_5ForCausalLM.forward = _make_forward(_qwen35.Qwen3_5ForCausalLM, is_conditional=False)
    _qwen35._GT_CHUNKED_CE_APPLIED = True
    print(f"[chunked_ce] patched Qwen3_5 forward: LM head + CE in chunks of {CHUNK} positions", flush=True)


apply()