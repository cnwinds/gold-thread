# 27B SFT 实跑记录（单卡 A800 80GB）· 2026-10-27

> 按 `START_HERE.md` 路径 B（27B 正式训练）执行。本文件记录**实测结果**与**与原文档的 5 处偏差**，
> 原文档保留不动，偏差都以"为什么必须改 + 改成了什么 + 验证数据"的形式写在这里。

## 0. 环境

| 项 | 值 |
| :--- | :--- |
| GPU | NVIDIA A800-SXM4-80GB ×1（Driver 595.71.05，CUDA 13.2 driver / 12.6 runtime） |
| 主机 | 16 vCPU / 236 GB RAM / overlay 178 GB（训练后剩 61 GB） |
| Python / torch | 3.12.11 / 2.7.1+cu126（bf16 支持 ✅） |
| transformers / accelerate / peft / trl | **5.8.0** / 1.11.0 / 0.18.1 / 0.24.0 |
| LLaMA-Factory | main @ `c683e59`（0.9.6.dev0） |
| flash-attn | 2.8.3（预编译 wheel，`cu12torch2.7cxx11abiTRUE-cp312`，走 ghfast 代理） |
| liger-kernel | 0.8.5（**27B 不用**，`qwen3_5` 不在支持列表，`enable_liger_kernel: false`） |
| bitsandbytes | 0.50.2（DPO ref 量化尝试用） |
| **flash-linear-attention / fla-core** | **0.4.2**（必需，见偏差 ①） |
| 底座 | `/data/models/Qwen3.8-27B`（52 GB，18 shard，index 校验无缺失） |

底座核实（与 handoff §3 一致）：`Qwen3_5ForConditionalGeneration` / `model_type=qwen3_5` /
64 层（48 linear_attention + 16 full_attention）/ 5120 hidden / 248320 vocab /
`max_position_embeddings=262144`、`rope_scaling=None` / 多模态 vision 27 层。

## 1. 结果

| 项目 | 数值 |
| :--- | :--- |
| 数据 | `pi_sft_step_windows_train_v2` 548 条 × 3 epoch = **411 步**（bs1 × ga4）/ eval 221 条 |
| 方法 | LoRA r32 / `gate_proj,up_proj,down_proj` / `mask_history` / bf16 / fa2 / 无 deepspeed |
| 耗时 | **2:20:53**（≈ 20.6 s/step，含 8K~10K 长样本） |
| 显存峰值 | **76.0 GB / 80 GB**（`nvidia-smi` 采样峰值 77.8 GB） |
| train_loss | 首步 1.139 → 均值 **0.6503**；最好 0.342；末 20 次均值 **0.444** |
| eval_loss | **1.1121**（整项目留出 meowdoku / riddle，7:02 跑完，峰值 57.5 GB） |
| 可训练参数 | 138,412,032 / 27,495,140,592 = **0.50%** |
| 产物 | adapter `/data/saves/qwen38-27b-goldthread-sft`（2.2 GB，含 checkpoint-411）<br>merged `/data/models/Qwen3.8-27B-merged`（51 GB，12 shard） |

loss 曲线（每 5 步）：`1.139 → 0.927 → 0.860 → … → 0.636 (190) → 0.447 (290) → 0.4196 (405) → 0.4993 (411)`。
末段偶有回弹（0.37~0.50），属 548 条小数据集 3 epoch 的正常噪声，没有发散。

## 2. 与原文档的 5 处偏差（都实测验证过）

### ① 必须装 `flash-linear-attention`（文档未提）

现象：第一个 step 之前直接 `ImportError`：
```
patch_qwen3_5_forward_gpu → _check_fla_dependencies()
ImportError: Qwen3.5 packing-seq forwarding requires `flash-linear-attention>=0.4.1`
```
原因：LLaMA-Factory `model/patcher.py` 对 `qwen3_5` 无条件 patch decoder forward（传 `position_ids` 给
linear_attention），**与是否 packing 无关**。handoff §3.1 写的"linear_attention 走模型自带 kernel"只对
裸 transformers 成立，在 LLaMA-Factory 下必须有 fla。

处置：`pip install "flash-linear-attention==0.4.2"`（自带 `fla-core`，与 torch 2.7.1 / triton 3.3.1 兼容）。
装后 `fla.modules.convolution.causal_conv1d`、`fla.ops.gated_delta_rule.{chunk,fused_recurrent}_gated_delta_rule` 均可导入。

### ② `lora_target: mlp` 在本机直接报 ValueError

现象：
```
ValueError: Target module Qwen3_5MLP(...) is not supported.
Currently, only ... torch.nn.Linear, Embedding, Conv1d/2d/3d, Conv1D, MultiheadAttention are supported.
```
原因：`mlp` 不是别名，LLaMA-Factory 会把它当成模块名交给 peft，而 `qwen3_5` 的 MLP 是**复合模块**
`Qwen3_5MLP`（里面才是 gate/up/down 三个 Linear），peft 不支持把复合模块整体包 LoRA。

处置：`lora_target: gate_proj,up_proj,down_proj`——语义与原意**完全一致**（只训 MLP 投影、不动注意力，
保住长上下文），可训练参数 138 M。

### ③ `cutoff_len: 16384` 在单卡 80G 上 OOM，实测降到 10240

| cutoff | 最长样本（14.2K token）实测峰值 | 结果 |
| ---: | ---: | :--- |
| 16384 | 78.5 GB → 仍要再分配 | ❌ OOM（在 fla `chunk_delta_h` backward / triton autotune 处） |
| 12288 | 79.8 GB | ⚠️ 能跑完，但只剩 0.2 GB 余量，风险不可接受 |
| **10240** | **76.4 GB** | ✅ 采用 |
| 8192 | 73.1 GB | ✅ 备选（余量更大，但裁掉的历史更多） |

为什么会超预算：27B 权重 52 GB 固定占用，剩余 ~28 GB 里要放 fp32 logits（16384×248320×4 ≈ **16.3 GB**，
外加同尺寸 bf16 logits 8.2 GB）+ 激活。handoff §2 的"64~72 GB"是按 8B 的 Liger 融合 CE 经验外推的。

**裁掉的是什么（关键）**：`mask_history: true` 时 LLaMA-Factory 是**反向编码**（最后一轮优先），
`infer_seqlen` 按 turn 分配预算、超了就 `break`。所以 10240 只会裁掉**最早的历史步**，
**目标步永远完整保留**；实测缓存里 14.2K 的样本被裁成 10240，`labels` 里 120 个有效 token 全部落在目标步，
目标步的 `</tool_call><|im_end|>` 完整。p99=12085，只有 5 条（0.9%）被裁历史。

### ④ 新增分块 CE 补丁（`chunked_ce_patch.py` + `run_train.py`）

即使不 OOM，fp32 logits 那 16.3 GB 也是纯浪费。这个模型 `lm_head` 是独立权重（2.5 GB），
所以把 `lm_head + cross_entropy` 按 **1024 位置/块**分块求和即可，每块只有 ≈1 GB 的 fp32 logits。

- 数值等价性验证：同一份数据、同一 seed、cutoff 8192 跑 10 步，
  不打补丁 vs 打补丁的逐步 loss：`0.9976/0.9785/1.346/1.213/1.185` vs `0.9984/0.9813/1.349/1.215/1.187`（差 ≤ 2e-3）。
- 归一化与 transformers 一致：传 `num_items_in_batch` → `sum/num_items_in_batch`；否则 `sum/有效token数`。
- 用法：`python run_train.py train <yaml>`（`run_train.py` 先 import 补丁再调 `llamafactory-cli` 的 main）。
- **DPO 不要用这个补丁**：DPO 需要 `outputs.logits` 算 logps，补丁在有 labels 时返回 `logits=None`。

### ⑤ `train_monitor.py --timeout-hours` 要给足

27B 单卡 ≈ 20.6 s/step，411 步 = 2h21m，**远超文档示例的 3 小时**（首次用 3h 跑到第 10 步时改成了 8h 重启）。
建议 27B 一律 `--timeout-hours 8`。

## 3. 验收（合并后）

### 3.1 工具调用冒烟（`smoke_infer_merged.py`，采样 temp .6 / top_p .95 / top_k 20，1024 token）

| # | prompt tok | 生成 tok | think 闭合 | tool_calls | JSON 可解析 | 判定 |
| ---: | ---: | ---: | :---: | ---: | ---: | :--- |
| 1 | 3249 | 1024（撞上限） | ✅ | 1 | 0（被截断） | ⚠️ 截断，非格式问题 |
| 2 | 3569 | 80 | ✅ | 1 | 1 | ✅ |
| 3 | 3783 | 584 | ✅ | 1 | 1 | ✅ |
| 4 | **10050** | 123 | ✅ | 1 | 1 | ✅ |
| 5 | 4761 | 417 | ✅ | 2 | 2 | ✅ |

**4/5 通过**，5/5 都正常闭合思考并落到 `<tool_call>`（第 1 条是 1024 token 上限截断，和 8B 时同样的现象）。
补丁：`smoke_infer_merged.py` 原来用 `"<"+"think>" in gen` 判"有没有思考"，但官方 chat_template 在
`add_generation_prompt` 时**已经把开标签写进 prompt**，续写里自然只有闭标签 → 误报 FAIL。
已改成 `(open_tag in gen or open_tag in text) and close_tag in gen`，原文件备份为 `.orig.py`。

### 3.2 长上下文（`verify_longctx.py`）

| 目标 | 实际 token | 首轮耗时 | 峰值显存 | 结果 |
| ---: | ---: | ---: | ---: | :--- |
| 8192 | 7994 | 21.5 s | 52.2 GB | ✅ |
| 32768 | 32579 | 20.4 s | 58.3 GB | ✅ |
| 65536 | 65339 | 32.9 s | 66.5 GB | ✅ |

**没有验 256K**：按 handoff §9.4 的算式，bf16 权重 52 G + 256K KV（64 KB/token）16 G + 激活 ≈ 72~75 G，
单卡 80 G 属"能塞但不稳"；且本 LoRA 只在 ≤10K 上训过，100K+ 表现未被强化。对外不要宣称"保住了 256K"。
65K 这一档是实测可用上限（含生成）。

## 4. DPO：单卡 80G 没跑通（已按文档顺序试过两种配置）

| 尝试 | 配置 | 结果 |
| :--- | :--- | :--- |
| ① | policy bf16(52G) + `ref_model_quantization_bit: 8`（27G），cutoff 8192 | ❌ OOM |
| ② | policy bf16 + ref **4bit**（14G），cutoff 4096（v2w 数据最长 3506 token，全覆盖） | ❌ OOM，峰值 77.1 G |
| ③ | policy **4bit** + ref 4bit（合计 28 G），cutoff 4096 | ❌ 仍 OOM，峰值 77.6 G |

③ 的失败说明瓶颈不再是权重：DPO 要同时保留 **chosen/rejected × policy/ref 四份 logits**
（4096×248320×4 ≈ 4 GB/份）+ 两套计算图，还要在 fla 的 `chunk_delta_h` backward 里再开 triton buffer。
在单卡 80 G 上继续压只能牺牲窗口长度（<2048 会裁掉 observation，正是 `prep_dpo_window.py` 想避免的）。

**建议后续**：2×80G / 2×48G（TP=2）跑 bf16 policy + 8bit ref；或在 80G 上接受 QLoRA + 窗口 ≤2048 再试。
本轮 SFT 产物不受影响（DPO 未产出，也未覆盖 adapter）。

## 5. 产物位置

```
/data/models/Qwen3.8-27B/                   52 G  底座（保留，重训/再合并都需要）
/data/models/Qwen3.8-27B-merged/            51 G  SFT 合并版（12 shard，可直接推理）
/data/saves/qwen38-27b-goldthread-sft/     2.2 G  LoRA adapter（+ checkpoint-411）
/data/goldthread/03_train/logs/                  27b_sft.log / 27b_eval.log / 27b_merge.log / 27b_dpo*.log
```

## 6. 复现命令（本机实测可用）

```bash
cd /data/goldthread/03_train

# 1) 训练（分块 CE + expandable_segments）
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_monitor.py --timeout-hours 8 --log logs/27b_sft.log -- \
  python run_train.py train /data/goldthread/03_train/train_sft.yaml

# 2) 单独 eval
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python train_monitor.py --timeout-hours 3 --log logs/27b_eval.log -- \
  python run_train.py train /data/goldthread/03_train/eval_sft.yaml

# 3) 合并
llamafactory-cli export --model_name_or_path /data/models/Qwen3.8-27B \
  --adapter_name_or_path /data/saves/qwen38-27b-goldthread-sft \
  --template qwen3_8 --finetuning_type lora \
  --export_dir /data/models/Qwen3.8-27B-merged --export_size 5

# 4) 冒烟 + 长上下文
python smoke_infer_merged.py --model /data/models/Qwen3.8-27B-merged --n 5 --max-new-tokens 1024 --sample
python verify_longctx.py --model /data/models/Qwen3.8-27B-merged --lengths 8192,32768,65536
```

## 7. 文档里已修正的小 bug（不影响训练）

- `check_env.py`：`accelerate` 版本比较用 `float("1.11") >= 1.3` → 误报 FAIL；改成元组比较
  （`trl` 的 `<=0.24` 同理）。
- `check_env.py` / `check_data.py` 的 think 检查用的是**模型自带 chat_template**（`apply_chat_template`），
  它会给**每一轮历史 assistant** 注入一对空 `think`，所以 27B 上恒定显示 `think×6`（多轮窗口），
  这是检查口径问题，不是训练模板问题：训练走的是 LLaMA-Factory 的 `qwen3_8` 模板
  （`format_assistant` 原样透传内容、`preserve_thinking=True`）。
  实测训练缓存里每条样本目标步的 `think` 各 1 次，`labels` 有效 token 全在目标步。