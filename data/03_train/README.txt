GoldThread 训练交付包 · ab56c1d1 数据 + 80G 脚本
=========================================================

数据字节来自 goldthread-delivery-ab56c1d1.zip 里实际打包的 jsonl。
脚本和说明是当前仓库里的 80G 版本（train_lowmem.py / lowmem_dpo.py）。

快速开始：
1. unzip goldthread-ab56c1d1-lowmem.zip -d /data/goldthread && cd /data/goldthread/03_train
2. 先读 START_HERE.md，细节见 handoff.md
3. 27B 用 python train_lowmem.py train_sft.yaml 启动

数据集：
  gt_sft_train / gt_sft_eval    SFT 单步窗口  548 / 221
  gt_dpo_train / gt_dpo_eval    DPO 偏好对    100 / 143
  另附黄金轨迹与 OpenAI 格式 jsonl（不在默认 yaml 里）

这个数据包没有单独的 DPO 窗口裁剪文件，train_dpo.yaml 指向 gt_dpo_*。
