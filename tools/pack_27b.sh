#!/usr/bin/env bash
# 打 27B 训练包：发布版数据（data/03_train/releases/<版本>）+ 27B 配置 + 全部脚本/文档
# 用法：bash tools/pack_27b.sh [输出路径] [发布版本，默认 LATEST]
# 说明：数据只来自已审核批准的冻结发布；dataset_info.json / manifest.json 随发布一起拷入。
set -euo pipefail

OUT="${1:-03_train_qwen38_27b.tar.gz}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT/data/03_train"
REL_ROOT="$SRC/releases"
VER="${2:-$(cat "$REL_ROOT/LATEST" 2>/dev/null | tr -d '[:space:]' || true)}"
[ -n "$VER" ] || { echo "[err] 还没有发布：先在界面「发布」页或 python -m pipeline.run release 生成" >&2; exit 1; }
REL="$REL_ROOT/$VER"
[ -f "$REL/manifest.json" ] || { echo "[err] 发布不存在或不完整: $REL" >&2; exit 1; }
echo "[release] $VER"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

DEST="$STAGE/03_train"
mkdir -p "$DEST"

# ── 数据（发布目录全部文件：*.jsonl + dataset_info.json + manifest.json）──
cp "$REL"/* "$DEST/"

# ── 配置 ──────────────────────────────────────────────────────
CONFIGS=(
  # 27B 正式
  train_sft.yaml
  train_sft_qlora.yaml
  train_dpo.yaml
  eval_sft.yaml
  # 8B 冒烟（START_HERE 的路径 A 需要，几 KB，一并带上）
  train_sft_qwen3_8b.yaml
  train_sft_smoke_qwen3_8b.yaml
  train_dpo_qwen3_8b.yaml
  train_dpo_smoke_qwen3_8b.yaml
  eval_sft_qwen3_8b.yaml
  # deepspeed（多卡时才用）
  ds_z2_config.json
  ds_z3_config.json
)
for f in "${CONFIGS[@]}"; do
  [ -f "$SRC/$f" ] || { echo "[err] 缺少配置: $f" >&2; exit 1; }
  cp "$SRC/$f" "$DEST/"
done

# ── 脚本 ──────────────────────────────────────────────────────
SCRIPTS=(
  check_env.py
  check_data.py
  train_lowmem.py
  lowmem_dpo.py
  train_monitor.py
  smoke_infer_merged.py
  verify_longctx.py
  verify_longctx_api.py
  probe_24g.py
  serve_api.sh
  serve_vllm.sh
  reasoning_proxy.py
)
for f in "${SCRIPTS[@]}"; do
  [ -f "$SRC/$f" ] || { echo "[err] 缺少脚本: $f" >&2; exit 1; }
  cp "$SRC/$f" "$DEST/"
  case "$f" in *.py|*.sh) chmod +x "$DEST/$f";; esac
done

# ── 文档 ──────────────────────────────────────────────────────
DOCS=(README.md START_HERE.md handoff.md RESULT.md)
for f in "${DOCS[@]}"; do
  [ -f "$SRC/$f" ] && cp "$SRC/$f" "$DEST/" || echo "[warn] 可选文档缺失: $f"
done

# ── 自检：所有 YAML 引用的 dataset 必须在本包 dataset_info 内 ──
python - "$DEST" <<'PY'
import io, json, os, re, sys, glob
dest = sys.argv[1]
info = json.load(io.open(os.path.join(dest, "dataset_info.json"), encoding="utf-8"))
bad = []
for y in sorted(glob.glob(os.path.join(dest, "*.yaml"))):
    s = io.open(y, encoding="utf-8").read()
    for key in ("dataset", "eval_dataset"):
        m = re.search(rf"^{key}:\s*(\S+)", s, re.M)
        if not m:
            continue
        name = m.group(1).strip()
        if name not in info:
            bad.append(f"{os.path.basename(y)}: {key}={name} 未在 dataset_info.json 注册")
        elif not os.path.exists(os.path.join(dest, info[name]["file_name"])):
            bad.append(f"{os.path.basename(y)}: {key}={name} 指向的文件缺失")
if bad:
    print("[FAIL] 一致性检查失败：")
    for b in bad:
        print("  -", b)
    sys.exit(1)
print("[OK] YAML / dataset_info / file 三者一致")
PY

# ── 打包 ──────────────────────────────────────────────────────
mkdir -p "$(dirname "$OUT")"
tar czf "$OUT" -C "$STAGE" 03_train

echo
echo "[done] $OUT"
ls -lh "$OUT"
echo
echo "包内文件数: $(tar tzf "$OUT" | wc -l)"