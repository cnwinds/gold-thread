# 代码审查报告

## 基本信息

**审查范围**: 当前工作区未提交的变更（Git: 已暂存 + 未暂存）。未跟踪的 `_tmp_*`、`data/03_train` 数据与备份、`tools/_*.py` 不纳入本次提交。

---

## 审查结论

**审查结果**: 有条件通过

**综合评分**: 7/10

| 维度 | 评分 | 说明 |
|------|------|------|
| 正确性 | 8/10 | 交付包把工具调用、template、parser 锁成一套；格式测试通过。Hermes 配置会把 27B YAML 的 template 改成 qwen3，这是显式产品选择。 |
| 安全性 | 8/10 | 导出界面用 `esc()`。打包失败不会写出半截 zip。 |
| 可维护性 | 7/10 | 注册表集中在 `EXPORT_PROFILES`。仓库 `START_HERE.md` §6 仍按一次 Hermes 实跑写 27B 推理参数，和默认 XML 包不是同一套。 |
| 性能 | 8/10 | 打包时整表扫描工具调用，数据量在当前规模可接受。 |
| 代码风格 | 8/10 | 与现有 pipeline / 测试风格一致。 |

**审查意见**: 可以提交已跟踪的 9 个文件。提交前已修三处：`START_HERE.md` 标题粘连、DPO 排除账本值不是对象时会中断 stage3、交付页把改写次数直接拼进 HTML。`tests/test_delivery_pack.py` 在中文 Windows 上用 GBK 读 `check_data.py` 输出会把断言打崩，已改为按 UTF-8 读取。15 个交付包测试通过。

---

## 问题汇总

### 中等问题 (建议修复)

```
文档与默认包不一致
仓库 data/03_train/START_HERE.md §6 的 27B 服务命令使用 --tool-call-parser hermes。
默认交付包（Qwen XML）锁定的是 qwen3_coder，并会改写 assistant 侧工具调用。
两套都写了适用条件，但操作者若只抄 §6，会和默认 zip 的 FORMAT_CONTRACT.json 不一致。
[data/03_train/START_HERE.md:338]
```

```
未跟踪工具的计数缺陷（未纳入本次提交）
tools/export_toolstyle.py 的 _style_report 在同一行先遇到无法识别的块时，mixed 加一后仍可能再计入 hermes/xml。
[tools/export_toolstyle.py:70]
```

### 轻微问题 (可选修复)

```
调用链外的脚本未入库
pipeline/common/format.py 注释要求 profile id 与 tools/export_toolstyle.py 一致，该脚本目前仍是未跟踪文件。
交付 zip 路径不依赖它。
[pipeline/common/format.py:192]
```

### 问题统计

| 问题类型 | 数量 |
|----------|------|
| 接口变更未同步 | 0 |
| 未解决问题 | 0 |
| 资源泄露 | 0 |
| 空指针风险 | 0 |
| 死循环风险 | 0 |
| 性能问题 | 0 |
| 非最优解 | 0 |
| 安全漏洞 | 0 |
| 代码风格不一致 | 0 |
| **总计** | **2（1 条文档偏差 + 1 条未入库脚本）** |

---

# 详细分析

## 调用链

```
build_delivery_zip
├── 定义位置: pipeline/package.py
├── 被以下函数调用:
│   ├── server/app.py _run_job（/api/export/package）
│   └── pipeline/stage3_synth.py run（不传 profile，沿用 export_profile.json）
└── 调用:
    ├── resolve_export_profile
    ├── _apply_tool_style → convert_sharegpt_row → convert_toolcall_text
    ├── _force_template
    └── compute_package_hash
```

```
_load_dpo_exclusions
├── 定义位置: pipeline/stage3_synth.py
├── 被 run 调用
└── 只读 data/00_state/dpo_exclusions.json；缺失或损坏当空账本
```

observation / human / system 里的 `<tool_call>` 不改写。assistant 侧无法识别的块会让整次打包失败，且发生在创建 zip 之前。

## 接口变更

`build_delivery_zip` 增加可选参数 `profile`。`server` 已传入；stage3 不传，走上次记住的格式，缺省 Qwen XML。`POST /api/export/package` 增加可选 JSON `{profile}`。前端 `exportPackage()` 已发送。`export_profiles` 加在 runbook 响应里，旧字段仍在。

## 测试

`tests/test_delivery_pack.py` 15 项通过。length gate 因本机拉取 tokenizer 被代理 403 而跳过，不影响格式锁定断言。
