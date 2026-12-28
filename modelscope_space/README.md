---
sdk: docker
app_port: 7860
title: pedaLM · 电吉他与电贝斯 LV2 智能音色工作站
emoji: 🎸
description: 基于 Qwen3-0.6B + SP-Tree Line DSL + Pedal Isolated CoT 的 124 插件真实 LV2 音色生成与多轮精修工作站
license: other
license_name: pedalm-academic-noncommercial-1.0
---

# pedaLM · 魔搭创空间（ModelScope Docker Studio）

**pedaLM** 将自然语言音色需求与多轮工作室反馈直接转化为可执行的 **MOD Desktop LV2** 真实电吉他/电贝斯效果器链（覆盖 **124 个真实 DSP 插件**），内置 **Pedal Isolated CoT** 音色师推演、交互式旋钮微调与干湿声 A/B 试听。

- **开源仓库**：https://github.com/sharkirby/pedaLM
- **魔搭模型库**：https://www.modelscope.cn/models/__MS_MODEL_REPO__
- **运行模式**：同一镜像同时兼容魔搭 **免费 CPU 创空间**（自动 BF16 省内存模式）与 **GPU 创空间**（自动开启 NAM-Nano 浏览器声卡实时烘培）。

## 可选环境变量（在创空间「设置 → 环境变量」中配置）

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `PEDALM_HUB` | `modelscope` | 使用魔搭国内高速源拉取模型与 LV2 资产 |
| `PEDALM_MODEL_ID` | `__MS_MODEL_REPO__` | 魔搭模型库 ID（含权重、`lv2_plugins_124.tar.gz`、`di_bank_10.tar.gz`） |
| `PEDALM_RATE_LIMIT_RPM` | `20` | 单 IP 每分钟最大生成次数（防刷保护） |
| `PEDALM_MAX_QUEUE` | `4` | 并发排队上限 |
| `PEDALM_CPU_BF16` | `1` | CPU 环境下启用 BF16 权重（内存减半至 ~1.2 GB） |

## 许可协议（License）

本项目原创代码、模型权重、数据集、CoT 标注与评测基准采用 **pedaLM 纯学术研究与非商业使用许可协议 v1.0**（见仓库 `LICENSE`）：**仅限非商业学术研究、教学与个人评估，严格禁止任何商业用途、商业微调/蒸馏及商业再分发**。底座模型 `Qwen3-0.6B`（Apache-2.0）、各开源 LV2 DSP 插件（GPL/LGPL/MIT/ISC 等）、社区预设及 DI 干声各自保留其上游原始许可协议。
