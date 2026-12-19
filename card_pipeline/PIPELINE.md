# Card-Grounded Acoustic Pipeline & Astra v6 (`card_pipeline/`)

> 本目录实现了“**声学响应卡（Acoustic Response Card）+ 程序化虚拟设备增广 + 盲标 Astra v6 + 实测事实骨架 CoT + 因果卡干预评测**”的完整离线管线。所有文件位于 `/data/local/guitar_oia_train/card_pipeline/`，**不修改**原有 `dataset/raw_v5`、`packed_qwen06b` 或正在运行的 `guitar_sft` 训练任务。

---

## 1. 与 V5 旧管线的核心差异

| 维度 | V5 (`stage3_distill_factory.py`) | 新管线 (`card_pipeline/`) |
| :--- | :--- | :--- |
| **Astra 输入** | 看到 `board JSON`、插件名、参数值、精确 `json_diff`（导致事后编理由） | **完全盲听**：只收音频（单段 / 一声嘀=A、两声嘀=B），不给任何参数或插件信息 |
| **Astra 输出** | 同时写 `user_followup` + `delta_cot` | 只产出感知层文本与 1–7 绝对评分 / −3..+3 变化评分（`blind_caption` / `blind_delta`） |
| **CoT 来源** | Astra / Qwen 凭先验写双向权衡 | `cot_skeleton.py` 由**响应卡查表 + 链内逐级实测**生成确定性事实骨架，再由本地 LLM 润色并过一致性校验器 |
| **设备命名与切分** | 真实插件名；按 `board_id` 切分（124 插件全部出现在训练集） | 设备名 `DEV-XXNN`、旋钮名同义替换或 `K1..Kn` 匿名化；按**设备级留出**切分（18 个留出设备含 2 吉他箱头 + 1 贝斯箱头） |
| **卡多样性** | 无卡 | 124 张真实卡 + 306+ 张程序化虚拟设备卡（重标量程、非线性 taper 扭曲、反转方向、子区间、宏旋钮、隐藏固定参数） |
| **质检** | 只查长度、插件覆盖率、品牌泄漏 | 增加：实测方向一致性（`lexicon.check_delta`）、数值来源白名单、方向冲突检查、泄漏检查、因果卡干预测试 |
| **API 成本控制** | 直接打线上 | `astra_v6.py run` 默认 **dry-run**；仅当同时传 `--live` 且设置了 `ASTRA_API_KEY` 才真正调用 |

---

## 2. 文件清单

| 文件 | 作用 |
| :--- | :--- |
| `common.py` | 路径、LV2 引擎单例、`Device` 抽象（真实 LV2 与虚拟设备统一接口） |
| `probes.py` | 与平台无关的探测信号栈（`arc-probe-v0.1`）：−30 dBFS 指数正弦扫频、−60..−6 dBFS 阶梯 220 Hz 正弦、60 ms 噪声突发+3 s 尾音、440 Hz 持续音、乐器 DI 描述量 |
| `lexicon.py` | 三处共用的声学词表：实测特征 ↔ 主观听感词；文本属性解析（`parse_text_attrs`）；变化一致性核验（`check_delta`） |
| `card_gen.py` | 扫描真实/虚拟设备并生成结构化响应卡 `cards.jsonl` 与可读文本 `text/*.txt`；支持 `--resume`、`--rebuild-only`、`--safe-isolated`（子进程隔离防插件崩溃） |
| `card_text.py` | 将结构化卡渲染为紧凑文本（支持匿名别名、开关听感层/类比层、显著旋钮优先排序） |
| `split_devices.py` | 设备级留出切分，输出 `out/splits/device_split.json` 与 `sample_assignment.json` |
| `virtual_devices.py` | 从非留出、无崩溃、非纯直通的真实插件生成虚拟设备规格 `out/virtual/virtual_devices.jsonl`（含精确逆映射 `from_base_value`） |
| `cot_skeleton.py` | 从卡和 OIA 逐级渲染构建事实骨架 `build_facts`、本地 Qwen 润色 `paraphrase`、确定性模板回退 `template_cot`、严格核验器 `check_cot` |
| `build_stage1.py` | 构建第一阶段读卡 SFT 样本（匿名化 + 干扰卡 + 可选虚拟设备替换 + 实测 CoT + Python DSL 输出） |
| `card_intervention.py` | 构建因果卡干预评测集（翻转主旋钮方向、互换旋钮名、仅改名对照、翻转 `builtin_cab_like` 拓扑标志） |
| `astra_v6.py` | 盲听 Astra v6 标注管线：`prepare` / `run`（默认 dry-run）/ `validate` |
| `calibrate_lexicon.py` | 词表标定：弱监督 AUC（现有 V5 L3）与盲评 Spearman（待 Astra v6 产出） |
| `selftest_pipeline.py` | 零成本单元测试：虚拟设备可逆性与逐样本渲染一致、CoT 核验器、Astra 校验器 |

---

## 3. 跨平台参考条件（接入 VST3 / NDSP / 硬件回录时必守）

- 采样率固定 **48 kHz**；探测信号全部按绝对数字电平（dBFS）定义。
- 硬件回录（re-amp）必须记录并统一模拟校准基准：例如 `0 dBFS = +12 dBu`（或在卡元数据里显式记录换算关系），避免非线性阈值跨平台偏移。
- `card_gen.py` 只依赖 `Device.render(x_lr, vparams)` 接口；接入 Windows VST3（`pedalboard` / DawDreamer）或声卡回录后端时，只需新增一个 `Device` 子类，无需改动 `probes.py`、`card_text.py`、`cot_skeleton.py` 或 `lexicon.py`。

---

## 4. 关键实测发现与已知插件问题

1. **124/124 真实卡生成完毕（0 失败）**：
   - `nonlinear`（−24 或 −12 dBFS THD > 2%）：58/124。
   - `builtin_cab_like`（仅限 `amp_cab_sim` 且 8 kHz 相对 1 kHz 滚降 < −20 dB）：`GxCreamMachine`、`GxEpic`、`GxPlexi`、`GxUltraCab`。非箱头设备的强高频滚降仅标为 `hf_rolloff_steep`（不误报“自带箱体”）。
   - `no_effect_default`（默认接近直通）：含 `Neural Amp Modeler`、`Convolution Loader`（未加载 `.nam`/IR 文件）以及默认平直的 EQ/压缩/调制插件。
2. **发现 3 个真实 LV2 边界崩溃值（必须避开，否则会炸掉 RL/评测进程）**：
   - `Granulator`：`grain_length = 0.01` → `SIGFPE`（`rc=-8`）
   - `Harmonizer`：`Fidelity = 0.0` → `SIGABRT`（`rc=-6`）
   - `Harmonizer2`：`Fidelity = 0.0` → `SIGABRT`（`rc=-6`）
   这三处已通过 `--safe-isolated` 测完并在卡上标出 `（避开崩溃值: ...）`，`virtual_devices.py` 默认跳过它们以及纯直通/仅音量旋钮插件（如 `Neural Amp Modeler`、`Convolution Loader`）。
3. **Guitarix 物理细节被真实测出**：`GxPlexi` 和 `GxUltraCab` 在 −36 dBFS 附近存在交越失真/门限扩展行为（奇次谐波先高后低，`comp_slope > 1.2`），属于真实 DSP 响应；`GxSD1`、`dm-TubeScreamer`、`GxCreamMachine`、`GxEpic` 等呈典型随输入电平单调增大的 THD 与压缩。
4. **词表弱监督标定（V5 1,500 条 L3）**：
   - `space` AUC **0.923**、`brightness` **0.863**、`low_weight` **0.807**（可用）
   - `gain` **0.676**、`modulation` **0.646**（偏弱；说明仅靠 DI 峰均比/平坦度和 50 ms 包络方差还不够，后续建议补 `thd` 类特征及 Astra v6 盲评 1–7 评分重拟合）

---

## 5. 常用命令

> 注：如需启用 `--qwen` 全量润色构建，请先在本地启动兼容 OpenAI API 的教师模型服务（默认 `http://127.0.0.1:8008/v1`）。

```bash
cd /data/local/guitar_oia_train/card_pipeline
PY=../venv/bin/python

# 1. 重建全部 124 张真实卡（复用 raw/*.json 秒级重建）
$PY card_gen.py --rebuild-only --out out/cards

# 2. 重新切分设备留出集（仅需在原始数据集更新后重跑）
$PY split_devices.py --search 4000 --seed 0

# 3. 生成虚拟设备规格与响应卡（支持更多 --per-device，如 10）
$PY virtual_devices.py --per-device 3 --representable-frac 0.6 --seed 7
$PY card_gen.py --virtual out/virtual/virtual_devices.jsonl --workers 16 --timeout 180 --out out/cards_virtual

# 4. 构建 Stage-1 读卡训练/评测数据（Qwen3.8 在线时加 --qwen）
$PY build_stage1.py --split train --n 10000 --virtual-frac 0.4 --distractors 3 --opaque-p 0.25 --workers 16 --out out/stage1/s1_train.jsonl
$PY build_stage1.py --split zs_val --n 159 --virtual-frac 0.0 --distractors 3 --opaque-p 0.25 --workers 12 --out out/stage1/s1_zs_val.jsonl
$PY build_stage1.py --split zs_test --n 95 --virtual-frac 0.0 --distractors 3 --opaque-p 0.25 --workers 12 --out out/stage1/s1_zs_test.jsonl

# 5. 构建因果卡干预评测集
$PY card_intervention.py --in out/stage1/s1_zs_val.jsonl --out out/stage1/interventions_zs_val.jsonl

# 6. Astra v6 盲听标注（不传 --live 仅 dry-run；小批试跑确认成本后再放大）
$PY astra_v6.py prepare --task blind_delta --split train --n 200
$PY astra_v6.py run     --task blind_delta --split train                         # dry-run
# export ASTRA_API_URL=https://api.openai.com/v1/responses
# export ASTRA_API_KEY=...
# $PY astra_v6.py run   --task blind_delta --split train --live --limit 20 --workers 6
$PY astra_v6.py validate --task blind_delta --split train

# 7. Astra 盲评完成后重标定词表
$PY calibrate_lexicon.py --ratings out/astra_v6/blind_caption_train_accepted.jsonl

# 8. 单元测试
$PY selftest_pipeline.py
```

---

## 6. 后续待办与边界

- **多轮 Stage-1 数据**：当前 `build_stage1.py` 覆盖单轮；接入 `astra_v6` 盲听 `blind_delta` 通过校验的结果后，可同样按“旧链+新链卡+变化事实骨架”构建多轮读卡样本。
- **V6 外部模型/IR**：为 `lv2_offline_host.c` 补上 `patch:Set` 后，`Neural Amp Modeler`（261 个 `.nam`）和 `Convolution Loader`（452 个 IR）即可作为真实设备直接出卡（目前为直通占位）。
- **虚拟设备组合（宏/串接）**：目前 `build_stage1.py` 仅使用 `representable=True`（无宏、无隐藏参数、无子区间截断）的虚拟设备做精确逆映射；带宏旋钮和串联打包（如 `amp+eq`）的虚拟设备需要通过目标音色匹配或探测采样来构造训练对，留作下一版扩增。
- **密码与 API Key 安全**：不要把 `ASTRA_API_KEY` 写入脚本、日志或文档；仅通过运行时环境变量注入。
