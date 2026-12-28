# RigBot 完整功能与端到端自动化测试用例集（Native C++20 DLL 零 Python 版）

执行方式（在仓库根目录运行；测试驱动直接通过 `ctypes` 调用编译后的 `PedaLMEngine.dll` C ABI）：
```powershell
& 'C:\Users\shawn\anaconda3\envs\RL_UAV\python.exe' -u 'pedalm_vst\tests\run_full_test_suite.py' --with-ui
```
仅跑原生 DLL + 单包 + C++ DSP + Cubase ABI 回归（不含 GUI 截屏）：
```powershell
& 'C:\Users\shawn\anaconda3\envs\RL_UAV\python.exe' -u 'pedalm_vst\tests\run_full_test_suite.py'
```

## 测试用例清单（11 大核心用例，覆盖零 Python 原生 DLL 引擎、全部功能与 Cubase VST3 宿主稳定性）

| ID | 用例名称 | 验证内容 | 预期结果 |
|---|---|---|---|
| **T01** | C++ 端到端音频 DSP + Native DLL 自测 (`PedaLMSelfTest`) | 直接通过 `PedaLMEngine.dll` 完成本地 VST3/LV2 扫描、跨格式混编音频（NDSP+LV2+用户切片 VST3）、本地 GPU 推理与 KV-Hit 多轮微调 | 7/7 全部通过，音频 RMS 变化显著，退出码 0 |
| **T02** | 零 Python 单包 `.vst3` 完整性校验 | 检查 `RigBot.vst3` 内是否完整打包主插件二进制、`moduleinfo.json`、`PedaLMEngine.dll`、`PedaLMProbeWorker.exe`、精简 `llama-server.exe` + CUDA/CPU DLL、权重与本地声学资产；强制断言 `.py` 文件数 `== 0` 且无 `backend/` 目录或套娃目录 | 所有原生二进制完整、0 个 `.py` 文件、0 冗余 KV-bin |
| **T03** | 首次启动动态构建 KV-Cache 与二次启动自动加载 | 清空 `%APPDATA%\PedaLM\kv_cache` 模拟新用户首次加载 `PedaLMEngine.dll`，验证 `kv_cache_needs_first_build == True` -> 构建落盘（~1.1s）-> 二次冷启动自动从磁盘恢复（~0.29s）-> Turn 1 首轮推理直接 KV-HIT | 二次启动自动恢复 >2000 tok，首轮推理 `cache_hit == True` |
| **T04** | 添加新单块后 KV-Cache 刷新 | 通过 `PedaLMEngine.dll` 调用 `POST /api/kv_cache/refresh` 预热更新后的 Gear Pool 并持久化 `pedalm_user_pool_kv.bin` | `ok == True`，`tokens > 1000`，缓存文件落盘 |
| **T05** | 吉他效果器 OOD 拦截 + 原生 `PedaLMProbeWorker.exe` 实测 | 通过 `PedaLMEngine.dll` 验证合成器、母带/分析工具、64 旋钮超复杂非单块、无吉他特征工具全部拦截 + API 400 强制拒收；并用原生 C++ `PedaLMProbeWorker.exe inspect` 实测解析真实 VST3 参数 | 4 类违规插件全部被拒、吉他效果器放行；原生 Prober 零 Python 检出 >2000 个 VST3 参数 |
| **T06** | Prefix-Trie 约束解码 + 死循环 Watchdog 自动重试 | 通过 `PedaLMEngine.dll` 校验 C++ `buildSpDslGbnf` 与 `detectTrieLoopOrStall`；发起 `simulate_trie_loop=True` 流式推理 | 先收到 `retry_notice` 报错事件，随后自动触发第 2 次重试并成功返回 `done.ok == True`（`retries >= 1`） |
| **T07** | Temperature 轴（Precise ↔ Creative）与持久化 | 通过 `PedaLMEngine.dll` 设置 `0.0` 与 `0.85`，检查 `/api/health` 与 `settings.json` 持久化并恢复默认 | 数值读写与持久化精确一致 |
| **T08** | 计算后端 `GPU (CUDA) ↔ CPU Only` 实时热切换 | 通过 `PedaLMEngine.dll` 切至 `cpu`（校验 `vram_mb == 0`）并切回 `gpu`（校验 `vram_mb > 400`） | 两次切换均 `ok == True` 且 `llama-server.exe` 健康 |
| **T09** | 自定义命名保存预设与持久化 | 通过 `PedaLMEngine.dll` 写入自定义预设名，验证可读并清理测试条目 | 读写一致且持久化到 `%APPDATA%\PedaLM\presets.json` |
| **T10** | 实机 Native-DLL GUI 交互与截屏验证 (`--with-ui`) | 拉起无 Python 依赖的 `RigBot.exe`，实测并截取首次 Setup 弹窗、主界面、点击 `+` 弹出的内置 `Add new gear` 弹窗、Settings 浮层、精简 About 窗（`RigBot 1.0`）及 Reset 确认弹窗 | 6 张实机截图完整生成且无崩溃 |
| **T11** | Cubase VST3 宿主 ABI + 单声道零分配 + 快速开关防 UAF 压测 | 用 Steinberg `VST3PluginFormat` 加载已安装的零 Python `RigBot.vst3`，验证单声道（1ch）与立体声（2ch）实时干声直通、`createView("editor")` + Win32 `HWND` 连续 3 次快速打开/销毁，以及卸载排空 1.6s 延迟回调 | 0 崩溃、0 卡死、0 UAF，单/立体声直通 RMS > -30 dBFS |
