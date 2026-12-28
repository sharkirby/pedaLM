# Changelog

All notable releases and engineering iterations of **RigBot** (PedaLM Desktop & VST3) are documented here.
The project follows [Semantic Versioning](https://semver.org/) driven by the root `VERSION` file.

## [0.1.0-alpha.1] - 2026-12-28

> Early Alpha preview release for internal testing and iterative feedback.

### Added
- **Native C++20 Zero-Python Engine (`PedaLMEngine.dll` & `PedaLMProbeWorker.exe`)**: Replaces all Python runtime dependencies with in-process C ABI orchestration, BPE-safe SP-DSL Trie constrained decoding with automatic deadlock recovery, crash-isolated VST3 audio probing, and live GPU/CPU `llama-server` lifecycle management.
- **RigBot VST3 Plugin (`RigBot.vst3`)**: Self-contained zero-Python Windows x64 VST3 bundle with 85 built-in MOD LV2 audio modules, Psycho-Card v3.2 acoustic profiles, `qwen3_0.6b_grpo_psycho_v3_1` Q8_0 GGUF weights, and 25 Astra 6.3-verified multi-genre factory presets (zero third-party NDSP prior).
- **RigBot Standalone Desktop App (`RigBot.exe`)**: Portable Windows x64 standalone guitar rig host with full Steinberg **ASIO**, **WASAPI (Shared / Exclusive / Low Latency)**, and **DirectSound** audio device selection, individual mono input/output channel routing (auto dual-mono for single Hi-Z guitar input), sample rate & buffer size control, hot-plug device rescan, and native ASIO Control Panel launch.
- **Studio UI & Multi-Turn CoT**: White-studio 3D hardware pedalboard with drag/zoom/fork DAG validation, incremental multi-turn diff animations, versioned prompt history rail, tabbed Gear Settings (`Add new gear` FX-only DAW VST scanner + custom VST folders & `AI Accessibility` pool configurations), and dark monochrome modals/banners.
- **Release Lifecycle & Windows Installer**: Unified `clean.ps1`, `build.ps1`, and `release.ps1` lifecycle scripts, reproducible JUCE patch (`pedalm_vst/patches/juce-8.0.15-rigbot.patch`), automated `PedaLMSelfTest` + `T01–T11` verification suite, and Inno Setup 6 Windows installer (`RigBot-v1.0.0-Windows-x64-Setup.exe`) shipping VST3 + Standalone with deduplicated shared resources.

### Fixed
- Eliminated Cubase 12 unload Loader-Lock deadlock (`~PedaLMProcessor()` teardown outside `DLL_PROCESS_DETACH`) and Intel Iris Xe `igd10um64xe.DLL` D3D11 shutdown deadlock (`PEDALM_FORCE_GDI_RENDERER=1`).
- Eliminated mono guitar track per-block heap allocation and background thread Editor UAF risks.
