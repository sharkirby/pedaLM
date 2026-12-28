# Changelog

All notable releases and engineering iterations of **RigBot** (PedaLM Desktop & VST3) are documented here.
The project follows [Semantic Versioning](https://semver.org/) driven by the root `VERSION` file.

## [0.2.0-alpha.1] - 2026-12-28

### Added
- **Pluggable User-Directory LV2 Gear Architecture (`%APPDATA%\PedaLM\lv2\`)**:
  - Built-in LV2 audio modules are no longer hardcoded inside `RigBot.vst3` / `RigBot_Standalone`. Instead, installed `.lv2` bundles live directly in the user's local configuration directory (`%APPDATA%\PedaLM\lv2\`) alongside `user_gear_pool.json`, `presets.json`, `settings.json`, and `config.json`.
  - RigBot (`GearRegistry` + `PedaLMProcessor`) dynamically auto-discovers `.lv2` bundles from `%APPDATA%\PedaLM\lv2\` (plus any explicit `custom_lv2_dirs` in `config.json`), pruning stale cache entries on boot and auto-syncing KV-Cache whenever bundles are plugged or unplugged.
  - Portable `RigBot.vst3` & `RigBot_Standalone` ship only a lightweight 35-bundle `Resources\lv2_seed\` that auto-unpacks once on first boot if neither `%APPDATA%\PedaLM\lv2\` nor `installed_pack.json` exists.
- **Verified Original Hardware Prototype Naming Across UI (`pedalm_vst/catalog/gear_catalog.json` & `docs/GEAR_HARDWARE_CATALOG.md`)**:
  - Audited all 121 cards directly against upstream `.ttl` metadata (fixing inaccurate legacy mappings such as `GxSupersonic` -> `Rickenbacker M-16`, `GxUVox720k` -> `Univox U-720K`, `GxTimRay` -> `Vemuram Jan Ray`, `GxToneBender` -> `Vox ToneBender MkIII`, etc.).
  - Renamed every gear across the Lower Deck Gear Grid, Search, Hardware Detail Editor, Upper 3D Studio Stage, Chat History chips, and Gear Settings -> AI Accessibility dual-list to its recognizable original hardware prototype name (`Klon Centaur`, `Fulltone OCD`, `Matchless Hot Box`, `Mesa Bottle Rocket`, `Boss MT-2 Metal Zone`, `EHX Big Muff Pi`, `Ampeg SVT`, `DigiTech Whammy`, etc.) while keeping internal canonical IDs intact for 100% LLM SP-DSL Trie compatibility.
- **Interactive Windows Installer Gear Pack Chooser (`RigBot.iss`)**:
  - Added mutually-exclusive Gear Library selection in `RigBot-v0.2.0-alpha.1-Windows-x64-Setup.exe`:
    - **Curated Essentials Pack (Recommended)** — 35 pure 1-to-1 iconic hardware clones & studio staples (zero multi-plugin bundle bleed, 21 curated factory presets spanning all 9 genres).
    - **Full MOD Desktop Pack** — all 79 Windows MOD LV2 effects (71 `.lv2` bundles, all 28 factory presets).
    - **No Built-in LV2 Gear** — bring your own third-party VST3 plugins only (`Add new gear`).
  - Cleanly upgrades/switches between packs via `managed_lv2_bundles.txt` without touching custom user `.lv2` folders.

## [0.1.0-alpha.3] - 2026-12-28

### Fixed
- **Gain Staging & Output Safety Limiter (Eliminated Slider Explosion / Crackle)**:
  - Fixed a severe `0.89 -> 0.71` (-15 dB) hard step discontinuity in `OutputSafetyNode` (`if (abs(s) > 0.89) s = tanh(s)`) that caused violent digital crackling/popping whenever boosting `IN` or `OUT` sliders past `-1 dBFS`.
  - Replaced with a studio-grade **stereo-linked transparent brickwall peak limiter** (0.3 ms attack / 85 ms release, `-1.4 dBFS` onset) followed by a mathematically **C1-continuous soft-knee safety ceiling** (`0.90 -> 0.98` asymptote, zero waveform kink, never clips 0 dBFS).
  - Expanded clean `IN` trim range to **`-18 .. +24 dB`** (`0.1 dB` smooth steps, 25 ms multiplicative smoothing + C1 headroom guard above `0 dBFS`) so quiet passive guitar pickups have ample clean boost without blowing up downstream LV2 amp filters.
  - Added subtle `0 dB` unity reference notch and live dB value readout on both `IN` and `OUT` sliders, and fixed bottom-right Speaker Mute to drop cleanly to `0.0` (true silence instead of `-24 dB` clamp).
  - Added automated C++ DSP continuity, brickwall peak ceiling, and true-mute regression check in `PedaLMSelfTest`.

## [0.1.0-alpha.2] - 2026-12-28

### Fixed
- **Standalone Audio Interface Input & Silence Fixes**:
  - Smart anti-feedback auto-unmute: `shouldMuteInput` no longer forces silence on dedicated **ASIO**, **WASAPI Exclusive**, or external USB guitar interfaces (only defaults to muted on built-in laptop microphone array + speaker pairs); switching to ASIO or a new external input device automatically unmutes live input.
  - Patched JUCE `AudioDeviceSelectorComponent` & `AudioDeviceManager` (saved in `pedalm_vst/patches/juce-8.0.15-rigbot.patch`) so selecting an ASIO driver always activates default input channels (`useDefaultInputChannels = true`) and never latches `numInputChansNeeded = 0`; added zero-input auto-recovery in `StandaloneAudioHook.cpp`.
  - Added guitar-first **Mono guitar (sum active inputs)** routing (enabled by default, persisted in `RigBot.settings`) so plugging into Input 1, Hi-Z Input 2, or Input 3/4+ on multi-channel ASIO interfaces always feeds centered dual-mono signal into both mono and stereo chains.
  - Added a real-time perceptual dB **Input Level Meter & Status Strip** inside `Audio & ASIO Settings` (works on ASIO, WASAPI, and DirectSound, with 1-click unmute), perceptual `-54..0 dBFS` IN/OUT meters on the main bar, and clickable amber `MUTE` indicator when Standalone input is muted.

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
