# RigBot (PedaLM Desktop — VST3 & Standalone ASIO)

Native C++20 zero-Python Windows x64 VST3 plugin & Standalone ASIO/WASAPI guitar rig host powered by local GPU/CPU inference (`llama-server` + `PedaLMEngine.dll`), 85 built-in MOD LV2 audio modules, Psycho-Card v3.2 profiles, and 25 Astra 6.3-verified factory presets.

## Architecture

- `src/` — JUCE 8.0.15 plugin processor, white-studio 3D pedalboard editor, lower gear deck, Gear Settings (FX-only DAW VST scanner + AI Accessibility), and Standalone-only ASIO/WASAPI audio hook (`StandaloneAudioHook.cpp`).
- `engine/` — Native C++20 zero-Python `PedaLMEngine.dll` (C ABI, BPE-safe SP-DSL Trie decoding, KV-cache & `llama-server` lifecycle, DAW scanner, gear registry) and crash-isolated `PedaLMProbeWorker.exe`.
- `patches/` — Reproducible JUCE 8.0.15 patch (`juce-8.0.15-rigbot.patch`) for Cubase Intel Iris Xe GDI rendering stability and dark Standalone Audio/ASIO settings UI.
- `installer/` — Inno Setup 6 Windows x64 installer definition (`RigBot.iss`) shipping VST3 + Standalone with deduplicated shared `Resources/` via `resources_root.txt`.
- `scripts/` — JUCE patch bootstrapper (`ensure_juce.ps1`) and zero-Python packagers (`package_self_contained_vst3.ps1`, `package_standalone_exe.ps1`).
- `tests/` — Automated verification suite (`run_full_test_suite.py`, `TEST_CASES.md`) + C++ `PedaLMSelfTest`.

## Release Lifecycle Commands (Run from Repository Root)

Version is controlled by the single source of truth `VERSION` at the repository root.

```powershell
# 1. Clean build directory and caches (add -All to also clean dist/ and release/)
.\clean.ps1
.\clean.ps1 -All -StopProcesses

# 2. Standard iteration build + test + full release packaging
#    Outputs into release\v<VERSION>\:
#      - RigBot.vst3\                             (portable VST3 bundle)
#      - RigBot_Standalone\RigBot.exe             (portable Standalone ASIO/WASAPI app)
#      - RigBot-v<VERSION>-Windows-x64-Setup.exe  (Windows GUI Installer: VST3 + Standalone)
#      - release_manifest.json & SHA256SUMS.txt
.\build.ps1 -Test

# 3. Full clean rebuild + automated test gate + release packaging
.\build.ps1 -Clean -Test

# 4. Fast dev loop (skip Inno Setup compression, build & stage VST3 + Standalone only)
.\build.ps1 -SkipInstaller

# 5. Bump version (alpha | patch | minor | major), rebuild, test, and package new release
.\build.ps1 -BumpVersion alpha -Test

# 6. Run automated tests standalone
.\test.ps1           # Native C++ 7-stage E2E + T02 + T11
.\test.ps1 -Full     # Full T01-T11 suite
```
