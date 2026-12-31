# Changelog

All notable releases and engineering iterations of **RigBot** (PedaLM Desktop & VST3) are documented here.
The project follows [Semantic Versioning](https://semver.org/) driven by the root `VERSION` file.

## [0.2.0-alpha.12] - 2026-12-29

### Added
- **100% Real Hardware Artwork Coverage (`158 / 158` Gears, `0` Missing, `0` Duplicates)**:
  - Pulled **18 official upstream MODGUI screenshots** (`brummer10/Gx*.lv2` ×15 + `mod-audio/mod-lv2-data` for `ZamTube`, `ZamEQ2`, `GxRedeyeChump`).
  - Added per-canonical custom studio hardware art lookup (`local_assets/gear_art/<Canonical>.png`) in `GearRegistry.cpp` + VST3/Standalone packaging scripts, shipping **35 studio-lit straight-on orthographic transparent PNG cutouts** covering all **23 AIDA-X amp heads**, all **8 distinct speaker cabinets** (`Marshall 1960A`, `Mesa Rectifier`, `Fender Twin`, `Bassman 4x10`, `Vox AC30`, `Bass 1x15`, `Modern 4x12`, `UltraCab`), plus `GxMetalAmp`, `GxStudioPre`, `SpringReverb`, and `GxMxrDist`.
- **18 New Mainstream Guitar & Bass Classics (Full Pack `140 → 158` Win64 Native Gears)**:
  - **Essential Slot Gaps Filled**: `CryBaby Switchless Wah` (`GxSwitchlessWah.lv2`), `11-Band Graphic EQ` (`gx_graphiceq.lv2`), `Fender '63 Spring Reverb` (`MOD-ConvolutionLoader.lv2` + physically modeled 3-spring tank IR), `Leslie 122 Rotary Speaker` (`b_whirl_mod.lv2`), `Shin-Ei Uni-Vibe` (`gx_vibe.lv2`), `Analog Stereo Chorus` (`gx_chorus.lv2`), `Classic Analog Flanger` (`gx_flanger.lv2`), `Analog Pitch Vibrato` (`dm-Vibrato.lv2`), `Boss OC-2 Analog Octaver` (`gx_oc_2.lv2`), `Classic Guitar Compressor` (`gx_compressor.lv2`), `Thru-Zero Tape Flanger` (`mod-mda-ThruZero.lv2`).
  - **Iconic Overdrive / Boost Pedals**: `DOD Overdrive Preamp 250` (`gx_DOP250.lv2`), `MXR Distortion+` (`gx_mxrdist.lv2`), `Dallas Rangemaster Booster` (`gx_rangem.lv2`), plus promoted `MXR Micro Amp` (`GxMicroAmp`) into `drive` slot.
  - **Parametric Tunable AIDA-X Amps** (converted from GuitarML Proteus PyTorch → AIDA-X RTNeural with live `PARAM1` Gain/Drive knob + 7-knob tone stack): `Friedman Small Box 50`, `Bogner Ecstasy Blue`, `Revv G4 High-Gain`, and `Blackstar HT Club 40`.
- **Rebalanced Curated Essentials Pack (`62` All-Iconic Household-Name Gears across `40 .lv2` bundles)**:
  - Promoted all core newly added staples (`CryBaby Wah`, `11-Band Graphic EQ`, `Fender '63 Spring Reverb`, `Leslie 122`, `Uni-Vibe`, `Analog Chorus`, `Analog Flanger`, `Pitch Vibrato`, `Boss OC-2`, `Guitar Compressor`, `DOD 250`, `MXR Dist+`, `Rangemaster`, `MXR Micro Amp`, `Friedman Small Box`, `Bogner Ecstasy`) into Curated.
  - Moved 15 niche or overlapping gears out of Curated into the Extended Full Pack (`AidaPolytoneJazz`, `AidaMatchlessDC30`, `AidaFenderChamp`, `GxBlueAmp`, `GxPlexi`, `AidaMarshallJCM900`, `GxUltraCab`, `CollisionDrive`, `dm-Shredmaster`, `GxQuack`, `TapChorusFlanger`, `dm-Octaver`, `TapStereoEcho`, `Shiroverb`, `dm-Reverb`).
- **Authentic Hardware Faceplate Knob Labels (`GearRegistry`, `LowerDeckComponent`, `PluginProcessor`, `PluginEditor`)**:
  - Added `display_label` decoupled from underlying SP-DSL/LV2 `symbol` and `juce_name`, surfacing real hardware faceplate silkscreen names across all 62 Curated gears (e.g., Marshall JCM800 `Pre-Amp / Presence / Master`, CryBaby `Wah / Attack / Release`, 11-Band Graphic EQ `31Hz..24kHz` with knob bay expanded from 10 to 12 controls, Peavey 6505+ `Pre-Gain / Low / Mid / High / Resonance / Presence / Post-Gain`, Vox AC30 `Top Cut`, Friedman/Bogner `Gain / Input / Master`, MXR Dist+ `Distortion / Output`, Boss OC-2 `Direct / Oct 1 / Oct 2`, Fender '63 Spring Reverb `Mix / Dry / Tone`) plus clean `.ttl`/prettified fallbacks for all 158 built-in gears and third-party VST3s.
  - Hid internal host/bypass ports (`lv2_enabled`, `lv2_freewheel`, `enabled`, `enable`, `buffered`) from user-facing knob bays while preserving `requires_enable` (`SchrammelOJD`) activation, and fixed `GxRangemaster`'s continuous `Boost` knob no longer rendering as a toggle switch (while rendering Fulltone OCD's `HP / LP` as a chrome bat-handle toggle).

### Fixed
- **Multi-Plugin LV2 `modgui.ttl` Resolution Bug (`GearRegistry.cpp`)**:
  - Fixed `ttlBlob.find("<" + u + ">")` stopping at the first occurrence in `manifest.ttl` (which lacked `modgui:screenshot`), resolving mis-matched artwork in multi-plugin bundles (`CsPhaser1` previously showed 4-Band EQ, `InvadaPhaserStereo` showed Compressor, `reverb` showed `reverb-amb`).
  - Replaced `GxStudioPre`'s upstream wrong Alembic pedal PNG with authentic 2U brushed-black Mesa Studio Preamp rack artwork.
- **`GxOC2` Polynomial Overload Protection & `OutputSafetyNode` Spike Guard (`gx_oc_2.dll`, `GraphNodes.h`)**:
  - Clamped `oc_2.cc`'s 13th-degree FET polynomial stage to its physical `±4.5V` rail domain, eliminating `1e17`/`NaN` blowups when hit by hot boosts or fuzz pedals (`0` NaNs even at `+20 dBFS` input).
  - Hardened `OutputSafetyNode` against extreme finite plugin spikes latching `dcFilters` or `limEnv` to `+Inf`/`NaN`.

## [0.2.0-alpha.11] - 2026-12-29

### Added
- **Non-Empty Stage Guard for Top `Generate` & Save-via-Rename Continuation (`PluginEditor`)**:
  - Clicking `Generate` (or the top preset Omnibar) on a non-empty, manually edited rig with no active AI session now opens a unified `New AI Preset` confirmation modal asking whether to save the current rig first (`Save` / `Discard` / `Cancel`).
  - Choosing `Save` switches cleanly into inline top `RenameSave` (pre-filling `"Custom Rig"` when on `Init` to avoid colliding with built-in `Init`), and upon saving automatically resets to a clean `Init` stage and opens AI `PromptInput`; canceling rename preserves the current rig untouched.
  - Clicking `Generate` on a cleanly loaded, unmodified preset clears directly to `Init` and opens `PromptInput`.

### Fixed
- **Live Manual Knob & Custom DAG → SP-DSL Synchronization for Multi-Turn Bot Drawer (`PluginProcessor`, `PluginEditor`, `EngineMain`, `SelfTestMain`)**:
  - Synchronized manual knob adjustments (`setBlockParamRaw`) back into physical parameter values and live `currentDsl` (preserving both serial chains and `split:` parallel trees), and added `exportLiveSpDsl()` for topological export of custom Blueprint DAG wiring.
  - Fixed `submitBotFollowUp()` overriding live manual rig edits with stale `commits[headIdx].dsl`; sending a message in the Bot Drawer on any non-empty stage (with or without prior AI history) now always injects the live SP-DSL into the prompt (`修改需求：`) and suppresses conflicting stale chat turns when the rig has diverged manually.
  - Added automated live knob & custom-DAG SP-DSL synchronization verification to `PedaLMSelfTest`.

## [0.2.0-alpha.10] - 2026-12-29

### Added
- **Full Windows Port of All 37 Former `linux_only` LV2 Gears (140 / 140 Full Cross-Platform Parity, 0 Gaps)**:
  - **22 Official Pre-Built Win64 LV2s** integrated into `local_assets/extra_lv2_win64/`:
    - **10 `davemollen/dm-*` Iconic Pedals** (`Ibanez TS9 Screamer`, `Boss DS-1`, `Boss SD-1`, `ProCo RAT`, `Marshall Shredmaster`, `Gated Bias Fuzz`, `Analog Octaver`, `Granular Pitch Delay`, `Roland RE-201 Space Echo`, `Reverse Mod Reverb` — with full MODGUI hardware artwork).
    - **10 `brummer10/GxPlugins.lv2` Drives & Fuzzes** (`Silicon Fuzz Face`, `AnalogMan Sun Face`, `Maestro FZ-1B/1S`, `Lovepedal Eternity`, `Shaka Tube`, `ValveCaster`, `Club/Liquid Drive`, `Soft Tube Dist`).
    - **2 `zamaudio/zam-plugins` 4.5** (`ZamTube`, `ZamEQ2`).
  - **9 Cross-Compiled Headless Win64 Guitarix Core LV2 `.dll`s (15 Cards, Zero External Runtime Deps — `KERNEL32.dll` & `msvcrt.dll` only)**:
    - `gx_cabinet.lv2` unlocking **all 7 dedicated classic cabinets** (`Marshall 1960A 4x12`, `Mesa Rectifier 4x12`, `Fender Twin 2x12`, `Vox AC30 2x12`, `Fender Bassman 4x10`, `Bass 1x15`, `Modern 4x12`), expanding Windows cabinets from 1 to **8**.
    - **6 Guitarix Core Amps** (`Marshall JCM800 2203`, `Mesa Studio Preamp`, `Alembic F-2B`, `Fender Tweed Champ`, `Modern Metal Amp`, `Multi-Channel Tube Amp`) + `5-Band Distortion` & `Treble/Bass Booster`.
- **Rebalanced Curated Essentials Pack (`61 Iconic Gears` across `37 .lv2` bundles + `19` Tunable AIDA-X Amps)**:
  - Promoted newly ported legends into Curated: `Marshall JCM800 2203`, all 7 dedicated `GxCab*` cabinets, `Ibanez TS9 Screamer`, `Boss SD-1`, `Boss DS-1`, `ProCo RAT`, `Marshall Shredmaster`, `Silicon Fuzz Face`, `Analog Octaver`, `Roland RE-201 Space Echo`, and `Reverse Mod Reverb`.
  - Moved 13 niche/redundant legacy gears out of Curated into the Extended Full Pack (`Rickenbacker M-16`, `Vox MkII Conqueror`, `Vox Venue Bass 100`, `H&K Cream Machine`, `Class-A Valve Amp`, `Mesa Bottle Rocket`, `Matchless Hot Box`, `BK 911 Tube Driver`, `Boss SD-2 Lead`, `Univox Super-Fuzz`, `Vemuram Jan Ray`, `Marshall Guv'nor`, `Boss SG-1 Slow Gear`).
  - Upgraded factory presets to showcase JCM800, 8 dedicated cabinets, TS9, RAT, Fuzz Face, RE-201 Space Echo, and Ampeg SVT 1x15.

### Fixed
- **`gx_cabinet.dll` `c_model` Floating-Point Truncation & Virtual-Preset Pool Isolation (`PluginProcessor.cpp`, `gxcabinet.cpp`)**:
  - Fixed upstream `static_cast<uint32_t>(c_model_)` truncation in `gxcabinet.cpp` (which rounded `7.99999` down to `7`, collapsing Marshall→Bassman, Mesa→Bass15, and Twin→HighGain) using `std::lround(c_model_)` and fixed `val_changed()` comparison typo.
  - Isolated `instancePool` keys in `PluginProcessor.cpp` (`makeFxPoolKey`) per virtual preset (`lv2::<uri>::<plugin>`) so switching between different `GxCab*` cabinets is instantaneous and collision-free.

- **Full-140 Context Headroom (`LlamaBridge.cpp`, `GearRegistry.cpp`)**:
  - Raised `llama-server` `--ctx-size` from `24576` to `32768` (with Q8_0 Flash-Attn KV-Cache, bumped cache tag `v3_q8_fa_ctx32k`) so all 140 built-in gears (~24.9k shared-prefix tokens) plus user-imported VST3s and multi-turn conversations run cleanly without `exceed_context_size_error`.

## [0.2.0-alpha.9] - 2026-12-29

### Improved
- **Cleaner Top Preset Selector (`PluginEditor`)**:
  - Removed the redundant `RIGBOT` prefix inside the top preset selector when on `Init`, collapsing the empty category column cleanly so `Init` aligns flush-left.

## [0.2.0-alpha.8] - 2026-12-28

### Improved
- **Clean Empty `Init` Opening Preset (`PluginEditor`, `PluginProcessor`)**:
  - Default opening screen (both Standalone and fresh VST3 tracks) now starts cleanly on an empty `Init` preset (0 blocks, centered `IN — OUT` studio stage) instead of auto-loading a multi-pedal preset or restoring stale Standalone state (DAW VST3 project recall remains preserved). Added `Init` directly at the top of the Preset selector menu.
- **Extended `IN` / `OUT` Tail Wires & Live Magnetic "Dodge / Parting" Insertion Preview (`StudioStageComponent`)**:
  - Extended `IN` and `OUT` lead wires nearly 3× (`snugOffsetX` `52px -> 96px`) and added generous end-of-chain magnetic landing zones so inserting gears at the very beginning or very end (`lastBlock -> OUT`) of a chain feels effortless.
  - While dragging a gear into active `INSERT` state, existing blocks and `IN`/`OUT` pills smoothly glide apart ("躲开") into their exact post-drop spacing while the dragged hardware remains translucent/ghosted until mouse release; dragging away smoothly returns every unit to its exact original position.
- **Real-Time Stop Generation Button (`StudioStageComponent`, `PluginEditor`, `LlamaBridge`, `EngineMain`)**:
  - Morphed the Bot Drawer `Send` button into a crisp `Stop` square icon (and the top `Generate` button into `Stop`) during active AI generation.
  - Added instant `POST /api/cancel_stream` WinHTTP handle abortion so clicking Stop immediately terminates `llama-server` generation (even mid-prefill), cancels choreography, and preserves the active audio rig untouched.

## [0.2.0-alpha.7] - 2026-12-28

### Fixed
- **Eliminated Repeated "Setting Up" Loops & Unified Shared KV-Cache Across Standalone, VST3, CPU & GPU (`LlamaBridge`, `GearRegistry`, `EngineMain`, `PluginEditor`)**:
  - **Unified GPU & CPU KV-Cache Binary Format**: Standardized `llama-server.exe` on **both GPU and CPU** to `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --batch-size 1024 --ubatch-size 512 --threads <physical_cores>`, eliminating the `incompatible key rotation (128 instead of 0)` restore failure, halving CPU KV-Cache RAM/disk usage (~693 MB vs ~1.38 GB), and making Standalone/VST3 and GPU/CPU share the exact same on-disk KV-Cache with ~0.5s instant restore.
  - **Chunked Progressive Prefill (Zero 90s CPU Timeout Loop)**: Replaced the monolithic 90-second prefill call (which timed out on slower CPUs before saving to disk, causing an infinite "Setting Up" loop on every launch) with newline-aligned ~2,200-token progressive chunks (180s timeout per chunk) reporting live percentage progress (`0% -> 100%`) directly into the `Setting Up` modal.
  - **Content-Addressed Shared Cache (`kv_<hash16>.bin` + `.json`, 2-file LRU)**: Replaced the single overwriting `pedalm_user_pool_kv.bin` with content-addressed hashing (`model + format + system prompt`), atomic sidecar metadata commit, automatic self-healing on corrupt/legacy files, and up to 2 cached pool configs coexisting cleanly without thrashing.
  - **Cross-Process Lock & Peer Survival**: Added `Local\RigBotKvBuildLock` named mutex so opening Standalone and VST3 simultaneously never triggers duplicate builds, automatic shared-cache attachment on health poll and pre-inference, and automatic `llama-server` respawn + fast cache restore if a sibling process closes the shared server.
  - **Zero-Subprocess CUDA Auto-Detection (`nvcuda.dll`)**: Automatically defaults non-NVIDIA PCs cleanly to `CPU` with physical-core threading instead of misreporting `GPU` or oversubscribing logical hyperthreads.

## [0.2.0-alpha.6] - 2026-12-28

### Fixed
- **Input Caret vs. Placeholder Text Overlap & Optical Vertical Centering (`PluginEditor`, `LowerDeckComponent`, `StudioStageComponent`, `GearPoolWindow`)**:
  - Fixed the blinking text caret overlapping the leading letter of `"Describe a tone..."` in the expanded top Omnibar (and `"Preset name..."` in the inline Preset Rename input) by zeroing the internal `TextEditor` border, explicitly aligning placeholder coordinates cleanly to the right of the live caret position with breathing room, and repainting on focus changes.
  - Applied uniform `Justification::centredLeft` optical vertical centering and clean left indents across all single-line inputs (`omnibarInput`, `renameInput`, Lower Deck `Search...`, Bot Drawer `Refine tone...`, and Gear Settings search/config inputs), and unified the text caret & selection highlight colors in `ThinAmberScrollLookAndFeel` (replacing JUCE's default cyan).

## [0.2.0-alpha.5] - 2026-12-28

### Added
- **Minimalist Engine / Source Filter in Lower Deck Gear Pool (`LowerDeckComponent`, `GearRegistry`, `PluginEditor`)**:
  - Added an understated monochrome hairline segmented source filter (`ALL | LV2 | AIDA | NAM | VST`, defaulting to `ALL`) integrated flush-right onto the existing `Search...` row — zero extra vertical bar, zero height taken from the gear grid, and orthogonal to the left Signal-Type sidebar (`ALL`, `AMP`, `CAB`, `DRIVE`, `COMP`, `GATE`, `EQ`, `MOD`, `DELAY`, `REVERB`).
  - Removed the redundant `USER` item from the left Signal-Type sidebar (custom user categories remain supported) so signal role and gear engine/source never overlap.
  - Tagged every item returned by `/api/gear_pool` with its exact `"source"` engine (`"lv2"`, `"aida"`, `"nam"`, or `"vst"` for user-imported third-party VST3 plugins such as Neural DSP).
  - Automatically resets the active source filter back to `ALL` during AI greedy choreography (`aiFocusGearInPool`) so auto-selected gears are always visible, and displays a quiet single-line empty-state prompt when an unused source category (e.g., `NAM` or `VST` before importing third-party plugins) has zero gears.

## [0.2.0-alpha.4] - 2026-12-28

### Added
- **Drag-to-Stage Gear Placement & Automatic Wire-Splice Insertion (`LowerDeckComponent`, `StudioStageComponent`, `PluginEditor`)**:
  - Dragging any gear (Cab, Amp, Drive, FX, etc.) out of the Lower Deck Gear Pool now renders a live floating translucent 3D hardware preview following the cursor.
  - **Auto Wire-Splice**: Dragging near any existing connection wire (including the empty-stage `IN -> OUT` line) highlights the target wire in amber, renders live dashed splice preview lines + an `INSERT` indicator, and releases directly inside that wire (updating both the Blueprint DAG and live audio DSP routing).
  - **Free-Canvas Standalone Spawn & Bidirectional Wiring**: Dropping away from any wire spawns the block directly at the drop coordinates as an independent unwired node (highlighted with amber input/output port sockets) without disturbing existing positions or wires. Users can drag wires from any block's primary or secondary fork output (or `IN`) into this block, or drag from this block's output (or backwards from any input pin / `OUT`) to any other node or `OUT`, with real-time DAG cycle prevention.
  - Short single-clicking a gear tile continues to append the block cleanly as before.
- **`ESC` (and `Delete` / `Backspace`) Selected-Block Delete Shortcut (`PluginEditor`, `StudioStageComponent`)**:
  - Pressing `ESC` while a hardware block is selected on stage immediately deletes that block (preserving surrounding custom Blueprint DAG wiring and auto-bridging inline spliced connections) and returns the Lower Deck to the Gear Pool, while still prioritizing closing open modals/popovers or blurring focused text inputs first.
- **Automated Blueprint DAG DSP Regression Test (`PedaLMSelfTest`)**:
  - Added automated verification for standalone unwired Cab placement, live manual `Amp -> Cab -> OUT` audio re-wiring delta, and cyclic feedback loop rejection.

## [0.2.0-alpha.3] - 2026-12-28

### Improved
- **Unified Full Real-Hardware Display Names Across All UI Surfaces (`pedalm_vst/catalog/gear_catalog.json`)**:
  - Unified all 19 previously abbreviated/shortened real-hardware clones across the Lower Deck Gear Grid, Search, Upper 3D Studio Stage, Amp Grille Badges, Hardware Detail Editor, Chat History chips, and Gear Settings to their full, exact original hardware names (e.g., `Darkglass Alpha-Omega 900`, `Dumble Overdrive Special`, `Fender '68 Custom Twin Reverb`, `Fender Blues Deluxe Reissue`, `Fender 5F1 Tweed Champ`, `Gallien-Krueger 700RB-II`, `Hughes & Kettner Cream Machine`, `Hiwatt DR504 Custom 50`, `Marshall 1959 Super Lead`, `Mesa/Boogie Bottle Rocket`, `Mesa/Boogie Dual Rectifier`, `Mesa/Boogie Mark IIC+`, `Orange Rockerverb 50 MKII`, `Peavey 6505+`, `Rickenbacker M-16 Supersonic`, `BK Butler 911 Tube Driver`, `Boss SD-2 Dual Overdrive`, `Electro-Harmonix Big Muff Pi`, `Horizon Devices Precision Drive`).
  - Finalized the Curated Essentials Pack at **57 fully tunable gears** (29 classic guitar/bass amps across native LV2 + 19 tunable MOD Community AIDA-X captures + 28 pedals/cabs/FX; untunable static NAM snapshots excluded).
  - Widened Grid tile label rectangles, Stage block label boxes, and Amp Grille emblem plates (`HardwareArt.cpp`, `LowerDeckComponent.cpp`, `StudioStageComponent.cpp`) so full real-hardware model names display crisply without mid-word clipping.

## [0.2.0-alpha.2] - 2026-12-28

### Improved
- **Authentic MOD Desktop Hardware Textures, Materials & Photographed Knob Sprites (`pedalm_vst/assets/mod_textures/`)**:
  - Extracted 19 authentic hardware surface textures and 50–70 frame rotating knob filmstrips directly from MOD Desktop LV2 MODGUIs (woven tweed grille cloth, acoustic cab mesh, pebbled leather tolex, vintage amp wood grain, dark brushed anodized metal, cream powder-coat enamel, 65-frame Marshall gold-cap / dark studio / fluted black / vintage cream / NAM hardware knobs, chrome stomp footswitch, and ruby jewel LED) and bundled them into `RigBot.vst3`, `RigBot_Standalone`, and the Windows installer.
  - Upgraded MODGUI artwork discovery (`GearRegistry.cpp`) to prefer high-resolution photorealistic `*_ss.png` and `*screenshot*.png` hardware assets (e.g., `Rickenbacker M-16`, `BK 911 Tube Driver`, `Vemuram Jan Ray`, `DigiTech Drop`, `EHX Big Muff Pi`).
  - Integrated authentic cloned tolex, woven grille, brushed metal faceplate, and 65/70-frame photographed rotating knobs across both Upper Studio Stage hardware units (including all 24 newly added tunable classic/AIDA-X amps) and the Lower Deck Hardware Detail Editor.
- **Ultra-Soft Studio Contact & Penumbra Shadows (`HardwareArt.cpp`)**:
  - Added automatic transparent alpha-margin trimming on cached MOD hardware PNGs so every pedal and amp sits flush on the cyclorama studio floor with zero floating gap.
  - Replaced hard flat elliptical drop shadows with a cached C2-smooth 2D Gaussian-feathered multi-pass studio light shadow (wide softbox spill + mid penumbra + soft feathered contact AO).
- **Proportional UI Scale-Up & Larger Typography**:
  - Proportionally scaled the default window from `1080×700` to `1280×830` (preserving exact aspect ratio, resize range `960×622` to `1920×1245`), expanding stage pedals, grid tiles, hardware detail chassis, bars, and modals in lockstep.
  - Enlarged global typography (`1.13×`) across display headers, hardware prototype labels, knobs, telemetry strip, and Gear Settings lists with generously expanded row heights and label boxes for zero clipping.

## [0.2.0-alpha.1] - 2026-12-28

### Added
- **Pluggable User-Directory LV2 Gear Architecture (`%APPDATA%\PedaLM\lv2\`)**:
  - Built-in LV2 audio modules are no longer hardcoded inside `RigBot.vst3` / `RigBot_Standalone`. Instead, installed `.lv2` bundles live directly in the user's local configuration directory (`%APPDATA%\PedaLM\lv2\`) alongside `user_gear_pool.json`, `presets.json`, `settings.json`, and `config.json`.
  - RigBot (`GearRegistry` + `PedaLMProcessor`) dynamically auto-discovers `.lv2` bundles from `%APPDATA%\PedaLM\lv2\` (plus any explicit `custom_lv2_dirs` in `config.json`), pruning stale cache entries on boot and auto-syncing KV-Cache whenever bundles are plugged or unplugged.
  - Portable `RigBot.vst3` & `RigBot_Standalone` ship only a lightweight 35-bundle `Resources\lv2_seed\` that auto-unpacks once on first boot if neither `%APPDATA%\PedaLM\lv2\` nor `installed_pack.json` exists.
- **Verified Original Hardware Prototype Naming Across UI (`pedalm_vst/catalog/gear_catalog.json` & `docs/GEAR_HARDWARE_CATALOG.md`)**:
  - Audited all 121 cards directly against upstream `.ttl` metadata (fixing inaccurate legacy mappings such as `GxSupersonic` -> `Rickenbacker M-16`, `GxUVox720k` -> `Univox U-720K`, `GxTimRay` -> `Vemuram Jan Ray`, `GxToneBender` -> `Vox ToneBender MkIII`, etc.).
  - Renamed every gear across the Lower Deck Gear Grid, Search, Hardware Detail Editor, Upper 3D Studio Stage, Chat History chips, and Gear Settings -> AI Accessibility dual-list to its recognizable original hardware prototype name (`Klon Centaur`, `Fulltone OCD`, `Matchless Hot Box`, `Mesa Bottle Rocket`, `Boss MT-2 Metal Zone`, `EHX Big Muff Pi`, `Ampeg SVT`, `DigiTech Whammy`, etc.) while keeping internal canonical IDs intact for 100% LLM SP-DSL Trie compatibility.
- **Classic Guitar & Bass Amplifier Expansion (+24 Tunable Iconic Amps — Native LV2 + MOD Community AIDA-X; Untunable NAM Excluded)**:
  - Expanded Curated Essentials from 7 amps to **29 tunable iconic guitar & bass amps** (**57 curated gears** across 39 `.lv2` bundles; **103 total Windows gears** across 77 `.lv2` bundles in Full Pack), directly covering Marshall, Fender, Vox, Matchless, Mesa/Boogie, Peavey/EVH 5150, Orange, Soldano, Dumble, Hiwatt, Polytone Jazz, Gallien-Krueger, and Darkglass (removed 5 untunable `neural_amp_modeler.lv2` NAM snapshots that lacked tone-stack controls):
    - **5 Official Windows x64 Native LV2 Amps (`brummer10/GxPlugins.lv2` v1.0)**: `Marshall 1959 Plexi` (`GxPlexi`), `Fender Blues Junior` (`GxBlueAmp`), `H&K Cream Machine` (`GxCreamMachine`) in Curated; plus `Low-Voltage Tube Pre` (`GxBoobTube`) and `MXR Micro Amp` (`GxMicroAmp`) in Full Pack.
    - **19 MOD Desktop Community AIDA-X Neural Amps (`rt-neural-generic.lv2` with full 7-knob amp tone stack: `PREGAIN`, `BASS`, `MID`, `TREBLE`, `DEPTH`, `PRESENCE`, `MASTER`)**: `Fender '68 Twin Reverb`, `Fender Blues Deluxe`, `Fender Princeton Reverb`, `Fender Tweed Champ 5F1`, `Marshall JMP 1959`, `Marshall JCM900`, `Marshall JVM 410H`, `Vox AC30 Top Boost`, `Matchless DC30`, `Mesa Dual Rectifier`, `Mesa Mark II-B/C+`, `Orange Rockerverb 50`, `Peavey 6505+ / 5150`, `Soldano SLO-100`, `Dumble ODS`, `Hiwatt DR504`, `Polytone Mini Brute`, `GK 700RB-II Bass`, and `Darkglass AO900 Bass`.
  - Probed all 19 AIDA-X neural amps through the real 48 kHz LV2 + AudioCommons 7-dim **Psycho-Card v3.2** pipeline (`local_assets/cards/v3_2/profiles_psycho.jsonl`, `local_assets/neural_models/MANIFEST.json`) with peak-safe default output gain trims, and added 9 classic-amp factory presets (`Fender '68 Twin Clean`, `Vox AC30 British Chime`, `Marshall 1959 Plexi Rock`, `Mesa Dual Rectifier Metal`, `Peavey 6505+ / 5150 Metal`, `Dumble ODS Blues Fusion`, `Orange Rockerverb Grunge`, `Fender Blues Deluxe Crunch`, `Darkglass Modern Metal Bass`).
  - Added full asset-backed LV2 neural model hosting in C++20 (`GearRegistry` + `PedaLMProcessor` per-asset `instancePool` isolation, bespoke brand-colored 3D amp chassis in `HardwareArt.cpp`), and patched JUCE 8.0.15 LV2 hosting (`pedalm_vst/patches/juce-8.0.15-rigbot.patch`) for `LV2_STATE__mapPath` / `freePath`, real-time-safe Release `LV2_LOG__log` (preventing upstream `rt-neural-generic.dll` null-logger crash), and `LV2::prepareToPlay` fast-path (preventing MinGW/MSVC cross-CRT `free()` crash on unchanged SR/blockSize).
- **Interactive Windows Installer Gear Pack Chooser (`RigBot.iss`)**:
  - Added mutually-exclusive Gear Library selection in `RigBot-v0.2.0-alpha.2-Windows-x64-Setup.exe`:
    - **Curated Essentials Pack (Recommended)** — 57 iconic hardware clones & 29 tunable classic amps (39 `.lv2` bundles + 19 AIDA-X amp models, 30 curated factory presets spanning all 9 genres).
    - **Full MOD Desktop Pack** — all 103 Windows gears (77 `.lv2` bundles + 19 AIDA-X amp models, all 37 factory presets).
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
