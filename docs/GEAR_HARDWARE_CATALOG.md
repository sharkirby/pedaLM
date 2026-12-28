# RigBot Gear Hardware Prototype Catalog

Complete verified mapping between RigBot's Psycho-Card v3.2 LV2 gear library and original hardware prototypes (cross-checked directly against upstream LV2 `.ttl` metadata).

- **Curated Essentials Pack (`curated`)**: **35 blocks** (35 1-to-1 `.lv2` bundles — recommended default, zero obscure/experimental clutter)
- **Extended MOD Desktop Pack (`full` adds)**: **+44 blocks** (total **79 Windows LV2 blocks** across 71 `.lv2` bundles)
- **Linux-Only Cards (not built in Windows MOD Desktop)**: **42 cards** (retained in training/card index only)
- **Pluggable Storage Location**: `%APPDATA%\PedaLM\lv2\` (stored directly alongside `user_gear_pool.json`, `presets.json`, `settings.json`, and `config.json`; auto-discovered at launch)

## 1. Curated Essentials Pack (35 Iconic Hardware Clones & Studio Staples)

| # | Slot | Display Name (Hardware Prototype) | Internal ID | Original Hardware / Circuit | Windows LV2 Bundle |
|---:|---|---|---|---|---|
| 1 | `amp` | **Ampeg SVT** | `GxSVT` | Ampeg SVT Tube Bass Preamp | `gx_ampegsvt.lv2` |
| 2 | `amp` | **Class-A Valve Amp** | `GxEpic` | High-Gain Class-A Valve Guitar Amplifier (Guitarix) | `gx_epic.lv2` |
| 3 | `amp` | **Matchless Hot Box** | `GxHotBox` | Matchless Hot Box (Class-A 12AX7 Tube Preamp) | `gx_hotbox.lv2` |
| 4 | `amp` | **Mesa Bottle Rocket** | `GxBottleRocket` | Mesa/Boogie V-Twin / Bottle Rocket Tube Preamp | `gx_bottlerocket.lv2` |
| 5 | `amp` | **Rickenbacker M-16** | `GxSupersonic` | Rickenbacker M-16 Supersonic (1960s Tube Amp) | `gx_supersonic.lv2` |
| 6 | `amp` | **Vox MkII Conqueror** | `GxVMK2` | Vox MkII Conqueror Preamp (1960s British) | `gx_vmk2d.lv2` |
| 7 | `amp` | **Vox Venue Bass 100** | `GxVBassPreAmp` | 1984 Vox Venue Bass 100 Preamp | `gx_voxbass.lv2` |
| 8 | `cab` | **UltraCab 4x12** | `GxUltraCab` | Non-Linear Guitar Cabinet Simulator (Guitarix) | `gx_ultracab.lv2` |
| 9 | `drive` | **BK 911 Tube Driver** | `GxTubeDriver` | BK Butler 911 12AX7 Tube Driver | `gx_bajatubedriver.lv2` |
| 10 | `drive` | **Boss MT-2 Metal Zone** | `MetalTone` | Boss MT-2 Metal Zone High-Gain Distortion | `MetalTone.lv2` |
| 11 | `drive` | **Boss SD-2 Lead** | `GxSD2Lead` | Boss SD-2 Dual Overdrive (Lead Channel) | `gx_sd2lead.lv2` |
| 12 | `drive` | **EHX Big Muff Pi** | `OpenBigMuff` | Electro-Harmonix Big Muff Pi Fuzz | `mod-bigmuff.lv2` |
| 13 | `drive` | **Fulltone OCD** | `SchrammelOJD` | Fulltone OCD MOSFET Overdrive | `OJD.lv2` |
| 14 | `drive` | **Horizon Precision Drive** | `CollisionDrive` | Horizon Devices Precision Drive (Modern Metal OD) | `CollisionDrive.lv2` |
| 15 | `drive` | **Klon Centaur** | `ChowCentaur` | Klon Centaur Transparent Overdrive | `ChowCentaur.lv2` |
| 16 | `drive` | **Marshall Guv'nor** | `GxGuvnor` | Marshall Guv'nor British Overdrive/Distortion | `gx_guvnor.lv2` |
| 17 | `drive` | **Univox Super-Fuzz** | `GxSuperFuzz` | Univox Super-Fuzz Vintage Octave Fuzz | `gx_sfp.lv2` |
| 18 | `drive` | **Vemuram Jan Ray** | `GxTimRay` | Vemuram Jan Ray / Paul Cochrane Timmy Overdrive | `gx_timray.lv2` |
| 19 | `comp` | **Studio Compressor** | `ZamComp` | Hardware-Style Mono Studio Compressor (ZamComp) | `ZamComp.lv2` |
| 20 | `gate` | **Noise Gate** | `abGate` | Fast Hard-Cut Guitar Noise Gate (abGate) | `abGate.lv2` |
| 21 | `eq_filter` | **Mu-Tron Auto-Wah** | `GxQuack` | Envelope-Controlled Auto-Wah Pedal (GxQuack) | `gx_quack.lv2` |
| 22 | `eq_filter` | **Studio 4-Band EQ** | `X42EqMono` | 4-Band Parametric Studio EQ + HPF/LPF (x42-eq) | `fil4.lv2` |
| 23 | `mod_pitch` | **Boss SG-1 Slow Gear** | `GxSlowGear` | Boss SG-1 Slow Gear Auto-Swell Volume Pedal | `gx_slowgear.lv2` |
| 24 | `mod_pitch` | **DigiTech Drop** | `Drop` | Polyphonic Down-Tuner (-12 Semitones) | `mod-drop.lv2` |
| 25 | `mod_pitch` | **DigiTech Whammy** | `SuperWhammy` | DigiTech Whammy Pitch-Shifter (-12/+24 Semitones) | `mod-superwhammy.lv2` |
| 26 | `mod_pitch` | **Stereo Chorus/Flanger** | `TapChorusFlanger` | Classic Stereo Chorus & Flanger (CE-1 Style) | `tap-chorusflanger.lv2` |
| 27 | `mod_pitch` | **Vintage Amp Tremolo** | `TapTremolo` | Classic 1940s Tube-Amp Amplitude Tremolo | `tap-tremolo.lv2` |
| 28 | `mod_pitch` | **Vintage Phaser** | `CapsPhaserII` | Multi-Stage Analog Phaser (Small Stone / Phase 90) | `mod-caps-PhaserII.lv2` |
| 29 | `delay` | **Analog BBD Delay** | `Modulay` | Modulated Analog Delay (Memory Man Style) | `Modulay.lv2` |
| 30 | `delay` | **Stereo Ping-Pong Delay** | `TapStereoEcho` | Dual Stereo / Haas Ping-Pong Echo | `tap-echo.lv2` |
| 31 | `delay` | **Tempo Digital Delay** | `BollieDelay` | Tempo-Synced Filtered Stereo Digital Delay | `bolliedelay.lv2` |
| 32 | `reverb` | **Concert Hall Reverb** | `DragonflyHall` | Lush Concert Hall Reverb (Dragonfly) | `DragonflyHallReverb.lv2` |
| 33 | `reverb` | **Shimmer Reverb** | `Shiroverb` | Octave Pitch-Shifted Shimmer Ambient Reverb | `Shiroverb.lv2` |
| 34 | `reverb` | **Studio Plate Reverb** | `DragonflyPlate` | Bright Metallic Plate Reverb (Dragonfly) | `DragonflyPlateReverb.lv2` |
| 35 | `reverb` | **Studio Room Reverb** | `DragonflyRoom` | Natural Studio Room Reverb (Dragonfly) | `DragonflyRoomReverb.lv2` |

## 2. Extended MOD Desktop Pack (+44 Additional Windows LV2 Effects)

| # | Slot | Display Name | Internal ID | Original Hardware / Circuit | Windows LV2 Bundle |
|---:|---|---|---|---|---|
| 1 | `amp` | **Univox U-720K** | `GxUVox720k` | Univox U-720K Solid-State Amp | `gx_uvox.lv2` |
| 2 | `drive` | **Analog Saturator** | `GxSaturator` | Warm Analog Harmonic Saturator | `gx_saturate.lv2` |
| 3 | `drive` | **Bitcrusher Mangler** | `paranoia` | Digital Bitcrusher / Aliasing Mangler (Paranoia) | `paranoia.lv2` |
| 4 | `drive` | **Devi Ever Fuzz Master** | `GxVintageFuzz` | Devi Ever Vintage Fuzz Master | `gx_vfm.lv2` |
| 5 | `drive` | **Devi Ever Hyperion** | `GxHyperion` | Devi Ever Hyperion Bass/Wall Fuzz | `gx_hyperion.lv2` |
| 6 | `drive` | **FatFrog High-Gain** | `FatFrog` | Hybrid Multi-Stage High-Gain Amplifier Pedal | `FatFrog.lv2` |
| 7 | `drive` | **Foxx Tone Machine** | `GxToneMachine` | Foxx Tone Machine Vintage Octave Fuzz | `gx_tonemachine.lv2` |
| 8 | `drive` | **Freakclip Filter** | `Freakclip` | Experimental Clipped Waveshaper Filter | `Freakclip.lv2` |
| 9 | `drive` | **Knight Fuzz KG-389** | `GxKnightFuzz` | 1960s Knight Fuzz KG-389 Vintage DIY Fuzz | `gx_KnightFuzz.lv2` |
| 10 | `drive` | **Prefreak Lo-Fi** | `Prefreak` | Blurry Lo-Fi Pre-Delay Distortion (Freak Pair) | `Prefreak.lv2` |
| 11 | `drive` | **Tube Tape Warmth** | `TapTubewarmth` | Triode Tube & Analog Tape Harmonic Warmer | `tap-tubewarmth.lv2` |
| 12 | `drive` | **Voodoo Lab SuperFuzz** | `GxVoodooFuzz` | Voodoo Lab SuperFuzz (Bosstone/ToneMachine) | `gx_voodoo.lv2` |
| 13 | `drive` | **Vox Suppa ToneBender** | `GxToneBender` | Vox Suppa ToneBender MkIII British Fuzz | `gx_vstb.lv2` |
| 14 | `drive` | **Vox Tone Bender** | `GxVoxTonebender` | Vox Tone Bender Vintage British Fuzz | `gx_voxtb.lv2` |
| 15 | `comp` | **Invada Compressor** | `InvadaCompMono` | Relaxed Mono Studio RMS/Peak Compressor | `invada.lv2` |
| 16 | `eq_filter` | **4-Band Guitar EQ** | `Kuiza` | 4-Band Musical Guitar Equalizer (OpenAV Kuiza) | `artyfx.lv2` |
| 17 | `eq_filter` | **Auto-Wah Filter** | `AutoWah` | Resonant Envelope Low-Pass Auto-Wah (Fomp) | `fomp.lv2` |
| 18 | `eq_filter` | **Band-Pass Filter** | `BandPassFilter` | Precision Telephone/Radio Band-Pass Filter | `mod-bpf.lv2` |
| 19 | `eq_filter` | **DJ Sweep Filter** | `Filta` | Single-Knob Highpass/Lowpass DJ Filter (OpenAV) | `artyfx.lv2` |
| 20 | `eq_filter` | **Dynamic Auto-Filter** | `CapsAutoFilter` | Envelope & Fractal-LFO Dynamic Filter (CAPS) | `mod-caps-AutoFilter.lv2` |
| 21 | `eq_filter` | **High-Pass Filter** | `HighPassFilter` | Precision Low-Cut High-Pass Filter | `mod-hpf.lv2` |
| 22 | `eq_filter` | **Low-Pass Filter** | `LowPassFilter` | Precision High-Cut Low-Pass Filter | `mod-lpf.lv2` |
| 23 | `eq_filter` | **Sonic Exciter** | `CapsSpice` | High/Low Harmonic Exciter (BBE Sonic Maximizer Style) | `mod-caps-Spice.lv2` |
| 24 | `mod_pitch` | **2-Voice Harmonizer** | `Harmonizer2` | Intelligent Diatonic 2-Voice Pitch Harmonizer | `mod-harmonizer2.lv2` |
| 25 | `mod_pitch` | **ADT Stereo Doubler** | `TapDoubler` | Automatic Double-Tracking Stereo Thickener | `tap-doubler.lv2` |
| 26 | `mod_pitch` | **Auto Ping-Pong Pan** | `PingPongPan` | Stereo Auto-Panner | `PingPongPan.lv2` |
| 27 | `mod_pitch` | **Classic Phaser** | `CsPhaser1` | Multi-Stage Analog Phaser (Fomp) | `fomp.lv2` |
| 28 | `mod_pitch` | **Digital Capo** | `Capo` | Polyphonic Up-Tuner (+12 Semitones) | `mod-capo.lv2` |
| 29 | `mod_pitch` | **Dual-LFO Chorus** | `CsChorus1` | Subtle Dual-LFO Stereo Chorus (Fomp) | `fomp.lv2` |
| 30 | `mod_pitch` | **MicroPitch Detune** | `MdaDetune` | Stereo Micro-Detune Thickener (Eventide Style) | `mod-mda-Detune.lv2` |
| 31 | `mod_pitch` | **Stereo Image Wider** | `CapsWider` | Complementary-Filter Stereo Image Widener (CAPS) | `mod-caps-Wider.lv2` |
| 32 | `mod_pitch` | **Stereo Phaser** | `InvadaPhaserStereo` | Wide Stereo Modulation Phaser (Invada) | `invada.lv2` |
| 33 | `mod_pitch` | **Tri-Chorus** | `TripleChorus` | 3-Voice Lush Stereo Analog Tri-Chorus (Fomp) | `fomp.lv2` |
| 34 | `delay` | **Glitch Stutter Delay** | `avocado` | Random Slice Glitch Stutter Effect (Avocado) | `avocado.lv2` |
| 35 | `delay` | **Lo-Fi Munge Delay** | `InvadaDelaySum` | Modulated Saturated Dual-Sum Delay (Invada) | `invada.lv2` |
| 36 | `delay` | **Reverse Slicer Delay** | `TapReflector` | Psychedelic Reverse Audio Slicer (TAP Reflector) | `tap-reflector.lv2` |
| 37 | `delay` | **Rhythmic Filter Delay** | `CapsScape` | Modulated Dotted-Rhythm Stereo Delay (CAPS Scape) | `mod-caps-Scape.lv2` |
| 38 | `delay` | **Tape Pitch Delay** | `floaty` | Variable-Speed Warped Tape Pitch Delay (Floaty) | `floaty.lv2` |
| 39 | `reverb` | **Dattorro Hall Reverb** | `MVerb` | Dattorro Figure-of-Eight Smooth Studio Reverb | `MVerb.lv2` |
| 40 | `reverb` | **Early Reflections** | `DragonflyER` | Moorer Natural Early Reflections Room (Dragonfly) | `DragonflyEarlyReflections.lv2` |
| 41 | `reverb` | **EMT-140 Plate Reverb** | `CapsPlateX2` | Classic Dual Stereo Plate Reverb (CAPS PlateX2) | `mod-caps-PlateX2.lv2` |
| 42 | `reverb` | **G-Reverb Concert Hall** | `reverb` | Split-Band Stereo Concert Hall Reverb (Fomp) | `fomp.lv2` |
| 43 | `reverb` | **Modulated Tail Reverb** | `Freaktail` | Experimental Modulated Ambient Tail (Freak Pair) | `Freaktail.lv2` |
| 44 | `reverb` | **Simple Room Reverb** | `Roomy` | 3-Knob Compact Room Reverb (OpenAV Roomy) | `artyfx.lv2` |

## 3. Linux-Only Psycho-Card v3.2 Entries (42 Cards — Not Bundled on Windows)

| # | Slot | Display Name (Hardware Prototype) | Internal ID | Original Hardware / Circuit |
|---:|---|---|---|---|
| 1 | `amp` | **Alembic F-2B** | `GxAlembic` | Alembic F-2B Tube Bass Preamp |
| 2 | `amp` | **Fender Blues Junior** | `GxBlueAmp` | Fender Blues Junior Style Tube Amp |
| 3 | `amp` | **Fender Tweed Champ** | `GxRedeyeChump` | Fender Tweed Champ Single-Ended Tube Amp |
| 4 | `amp` | **H&K Cream Machine** | `GxCreamMachine` | Hughes & Kettner Cream Machine Tube Preamp |
| 5 | `amp` | **Low-Voltage Tube Pre** | `GxBoobTube` | Low-Voltage Tube Saturation Preamp |
| 6 | `amp` | **Marshall 1959 Plexi** | `GxPlexi` | Marshall 1959 Super Lead Plexi Tube Amp |
| 7 | `amp` | **Marshall JCM800 2203** | `GxJcm800Pre` | Marshall JCM800 2203 High-Gain Tube Preamp |
| 8 | `amp` | **Mesa Studio Preamp** | `GxStudioPre` | Mesa/Boogie Studio Preamp (12AX7) |
| 9 | `amp` | **Modern Metal Amp** | `GxMetalAmp` | High-Gain American Metal Tube Amplifier |
| 10 | `amp` | **Multi-Channel Tube Amp** | `GxAmpX` | Multi-Channel Tube Guitar Amplifier (Guitarix) |
| 11 | `amp` | **MXR Micro Amp** | `GxMicroAmp` | MXR Micro Amp Clean Preamp Booster |
| 12 | `cab` | **Bass 1x15 Cab** | `GxCabBass15` | 1x15 Bass Speaker Cabinet |
| 13 | `cab` | **Fender Bassman 4x10** | `GxCabBassman` | Fender 4x10 Bassman Vintage Cabinet |
| 14 | `cab` | **Fender Twin 2x12** | `GxCabTwin` | Fender Twin Reverb 2x12 Open-Back Cabinet |
| 15 | `cab` | **Marshall 1960A 4x12** | `GxCabMarshall` | Marshall 1960A 4x12 Celestion Cabinet |
| 16 | `cab` | **Mesa Rectifier 4x12** | `GxCabMesa` | Mesa/Boogie Rectifier 4x12 V30 Cabinet |
| 17 | `cab` | **Modern 4x12 Cab** | `GxCabHighGain` | Closed-Back 4x12 High-Gain Metal Cabinet |
| 18 | `cab` | **Vox AC30 2x12 Cab** | `GxCabAC30` | Vox AC30 2x12 Alnico Blue Open-Back Cabinet |
| 19 | `drive` | **5-Band Distortion** | `GxMultiBandDist` | 5-Band Multiband Precision Distortion |
| 20 | `drive` | **AnalogMan Sun Face** | `GxSunFace` | AnalogMan Sun Face Germanium Fuzz |
| 21 | `drive` | **Boss DS-1 Distortion** | `dm-DS1` | Boss DS-1 Classic Orange Distortion |
| 22 | `drive` | **Boss SD-1 Overdrive** | `dm-SD1` | Boss SD-1 Super Overdrive |
| 23 | `drive` | **Club Vintage Drive** | `GxClubDrive` | British Mid-Focused Vintage Overdrive |
| 24 | `drive` | **Gated Bias Fuzz** | `dm-Fuzz` | Adjustable-Bias Classic Gated Fuzz |
| 25 | `drive` | **Ibanez TS9 Screamer** | `dm-TubeScreamer` | Ibanez TS9 / TS808 Tube Screamer |
| 26 | `drive` | **Liquid Lead Drive** | `GxLiquidDrive` | Smooth High-Sustain Lead Overdrive |
| 27 | `drive` | **Lovepedal Eternity** | `GxEternity` | Lovepedal Eternity Glassy Overdrive |
| 28 | `drive` | **Maestro FZ-1B Fuzz** | `GxFz1b` | Maestro FZ-1B Vintage Fuzz-Tone |
| 29 | `drive` | **Maestro FZ-1S Fuzz** | `GxFz1s` | Maestro FZ-1S Super Fuzz-Tone |
| 30 | `drive` | **Marshall Shredmaster** | `dm-Shredmaster` | Marshall Shredmaster High-Gain Distortion |
| 31 | `drive` | **ProCo RAT** | `dm-Rat` | ProCo RAT Classic Op-Amp Distortion |
| 32 | `drive` | **Shaka Tube Drive** | `GxShakaTube` | Tight Mid-High Tube Overdrive Pedal |
| 33 | `drive` | **Silicon Fuzz Face** | `GxAxisFace` | Dallas Arbiter Silicon Fuzz Face |
| 34 | `drive` | **Soft Tube Distortion** | `GxTubeDist` | Natural Preamp Tube Saturation |
| 35 | `drive` | **Tone-Stack Tube Drive** | `ZamTube` | 3-Band Tone Stack Tube Saturator (ZamTube) |
| 36 | `drive` | **Treble/Bass Booster** | `GxBooster` | Dual-Band Clean Treble & Bass Booster |
| 37 | `drive` | **ValveCaster Tube OD** | `GxValveCaster` | 12AU7 Low-Voltage DIY Tube Overdrive |
| 38 | `eq_filter` | **2-Band Parametric EQ** | `ZamEQ2` | 2-Band Hardware Parametric & Shelf EQ (ZamEQ2) |
| 39 | `mod_pitch` | **Analog Octaver** | `dm-Octaver` | Classic Sub/Up Analog Octave Pedal |
| 40 | `delay` | **Granular Pitch Delay** | `dm-GrainDelay` | Granular Reverse Pitch Ambient Delay (Microcosm) |
| 41 | `delay` | **Roland RE-201 Space Echo** | `dm-SpaceEcho` | Roland RE-201 Vintage Tape Echo |
| 42 | `reverb` | **Reverse Mod Reverb** | `dm-Reverb` | Shoegaze Reverse & Modulated Space Reverb |
