# RigBot Gear Hardware Prototype Catalog

Complete verified mapping between RigBot's Psycho-Card v3.2 LV2 gear library (native MOD LV2 + official GxPlugins.lv2 win64 + MOD Community AIDA-X & GPL-3.0 NAM classic amps) and original hardware prototypes.

- **Curated Essentials Pack (`curated`)**: **62 gears** (34 classic guitar/bass amps + 28 iconic pedals/cabs/FX across **40 `.lv2` bundles** + 24 neural captures — recommended default)
- **Extended MOD Desktop Pack (`full` adds)**: **+46 gears** (total **108 Windows gears** across **78 `.lv2` bundles**)
- **Linux-Only Cards (not built on Windows)**: **37 cards** (retained in training/card index only)
- **Pluggable Storage Location**: `%APPDATA%\PedaLM\lv2\` (stored alongside `user_gear_pool.json`, `presets.json`, `settings.json`, and `config.json`; auto-discovered at launch)

## 1. Curated Essentials Pack (62 Iconic Hardware Clones & Classic Amps)

| # | Slot | Display Name (Hardware Prototype) | Internal ID | Original Hardware / Circuit | Windows LV2 Bundle |
|---:|---|---|---|---|---|
| 1 | `amp` | **Ampeg SVT** | `GxSVT` | Ampeg SVT Tube Bass Preamp | `gx_ampegsvt.lv2` |
| 2 | `amp` | **Class-A Valve Amp** | `GxEpic` | High-Gain Class-A Valve Guitar Amplifier (Guitarix) | `gx_epic.lv2` |
| 3 | `amp` | **Darkglass AO900 Bass** | `AidaBassDarkglass` | Darkglass Alpha-Omega 900 Bass Preamp Light Drive (AIDA-X) | `rt-neural-generic.lv2` + `AidaBassDarkglass.json` |
| 4 | `amp` | **Dumble ODS** | `AidaDumbleODS` | Dumble Overdrive Special Medium Gain (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaDumbleODS.json` |
| 5 | `amp` | **Fender '68 Twin Reverb** | `AidaFenderTwin` | Fender '68 Custom Twin Reverb (Vintage Channel, AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderTwin.json` |
| 6 | `amp` | **Fender Blues Deluxe** | `AidaFenderDeluxe` | Fender Blues Deluxe Reissue PR246 (AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderDeluxe.json` |
| 7 | `amp` | **Fender Blues Junior** | `GxBlueAmp` | Fender Blues Junior Style Tube Amp | `gx_blueamp.lv2` |
| 8 | `amp` | **Fender Princeton Reverb** | `AidaFenderPrinceton` | Fender Princeton Reverb Tube Combo (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderPrinceton.json` |
| 9 | `amp` | **Fender Tweed Champ 5F1** | `AidaFenderChamp` | Fender 5F1 Tweed Champ Single-Ended Tube Amp (AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderChamp.json` |
| 10 | `amp` | **Fender Twin Vibrato [NAM]** | `NamFenderTwin` | Fender Twin Reverb Vibrato Bright Channel DI Capture (GPL-3.0 NAM) | `neural_amp_modeler.lv2` + `NamFenderTwin.nam` |
| 11 | `amp` | **Friedman Dirty Shirley [NAM]** | `NamFriedmanDirtyShirley` | Friedman Dirty Shirley Hot-Rodded JTM45/Plexi Capture (GPL-3.0 NAM) | `neural_amp_modeler.lv2` + `NamFriedmanDirtyShirley.nam` |
| 12 | `amp` | **GK 700RB-II Bass** | `AidaBassGK700` | Gallien-Krueger 700RB-II Bass Amp Direct Out (AIDA-X) | `rt-neural-generic.lv2` + `AidaBassGK700.json` |
| 13 | `amp` | **H&K Cream Machine** | `GxCreamMachine` | Hughes & Kettner Cream Machine Tube Preamp | `gx_CreamMachine.lv2` |
| 14 | `amp` | **Hiwatt DR504** | `AidaHiwattDR504` | 1975 Hiwatt DR504 Custom 50 Tube Amp (AIDA-X) | `rt-neural-generic.lv2` + `AidaHiwattDR504.json` |
| 15 | `amp` | **Marshall 1959 Plexi** | `GxPlexi` | Marshall 1959 Super Lead Plexi Tube Amp | `gx_plexi.lv2` |
| 16 | `amp` | **Marshall JCM2000 [NAM]** | `NamMarshallJCM2000` | Marshall JCM2000 DSL Crunch Tube Amp DI Capture (GPL-3.0 NAM) | `neural_amp_modeler.lv2` + `NamMarshallJCM2000.nam` |
| 17 | `amp` | **Marshall JCM900** | `AidaMarshallJCM900` | Marshall JCM900 High Gain Dual Reverb Preamp (AIDA-X) | `rt-neural-generic.lv2` + `AidaMarshallJCM900.json` |
| 18 | `amp` | **Marshall JMP 1959** | `AidaMarshallJMP` | Marshall JMP Low-Sensitivity Tube Amp (ESR 0.003, AIDA-X) | `rt-neural-generic.lv2` + `AidaMarshallJMP.json` |
| 19 | `amp` | **Marshall JVM 410H** | `AidaMarshallJVM` | Marshall JVM 410H Tube Head OD1 Channel (AIDA-X) | `rt-neural-generic.lv2` + `AidaMarshallJVM.json` |
| 20 | `amp` | **Matchless DC30** | `AidaMatchlessDC30` | Matchless DC30 Ch1 Boutique Class-A EL84 Combo (All-in-One, AIDA-X) | `rt-neural-generic.lv2` + `AidaMatchlessDC30.json` |
| 21 | `amp` | **Matchless Hot Box** | `GxHotBox` | Matchless Hot Box (Class-A 12AX7 Tube Preamp) | `gx_hotbox.lv2` |
| 22 | `amp` | **Mesa Bottle Rocket** | `GxBottleRocket` | Mesa/Boogie V-Twin / Bottle Rocket Tube Preamp | `gx_bottlerocket.lv2` |
| 23 | `amp` | **Mesa Dual Rectifier** | `AidaMesaDualRec` | Mesa/Boogie Dual Rectifier Modern High-Gain Red (AIDA-X) | `rt-neural-generic.lv2` + `AidaMesaDualRec.json` |
| 24 | `amp` | **Mesa Mark II-B/C+** | `AidaMesaMarkIIC` | Mesa/Boogie Mark II High-Gain Lead Tube Amp (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaMesaMarkIIC.json` |
| 25 | `amp` | **Orange Rockerverb 50** | `AidaOrangeRockerverb` | Orange Rockerverb 50 MK II Dirty Channel (AIDA-X) | `rt-neural-generic.lv2` + `AidaOrangeRockerverb.json` |
| 26 | `amp` | **Peavey 5150 Block [NAM]** | `Nam5150BlockLetter` | 1992 Peavey 5150 Block Letter Tube Amp DI Capture (GPL-3.0 NAM) | `neural_amp_modeler.lv2` + `Nam5150BlockLetter.nam` |
| 27 | `amp` | **Peavey 6505+ / 5150** | `AidaEVH5150` | Peavey 6505+ / EVH 5150 Red High-Gain Direct Out (GPL-3.0 GuitarML / AIDA-X) | `rt-neural-generic.lv2` + `AidaEVH5150.json` |
| 28 | `amp` | **Polytone Mini Brute** | `AidaPolytoneJazz` | Polytone Mini Brute Classic Solid-State Jazz Preamp (AIDA-X) | `rt-neural-generic.lv2` + `AidaPolytoneJazz.json` |
| 29 | `amp` | **Rickenbacker M-16** | `GxSupersonic` | Rickenbacker M-16 Supersonic (1960s Tube Amp) | `gx_supersonic.lv2` |
| 30 | `amp` | **Soldano SLO-100** | `AidaSoldanoSLO` | Soldano SLO-100 Super Lead Overdrive (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaSoldanoSLO.json` |
| 31 | `amp` | **Vox AC15 Top Boost [NAM]** | `NamVoxAC15` | Vox AC15 Top Boost Tube Amp DI Capture (GPL-3.0 NAM) | `neural_amp_modeler.lv2` + `NamVoxAC15.nam` |
| 32 | `amp` | **Vox AC30 Top Boost** | `AidaVoxAC30` | Vox AC30 Top Boost Class-A EL84 Combo (All-in-One, AIDA-X) | `rt-neural-generic.lv2` + `AidaVoxAC30.json` |
| 33 | `amp` | **Vox MkII Conqueror** | `GxVMK2` | Vox MkII Conqueror Preamp (1960s British) | `gx_vmk2d.lv2` |
| 34 | `amp` | **Vox Venue Bass 100** | `GxVBassPreAmp` | 1984 Vox Venue Bass 100 Preamp | `gx_voxbass.lv2` |
| 35 | `cab` | **UltraCab 4x12** | `GxUltraCab` | Non-Linear Guitar Cabinet Simulator (Guitarix) | `gx_ultracab.lv2` |
| 36 | `drive` | **BK 911 Tube Driver** | `GxTubeDriver` | BK Butler 911 12AX7 Tube Driver | `gx_bajatubedriver.lv2` |
| 37 | `drive` | **Boss MT-2 Metal Zone** | `MetalTone` | Boss MT-2 Metal Zone High-Gain Distortion | `MetalTone.lv2` |
| 38 | `drive` | **Boss SD-2 Lead** | `GxSD2Lead` | Boss SD-2 Dual Overdrive (Lead Channel) | `gx_sd2lead.lv2` |
| 39 | `drive` | **EHX Big Muff Pi** | `OpenBigMuff` | Electro-Harmonix Big Muff Pi Fuzz | `mod-bigmuff.lv2` |
| 40 | `drive` | **Fulltone OCD** | `SchrammelOJD` | Fulltone OCD MOSFET Overdrive | `OJD.lv2` |
| 41 | `drive` | **Horizon Precision Drive** | `CollisionDrive` | Horizon Devices Precision Drive (Modern Metal OD) | `CollisionDrive.lv2` |
| 42 | `drive` | **Klon Centaur** | `ChowCentaur` | Klon Centaur Transparent Overdrive | `ChowCentaur.lv2` |
| 43 | `drive` | **Marshall Guv'nor** | `GxGuvnor` | Marshall Guv'nor British Overdrive/Distortion | `gx_guvnor.lv2` |
| 44 | `drive` | **Univox Super-Fuzz** | `GxSuperFuzz` | Univox Super-Fuzz Vintage Octave Fuzz | `gx_sfp.lv2` |
| 45 | `drive` | **Vemuram Jan Ray** | `GxTimRay` | Vemuram Jan Ray / Paul Cochrane Timmy Overdrive | `gx_timray.lv2` |
| 46 | `comp` | **Studio Compressor** | `ZamComp` | Hardware-Style Mono Studio Compressor (ZamComp) | `ZamComp.lv2` |
| 47 | `gate` | **Noise Gate** | `abGate` | Fast Hard-Cut Guitar Noise Gate (abGate) | `abGate.lv2` |
| 48 | `eq_filter` | **Mu-Tron Auto-Wah** | `GxQuack` | Envelope-Controlled Auto-Wah Pedal (GxQuack) | `gx_quack.lv2` |
| 49 | `eq_filter` | **Studio 4-Band EQ** | `X42EqMono` | 4-Band Parametric Studio EQ + HPF/LPF (x42-eq) | `fil4.lv2` |
| 50 | `mod_pitch` | **Boss SG-1 Slow Gear** | `GxSlowGear` | Boss SG-1 Slow Gear Auto-Swell Volume Pedal | `gx_slowgear.lv2` |
| 51 | `mod_pitch` | **DigiTech Drop** | `Drop` | Polyphonic Down-Tuner (-12 Semitones) | `mod-drop.lv2` |
| 52 | `mod_pitch` | **DigiTech Whammy** | `SuperWhammy` | DigiTech Whammy Pitch-Shifter (-12/+24 Semitones) | `mod-superwhammy.lv2` |
| 53 | `mod_pitch` | **Stereo Chorus/Flanger** | `TapChorusFlanger` | Classic Stereo Chorus & Flanger (CE-1 Style) | `tap-chorusflanger.lv2` |
| 54 | `mod_pitch` | **Vintage Amp Tremolo** | `TapTremolo` | Classic 1940s Tube-Amp Amplitude Tremolo | `tap-tremolo.lv2` |
| 55 | `mod_pitch` | **Vintage Phaser** | `CapsPhaserII` | Multi-Stage Analog Phaser (Small Stone / Phase 90) | `mod-caps-PhaserII.lv2` |
| 56 | `delay` | **Analog BBD Delay** | `Modulay` | Modulated Analog Delay (Memory Man Style) | `Modulay.lv2` |
| 57 | `delay` | **Stereo Ping-Pong Delay** | `TapStereoEcho` | Dual Stereo / Haas Ping-Pong Echo | `tap-echo.lv2` |
| 58 | `delay` | **Tempo Digital Delay** | `BollieDelay` | Tempo-Synced Filtered Stereo Digital Delay | `bolliedelay.lv2` |
| 59 | `reverb` | **Concert Hall Reverb** | `DragonflyHall` | Lush Concert Hall Reverb (Dragonfly) | `DragonflyHallReverb.lv2` |
| 60 | `reverb` | **Shimmer Reverb** | `Shiroverb` | Octave Pitch-Shifted Shimmer Ambient Reverb | `Shiroverb.lv2` |
| 61 | `reverb` | **Studio Plate Reverb** | `DragonflyPlate` | Bright Metallic Plate Reverb (Dragonfly) | `DragonflyPlateReverb.lv2` |
| 62 | `reverb` | **Studio Room Reverb** | `DragonflyRoom` | Natural Studio Room Reverb (Dragonfly) | `DragonflyRoomReverb.lv2` |

## 2. Extended MOD Desktop Pack (+46 Additional Windows LV2 Effects)

| # | Slot | Display Name | Internal ID | Original Hardware / Circuit | Windows LV2 Bundle |
|---:|---|---|---|---|---|
| 1 | `amp` | **Low-Voltage Tube Pre** | `GxBoobTube` | Low-Voltage Tube Saturation Preamp | `gx_boobtube.lv2` |
| 2 | `amp` | **MXR Micro Amp** | `GxMicroAmp` | MXR Micro Amp Clean Preamp Booster | `gx_MicroAmp.lv2` |
| 3 | `amp` | **Univox U-720K** | `GxUVox720k` | Univox U-720K Solid-State Amp | `gx_uvox.lv2` |
| 4 | `drive` | **Analog Saturator** | `GxSaturator` | Warm Analog Harmonic Saturator | `gx_saturate.lv2` |
| 5 | `drive` | **Bitcrusher Mangler** | `paranoia` | Digital Bitcrusher / Aliasing Mangler (Paranoia) | `paranoia.lv2` |
| 6 | `drive` | **Devi Ever Fuzz Master** | `GxVintageFuzz` | Devi Ever Vintage Fuzz Master | `gx_vfm.lv2` |
| 7 | `drive` | **Devi Ever Hyperion** | `GxHyperion` | Devi Ever Hyperion Bass/Wall Fuzz | `gx_hyperion.lv2` |
| 8 | `drive` | **FatFrog High-Gain** | `FatFrog` | Hybrid Multi-Stage High-Gain Amplifier Pedal | `FatFrog.lv2` |
| 9 | `drive` | **Foxx Tone Machine** | `GxToneMachine` | Foxx Tone Machine Vintage Octave Fuzz | `gx_tonemachine.lv2` |
| 10 | `drive` | **Freakclip Filter** | `Freakclip` | Experimental Clipped Waveshaper Filter | `Freakclip.lv2` |
| 11 | `drive` | **Knight Fuzz KG-389** | `GxKnightFuzz` | 1960s Knight Fuzz KG-389 Vintage DIY Fuzz | `gx_KnightFuzz.lv2` |
| 12 | `drive` | **Prefreak Lo-Fi** | `Prefreak` | Blurry Lo-Fi Pre-Delay Distortion (Freak Pair) | `Prefreak.lv2` |
| 13 | `drive` | **Tube Tape Warmth** | `TapTubewarmth` | Triode Tube & Analog Tape Harmonic Warmer | `tap-tubewarmth.lv2` |
| 14 | `drive` | **Voodoo Lab SuperFuzz** | `GxVoodooFuzz` | Voodoo Lab SuperFuzz (Bosstone/ToneMachine) | `gx_voodoo.lv2` |
| 15 | `drive` | **Vox Suppa ToneBender** | `GxToneBender` | Vox Suppa ToneBender MkIII British Fuzz | `gx_vstb.lv2` |
| 16 | `drive` | **Vox Tone Bender** | `GxVoxTonebender` | Vox Tone Bender Vintage British Fuzz | `gx_voxtb.lv2` |
| 17 | `comp` | **Invada Compressor** | `InvadaCompMono` | Relaxed Mono Studio RMS/Peak Compressor | `invada.lv2` |
| 18 | `eq_filter` | **4-Band Guitar EQ** | `Kuiza` | 4-Band Musical Guitar Equalizer (OpenAV Kuiza) | `artyfx.lv2` |
| 19 | `eq_filter` | **Auto-Wah Filter** | `AutoWah` | Resonant Envelope Low-Pass Auto-Wah (Fomp) | `fomp.lv2` |
| 20 | `eq_filter` | **Band-Pass Filter** | `BandPassFilter` | Precision Telephone/Radio Band-Pass Filter | `mod-bpf.lv2` |
| 21 | `eq_filter` | **DJ Sweep Filter** | `Filta` | Single-Knob Highpass/Lowpass DJ Filter (OpenAV) | `artyfx.lv2` |
| 22 | `eq_filter` | **Dynamic Auto-Filter** | `CapsAutoFilter` | Envelope & Fractal-LFO Dynamic Filter (CAPS) | `mod-caps-AutoFilter.lv2` |
| 23 | `eq_filter` | **High-Pass Filter** | `HighPassFilter` | Precision Low-Cut High-Pass Filter | `mod-hpf.lv2` |
| 24 | `eq_filter` | **Low-Pass Filter** | `LowPassFilter` | Precision High-Cut Low-Pass Filter | `mod-lpf.lv2` |
| 25 | `eq_filter` | **Sonic Exciter** | `CapsSpice` | High/Low Harmonic Exciter (BBE Sonic Maximizer Style) | `mod-caps-Spice.lv2` |
| 26 | `mod_pitch` | **2-Voice Harmonizer** | `Harmonizer2` | Intelligent Diatonic 2-Voice Pitch Harmonizer | `mod-harmonizer2.lv2` |
| 27 | `mod_pitch` | **ADT Stereo Doubler** | `TapDoubler` | Automatic Double-Tracking Stereo Thickener | `tap-doubler.lv2` |
| 28 | `mod_pitch` | **Auto Ping-Pong Pan** | `PingPongPan` | Stereo Auto-Panner | `PingPongPan.lv2` |
| 29 | `mod_pitch` | **Classic Phaser** | `CsPhaser1` | Multi-Stage Analog Phaser (Fomp) | `fomp.lv2` |
| 30 | `mod_pitch` | **Digital Capo** | `Capo` | Polyphonic Up-Tuner (+12 Semitones) | `mod-capo.lv2` |
| 31 | `mod_pitch` | **Dual-LFO Chorus** | `CsChorus1` | Subtle Dual-LFO Stereo Chorus (Fomp) | `fomp.lv2` |
| 32 | `mod_pitch` | **MicroPitch Detune** | `MdaDetune` | Stereo Micro-Detune Thickener (Eventide Style) | `mod-mda-Detune.lv2` |
| 33 | `mod_pitch` | **Stereo Image Wider** | `CapsWider` | Complementary-Filter Stereo Image Widener (CAPS) | `mod-caps-Wider.lv2` |
| 34 | `mod_pitch` | **Stereo Phaser** | `InvadaPhaserStereo` | Wide Stereo Modulation Phaser (Invada) | `invada.lv2` |
| 35 | `mod_pitch` | **Tri-Chorus** | `TripleChorus` | 3-Voice Lush Stereo Analog Tri-Chorus (Fomp) | `fomp.lv2` |
| 36 | `delay` | **Glitch Stutter Delay** | `avocado` | Random Slice Glitch Stutter Effect (Avocado) | `avocado.lv2` |
| 37 | `delay` | **Lo-Fi Munge Delay** | `InvadaDelaySum` | Modulated Saturated Dual-Sum Delay (Invada) | `invada.lv2` |
| 38 | `delay` | **Reverse Slicer Delay** | `TapReflector` | Psychedelic Reverse Audio Slicer (TAP Reflector) | `tap-reflector.lv2` |
| 39 | `delay` | **Rhythmic Filter Delay** | `CapsScape` | Modulated Dotted-Rhythm Stereo Delay (CAPS Scape) | `mod-caps-Scape.lv2` |
| 40 | `delay` | **Tape Pitch Delay** | `floaty` | Variable-Speed Warped Tape Pitch Delay (Floaty) | `floaty.lv2` |
| 41 | `reverb` | **Dattorro Hall Reverb** | `MVerb` | Dattorro Figure-of-Eight Smooth Studio Reverb | `MVerb.lv2` |
| 42 | `reverb` | **Early Reflections** | `DragonflyER` | Moorer Natural Early Reflections Room (Dragonfly) | `DragonflyEarlyReflections.lv2` |
| 43 | `reverb` | **EMT-140 Plate Reverb** | `CapsPlateX2` | Classic Dual Stereo Plate Reverb (CAPS PlateX2) | `mod-caps-PlateX2.lv2` |
| 44 | `reverb` | **G-Reverb Concert Hall** | `reverb` | Split-Band Stereo Concert Hall Reverb (Fomp) | `fomp.lv2` |
| 45 | `reverb` | **Modulated Tail Reverb** | `Freaktail` | Experimental Modulated Ambient Tail (Freak Pair) | `Freaktail.lv2` |
| 46 | `reverb` | **Simple Room Reverb** | `Roomy` | 3-Knob Compact Room Reverb (OpenAV Roomy) | `artyfx.lv2` |

## 3. Linux-Only Psycho-Card v3.2 Entries (37 Cards — Not Bundled on Windows)

| # | Slot | Display Name (Hardware Prototype) | Internal ID | Original Hardware / Circuit |
|---:|---|---|---|---|
| 1 | `amp` | **Alembic F-2B** | `GxAlembic` | Alembic F-2B Tube Bass Preamp |
| 2 | `amp` | **Fender Tweed Champ** | `GxRedeyeChump` | Fender Tweed Champ Single-Ended Tube Amp |
| 3 | `amp` | **Marshall JCM800 2203** | `GxJcm800Pre` | Marshall JCM800 2203 High-Gain Tube Preamp |
| 4 | `amp` | **Mesa Studio Preamp** | `GxStudioPre` | Mesa/Boogie Studio Preamp (12AX7) |
| 5 | `amp` | **Modern Metal Amp** | `GxMetalAmp` | High-Gain American Metal Tube Amplifier |
| 6 | `amp` | **Multi-Channel Tube Amp** | `GxAmpX` | Multi-Channel Tube Guitar Amplifier (Guitarix) |
| 7 | `cab` | **Bass 1x15 Cab** | `GxCabBass15` | 1x15 Bass Speaker Cabinet |
| 8 | `cab` | **Fender Bassman 4x10** | `GxCabBassman` | Fender 4x10 Bassman Vintage Cabinet |
| 9 | `cab` | **Fender Twin 2x12** | `GxCabTwin` | Fender Twin Reverb 2x12 Open-Back Cabinet |
| 10 | `cab` | **Marshall 1960A 4x12** | `GxCabMarshall` | Marshall 1960A 4x12 Celestion Cabinet |
| 11 | `cab` | **Mesa Rectifier 4x12** | `GxCabMesa` | Mesa/Boogie Rectifier 4x12 V30 Cabinet |
| 12 | `cab` | **Modern 4x12 Cab** | `GxCabHighGain` | Closed-Back 4x12 High-Gain Metal Cabinet |
| 13 | `cab` | **Vox AC30 2x12 Cab** | `GxCabAC30` | Vox AC30 2x12 Alnico Blue Open-Back Cabinet |
| 14 | `drive` | **5-Band Distortion** | `GxMultiBandDist` | 5-Band Multiband Precision Distortion |
| 15 | `drive` | **AnalogMan Sun Face** | `GxSunFace` | AnalogMan Sun Face Germanium Fuzz |
| 16 | `drive` | **Boss DS-1 Distortion** | `dm-DS1` | Boss DS-1 Classic Orange Distortion |
| 17 | `drive` | **Boss SD-1 Overdrive** | `dm-SD1` | Boss SD-1 Super Overdrive |
| 18 | `drive` | **Club Vintage Drive** | `GxClubDrive` | British Mid-Focused Vintage Overdrive |
| 19 | `drive` | **Gated Bias Fuzz** | `dm-Fuzz` | Adjustable-Bias Classic Gated Fuzz |
| 20 | `drive` | **Ibanez TS9 Screamer** | `dm-TubeScreamer` | Ibanez TS9 / TS808 Tube Screamer |
| 21 | `drive` | **Liquid Lead Drive** | `GxLiquidDrive` | Smooth High-Sustain Lead Overdrive |
| 22 | `drive` | **Lovepedal Eternity** | `GxEternity` | Lovepedal Eternity Glassy Overdrive |
| 23 | `drive` | **Maestro FZ-1B Fuzz** | `GxFz1b` | Maestro FZ-1B Vintage Fuzz-Tone |
| 24 | `drive` | **Maestro FZ-1S Fuzz** | `GxFz1s` | Maestro FZ-1S Super Fuzz-Tone |
| 25 | `drive` | **Marshall Shredmaster** | `dm-Shredmaster` | Marshall Shredmaster High-Gain Distortion |
| 26 | `drive` | **ProCo RAT** | `dm-Rat` | ProCo RAT Classic Op-Amp Distortion |
| 27 | `drive` | **Shaka Tube Drive** | `GxShakaTube` | Tight Mid-High Tube Overdrive Pedal |
| 28 | `drive` | **Silicon Fuzz Face** | `GxAxisFace` | Dallas Arbiter Silicon Fuzz Face |
| 29 | `drive` | **Soft Tube Distortion** | `GxTubeDist` | Natural Preamp Tube Saturation |
| 30 | `drive` | **Tone-Stack Tube Drive** | `ZamTube` | 3-Band Tone Stack Tube Saturator (ZamTube) |
| 31 | `drive` | **Treble/Bass Booster** | `GxBooster` | Dual-Band Clean Treble & Bass Booster |
| 32 | `drive` | **ValveCaster Tube OD** | `GxValveCaster` | 12AU7 Low-Voltage DIY Tube Overdrive |
| 33 | `eq_filter` | **2-Band Parametric EQ** | `ZamEQ2` | 2-Band Hardware Parametric & Shelf EQ (ZamEQ2) |
| 34 | `mod_pitch` | **Analog Octaver** | `dm-Octaver` | Classic Sub/Up Analog Octave Pedal |
| 35 | `delay` | **Granular Pitch Delay** | `dm-GrainDelay` | Granular Reverse Pitch Ambient Delay (Microcosm) |
| 36 | `delay` | **Roland RE-201 Space Echo** | `dm-SpaceEcho` | Roland RE-201 Vintage Tape Echo |
| 37 | `reverb` | **Reverse Mod Reverb** | `dm-Reverb` | Shoegaze Reverse & Modulated Space Reverb |
