# RigBot Gear Hardware Prototype Catalog

Complete verified mapping between RigBot's Psycho-Card v3.2 LV2 gear library (native MOD LV2 + official GxPlugins.lv2 / davemollen `dm-*` / Zam Win64 + cross-compiled Guitarix core headless Win64 + MOD Community tunable AIDA-X classic amps) and original hardware prototypes. **158 / 158 gears ship with authentic front-facing transparent PNG hardware artwork (35 bespoke studio cutouts + 123 official MODGUI skins).**

- **Curated Essentials Pack (`curated`)**: **62 iconic gears** (19 classic guitar/bass amps + 7 dedicated cabinets + 36 iconic pedals/FX across **40 `.lv2` bundles** — recommended default)
- **Extended MOD Desktop Pack (`full` adds)**: **+96 gears** (total **158 / 158 Windows gears** across **122 `.lv2` bundles** — **0 Linux-only gaps!**)
- **Pluggable Storage Location**: `%APPDATA%\PedaLM\lv2\` (stored alongside `user_gear_pool.json`, `presets.json`, `settings.json`, and `config.json`; auto-discovered at launch)

## 1. Curated Essentials Pack (62 Iconic Hardware Clones, Classic Amps & Cabinets)

| # | Slot | Display Name (Hardware Prototype) | Internal ID | Original Hardware / Circuit | Windows LV2 Bundle |
|---:|---|---|---|---|---|
| 1 | `amp` | **Ampeg SVT** | `GxSVT` | Ampeg SVT Tube Bass Preamp | `gx_ampegsvt.lv2` |
| 2 | `amp` | **Bogner Ecstasy Blue** | `AidaBognerEcstasy` | Bogner Ecstasy 101B Blue Channel Boutique Tube Head (Parametric AIDA-X) | `rt-neural-generic.lv2` + `AidaBognerEcstasy.json` |
| 3 | `amp` | **Darkglass Alpha-Omega 900** | `AidaBassDarkglass` | Darkglass Alpha-Omega 900 Bass Preamp Light Drive (AIDA-X) | `rt-neural-generic.lv2` + `AidaBassDarkglass.json` |
| 4 | `amp` | **Dumble Overdrive Special** | `AidaDumbleODS` | Dumble Overdrive Special Medium Gain (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaDumbleODS.json` |
| 5 | `amp` | **Fender '68 Custom Twin Reverb** | `AidaFenderTwin` | Fender '68 Custom Twin Reverb (Vintage Channel, AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderTwin.json` |
| 6 | `amp` | **Fender Blues Deluxe Reissue** | `AidaFenderDeluxe` | Fender Blues Deluxe Reissue PR246 (AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderDeluxe.json` |
| 7 | `amp` | **Fender Princeton Reverb** | `AidaFenderPrinceton` | Fender Princeton Reverb Tube Combo (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderPrinceton.json` |
| 8 | `amp` | **Friedman Small Box 50** | `AidaFriedmanSmallBox` | Friedman Small Box 50 Hot-Rodded British Plexi Tube Head (Parametric AIDA-X) | `rt-neural-generic.lv2` + `AidaFriedmanSmallBox.json` |
| 9 | `amp` | **Gallien-Krueger 700RB-II** | `AidaBassGK700` | Gallien-Krueger 700RB-II Bass Amp Direct Out (AIDA-X) | `rt-neural-generic.lv2` + `AidaBassGK700.json` |
| 10 | `amp` | **Hiwatt DR504 Custom 50** | `AidaHiwattDR504` | 1975 Hiwatt DR504 Custom 50 Tube Amp (AIDA-X) | `rt-neural-generic.lv2` + `AidaHiwattDR504.json` |
| 11 | `amp` | **Marshall JCM800 2203** | `GxJcm800Pre` | Marshall JCM800 2203 High-Gain Tube Preamp | `gx_jcm800pre.lv2` |
| 12 | `amp` | **Marshall JMP 1959** | `AidaMarshallJMP` | Marshall JMP Low-Sensitivity Tube Amp (ESR 0.003, AIDA-X) | `rt-neural-generic.lv2` + `AidaMarshallJMP.json` |
| 13 | `amp` | **Marshall JVM 410H** | `AidaMarshallJVM` | Marshall JVM 410H Tube Head OD1 Channel (AIDA-X) | `rt-neural-generic.lv2` + `AidaMarshallJVM.json` |
| 14 | `amp` | **Mesa/Boogie Dual Rectifier** | `AidaMesaDualRec` | Mesa/Boogie Dual Rectifier Modern High-Gain Red (AIDA-X) | `rt-neural-generic.lv2` + `AidaMesaDualRec.json` |
| 15 | `amp` | **Mesa/Boogie Mark IIC+** | `AidaMesaMarkIIC` | Mesa/Boogie Mark II High-Gain Lead Tube Amp (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaMesaMarkIIC.json` |
| 16 | `amp` | **Orange Rockerverb 50 MKII** | `AidaOrangeRockerverb` | Orange Rockerverb 50 MK II Dirty Channel (AIDA-X) | `rt-neural-generic.lv2` + `AidaOrangeRockerverb.json` |
| 17 | `amp` | **Peavey 6505+** | `AidaEVH5150` | Peavey 6505+ / EVH 5150 Red High-Gain Direct Out (GPL-3.0 GuitarML / AIDA-X) | `rt-neural-generic.lv2` + `AidaEVH5150.json` |
| 18 | `amp` | **Soldano SLO-100** | `AidaSoldanoSLO` | Soldano SLO-100 Super Lead Overdrive (MIT ToobAmp / AIDA-X) | `rt-neural-generic.lv2` + `AidaSoldanoSLO.json` |
| 19 | `amp` | **Vox AC30 Top Boost** | `AidaVoxAC30` | Vox AC30 Top Boost Class-A EL84 Combo (All-in-One, AIDA-X) | `rt-neural-generic.lv2` + `AidaVoxAC30.json` |
| 20 | `cab` | **Bass 1x15 Cab** | `GxCabBass15` | 1x15 Bass Speaker Cabinet | `gx_cabinet.lv2` |
| 21 | `cab` | **Fender Bassman 4x10** | `GxCabBassman` | Fender 4x10 Bassman Vintage Cabinet | `gx_cabinet.lv2` |
| 22 | `cab` | **Fender Twin 2x12** | `GxCabTwin` | Fender Twin Reverb 2x12 Open-Back Cabinet | `gx_cabinet.lv2` |
| 23 | `cab` | **Marshall 1960A 4x12** | `GxCabMarshall` | Marshall 1960A 4x12 Celestion Cabinet | `gx_cabinet.lv2` |
| 24 | `cab` | **Mesa Rectifier 4x12** | `GxCabMesa` | Mesa/Boogie Rectifier 4x12 V30 Cabinet | `gx_cabinet.lv2` |
| 25 | `cab` | **Modern 4x12 Cab** | `GxCabHighGain` | Closed-Back 4x12 High-Gain Metal Cabinet | `gx_cabinet.lv2` |
| 26 | `cab` | **Vox AC30 2x12 Cab** | `GxCabAC30` | Vox AC30 2x12 Alnico Blue Open-Back Cabinet | `gx_cabinet.lv2` |
| 27 | `comp` | **Classic Guitar Compressor** | `GxComp` | MXR Dyna Comp / Classic Guitar Sustain Compressor | `gx_compressor.lv2` |
| 28 | `comp` | **Studio Compressor** | `ZamComp` | Hardware-Style Mono Studio Compressor (ZamComp) | `ZamComp.lv2` |
| 29 | `gate` | **Noise Gate** | `abGate` | Fast Hard-Cut Guitar Noise Gate (abGate) | `abGate.lv2` |
| 30 | `drive` | **Boss DS-1 Distortion** | `dm-DS1` | Boss DS-1 Classic Orange Distortion | `dm-DS1.lv2` |
| 31 | `drive` | **Boss MT-2 Metal Zone** | `MetalTone` | Boss MT-2 Metal Zone High-Gain Distortion | `MetalTone.lv2` |
| 32 | `drive` | **Boss SD-1 Overdrive** | `dm-SD1` | Boss SD-1 Super Overdrive | `dm-SD1.lv2` |
| 33 | `drive` | **Dallas Rangemaster Booster** | `GxRangemaster` | Dallas Rangemaster Germanium Treble Booster | `gx_rangem.lv2` |
| 34 | `drive` | **DOD Overdrive Preamp 250** | `GxDOP250` | DOD Overdrive Preamp 250 Hard-Clipping Overdrive | `gx_DOP250.lv2` |
| 35 | `drive` | **Electro-Harmonix Big Muff Pi** | `OpenBigMuff` | Electro-Harmonix Big Muff Pi Fuzz | `mod-bigmuff.lv2` |
| 36 | `drive` | **Fulltone OCD** | `SchrammelOJD` | Fulltone OCD MOSFET Overdrive | `OJD.lv2` |
| 37 | `drive` | **Ibanez TS9 Screamer** | `dm-TubeScreamer` | Ibanez TS9 / TS808 Tube Screamer | `dm-TubeScreamer.lv2` |
| 38 | `drive` | **Klon Centaur** | `ChowCentaur` | Klon Centaur Transparent Overdrive | `ChowCentaur.lv2` |
| 39 | `drive` | **MXR Distortion+** | `GxMxrDist` | MXR Distortion+ Classic Germanium Hard-Clipping Distortion | `gx_mxrdist.lv2` |
| 40 | `drive` | **MXR Micro Amp** | `GxMicroAmp` | MXR Micro Amp Clean Preamp Booster | `gx_MicroAmp.lv2` |
| 41 | `drive` | **ProCo RAT** | `dm-Rat` | ProCo RAT Classic Op-Amp Distortion | `dm-Rat.lv2` |
| 42 | `drive` | **Silicon Fuzz Face** | `GxAxisFace` | Dallas Arbiter Silicon Fuzz Face | `gx_AxisFace.lv2` |
| 43 | `eq_filter` | **11-Band Graphic EQ** | `GxGraphicEQ` | Boss GE-7 / MXR 10-Band Style 11-Band Graphic Equalizer | `gx_graphiceq.lv2` |
| 44 | `eq_filter` | **CryBaby Switchless Wah** | `GxSwitchlessWah` | Dunlop CryBaby Switchless Analog Wah Pedal | `GxSwitchlessWah.lv2` |
| 45 | `eq_filter` | **Studio 4-Band EQ** | `X42EqMono` | 4-Band Parametric Studio EQ + HPF/LPF (x42-eq) | `fil4.lv2` |
| 46 | `mod_pitch` | **Analog Pitch Vibrato** | `dm-Vibrato` | Boss VB-2 Style True Pitch-Modulation Vibrato Pedal | `dm-Vibrato.lv2` |
| 47 | `mod_pitch` | **Analog Stereo Chorus** | `GxChorus` | Boss CE-2 / Roland Jazz Chorus Style Analog Stereo Chorus | `gx_chorus.lv2` |
| 48 | `mod_pitch` | **Boss OC-2 Analog Octaver** | `GxOC2` | Boss OC-2 Classic Analog Dual Sub-Octave Divider | `gx_oc_2.lv2` |
| 49 | `mod_pitch` | **Classic Analog Flanger** | `GxFlanger` | MXR Flanger / Boss BF-2 Classic Analog Flanger | `gx_flanger.lv2` |
| 50 | `mod_pitch` | **DigiTech Drop** | `Drop` | Polyphonic Down-Tuner (-12 Semitones) | `mod-drop.lv2` |
| 51 | `mod_pitch` | **DigiTech Whammy** | `SuperWhammy` | DigiTech Whammy Pitch-Shifter (-12/+24 Semitones) | `mod-superwhammy.lv2` |
| 52 | `mod_pitch` | **Leslie 122 Rotary Speaker** | `SetBfreeWhirl` | Leslie 122 / Fender Vibratone Rotating Speaker Cabinet | `b_whirl_mod.lv2` |
| 53 | `mod_pitch` | **Shin-Ei Uni-Vibe** | `GxVibe` | Shin-Ei Uni-Vibe Optical Photocells Chorus/Vibrato | `gx_vibe.lv2` |
| 54 | `mod_pitch` | **Vintage Amp Tremolo** | `TapTremolo` | Classic 1940s Tube-Amp Amplitude Tremolo | `tap-tremolo.lv2` |
| 55 | `mod_pitch` | **Vintage Phaser** | `CapsPhaserII` | Multi-Stage Analog Phaser (Small Stone / Phase 90) | `mod-caps-PhaserII.lv2` |
| 56 | `delay` | **Analog BBD Delay** | `Modulay` | Modulated Analog Delay (Memory Man Style) | `Modulay.lv2` |
| 57 | `delay` | **Roland RE-201 Space Echo** | `dm-SpaceEcho` | Roland RE-201 Vintage Tape Echo | `dm-SpaceEcho.lv2` |
| 58 | `delay` | **Tempo Digital Delay** | `BollieDelay` | Tempo-Synced Filtered Stereo Digital Delay | `bolliedelay.lv2` |
| 59 | `reverb` | **Concert Hall Reverb** | `DragonflyHall` | Lush Concert Hall Reverb (Dragonfly) | `DragonflyHallReverb.lv2` |
| 60 | `reverb` | **Fender '63 Spring Reverb** | `SpringReverb` | Fender '63 6G15 Accutronics 3-Spring Reverb Tank | `MOD-ConvolutionLoader.lv2` + `fender_63_spring.wav` |
| 61 | `reverb` | **Studio Plate Reverb** | `DragonflyPlate` | Bright Metallic Plate Reverb (Dragonfly) | `DragonflyPlateReverb.lv2` |
| 62 | `reverb` | **Studio Room Reverb** | `DragonflyRoom` | Natural Studio Room Reverb (Dragonfly) | `DragonflyRoomReverb.lv2` |

## 2. Extended Full Pack (+96 Additional Built-in Windows Gears)

| # | Slot | Display Name (Hardware Prototype) | Internal ID | Original Hardware / Circuit | Windows LV2 Bundle |
|---:|---|---|---|---|---|
| 1 | `amp` | **Alembic F-2B** | `GxAlembic` | Alembic F-2B Tube Bass Preamp | `gx_alembic.lv2` |
| 2 | `amp` | **Blackstar HT Club 40** | `AidaBlackstarHT40` | Blackstar HT Club 40 Boutique Clean Tube Combo (AIDA-X) | `rt-neural-generic.lv2` + `AidaBlackstarHT40.json` |
| 3 | `amp` | **Class-A Valve Amp** | `GxEpic` | High-Gain Class-A Valve Guitar Amplifier (Guitarix) | `gx_epic.lv2` |
| 4 | `amp` | **Fender 5F1 Tweed Champ** | `AidaFenderChamp` | Fender 5F1 Tweed Champ Single-Ended Tube Amp (AIDA-X) | `rt-neural-generic.lv2` + `AidaFenderChamp.json` |
| 5 | `amp` | **Fender Blues Junior** | `GxBlueAmp` | Fender Blues Junior Style Tube Amp | `gx_blueamp.lv2` |
| 6 | `amp` | **Fender Tweed Champ** | `GxRedeyeChump` | Fender Tweed Champ Single-Ended Tube Amp | `gx_redeye.lv2` |
| 7 | `amp` | **Hughes & Kettner Cream Machine** | `GxCreamMachine` | Hughes & Kettner Cream Machine Tube Preamp | `gx_CreamMachine.lv2` |
| 8 | `amp` | **Low-Voltage Tube Pre** | `GxBoobTube` | Low-Voltage Tube Saturation Preamp | `gx_boobtube.lv2` |
| 9 | `amp` | **Marshall 1959 Super Lead** | `GxPlexi` | Marshall 1959 Super Lead Plexi Tube Amp | `gx_plexi.lv2` |
| 10 | `amp` | **Marshall JCM900** | `AidaMarshallJCM900` | Marshall JCM900 High Gain Dual Reverb Preamp (AIDA-X) | `rt-neural-generic.lv2` + `AidaMarshallJCM900.json` |
| 11 | `amp` | **Matchless DC30** | `AidaMatchlessDC30` | Matchless DC30 Ch1 Boutique Class-A EL84 Combo (All-in-One, AIDA-X) | `rt-neural-generic.lv2` + `AidaMatchlessDC30.json` |
| 12 | `amp` | **Matchless Hot Box** | `GxHotBox` | Matchless Hot Box (Class-A 12AX7 Tube Preamp) | `gx_hotbox.lv2` |
| 13 | `amp` | **Mesa Studio Preamp** | `GxStudioPre` | Mesa/Boogie Studio Preamp (12AX7) | `gx_studiopre.lv2` |
| 14 | `amp` | **Mesa/Boogie Bottle Rocket** | `GxBottleRocket` | Mesa/Boogie V-Twin / Bottle Rocket Tube Preamp | `gx_bottlerocket.lv2` |
| 15 | `amp` | **Modern Metal Amp** | `GxMetalAmp` | High-Gain American Metal Tube Amplifier | `gxmetal_amp.lv2` |
| 16 | `amp` | **Multi-Channel Tube Amp** | `GxAmpX` | Multi-Channel Tube Guitar Amplifier (Guitarix) | `gx_amp.lv2` |
| 17 | `amp` | **Polytone Mini Brute** | `AidaPolytoneJazz` | Polytone Mini Brute Classic Solid-State Jazz Preamp (AIDA-X) | `rt-neural-generic.lv2` + `AidaPolytoneJazz.json` |
| 18 | `amp` | **Revv G4 High-Gain** | `AidaRevvG4` | Revv Generator G4 Red Channel Modern Metal Head (Parametric AIDA-X) | `rt-neural-generic.lv2` + `AidaRevvG4.json` |
| 19 | `amp` | **Rickenbacker M-16 Supersonic** | `GxSupersonic` | Rickenbacker M-16 Supersonic (1960s Tube Amp) | `gx_supersonic.lv2` |
| 20 | `amp` | **Univox U-720K** | `GxUVox720k` | Univox U-720K Solid-State Amp | `gx_uvox.lv2` |
| 21 | `amp` | **Vox MkII Conqueror** | `GxVMK2` | Vox MkII Conqueror Preamp (1960s British) | `gx_vmk2d.lv2` |
| 22 | `amp` | **Vox Venue Bass 100** | `GxVBassPreAmp` | 1984 Vox Venue Bass 100 Preamp | `gx_voxbass.lv2` |
| 23 | `cab` | **UltraCab 4x12** | `GxUltraCab` | Non-Linear Guitar Cabinet Simulator (Guitarix) | `gx_ultracab.lv2` |
| 24 | `comp` | **Invada Compressor** | `InvadaCompMono` | Relaxed Mono Studio RMS/Peak Compressor | `invada.lv2` |
| 25 | `drive` | **5-Band Distortion** | `GxMultiBandDist` | 5-Band Multiband Precision Distortion | `gx_mbdistortion.lv2` |
| 26 | `drive` | **Analog Saturator** | `GxSaturator` | Warm Analog Harmonic Saturator | `gx_saturate.lv2` |
| 27 | `drive` | **AnalogMan Sun Face** | `GxSunFace` | AnalogMan Sun Face Germanium Fuzz | `gx_SunFace.lv2` |
| 28 | `drive` | **Bitcrusher Mangler** | `paranoia` | Digital Bitcrusher / Aliasing Mangler (Paranoia) | `paranoia.lv2` |
| 29 | `drive` | **BK Butler 911 Tube Driver** | `GxTubeDriver` | BK Butler 911 12AX7 Tube Driver | `gx_bajatubedriver.lv2` |
| 30 | `drive` | **Boss SD-2 Dual Overdrive** | `GxSD2Lead` | Boss SD-2 Dual Overdrive (Lead Channel) | `gx_sd2lead.lv2` |
| 31 | `drive` | **Club Vintage Drive** | `GxClubDrive` | British Mid-Focused Vintage Overdrive | `gx_clubdrive.lv2` |
| 32 | `drive` | **Devi Ever Fuzz Master** | `GxVintageFuzz` | Devi Ever Vintage Fuzz Master | `gx_vfm.lv2` |
| 33 | `drive` | **Devi Ever Hyperion** | `GxHyperion` | Devi Ever Hyperion Bass/Wall Fuzz | `gx_hyperion.lv2` |
| 34 | `drive` | **FatFrog High-Gain** | `FatFrog` | Hybrid Multi-Stage High-Gain Amplifier Pedal | `FatFrog.lv2` |
| 35 | `drive` | **Foxx Tone Machine** | `GxToneMachine` | Foxx Tone Machine Vintage Octave Fuzz | `gx_tonemachine.lv2` |
| 36 | `drive` | **Freakclip Filter** | `Freakclip` | Experimental Clipped Waveshaper Filter | `Freakclip.lv2` |
| 37 | `drive` | **Gated Bias Fuzz** | `dm-Fuzz` | Adjustable-Bias Classic Gated Fuzz | `dm-Fuzz.lv2` |
| 38 | `drive` | **Horizon Devices Precision Drive** | `CollisionDrive` | Horizon Devices Precision Drive (Modern Metal OD) | `CollisionDrive.lv2` |
| 39 | `drive` | **Knight Fuzz KG-389** | `GxKnightFuzz` | 1960s Knight Fuzz KG-389 Vintage DIY Fuzz | `gx_KnightFuzz.lv2` |
| 40 | `drive` | **Liquid Lead Drive** | `GxLiquidDrive` | Smooth High-Sustain Lead Overdrive | `gx_liquiddrive.lv2` |
| 41 | `drive` | **Lovepedal Eternity** | `GxEternity` | Lovepedal Eternity Glassy Overdrive | `gx_eternity.lv2` |
| 42 | `drive` | **Maestro FZ-1B Fuzz** | `GxFz1b` | Maestro FZ-1B Vintage Fuzz-Tone | `gx_maestro_fz1b.lv2` |
| 43 | `drive` | **Maestro FZ-1S Fuzz** | `GxFz1s` | Maestro FZ-1S Super Fuzz-Tone | `gx_maestro_fz1s.lv2` |
| 44 | `drive` | **Marshall Guv'nor** | `GxGuvnor` | Marshall Guv'nor British Overdrive/Distortion | `gx_guvnor.lv2` |
| 45 | `drive` | **Marshall Shredmaster** | `dm-Shredmaster` | Marshall Shredmaster High-Gain Distortion | `dm-Shredmaster.lv2` |
| 46 | `drive` | **Prefreak Lo-Fi** | `Prefreak` | Blurry Lo-Fi Pre-Delay Distortion (Freak Pair) | `Prefreak.lv2` |
| 47 | `drive` | **Shaka Tube Drive** | `GxShakaTube` | Tight Mid-High Tube Overdrive Pedal | `gx_shakatube.lv2` |
| 48 | `drive` | **Soft Tube Distortion** | `GxTubeDist` | Natural Preamp Tube Saturation | `gx_TubeDistortion.lv2` |
| 49 | `drive` | **Tone-Stack Tube Drive** | `ZamTube` | 3-Band Tone Stack Tube Saturator (ZamTube) | `ZamTube.lv2` |
| 50 | `drive` | **Treble/Bass Booster** | `GxBooster` | Dual-Band Clean Treble & Bass Booster | `gxbooster.lv2` |
| 51 | `drive` | **Tube Tape Warmth** | `TapTubewarmth` | Triode Tube & Analog Tape Harmonic Warmer | `tap-tubewarmth.lv2` |
| 52 | `drive` | **Univox Super-Fuzz** | `GxSuperFuzz` | Univox Super-Fuzz Vintage Octave Fuzz | `gx_sfp.lv2` |
| 53 | `drive` | **ValveCaster Tube OD** | `GxValveCaster` | 12AU7 Low-Voltage DIY Tube Overdrive | `gx_valvecaster.lv2` |
| 54 | `drive` | **Vemuram Jan Ray** | `GxTimRay` | Vemuram Jan Ray / Paul Cochrane Timmy Overdrive | `gx_timray.lv2` |
| 55 | `drive` | **Voodoo Lab SuperFuzz** | `GxVoodooFuzz` | Voodoo Lab SuperFuzz (Bosstone/ToneMachine) | `gx_voodoo.lv2` |
| 56 | `drive` | **Vox Suppa ToneBender** | `GxToneBender` | Vox Suppa ToneBender MkIII British Fuzz | `gx_vstb.lv2` |
| 57 | `drive` | **Vox Tone Bender** | `GxVoxTonebender` | Vox Tone Bender Vintage British Fuzz | `gx_voxtb.lv2` |
| 58 | `eq_filter` | **2-Band Parametric EQ** | `ZamEQ2` | 2-Band Hardware Parametric & Shelf EQ (ZamEQ2) | `ZamEQ2.lv2` |
| 59 | `eq_filter` | **4-Band Guitar EQ** | `Kuiza` | 4-Band Musical Guitar Equalizer (OpenAV Kuiza) | `artyfx.lv2` |
| 60 | `eq_filter` | **Auto-Wah Filter** | `AutoWah` | Resonant Envelope Low-Pass Auto-Wah (Fomp) | `fomp.lv2` |
| 61 | `eq_filter` | **Band-Pass Filter** | `BandPassFilter` | Precision Telephone/Radio Band-Pass Filter | `mod-bpf.lv2` |
| 62 | `eq_filter` | **DJ Sweep Filter** | `Filta` | Single-Knob Highpass/Lowpass DJ Filter (OpenAV) | `artyfx.lv2` |
| 63 | `eq_filter` | **Dynamic Auto-Filter** | `CapsAutoFilter` | Envelope & Fractal-LFO Dynamic Filter (CAPS) | `mod-caps-AutoFilter.lv2` |
| 64 | `eq_filter` | **High-Pass Filter** | `HighPassFilter` | Precision Low-Cut High-Pass Filter | `mod-hpf.lv2` |
| 65 | `eq_filter` | **Low-Pass Filter** | `LowPassFilter` | Precision High-Cut Low-Pass Filter | `mod-lpf.lv2` |
| 66 | `eq_filter` | **Mu-Tron Auto-Wah** | `GxQuack` | Envelope-Controlled Auto-Wah Pedal (GxQuack) | `gx_quack.lv2` |
| 67 | `eq_filter` | **Sonic Exciter** | `CapsSpice` | High/Low Harmonic Exciter (BBE Sonic Maximizer Style) | `mod-caps-Spice.lv2` |
| 68 | `mod_pitch` | **2-Voice Harmonizer** | `Harmonizer2` | Intelligent Diatonic 2-Voice Pitch Harmonizer | `mod-harmonizer2.lv2` |
| 69 | `mod_pitch` | **ADT Stereo Doubler** | `TapDoubler` | Automatic Double-Tracking Stereo Thickener | `tap-doubler.lv2` |
| 70 | `mod_pitch` | **Analog Octaver** | `dm-Octaver` | Classic Sub/Up Analog Octave Pedal | `dm-Octaver.lv2` |
| 71 | `mod_pitch` | **Auto Ping-Pong Pan** | `PingPongPan` | Stereo Auto-Panner | `PingPongPan.lv2` |
| 72 | `mod_pitch` | **Boss SG-1 Slow Gear** | `GxSlowGear` | Boss SG-1 Slow Gear Auto-Swell Volume Pedal | `gx_slowgear.lv2` |
| 73 | `mod_pitch` | **Classic Phaser** | `CsPhaser1` | Multi-Stage Analog Phaser (Fomp) | `fomp.lv2` |
| 74 | `mod_pitch` | **Digital Capo** | `Capo` | Polyphonic Up-Tuner (+12 Semitones) | `mod-capo.lv2` |
| 75 | `mod_pitch` | **Dual-LFO Chorus** | `CsChorus1` | Subtle Dual-LFO Stereo Chorus (Fomp) | `fomp.lv2` |
| 76 | `mod_pitch` | **MicroPitch Detune** | `MdaDetune` | Stereo Micro-Detune Thickener (Eventide Style) | `mod-mda-Detune.lv2` |
| 77 | `mod_pitch` | **Stereo Chorus/Flanger** | `TapChorusFlanger` | Classic Stereo Chorus & Flanger (CE-1 Style) | `tap-chorusflanger.lv2` |
| 78 | `mod_pitch` | **Stereo Image Wider** | `CapsWider` | Complementary-Filter Stereo Image Widener (CAPS) | `mod-caps-Wider.lv2` |
| 79 | `mod_pitch` | **Stereo Phaser** | `InvadaPhaserStereo` | Wide Stereo Modulation Phaser (Invada) | `invada.lv2` |
| 80 | `mod_pitch` | **Thru-Zero Tape Flanger** | `MdaThruZero` | Studio Reel-to-Reel Thru-Zero Tape Flanger | `mod-mda-ThruZero.lv2` |
| 81 | `mod_pitch` | **Tri-Chorus** | `TripleChorus` | 3-Voice Lush Stereo Analog Tri-Chorus (Fomp) | `fomp.lv2` |
| 82 | `delay` | **Glitch Stutter Delay** | `avocado` | Random Slice Glitch Stutter Effect (Avocado) | `avocado.lv2` |
| 83 | `delay` | **Granular Pitch Delay** | `dm-GrainDelay` | Granular Reverse Pitch Ambient Delay (Microcosm) | `dm-GrainDelay.lv2` |
| 84 | `delay` | **Lo-Fi Munge Delay** | `InvadaDelaySum` | Modulated Saturated Dual-Sum Delay (Invada) | `invada.lv2` |
| 85 | `delay` | **Reverse Slicer Delay** | `TapReflector` | Psychedelic Reverse Audio Slicer (TAP Reflector) | `tap-reflector.lv2` |
| 86 | `delay` | **Rhythmic Filter Delay** | `CapsScape` | Modulated Dotted-Rhythm Stereo Delay (CAPS Scape) | `mod-caps-Scape.lv2` |
| 87 | `delay` | **Stereo Ping-Pong Delay** | `TapStereoEcho` | Dual Stereo / Haas Ping-Pong Echo | `tap-echo.lv2` |
| 88 | `delay` | **Tape Pitch Delay** | `floaty` | Variable-Speed Warped Tape Pitch Delay (Floaty) | `floaty.lv2` |
| 89 | `reverb` | **Dattorro Hall Reverb** | `MVerb` | Dattorro Figure-of-Eight Smooth Studio Reverb | `MVerb.lv2` |
| 90 | `reverb` | **Early Reflections** | `DragonflyER` | Moorer Natural Early Reflections Room (Dragonfly) | `DragonflyEarlyReflections.lv2` |
| 91 | `reverb` | **EMT-140 Plate Reverb** | `CapsPlateX2` | Classic Dual Stereo Plate Reverb (CAPS PlateX2) | `mod-caps-PlateX2.lv2` |
| 92 | `reverb` | **G-Reverb Concert Hall** | `reverb` | Split-Band Stereo Concert Hall Reverb (Fomp) | `fomp.lv2` |
| 93 | `reverb` | **Modulated Tail Reverb** | `Freaktail` | Experimental Modulated Ambient Tail (Freak Pair) | `Freaktail.lv2` |
| 94 | `reverb` | **Reverse Mod Reverb** | `dm-Reverb` | Shoegaze Reverse & Modulated Space Reverb | `dm-Reverb.lv2` |
| 95 | `reverb` | **Shimmer Reverb** | `Shiroverb` | Octave Pitch-Shifted Shimmer Ambient Reverb | `Shiroverb.lv2` |
| 96 | `reverb` | **Simple Room Reverb** | `Roomy` | 3-Knob Compact Room Reverb (OpenAV Roomy) | `artyfx.lv2` |
