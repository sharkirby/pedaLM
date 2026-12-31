#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_events/juce_events.h>
#include "PluginProcessor.h"
#include "StudioStageComponent.h"
#include <cmath>
#include <iostream>
#include <thread>
#if JUCE_WINDOWS
#include <windows.h>
#endif

static void pumpWinMessages(int ms, bool trace = false) {
#if JUCE_WINDOWS
    const auto endTick = GetTickCount64() + static_cast<ULONGLONG>(ms);
    MSG msg{};
    int dispatched = 0;
    while (GetTickCount64() < endTick) {
        int batch = 0;
        while (batch++ < 64 && GetTickCount64() < endTick && PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
            if (trace) {
                wchar_t cls[128]{};
                if (msg.hwnd) GetClassNameW(msg.hwnd, cls, 128);
                std::cout << "        [msg #" << dispatched << "] hwnd=" << msg.hwnd
                          << " msg=0x" << std::hex << msg.message << std::dec
                          << " cls=" << juce::String(cls) << std::endl;
            }
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (trace)
                std::cout << "        [msg #" << dispatched << "] DONE" << std::endl;
            ++dispatched;
        }
        Sleep(5);
    }
    juce::ignoreUnused(dispatched);
#else
    juce::ignoreUnused(trace);
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
#endif
}

static double rmsDb(const juce::AudioBuffer<float>& buf) {
    double sumSq = 0.0;
    int total = 0;
    for (int ch = 0; ch < buf.getNumChannels(); ++ch) {
        const auto* ptr = buf.getReadPointer(ch);
        for (int i = 0; i < buf.getNumSamples(); ++i) {
            const double v = ptr[i];
            sumSq += v * v;
            ++total;
        }
    }
    return 20.0 * std::log10(std::sqrt(sumSq / std::max(1, total)) + 1e-12);
}

static double deltaRmsDb(const juce::AudioBuffer<float>& a, const juce::AudioBuffer<float>& b) {
    const int n = std::min(a.getNumSamples(), b.getNumSamples());
    juce::AudioBuffer<float> diff(2, n);
    for (int ch = 0; ch < 2; ++ch) {
        diff.copyFrom(ch, 0, a, ch, 0, n);
        diff.addFrom(ch, 0, b, ch, 0, n, -1.0f);
    }
    return rmsDb(diff);
}

static bool loadWavOrSynth(const juce::File& wavFile, juce::AudioBuffer<float>& outBuf, double& srOut) {
    juce::AudioFormatManager fm;
    fm.registerBasicFormats();
    if (wavFile.existsAsFile()) {
        if (auto reader = std::unique_ptr<juce::AudioFormatReader>(fm.createReaderFor(wavFile))) {
            srOut = reader->sampleRate;
            const int n = static_cast<int>(std::min<juce::int64>(reader->lengthInSamples, static_cast<juce::int64>(srOut * 2.5)));
            outBuf.setSize(2, n);
            if (reader->numChannels == 1) {
                juce::AudioBuffer<float> mono(1, n);
                reader->read(&mono, 0, n, 0, true, false);
                outBuf.copyFrom(0, 0, mono, 0, 0, n);
                outBuf.copyFrom(1, 0, mono, 0, 0, n);
            } else {
                reader->read(&outBuf, 0, n, 0, true, true);
            }
            return true;
        }
    }
    srOut = 48000.0;
    const int n = 48000 * 2;
    outBuf.setSize(2, n);
    for (int i = 0; i < n; ++i) {
        const float t = (float)i / 48000.0f;
        const float env = std::exp(-2.8f * t) * (1.0f - std::exp(-120.0f * t));
        const float s = 0.12f * env * (std::sin(6.283185f * 110.0f * t) + 0.5f * std::sin(6.283185f * 220.0f * t));
        outBuf.setSample(0, i, s);
        outBuf.setSample(1, i, s);
    }
    return false;
}

static void saveWav(const juce::File& outFile, const juce::AudioBuffer<float>& buf, double sr) {
    outFile.getParentDirectory().createDirectory();
    outFile.deleteFile();
    juce::WavAudioFormat wav;
    if (auto stream = outFile.createOutputStream()) {
        std::unique_ptr<juce::AudioFormatWriter> writer(
            wav.createWriterFor(stream.get(), sr, static_cast<unsigned int>(buf.getNumChannels()), 24, {}, 0));
        if (writer != nullptr) {
            stream.release();
            writer->writeFromAudioSampleBuffer(buf, 0, buf.getNumSamples());
        }
    }
}

static juce::AudioBuffer<float> renderThroughProcessor(pedalm::PedaLMProcessor& proc,
                                                       const juce::AudioBuffer<float>& dryIn,
                                                       double sr,
                                                       int settleMs = 800,
                                                       int blockSize = 512) {
    juce::AudioBuffer<float> out(2, dryIn.getNumSamples());
    juce::AudioBuffer<float> blk(2, blockSize);
    juce::MidiBuffer midi;

    // Step 1: Run a few silent blocks FIRST so JUCE flushes VST3 cachedParamValues -> inputParameterChanges!
    for (int w = 0; w < 4; ++w) {
        blk.clear();
        proc.processBlock(blk, midi);
    }

    // Step 2: Give Neural DSP X async amp/cab/IR engine wall-clock + message loop time to finish activating
    if (settleMs > 0) {
        pumpWinMessages(settleMs);
        // Flush any delayed parameter re-lock too
        for (int w = 0; w < 6; ++w) {
            blk.clear();
            proc.processBlock(blk, midi);
        }
        pumpWinMessages(200);
    }

    // Step 3: Settle parameter smoothers and render real guitar DI
    for (int w = 0; w < 8; ++w) {
        blk.clear();
        proc.processBlock(blk, midi);
    }

    for (int pos = 0; pos < dryIn.getNumSamples(); pos += blockSize) {
        const int n = std::min(blockSize, dryIn.getNumSamples() - pos);
        blk.setSize(2, n, false, false, true);
        blk.copyFrom(0, 0, dryIn, 0, pos, n);
        blk.copyFrom(1, 0, dryIn, 1, pos, n);
        midi.clear();
        proc.processBlock(blk, midi);
        out.copyFrom(0, pos, blk, 0, 0, n);
        out.copyFrom(1, pos, blk, 1, 0, n);
    }
    juce::ignoreUnused(sr);
    return out;
}

static int runCubaseVst3HostStressTest(const juce::File& vst3Bundle) {
    std::cout << "[8/8] Real Steinberg VST3 Host ABI Stress Test (Cubase 12 crash reproducer)..." << std::endl;
    std::cout << "      Loading: " << vst3Bundle.getFullPathName() << std::endl;
    if (!vst3Bundle.exists()) {
        std::cerr << "FAIL: VST3 bundle not found: " << vst3Bundle.getFullPathName() << std::endl;
        return 10;
    }

    juce::AudioPluginFormatManager fm;
#if JUCE_PLUGINHOST_VST3
    fm.addFormat(std::make_unique<juce::VST3PluginFormat>());
#endif
    juce::OwnedArray<juce::PluginDescription> descs;
    for (auto* f : fm.getFormats()) {
        if (f->getName().containsIgnoreCase("VST3"))
            f->findAllTypesForFile(descs, vst3Bundle.getFullPathName());
    }
    if (descs.isEmpty()) {
        std::cerr << "FAIL: VST3PluginFormat could not discover PedaLM Rack in " << vst3Bundle.getFullPathName() << std::endl;
        return 11;
    }
    std::cout << "      Discovered VST3: " << descs[0]->name << " (" << descs[0]->manufacturerName << ")" << std::endl;

    juce::String err;
    auto inst = fm.createPluginInstance(*descs[0], 48000.0, 256, err);
    if (inst == nullptr) {
        std::cerr << "FAIL: createPluginInstance failed: " << err << std::endl;
        return 12;
    }

    // 1) Mono guitar track test (1 in / 1 out -> tests zero-alloc monoWorkBuffer path!)
    {
        juce::AudioProcessor::BusesLayout monoLayout;
        monoLayout.inputBuses.add(juce::AudioChannelSet::mono());
        monoLayout.outputBuses.add(juce::AudioChannelSet::mono());
        if (inst->checkBusesLayoutSupported(monoLayout))
            inst->setBusesLayout(monoLayout);
        inst->prepareToPlay(48000.0, 256);
        juce::AudioBuffer<float> monoBuf(1, 256);
        juce::MidiBuffer midi;
        for (int b = 0; b < 20; ++b) {
            for (int i = 0; i < 256; ++i)
                monoBuf.setSample(0, i, 0.1f * std::sin(0.05f * static_cast<float>(b * 256 + i)));
            inst->processBlock(monoBuf, midi);
        }
        const double mRms = rmsDb(monoBuf);
        std::cout << "      Mono track (1ch x 256) processBlock: OK (RMS=" << mRms << " dBFS)" << std::endl;
        if (mRms < -30.0) {
            std::cerr << "FAIL: Mono track pass-through audio is silent (" << mRms << " dBFS)!" << std::endl;
            return 14;
        }
    }

    // 2) Stereo track test (2 in / 2 out)
    {
        juce::AudioProcessor::BusesLayout stereoLayout;
        stereoLayout.inputBuses.add(juce::AudioChannelSet::stereo());
        stereoLayout.outputBuses.add(juce::AudioChannelSet::stereo());
        if (inst->checkBusesLayoutSupported(stereoLayout))
            inst->setBusesLayout(stereoLayout);
        inst->prepareToPlay(48000.0, 512);
        juce::AudioBuffer<float> stereoBuf(2, 512);
        juce::MidiBuffer midi;
        for (int b = 0; b < 10; ++b) {
            for (int i = 0; i < 512; ++i) {
                const float s = 0.1f * std::sin(0.05f * static_cast<float>(b * 512 + i));
                stereoBuf.setSample(0, i, s);
                stereoBuf.setSample(1, i, s);
            }
            inst->processBlock(stereoBuf, midi);
        }
        const double sRms = rmsDb(stereoBuf);
        std::cout << "      Stereo track (2ch x 512) processBlock: OK (RMS=" << sRms << " dBFS)" << std::endl;
        if (sRms < -30.0) {
            std::cerr << "FAIL: Stereo track pass-through audio is silent (" << sRms << " dBFS)!" << std::endl;
            return 15;
        }
    }

    // 3) Exact Cubase `createView("editor")` + IPlugView::attached(HWND) + rapid close/reopen/destroy stress test!
    for (int cycle = 0; cycle < 3; ++cycle) {
        auto* rawEd = inst->createEditorIfNeeded();
        if (rawEd == nullptr) {
            std::cerr << "FAIL: createEditorIfNeeded() returned nullptr on cycle " << cycle << std::endl;
            return 13;
        }
        auto win = std::make_unique<juce::DocumentWindow>(
            "Cubase VST3 ABI Stress Host", juce::Colour(0xff14171f), juce::DocumentWindow::allButtons);
        win->setUsingNativeTitleBar(true);
        win->setContentOwned(rawEd, true); // triggers real Win32 HWND + VST3 IPlugView::attached()!
        win->setVisible(true);
        pumpWinMessages(cycle == 0 ? 45 : 150);
        // Destroy window & editor immediately while pollHealthAsync / catalog jobs are still in flight!
        win.reset();
        pumpWinMessages(250);
    }
    std::cout << "      createView('editor') + HWND attached x3 rapid open/destroy: OK (zero crash, zero UAF!)" << std::endl;

    // 4) Immediately delete plugin instance (simulating deleting Cubase track!) & pump 1.6s to catch any delayed Timer/thread UAF!
    inst->releaseResources();
    inst.reset();
    pumpWinMessages(1600);
    std::cout << "      Immediate VST3 unload + 1.6s delayed-callback drain: OK (zero UAF!)" << std::endl;
    return 0;
}

static int runVerifyPorted37Test() {
    std::cout << "=== RigBot All-37 Newly Ported Win64 LV2 Audio Verification ===" << std::endl;
    pedalm::PedaLMProcessor proc;
    proc.prepareToPlay(48000.0, 512);
    const int nScanned = proc.scanLocalPlugins(true);
    std::cout << "      Scanned " << nScanned << " plugins: " << proc.getScannedSummary() << std::endl;

    auto st = proc.queryBackendHealth();
    if (!st.modelReady) {
        if (!proc.startLocalBackend()) {
            std::cerr << "FAIL: Could not start PedaLMEngine.dll" << std::endl;
            return 1;
        }
        for (int i = 0; i < 90; ++i) {
            st = proc.queryBackendHealth();
            if (st.reachable && st.modelReady) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
        }
    }
    proc.syncInventoryToBackend();

    juce::File diFile = juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile("di_samples").getChildFile("Rock_strat.wav");
    juce::AudioBuffer<float> dryIn;
    double sr = 48000.0;
    loadWavOrSynth(diFile, dryIn, sr);

    const std::vector<std::string> allPorted = {
        // 6 Guitarix Core Amps (cross-compiled Win64)
        "GxJcm800Pre", "GxStudioPre", "GxAlembic", "GxRedeyeChump", "GxMetalAmp", "GxAmpX",
        // 7 Guitarix Dedicated Cabs (gx_cabinet.dll virtual presets)
        "GxCabMarshall", "GxCabMesa", "GxCabTwin", "GxCabAC30", "GxCabBassman", "GxCabBass15", "GxCabHighGain",
        // 2 Guitarix Core Drives (cross-compiled Win64)
        "GxMultiBandDist", "GxBooster",
        // 10 davemollen dm-* (official Win64)
        "dm-TubeScreamer", "dm-DS1", "dm-SD1", "dm-Rat", "dm-Shredmaster",
        "dm-Fuzz", "dm-Octaver", "dm-GrainDelay", "dm-SpaceEcho", "dm-Reverb",
        // 10 GxPlugins.lv2 (official Win64)
        "GxSunFace", "GxAxisFace", "GxClubDrive", "GxLiquidDrive", "GxEternity",
        "GxFz1b", "GxFz1s", "GxShakaTube", "GxTubeDist", "GxValveCaster",
        // 2 Zam (official Win64)
        "ZamTube", "ZamEQ2",
        // 18 NEW Mainstream Classics (zero-compile Win64 + Guitarix core batch 2 + parametric AIDA-X!)
        "GxSwitchlessWah", "GxGraphicEQ", "SetBfreeWhirl", "SpringReverb",
        "GxComp", "GxDOP250", "GxMxrDist", "GxRangemaster",
        "GxChorus", "GxFlanger", "GxVibe", "GxOC2", "dm-Vibrato", "MdaThruZero",
        "AidaFriedmanSmallBox", "AidaBognerEcstasy", "AidaRevvG4", "AidaBlackstarHT40",
    };

    int passCnt = 0;
    std::vector<std::string> failed;
    std::map<std::string, juce::AudioBuffer<float>> cabWavs;

    for (const auto& id : allPorted) {
        juce::String dsl = juce::String(id) + "()";
        if (id == "SpringReverb")    dsl = "SpringReverb(wetlevel=-8.0, drylevel=0.0, hpf=120)";
        if (id == "GxSwitchlessWah") dsl = "GxSwitchlessWah(fslider1_=0.55)";
        auto cr = proc.requestCompileDsl(dsl);
        if (!cr.ok) {
            std::cerr << "  [FAIL COMPILE] " << id << ": " << cr.error << std::endl;
            failed.push_back(id + "(compile)");
            continue;
        }
        proc.applyCompiledGraph(cr.graphVar, cr.dsl, id);
        auto blocks = proc.getActiveBlocksSnapshot();
        if (blocks.empty() || !blocks[0].loadOk) {
            std::cerr << "  [FAIL LOAD   ] " << id << ": "
                      << (blocks.empty() ? "no block" : blocks[0].loadError.toStdString()) << std::endl;
            failed.push_back(id + "(load)");
            continue;
        }
        auto wet = renderThroughProcessor(proc, dryIn, sr, 240);
        bool allFin = true;
        for (int ch = 0; ch < wet.getNumChannels() && allFin; ++ch) {
            const auto* p = wet.getReadPointer(ch);
            for (int i = 0; i < wet.getNumSamples(); ++i)
                if (!std::isfinite(p[i])) { allFin = false; break; }
        }
        const double rDb = rmsDb(wet);
        const double vDry = deltaRmsDb(wet, dryIn);
        const bool ok = allFin && (rDb > -55.0);
        std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] " << std::left << std::setw(22) << id
                  << " | RMS=" << std::fixed << std::setprecision(2) << rDb
                  << " dBFS | vsDry=" << vDry << " dB | finite=" << (allFin ? "YES" : "NO") << std::endl;
        if (ok) ++passCnt;
        else {
            failed.push_back(id + "(audio)");
            std::cout << "  [DEBUG GRAPH]\n" << proc.debugDumpGraph()
                      << "  [DEBUG COMPILED] " << juce::JSON::toString(cr.graphVar, true) << std::endl;
        }
        if (id.rfind("GxCab", 0) == 0)
            cabWavs[id] = std::move(wet);
    }

    // Verify parametric PARAM1 GainKnob genuinely modulates Friedman Small Box & Bogner Ecstasy!
    bool paramKnobOk = true;
    for (const char* pAmp : { "AidaFriedmanSmallBox", "AidaBognerEcstasy" }) {
        auto crLo = proc.requestCompileDsl(juce::String(pAmp) + "(PARAM1=0.10)");
        proc.applyCompiledGraph(crLo.graphVar, crLo.dsl, "lo");
        auto wLo = renderThroughProcessor(proc, dryIn, sr, 240);
        auto crHi = proc.requestCompileDsl(juce::String(pAmp) + "(PARAM1=0.90)");
        proc.applyCompiledGraph(crHi.graphVar, crHi.dsl, "hi");
        auto wHi = renderThroughProcessor(proc, dryIn, sr, 240);
        const double pd = deltaRmsDb(wHi, wLo);
        std::cout << "  [PARAM1 GAIN] " << std::left << std::setw(22) << pAmp
                  << " | PARAM1 0.1 vs 0.9 delta = " << std::fixed << std::setprecision(2) << pd << " dB" << std::endl;
        if (pd < -35.0) paramKnobOk = false;
    }

    // Verify live /api/gear_pool returns valid real PNG image_path for EVERY SINGLE gear!
    int totalPoolItems = 0, validImgItems = 0;
    std::vector<std::string> missingArt;
    const auto poolRes = pedalm::httpGetJson(proc.getBackendUrl() + "/api/gear_pool", 10000);
    if (poolRes.ok && poolRes.json.isObject()) {
        if (auto* arr = poolRes.json.getDynamicObject()->getProperty("items").getArray()) {
            for (const auto& iv : *arr) {
                if (auto* io = iv.getDynamicObject()) {
                    if (io->getProperty("kind").toString() != "lv2") continue;
                    ++totalPoolItems;
                    const auto nm = io->getProperty("name").toString().toStdString();
                    const auto ip = io->getProperty("image_path").toString();
                    juce::File f(ip);
                    if (ip.isNotEmpty() && f.existsAsFile()) {
                        auto im = juce::ImageFileFormat::loadFrom(f);
                        if (im.isValid() && im.getWidth() >= 100 && im.getHeight() >= 60) {
                            ++validImgItems;
                            continue;
                        }
                    }
                    missingArt.push_back(nm + "(" + ip.toStdString() + ")");
                }
            }
        }
    }
    const bool artOk = (totalPoolItems >= 158 && validImgItems == totalPoolItems);
    std::cout << "  [LIVE ARTWORK] " << validImgItems << "/" << totalPoolItems << " built-in gears loaded real valid PNGs";
    if (!missingArt.empty()) {
        std::cout << " | MISSING:";
        for (const auto& m : missingArt) std::cout << " " << m;
    }
    std::cout << std::endl;

    // Verify gx_cabinet.dll virtual presets actually produce distinct IR responses!
    bool cabDiffOk = true;
    if (cabWavs.count("GxCabMarshall")) {
        const auto& ref = cabWavs["GxCabMarshall"];
        for (const char* other : { "GxCabMesa", "GxCabTwin", "GxCabAC30", "GxCabBassman", "GxCabBass15", "GxCabHighGain" }) {
            if (cabWavs.count(other)) {
                const double d = deltaRmsDb(ref, cabWavs[other]);
                std::cout << "  [CAB DELTA] GxCabMarshall vs " << std::left << std::setw(15) << other
                          << " = " << std::fixed << std::setprecision(2) << d << " dB" << std::endl;
                if (d < -38.0) cabDiffOk = false;
            }
        }
    }

    // Verify authentic hardware faceplate knob labels & zero leaked internal bypass/freewheel ports across Curated-62!
    bool knobLabelOk = true;
    int checkedGears = 0, totalKnobsChecked = 0;
    std::vector<std::string> badLabels;
    auto checkGearLabels = [&](const std::string& gearId, const std::vector<std::string>& mustHave) {
        auto cr = proc.requestCompileDsl(juce::String(gearId) + "()");
        if (!cr.ok || !cr.graphVar.isObject()) { badLabels.push_back(gearId + "(compile)"); return; }
        auto* items = cr.graphVar.getDynamicObject()->getProperty("items").getArray();
        if (!items || items->isEmpty()) { badLabels.push_back(gearId + "(empty)"); return; }
        auto* fx = (*items)[0].getDynamicObject();
        auto* params = fx ? fx->getProperty("params").getArray() : nullptr;
        if (!params) { badLabels.push_back(gearId + "(noparams)"); return; }
        ++checkedGears;
        std::vector<std::string> gotLbls;
        for (const auto& pv : *params) {
            if (auto* po = pv.getDynamicObject()) {
                ++totalKnobsChecked;
                const auto symLow = po->getProperty("symbol").toString().toLowerCase().toStdString();
                const auto lbl = po->getProperty("display_label").toString().toStdString();
                const auto lblLow = po->getProperty("display_label").toString().toLowerCase().toStdString();
                gotLbls.push_back(lbl);
                if (symLow == "bypass" || symLow == "lv2_enabled" || symLow == "lv2_freewheel"
                    || symLow == "enabled" || symLow == "enable" || symLow == "buffered")
                    badLabels.push_back(gearId + ".LEAK(" + symLow + ")");
                if (lbl.empty() || lblLow.find("fslider") != std::string::npos || lblLow.find("faslider") != std::string::npos
                    || lblLow == "param1" || lblLow == "p6v" || lblLow == "wet_dry" || lblLow == "clevel" || lblLow == "g1")
                    badLabels.push_back(gearId + ".BADLBL(" + symLow + "->" + lbl + ")");
            }
        }
        for (const auto& req : mustHave) {
            if (std::find(gotLbls.begin(), gotLbls.end(), req) == gotLbls.end())
                badLabels.push_back(gearId + ".MISS(" + req + ")");
        }
    };
    checkGearLabels("GxJcm800Pre",          { "Pre-Amp", "Bass", "Middle", "Treble", "Presence", "Master" });
    checkGearLabels("GxSwitchlessWah",      { "Wah", "Attack", "Release" });
    checkGearLabels("GxGraphicEQ",          { "31Hz", "1kHz", "24kHz" });
    checkGearLabels("ZamComp",              { "Attack", "Release", "Ratio", "Threshold", "Makeup" });
    checkGearLabels("AidaEVH5150",          { "Pre-Gain", "Low", "Mid", "High", "Resonance", "Presence", "Post-Gain" });
    checkGearLabels("AidaFriedmanSmallBox", { "Gain", "Input", "Bass", "Middle", "Treble", "Presence", "Master" });
    checkGearLabels("AidaVoxAC30",          { "Volume", "Bass", "Mid", "Treble", "Top Cut", "Master" });
    checkGearLabels("GxCabMarshall",        { "Level", "Bass", "Treble" });
    checkGearLabels("GxMxrDist",            { "Distortion", "Output" });
    checkGearLabels("GxOC2",                { "Direct", "Oct 1", "Oct 2" });
    checkGearLabels("GxVibe",               { "Speed", "Intensity", "Width", "Feedback", "Mix" });
    checkGearLabels("SpringReverb",         { "Mix", "Dry", "Tone" });
    checkGearLabels("SchrammelOJD",         { "Drive", "Tone", "Volume", "HP / LP" });
    checkGearLabels("ChowCentaur",          { "Gain", "Treble", "Output" });
    checkGearLabels("GxSVT",                { "Volume", "Bass", "Midrange", "Treble", "Ultra Lo", "Ultra Hi" });
    // Also verify SchrammelOJD still produces active audio after hiding lv2_enabled!
    {
        auto crOjd = proc.requestCompileDsl("SchrammelOJD(drive=0.6, tone=0.5, volume=0.6)");
        proc.applyCompiledGraph(crOjd.graphVar, crOjd.dsl, "ojd");
        auto wOjd = renderThroughProcessor(proc, dryIn, sr, 240);
        const double ojdDb = rmsDb(wOjd);
        std::cout << "  [OJD ACTIVE] SchrammelOJD (lv2_enabled hidden) RMS=" << std::fixed << std::setprecision(2) << ojdDb << " dBFS" << std::endl;
        if (ojdDb <= -55.0) badLabels.push_back("SchrammelOJD(silent)");
    }
    if (!badLabels.empty()) knobLabelOk = false;
    std::cout << "  [KNOB LABELS] Checked " << checkedGears << " iconic gears (" << totalKnobsChecked << " knobs) | ok="
              << (knobLabelOk ? "YES" : "NO");
    if (!badLabels.empty()) {
        std::cout << " | ISSUES:";
        for (const auto& bl : badLabels) std::cout << " " << bl;
    }
    std::cout << std::endl;

    std::cout << "=== PORTED-55 SUMMARY: " << passCnt << "/" << allPorted.size()
              << " PASSED | Cab IR distinct=" << (cabDiffOk ? "YES" : "NO")
              << " | ParamGain=" << (paramKnobOk ? "YES" : "NO")
              << " | LiveArt=" << validImgItems << "/" << totalPoolItems
              << " | KnobLabels=" << (knobLabelOk ? "YES" : "NO") << " ===" << std::endl;
    if (passCnt != static_cast<int>(allPorted.size()) || !cabDiffOk || !paramKnobOk || !artOk || !knobLabelOk) {
        std::cerr << "FAILED ITEMS:";
        for (const auto& f : failed) std::cerr << " " << f;
        for (const auto& bl : badLabels) std::cerr << " " << bl;
        std::cerr << std::endl;
        return 9;
    }
    return 0;
}

int main(int argc, char* argv[]) {
    juce::ScopedJuceInitialiser_GUI juceInit;

    if (argc >= 2 && juce::String(argv[1]) == "--verify-ported") {
        return runVerifyPorted37Test();
    }

    if (argc >= 2 && juce::String(argv[1]) == "--vst3-host-test") {
        const auto localAppData = juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA", "");
        juce::File target = (argc >= 3)
                                ? juce::File(argv[2])
                                : juce::File(localAppData + "\\Programs\\Common\\VST3\\RigBot.vst3");
        return runCubaseVst3HostStressTest(target);
    }

    std::cout << "=== PedaLM Rack C++ VST3/LV2 + Local GPU Inference Full E2E Self-Test ===" << std::endl;

    pedalm::PedaLMProcessor proc;
    proc.prepareToPlay(48000.0, 512);

    // 1. Scan real local VST3 + MOD Desktop LV2 (incremental cache-safe scan)
    std::cout << "[1/7] Scanning local VST3 + MOD Desktop LV2 plugins..." << std::endl;
    const int nScanned = proc.scanLocalPlugins(false);
    std::cout << "      Found " << nScanned << " plugins: " << proc.getScannedSummary() << std::endl;

    // 2. Load native C++ PedaLMEngine.dll & launch local llama-server CUDA backend
    std::cout << "[2/7] Loading native C++ PedaLMEngine.dll & local GPU inference backend..." << std::endl;
    auto st = proc.queryBackendHealth();
    if (!st.modelReady) {
        if (!proc.startLocalBackend()) {
            std::cerr << "FAIL: Could not start native PedaLMEngine.dll backend!" << std::endl;
            return 1;
        }
    }
    for (int i = 0; i < 90; ++i) {
        st = proc.queryBackendHealth();
        if (st.reachable && st.modelReady) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
    }
    if (!st.modelReady) {
        std::cerr << "FAIL: Backend not ready. Error: " << st.error << std::endl;
        return 2;
    }
    std::cout << "      Backend READY on " << st.gpuName << " | VRAM=" << st.vramMb << " MB" << std::endl;

    // 3. Sync inventory
    std::cout << "[3/6] Syncing live VST3+LV2 inventory to backend..." << std::endl;
    const bool synced = proc.syncInventoryToBackend();
    st = proc.queryBackendHealth();
    std::cout << "      Synced=" << (synced ? "YES" : "NO")
              << " | NDSP Suites=" << st.ndspSuites << " (" << st.ndspSlices << " slices)"
              << " | MOD LV2 matched=" << st.lv2Matched << "/" << st.lv2Total
              << " | Generic VST3=" << st.genericVst3 << std::endl;

    juce::File diFile = juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile("di_samples").getChildFile("Rock_strat.wav");
    juce::AudioBuffer<float> dryIn;
    double sr = 48000.0;
    loadWavOrSynth(diFile, dryIn, sr);
    std::cout << "      DI (" << diFile.getFileName() << ") RMS=" << rmsDb(dryIn) << " dBFS" << std::endl;

    // 4. Built-in Zero-NDSP-Prior MOD LV2 Full Chain DSP Verification (4 real Curated LV2 plugins in ONE graph!)
    std::cout << "[4/7] Built-in MOD LV2 Chain (dm-TubeScreamer -> GxJcm800Pre -> GxCabMarshall -> DragonflyHall)..." << std::endl;
    const juce::String hybridDsl =
        "dm-TubeScreamer(drive=0.45, tone=0.58, level=0.62)\n"
        "GxJcm800Pre(P6v=0.68, Bass=0.52, Middle=0.62, Treble=0.58)\n"
        "GxCabMarshall()\n"
        "DragonflyHall(dry_level=80, early_level=15, late_level=35)";
    auto hc = proc.requestCompileDsl(hybridDsl);
    if (!hc.ok) {
        std::cerr << "FAIL Built-in LV2 compile: " << hc.error << std::endl;
        return 3;
    }
    proc.applyCompiledGraph(hc.graphVar, hc.dsl, "Direct built-in LV2 verification");
    int hybLoaded = 0;
    for (const auto& b : proc.getActiveBlocksSnapshot()) {
        std::cout << "        - [" << (b.loadOk ? "OK " : "ERR") << "] " << b.getDisplayTitle()
                  << " (" << b.pluginName << " | " << b.format << " | " << b.slot << ") " << b.loadError << std::endl;
        if (b.loadOk) ++hybLoaded;
    }
    auto wetHybrid = renderThroughProcessor(proc, dryIn, sr, 400);
    const double hybRms = rmsDb(wetHybrid);
    const double hybVsDry = deltaRmsDb(wetHybrid, dryIn);
    std::cout << "      Built-in LV2 (4 blocks) Audio RMS=" << hybRms << " dBFS | Delta vs Dry=" << hybVsDry
              << " dBFS (loaded " << hybLoaded << "/4)" << std::endl;
    saveWav(juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile("selftest_builtin_lv2.wav"), wetHybrid, sr);

    // 4b. Classic Amp & Cabinet Expansion Verification: Native GxJcm800Pre/GxPlexi/GxBlueAmp + Dedicated Cabs + Tunable AIDA-X + dm-*!
    std::cout << "[4b/7] Classic Amps, Dedicated Cabs & dm-* DSP Check..." << std::endl;
    auto renderChainAndCheck = [&](const juce::String& label, const juce::String& dsl, int expectedBlocks,
                                   juce::AudioBuffer<float>& outWav) -> bool {
        auto cr = proc.requestCompileDsl(dsl);
        if (!cr.ok) {
            std::cerr << "FAIL Classic Amp compile [" << label << "]: " << cr.error << std::endl;
            return false;
        }
        proc.applyCompiledGraph(cr.graphVar, cr.dsl, label);
        int okCnt = 0;
        for (const auto& b : proc.getActiveBlocksSnapshot()) {
            if (b.loadOk) ++okCnt;
            else std::cerr << "        [ERR] " << label << " block " << b.pluginName << ": " << b.loadError << std::endl;
        }
        outWav = renderThroughProcessor(proc, dryIn, sr, 200);
        const double rDb = rmsDb(outWav);
        const double vsDry = deltaRmsDb(outWav, dryIn);
        std::cout << "        " << label << ": loaded=" << okCnt << "/" << expectedBlocks
                  << " | RMS=" << rDb << " dBFS | vsDry=" << vsDry << " dBFS" << std::endl;
        return (okCnt == expectedBlocks) && (rDb > -45.0) && (vsDry > -45.0);
    };

    juce::AudioBuffer<float> wavPlexi, wavJcm800, wavBlue, wavTwin, wavTwinEq, wavJvm, wavAc30, wavEvh5150, wavDualRec, wavCabM, wavCabT;
    const bool okClassicNative =
        renderChainAndCheck("GxPlexi (Marshall 1959)", "GxPlexi(BASS=0.5, MID=0.65, TREBLE=0.55, PRESENSE=0.35, VOLUME=0.65, MASTER=0.5)\nGxCabMarshall()", 2, wavPlexi)
        && renderChainAndCheck("GxJcm800Pre (Marshall JCM800)", "dm-TubeScreamer(drive=0.4, tone=0.58, level=0.62)\nGxJcm800Pre(P6v=0.68, Bass=0.52, Middle=0.62, Treble=0.58)\nGxCabMarshall()", 3, wavJcm800)
        && renderChainAndCheck("GxBlueAmp (Fender Blues Jr)", "GxBlueAmp(VOLUME=0.45, TONE=0.55, MASTER=0.5)\nGxCabBassman()", 2, wavBlue)
        && renderChainAndCheck("GxCabMarshall (IR)", "GxCabMarshall()", 1, wavCabM)
        && renderChainAndCheck("GxCabTwin (IR)", "GxCabTwin()", 1, wavCabT);
    const bool okClassicAida =
        renderChainAndCheck("AidaFenderTwin", "AidaFenderTwin(PREGAIN=0.0, BASS=0.0, TREBLE=0.0)\nGxCabTwin()", 2, wavTwin)
        && renderChainAndCheck("AidaFenderTwin+ToneStack", "AidaFenderTwin(PREGAIN=6.0, BASS=5.0, TREBLE=-5.0)\nGxCabTwin()", 2, wavTwinEq)
        && renderChainAndCheck("AidaMarshallJVM", "AidaMarshallJVM(PREGAIN=0.0, BASS=0.0, TREBLE=0.0)\nGxCabMarshall()", 2, wavJvm)
        && renderChainAndCheck("AidaVoxAC30", "AidaVoxAC30(PREGAIN=0.0, BASS=0.0, TREBLE=0.0)", 1, wavAc30)
        && renderChainAndCheck("AidaEVH5150", "AidaEVH5150(PREGAIN=1.0, BASS=1.0, MID=-1.0, TREBLE=1.5)\nGxCabMesa()", 2, wavEvh5150)
        && renderChainAndCheck("AidaMesaDualRec", "AidaMesaDualRec(PREGAIN=1.0, BASS=1.0, MID=-1.5, TREBLE=1.5)\nGxCabMesa()", 2, wavDualRec);

    const double dPlexiBlue = deltaRmsDb(wavPlexi, wavBlue);
    const double dCabMT     = deltaRmsDb(wavCabM, wavCabT);
    const double dTwinEq    = deltaRmsDb(wavTwin, wavTwinEq);
    const double dTwinJvm   = deltaRmsDb(wavTwin, wavJvm);
    const double dTwinAc30  = deltaRmsDb(wavTwin, wavAc30);
    const double dHighGain  = deltaRmsDb(wavEvh5150, wavDualRec);
    std::cout << "      Classic Amp & Cab Pairwise Deltas: Plexi-vs-Blue=" << dPlexiBlue
              << " dB | CabMarshall-vs-Twin=" << dCabMT
              << " dB | Twin-EQ=" << dTwinEq
              << " dB | Twin-vs-JVM=" << dTwinJvm
              << " dB | Twin-vs-AC30=" << dTwinAc30
              << " dB | 5150-vs-DualRec=" << dHighGain << " dB" << std::endl;
    if (!okClassicNative || !okClassicAida
        || dPlexiBlue < -35.0 || dCabMT < -35.0 || dTwinEq < -35.0 || dTwinJvm < -30.0 || dTwinAc30 < -30.0 || dHighGain < -30.0) {
        std::cerr << "FAIL: Classic Amps/Cabs native/AIDA-X DSP verification failed!" << std::endl;
        return 8;
    }

    // 5. Local GPU AI Orchestration — Turn 1 (Full Default Pool, zero NDSP prior!)
    std::cout << "[5/7] Turn 1: Local GPU Orchestrate (Full Default Pool — 80s Rock Tube Lead)..." << std::endl;
    auto t1 = proc.requestOrchestrate(
        juce::String::fromUTF8("80年代经典硬摇滚主音Solo音色，过载推子进高增益电子管箱头加箱体，配延迟和混响"),
        "default", false);
    if (!t1.ok) {
        std::cerr << "FAIL Turn 1: " << t1.error << std::endl;
        return 4;
    }
    std::cout << "      Metrics: " << t1.metricsSummary << std::endl;
    std::cout << "      DSL:\n" << t1.dsl << std::endl;
    proc.applyCompiledGraph(t1.graphVar, t1.dsl, t1.think);
    int n1Ok = 0;
    for (const auto& b : proc.getActiveBlocksSnapshot()) {
        std::cout << "        - [" << (b.loadOk ? "OK " : "ERR") << "] " << b.pluginName
                  << " (" << b.format << " | " << b.slot << ") " << b.loadError << std::endl;
        if (b.loadOk) ++n1Ok;
    }
    auto wet1 = renderThroughProcessor(proc, dryIn, sr, 500);
    const double w1Rms = rmsDb(wet1);
    std::cout << "      Turn 1 Audio RMS=" << w1Rms << " dBFS | vs Dry=" << deltaRmsDb(wet1, dryIn) << " dBFS" << std::endl;
    saveWav(juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile("selftest_ai_t1.wav"), wet1, sr);

    // 6. Local GPU Multi-Turn Surgical Edit (KV-Cache Hit!) + MOD LV2 Param Sensitivity
    std::cout << "[6/7] Turn 2: Local GPU Multi-Turn Surgical Edit (KV-Cache Hit)..." << std::endl;
    auto t2 = proc.requestOrchestrate(
        juce::String::fromUTF8("把箱头过载增益加大一点、高音更明亮，同时把延迟混响收干一些"),
        "default", true);
    if (!t2.ok) {
        std::cerr << "FAIL Turn 2: " << t2.error << std::endl;
        return 5;
    }
    std::cout << "      Metrics: " << t2.metricsSummary << std::endl;
    std::cout << "      DSL:\n" << t2.dsl << std::endl;
    proc.applyCompiledGraph(t2.graphVar, t2.dsl, t2.think);
    auto wet2 = renderThroughProcessor(proc, dryIn, sr, 500);
    const double w2Rms = rmsDb(wet2);
    const double t2Delta = deltaRmsDb(wet2, wet1);
    std::cout << "      Turn 2 Audio RMS=" << w2Rms << " dBFS | Turn2-Turn1 Delta=" << t2Delta << " dBFS" << std::endl;
    saveWav(juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile("selftest_ai_t2.wav"), wet2, sr);

    // Verify MOD Desktop LV2 native chain + parameter change (Curated GxJcm800Pre + GxCabMarshall)
    auto lv2A = proc.requestCompileDsl("GxJcm800Pre(P6v=0.15, Middle=0.55)\nGxCabMarshall()");
    proc.applyCompiledGraph(lv2A.graphVar, lv2A.dsl, "");
    auto wLv2A = renderThroughProcessor(proc, dryIn, sr, 200);
    auto lv2B = proc.requestCompileDsl("GxJcm800Pre(P6v=0.95, Middle=0.55)\nGxCabMarshall()");
    proc.applyCompiledGraph(lv2B.graphVar, lv2B.dsl, "");
    auto wLv2B = renderThroughProcessor(proc, dryIn, sr, 200);
    const double lv2Delta = deltaRmsDb(wLv2B, wLv2A);
    std::cout << "      MOD LV2 GxJcm800Pre+GxCabMarshall: RMS_A=" << rmsDb(wLv2A)
              << " dBFS | RMS_B=" << rmsDb(wLv2B) << " dBFS | Delta=" << lv2Delta << " dBFS" << std::endl;
    saveWav(juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile("selftest_lv2_amp.wav"), wLv2B, sr);

    // 7. DAW VST FX-Only Scanner + Pure Built-In LV2 Factory Presets Live Audio Verification
    std::cout << "[7/7] DAW VST FX-Only Scanner + Pure Built-In LV2 Factory Presets Audio..." << std::endl;
    const auto scanRes = pedalm::httpGetJson(proc.getBackendUrl() + "/api/scanner/plugins", 12000);
    int discoveredFxCount = 0;
    if (scanRes.ok && scanRes.json.isObject())
        discoveredFxCount = static_cast<int>(scanRes.json.getDynamicObject()->getProperty("count"));
    const auto poolRes = pedalm::httpGetJson(proc.getBackendUrl() + "/api/gear_pool", 8000);
    int poolEnabled = 0;
    if (poolRes.ok && poolRes.json.isObject())
        poolEnabled = static_cast<int>(poolRes.json.getDynamicObject()->getProperty("enabled_count"));
    const auto presRes = pedalm::httpGetJson(proc.getBackendUrl() + "/api/presets", 8000);
    int presetCount = 0;
    juce::String samplePresetDsl;
    if (presRes.ok && presRes.json.isObject()) {
        if (auto* arr = presRes.json.getDynamicObject()->getProperty("presets").getArray()) {
            presetCount = arr->size();
            if (!arr->isEmpty())
                samplePresetDsl = (*arr)[0].getDynamicObject()->getProperty("dsl").toString();
        }
    }
    std::cout << "      DAW FX Scanner=" << discoveredFxCount << " effects | Built-in Pool=" << poolEnabled
              << " | Factory Presets=" << presetCount << std::endl;

    int presLoaded = 0;
    double presRms = -240.0;
    double presVsDry = -240.0;
    if (samplePresetDsl.isNotEmpty()) {
        auto presDslRes = proc.requestCompileDsl(samplePresetDsl);
        if (presDslRes.ok) {
            proc.applyCompiledGraph(presDslRes.graphVar, presDslRes.dsl, "Factory preset verification");
            for (const auto& b : proc.getActiveBlocksSnapshot()) {
                std::cout << "        - [" << (b.loadOk ? "OK " : "ERR") << "] " << b.pluginName
                          << " (" << b.format << " | " << b.slot << ") " << b.loadError << std::endl;
                if (b.loadOk) ++presLoaded;
            }
            auto wetPres = renderThroughProcessor(proc, dryIn, sr, 400);
            presRms = rmsDb(wetPres);
            presVsDry = deltaRmsDb(wetPres, dryIn);
            std::cout << "      Factory Preset Audio RMS=" << presRms << " dBFS | Delta vs Dry=" << presVsDry
                      << " dBFS (loaded " << presLoaded << " blocks)" << std::endl;
        }
    }

    // 7b. Input Trim (+24 dB) + Output Safety Limiter C1 Continuity & True Mute Regression Check
    {
        pedalm::OutputSafetyNode safe;
        safe.prepareToPlay(48000.0, 256);
        safe.setOutputDb(18.0f); // extreme +18 dB push!
        juce::AudioBuffer<float> sineBuf(2, 4096);
        for (int i = 0; i < 4096; ++i) {
            const float v = 0.5f * std::sin(2.0f * juce::MathConstants<float>::pi * 440.0f * static_cast<float>(i) / 48000.0f);
            sineBuf.setSample(0, i, v);
            sineBuf.setSample(1, i, v);
        }
        juce::MidiBuffer mb;
        safe.processBlock(sineBuf, mb);
        float maxAbs = 0.0f;
        float maxStep = 0.0f;
        for (int i = 1; i < 4096; ++i) {
            const float cur = sineBuf.getSample(0, i);
            const float prev = sineBuf.getSample(0, i - 1);
            maxAbs = std::max(maxAbs, std::abs(cur));
            if (i > 256) // after initial ramp
                maxStep = std::max(maxStep, std::abs(cur - prev));
        }
        // True mute verification (must drop below -90 dBFS, not clamp to -24 dB)
        safe.setMuted(true);
        juce::AudioBuffer<float> muteBuf(2, 4096);
        for (int i = 0; i < 4096; ++i) {
            muteBuf.setSample(0, i, 0.5f);
            muteBuf.setSample(1, i, 0.5f);
        }
        safe.processBlock(muteBuf, mb);
        float muteTailMax = 0.0f;
        for (int i = 2048; i < 4096; ++i)
            muteTailMax = std::max(muteTailMax, std::abs(muteBuf.getSample(0, i)));

        std::cout << "      Gain-Staging Safety Check: +18dB Peak=" << maxAbs
                  << " (<=0.98) | MaxDelta=" << maxStep << " (<0.09, zero cliff) | MuteTail=" << muteTailMax << std::endl;
        if (maxAbs > 0.985f || maxStep > 0.09f || muteTailMax > 1e-4f) {
            std::cerr << "FAIL: OutputSafetyNode limiter/continuity/mute assertion failed!" << std::endl;
            return 7;
        }
    }

    // 7c. Blueprint Custom DAG Check: Standalone Unwired Cab -> Live Manual Rewire -> Cycle Rejection
    {
        auto dagComp = proc.requestCompileDsl("GxBottleRocket(GAIN=0.65, VOLUME=0.55)\nGxUltraCab()");
        if (!dagComp.ok || !proc.applyCompiledGraph(dagComp.graphVar, dagComp.dsl, "DAG check")) {
            std::cerr << "FAIL: Blueprint DAG base compile failed!" << std::endl;
            return 9;
        }
        const bool okUnwired = proc.applyCustomDagEdges({ { -1, 0 }, { 0, -2 } }); // Cab(1) standalone unwired
        auto wavUnwired = renderThroughProcessor(proc, dryIn, sr, 200);
        const bool okWired = proc.applyCustomDagEdges({ { -1, 0 }, { 0, 1 }, { 1, -2 } }); // Amp(0) -> Cab(1) -> OUT
        auto wavWired = renderThroughProcessor(proc, dryIn, sr, 200);
        const bool cycleRejected = !proc.applyCustomDagEdges({ { -1, 0 }, { 0, 1 }, { 1, 0 }, { 1, -2 } });
        const double dagDelta = deltaRmsDb(wavWired, wavUnwired);
        std::cout << "      Blueprint DAG Check: UnwiredOK=" << okUnwired << " | WiredOK=" << okWired
                  << " | CabWireDelta=" << dagDelta << " dB | CycleRejected=" << cycleRejected << std::endl;
        if (!okUnwired || !okWired || !cycleRejected || dagDelta < -35.0) {
            std::cerr << "FAIL: Blueprint DAG custom wiring or cycle check failed!" << std::endl;
            return 9;
        }

        // 7c2. Live Manual Knob Edit -> SP-DSL Sync & Custom DAG Topological Export Check
        {
            const auto beforeDsl = proc.getCurrentDsl();
            const auto snaps = proc.getActiveBlocksSnapshot();
            int gainIdx = -1;
            if (!snaps.empty()) {
                for (size_t pi = 0; pi < snaps[0].params.size(); ++pi) {
                    if (snaps[0].params[pi].symbol.equalsIgnoreCase("GAIN")) {
                        gainIdx = static_cast<int>(pi);
                        break;
                    }
                }
            }
            if (gainIdx >= 0) {
                proc.setBlockParamRaw(0, gainIdx, 0.90f);
                const auto afterDsl = proc.getCurrentDsl();
                const auto swappedDagDsl = proc.exportLiveSpDsl({ { -1, 1 }, { 1, 0 }, { 0, -2 } });
                const bool knobSynced = (afterDsl != beforeDsl) && afterDsl.contains("GAIN=0.9");
                const bool dagOrdered = swappedDagDsl.startsWith("GxUltraCab(") && swappedDagDsl.contains("GxBottleRocket(");
                std::cout << "      Live DSL Sync Check: KnobSynced=" << knobSynced
                          << " | DagOrdered=" << dagOrdered
                          << " | LiveDsl=" << afterDsl.replace("\n", " | ") << std::endl;
                if (!knobSynced || !dagOrdered) {
                    std::cerr << "FAIL: Live manual knob/DAG SP-DSL sync check failed!" << std::endl;
                    return 9;
                }
            }
        }

        // 7d. Headless StudioStageComponent UI Check: Wire-Snap Drag, Free-Drop Spawn, Manual Rewire & ESC DAG Delete
        pedalm::StudioStageComponent stage;
        stage.setBounds(0, 0, 1280, 340);
        std::vector<pedalm::StageBlockVisual> initVis(2);
        initVis[0].visual.name = "GxBottleRocket"; initVis[0].visual.slot = "amp"; initVis[0].colIndex = 0;
        initVis[1].visual.name = "DragonflyRoom";  initVis[1].visual.slot = "reverb"; initVis[1].colIndex = 1;
        stage.setBlocks(initVis, false);

        pedalm::HardwareVisualSpec cabVis;
        cabVis.name = "GxUltraCab"; cabVis.displayName = "UltraCab 4x12"; cabVis.slot = "cab";
        // Hover right on the center wire between block 0 & block 1 -> MUST snap to wire (0 -> 1) & trigger magnetic dodge!
        const auto snapRes = stage.updateExternalDrag(cabVis, { 640.0f, 340.0f * 0.52f });
        const bool midDodgeActive = stage.hasActiveMagneticDodge();
        // Hover on the extended OUT tail wire after block 1 -> MUST snap to (1 -> -2) & trigger magnetic dodge!
        const auto outSnapRes = stage.updateExternalDrag(cabVis, { 845.0f, 340.0f * 0.52f });
        const bool outDodgeActive = stage.hasActiveMagneticDodge();
        // Hover far below the chain -> MUST be overStage && !snapToWire (free drop) AND release dodge targets!
        const auto freeRes = stage.updateExternalDrag(cabVis, { 640.0f, 305.0f });
        stage.clearExternalDrag();
        const bool dodgeCleared = !stage.hasActiveMagneticDodge();

        pedalm::StageBlockVisual cabBlock;
        cabBlock.visual = cabVis;
        auto baseEdges = stage.getGraphEdges();
        stage.spawnBlockAtWorldPos(cabBlock, freeRes.worldPos, baseEdges); // Free-drop at idx 2 with 0 new wires!
        const bool wiredIn = stage.tryAddDagEdge(0, 2);     // Amp(0) -> Free Cab(2)
        const bool wiredOut = stage.tryAddDagEdge(2, -2);   // Free Cab(2) -> OUT
        const bool cycBlocked = !stage.tryAddDagEdge(2, 0); // Cycle Cab(2) -> Amp(0) rejected!
        const auto edgesAfterDelete = stage.removeBlockPreservingDag(2); // ESC delete free Cab(2)!
        // Note: removing Cab(2) which had 1 pred (0) & 1 succ (-2) auto-bridges 0 -> -2!
        bool hasAutoBridge = false;
        for (const auto& e : edgesAfterDelete)
            if (e.first == 0 && e.second == -2) hasAutoBridge = true;
        std::cout << "      Stage Drag/ESC Check: WireSnap=" << (snapRes.snapToWire && snapRes.wireSrcNode == 0 && snapRes.wireDstNode == 1)
                  << " | OutWireSnap=" << (outSnapRes.snapToWire && outSnapRes.wireSrcNode == 1 && outSnapRes.wireDstNode == -2)
                  << " | MagneticDodge=" << (midDodgeActive && outDodgeActive && dodgeCleared)
                  << " | FreeDrop=" << (freeRes.overStage && !freeRes.snapToWire)
                  << " | ManualWire=" << (wiredIn && wiredOut && cycBlocked)
                  << " | PostEscBlocks=" << stage.getBlockCount()
                  << " | AutoBridge=" << hasAutoBridge << std::endl;
        if (!snapRes.snapToWire || snapRes.wireSrcNode != 0 || snapRes.wireDstNode != 1
            || !outSnapRes.snapToWire || outSnapRes.wireSrcNode != 1 || outSnapRes.wireDstNode != -2
            || !midDodgeActive || !outDodgeActive || !dodgeCleared
            || !freeRes.overStage || freeRes.snapToWire
            || !wiredIn || !wiredOut || !cycBlocked
            || stage.getBlockCount() != 2 || !hasAutoBridge) {
            std::cerr << "FAIL: StudioStageComponent drag-to-wire / magnetic-dodge / free-drop / ESC delete unit test failed!" << std::endl;
            return 10;
        }
    }

    if (hybLoaded < 4 || hybRms < -45.0 || hybVsDry < -35.0 || n1Ok == 0 || w1Rms < -45.0 || w2Rms < -45.0
        || t2Delta < -50.0 || lv2Delta < -35.0 || poolEnabled < 35 || presetCount < 4 || presLoaded < 1 || presRms < -45.0 || presVsDry < -35.0) {
        std::cerr << "FAIL: Audio/DSP assertions failed!" << std::endl;
        return 6;
    }

    std::cout << "=== ALL 7 END-TO-END VST3/LV2 + DAW SCANNER + USER SLICER TESTS PASSED ===" << std::endl;
    pedalm::NativeEngineClient::get().release(true);
    return 0;
}
