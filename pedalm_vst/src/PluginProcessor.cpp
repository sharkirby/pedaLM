#include "PluginProcessor.h"
#include "PluginEditor.h"
#include <juce_audio_formats/juce_audio_formats.h>
#include "HardwareArt.h"
#include <algorithm>
#include <cstdlib>
#include <unordered_map>

#if JUCE_WINDOWS
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace pedalm {

static std::atomic<int> gActiveProcessorCount{ 0 };
static std::function<void()> gStandaloneOpenAudioSettingsFn;
static std::function<juce::String()> gStandaloneAudioSummaryFn;
static std::function<bool()> gStandaloneIsInputMutedFn;
static std::function<void()> gStandaloneUnmuteInputFn;
static std::function<float(int)> gStandaloneRealLatencyMsFn;

void PedaLMProcessor::registerStandaloneAudioSettingsHook(std::function<void()> openDialogFn,
                                                          std::function<juce::String()> summaryFn,
                                                          std::function<bool()> isInputMutedFn,
                                                          std::function<void()> unmuteInputFn,
                                                          std::function<float(int)> realLatencyMsFn) {
    gStandaloneOpenAudioSettingsFn = std::move(openDialogFn);
    gStandaloneAudioSummaryFn = std::move(summaryFn);
    gStandaloneIsInputMutedFn = std::move(isInputMutedFn);
    gStandaloneUnmuteInputFn = std::move(unmuteInputFn);
    gStandaloneRealLatencyMsFn = std::move(realLatencyMsFn);
}

bool PedaLMProcessor::isStandaloneAudioSettingsAvailable() {
    return static_cast<bool>(gStandaloneOpenAudioSettingsFn);
}

void PedaLMProcessor::openStandaloneAudioSettings() {
    if (gStandaloneOpenAudioSettingsFn)
        gStandaloneOpenAudioSettingsFn();
}

juce::String PedaLMProcessor::getStandaloneAudioSummary() {
    if (gStandaloneAudioSummaryFn)
        return gStandaloneAudioSummaryFn();
    return {};
}

bool PedaLMProcessor::isStandaloneInputMuted() {
    return gStandaloneIsInputMutedFn ? gStandaloneIsInputMutedFn() : false;
}

void PedaLMProcessor::unmuteStandaloneInput() {
    if (gStandaloneUnmuteInputFn)
        gStandaloneUnmuteInputFn();
}

static juce::File getCurrentModuleFile() {
#if JUCE_WINDOWS
    HMODULE hMod = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&getCurrentModuleFile),
            &hMod) && hMod != nullptr) {
        wchar_t pathBuf[MAX_PATH * 4]{};
        const DWORD len = GetModuleFileNameW(hMod, pathBuf, static_cast<DWORD>(std::size(pathBuf)));
        if (len > 0 && len < std::size(pathBuf))
            return juce::File(juce::String(pathBuf, static_cast<size_t>(len)));
    }
#endif
    return juce::File::getSpecialLocation(juce::File::currentApplicationFile);
}

// ---------------------------------------------------------------------------
// Hosted Native Plugin Editor Window
// ---------------------------------------------------------------------------
struct PedaLMProcessor::HostedWindow final : public juce::DocumentWindow {
    HostedWindow(const juce::String& title, juce::AudioProcessorEditor* editor,
                 std::function<void(HostedWindow*)> onCloseCb)
        : DocumentWindow(title, juce::Colour(0xff14171f), DocumentWindow::closeButton | DocumentWindow::minimiseButton),
          onClose(std::move(onCloseCb)) {
        setUsingNativeTitleBar(true);
        setContentOwned(editor, true);
        setResizable(editor->isResizable(), false);
        centreWithSize(getWidth(), getHeight());
        setVisible(true);
        toFront(true);
    }

    void closeButtonPressed() override {
        if (onClose) onClose(this);
    }

    std::function<void(HostedWindow*)> onClose;
};

// ---------------------------------------------------------------------------
// Constructor / Destructor / Config
// ---------------------------------------------------------------------------
PedaLMProcessor::PedaLMProcessor()
    : AudioProcessor(BusesProperties()
                         .withInput("Input", juce::AudioChannelSet::stereo(), true)
                         .withOutput("Output", juce::AudioChannelSet::stereo(), true)) {
    gActiveProcessorCount.fetch_add(1, std::memory_order_acq_rel);
    loadConfig();
    backgroundPool = std::make_unique<juce::ThreadPool>(4);

    // Register VST3 and LV2 hosting formats (note: do NOT set LV2_PATH on Windows because
    // JUCE 8 LV2PluginFormat::getDefaultLocationsToSearch replaces ':' with ';'!)
#if JUCE_PLUGINHOST_VST3
    formatManager.addFormat(std::make_unique<juce::VST3PluginFormat>());
#endif
#if JUCE_PLUGINHOST_LV2
    auto lv2Fmt = std::make_unique<juce::LV2PluginFormat>();
    {
        juce::FileSearchPath lv2Paths;
        for (const auto& d : extraLv2Dirs) {
            juce::File dir(d);
            if (dir.isDirectory())
                lv2Paths.add(dir);
        }
        if (lv2Paths.getNumPaths() > 0)
            lv2Fmt->searchPathsForPlugins(lv2Paths, true, false);
    }
    formatManager.addFormat(std::move(lv2Fmt));
#endif

    initBaseGraph();

    // Load cached plugin scan if available (fast startup inside DAW)
    const auto cacheFile = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                               .getChildFile("PedaLM")
                               .getChildFile("plugin_cache.xml");
    if (cacheFile.existsAsFile()) {
        if (auto xml = juce::parseXML(cacheFile))
            knownPlugins.recreateFromXml(*xml);
    }
}

PedaLMProcessor::~PedaLMProcessor() {
    shutdownFlag->store(true, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(aliveGuard->mutex);
        aliveGuard->alive = false;
    }
    if (backgroundPool != nullptr) {
        backgroundPool->removeAllJobs(true, 4000);
        backgroundPool.reset();
    }
    ++graphGeneration;
    closeAllPluginWindows();
    mainGraph.suspendProcessing(true);
    mainGraph.clear();
    for (auto& entry : instancePool) {
        if (entry && entry->instance)
            entry->instance->releaseResources();
    }
    instancePool.clear();

    // Cleanly tear down native PedaLMEngine.dll + llama-server OUTSIDE the Windows OS Loader Lock
    // when the final RigBot instance is removed from the DAW (avoids DllMain deadlock on FreeLibrary!).
    if (gActiveProcessorCount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        NativeEngineClient::get().release(true);
    }
}

void PedaLMProcessor::runBackgroundTask(std::function<void()> task) {
    if (shutdownFlag->load(std::memory_order_acquire) || backgroundPool == nullptr)
        return;
    backgroundPool->addJob(std::move(task));
}

void PedaLMProcessor::reloadConfigAndDawPaths() {
    extraVst3Dirs.clear();
    extraLv2Dirs.clear();
    loadConfig();
}

void PedaLMProcessor::discoverDawPluginPaths() {
    auto addUniqueDir = [](juce::StringArray& arr, const juce::String& dirStr) {
        const auto trimmed = dirStr.trim();
        if (trimmed.isEmpty()) return;
        juce::File f(trimmed);
        if (f.isDirectory() && !arr.contains(f.getFullPathName(), true))
            arr.add(f.getFullPathName());
    };

    const auto roaming = juce::SystemStats::getEnvironmentVariable("APPDATA", "");
    const auto progFiles = juce::SystemStats::getEnvironmentVariable("ProgramFiles", "C:\\Program Files");

    // 1) Steinberg Cubase / Nuendo VST search paths & install VST3 dirs
    if (roaming.isNotEmpty()) {
        juce::File stDir(roaming + "\\Steinberg");
        if (stDir.isDirectory()) {
            for (const auto& dawDir : stDir.findChildFiles(juce::File::findDirectories, false)) {
                for (const auto& xmlF : dawDir.findChildFiles(juce::File::findFiles, false, "Vst2xPlugin SearchPaths*.xml")) {
                    if (auto xml = juce::parseXML(xmlF)) {
                        std::function<void(const juce::XmlElement*)> walk = [&](const juce::XmlElement* el) {
                            if (el == nullptr) return;
                            if (el->hasTagName("obj") && el->getStringAttribute("class") == "FNPath") {
                                juce::String nm, pth;
                                for (auto* ch : el->getChildWithTagNameIterator("string")) {
                                    if (ch->getStringAttribute("name") == "Name") nm = ch->getStringAttribute("value");
                                    else if (ch->getStringAttribute("name") == "Path") pth = ch->getStringAttribute("value");
                                }
                                if (pth.isNotEmpty()) {
                                    juce::File full = nm.isNotEmpty() ? juce::File(pth).getChildFile(nm) : juce::File(pth);
                                    if (full.getFullPathName().containsIgnoreCase("vst3"))
                                        addUniqueDir(extraVst3Dirs, full.getFullPathName());
                                }
                            }
                            for (auto* child : el->getChildIterator())
                                walk(child);
                        };
                        walk(xml.get());
                    }
                }
            }
        }

        // 2) Cockos REAPER reaper.ini (`vstpath`, `vstpath64`, `lv2path`)
        juce::File reaperIni(roaming + "\\REAPER\\reaper.ini");
        if (reaperIni.existsAsFile()) {
            juce::StringArray lines;
            reaperIni.readLines(lines);
            for (const auto& line : lines) {
                if (line.startsWithIgnoreCase("vstpath=") || line.startsWithIgnoreCase("vstpath64=")) {
                    const auto vals = juce::StringArray::fromTokens(line.fromFirstOccurrenceOf("=", false, false), ";", "\"");
                    for (const auto& v : vals)
                        if (v.containsIgnoreCase("vst3")) addUniqueDir(extraVst3Dirs, v);
                } else if (!managedLv2Mode && line.startsWithIgnoreCase("lv2path=")) {
                    const auto vals = juce::StringArray::fromTokens(line.fromFirstOccurrenceOf("=", false, false), ";", "\"");
                    for (const auto& v : vals)
                        addUniqueDir(extraLv2Dirs, v);
                }
            }
        }
    }

    // 3) Steinberg Program Files VST3 dirs
    juce::File stInstall(progFiles + "\\Steinberg");
    if (stInstall.isDirectory()) {
        for (const auto& sub : stInstall.findChildFiles(juce::File::findDirectories, false)) {
            auto v3 = sub.getChildFile("VST3");
            if (v3.isDirectory())
                addUniqueDir(extraVst3Dirs, v3.getFullPathName());
        }
    }
}

void PedaLMProcessor::loadConfig() {
    const auto appDataDir = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                                .getChildFile("PedaLM");
    appDataDir.createDirectory();

    // 1) Prefer self-contained Bundle Resources (`RigBot.vst3/Contents/Resources/` or `<StandaloneDir>/Resources/`),
    //    or shared installer pointer (`resources_root.txt` written by Windows Setup when VST3 + Standalone share Resources).
    //    Resolve via our own DLL module handle (never currentExecutableFile, which points to Cubase12.exe inside a DAW!)
    const auto moduleFile = getCurrentModuleFile();
    juce::File bundleRes;
    const juce::Array<juce::File> resCandidates {
        moduleFile.getParentDirectory().getParentDirectory().getChildFile("Resources"),
        moduleFile.getChildFile("Contents").getChildFile("Resources"),
        moduleFile.getParentDirectory().getChildFile("Resources"),
        moduleFile.getParentDirectory()
    };
    auto isValidResourcesDir = [](const juce::File& dir) -> bool {
        return dir.isDirectory()
            && (dir.getChildFile("PedaLMEngine.dll").existsAsFile()
                || dir.getChildFile("local_assets").isDirectory());
    };
    for (const auto& cand : resCandidates) {
        if (isValidResourcesDir(cand)) {
            bundleRes = cand;
            break;
        }
        const auto ptrFile = cand.getChildFile("resources_root.txt");
        if (ptrFile.existsAsFile()) {
            const auto targetPath = ptrFile.loadFileAsString().trim();
            if (targetPath.isNotEmpty()) {
                const juce::File sharedDir(targetPath);
                if (isValidResourcesDir(sharedDir)) {
                    bundleRes = sharedDir;
                    break;
                }
            }
        }
    }
    if (bundleRes == juce::File())
        bundleRes = resCandidates[0];

    juce::File repoRoot(PEDALM_REPO_ROOT);
    juce::File dllCand = bundleRes.getChildFile("PedaLMEngine.dll");
    if (!dllCand.existsAsFile())
        dllCand = moduleFile.getParentDirectory().getChildFile("PedaLMEngine.dll");
    if (!dllCand.existsAsFile())
        dllCand = repoRoot.getChildFile("pedalm_vst/build/Release/PedaLMEngine.dll");
    if (!dllCand.existsAsFile())
        dllCand = repoRoot.getChildFile("pedalm_vst/dist/RigBot.vst3/Contents/Resources/PedaLMEngine.dll");

    nativeEngineDllPath = dllCand.getFullPathName();
    bundleResourcesDir = bundleRes.getChildFile("local_assets").isDirectory()
                             ? bundleRes.getFullPathName()
                             : repoRoot.getFullPathName();
    backendUrl = "native://pedalm";
    NativeEngineClient::get().configure(juce::File(nativeEngineDllPath), juce::File(bundleResourcesDir));

    // Locate cloned MOD Desktop hardware textures & rotating knob filmstrips
    {
        auto modTexDir = juce::File(bundleResourcesDir).getChildFile("local_assets").getChildFile("mod_textures");
        if (!modTexDir.isDirectory())
            modTexDir = repoRoot.getChildFile("pedalm_vst/assets/mod_textures");
        if (!modTexDir.isDirectory())
            modTexDir = repoRoot.getChildFile("local_assets/mod_textures");
        if (modTexDir.isDirectory())
            art::setModTexturesRoot(modTexDir);
    }

    const auto localAppData = juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA", "");
    const auto roamingAppData = juce::SystemStats::getEnvironmentVariable("APPDATA", "");

    // 1) Pluggable User LV2 Gear Shelf (`%APPDATA%\PedaLM\lv2\`) right next to user configs!
    //    Portable first-boot auto-seed: if neither `%APPDATA%\PedaLM\lv2\` nor `installed_pack.json`
    //    exists yet and portable `Resources/lv2_seed/` is bundled, unpack Curated Essentials once.
    const auto userLv2Dir = appDataDir.getChildFile("lv2");
    const auto packMarker = appDataDir.getChildFile("installed_pack.json");
    bool wantsZeroLv2 = false;
    if (packMarker.existsAsFile()) {
        const auto pv = juce::JSON::parse(packMarker);
        if (auto* po = pv.getDynamicObject())
            wantsZeroLv2 = po->getProperty("pack").toString().equalsIgnoreCase("none");
    }
    const bool userLv2Empty = !userLv2Dir.isDirectory()
                           || userLv2Dir.findChildFiles(juce::File::findDirectories, false, "*.lv2").isEmpty();
    if (userLv2Empty && !wantsZeroLv2) {
        const auto seedDir = bundleRes.getChildFile("lv2_seed");
        if (seedDir.isDirectory() && !seedDir.findChildFiles(juce::File::findDirectories, false, "*.lv2").isEmpty()) {
            userLv2Dir.createDirectory();
            for (const auto& bdir : seedDir.findChildFiles(juce::File::findDirectories, false, "*.lv2"))
                bdir.copyDirectoryTo(userLv2Dir.getChildFile(bdir.getFileName()));
            if (!packMarker.existsAsFile()) {
                auto* mObj = new juce::DynamicObject();
                mObj->setProperty("pack", "curated");
                mObj->setProperty("seeded_from", "portable");
                packMarker.replaceWithText(juce::JSON::toString(juce::var(mObj), false));
            }
        }
    }

    managedLv2Mode = userLv2Dir.isDirectory() || packMarker.existsAsFile();
    if (managedLv2Mode) {
        if (userLv2Dir.isDirectory())
            extraLv2Dirs.add(userLv2Dir.getFullPathName());
    } else {
        // Unmanaged raw developer fallback ONLY when neither `%APPDATA%\PedaLM\lv2\` nor `installed_pack.json` exists
        const auto bundledLv2 = bundleRes.getChildFile("lv2");
        if (bundledLv2.isDirectory())
            extraLv2Dirs.add(bundledLv2.getFullPathName());
        if (roamingAppData.isNotEmpty())
            extraLv2Dirs.add(roamingAppData + "\\LV2");
        if (localAppData.isNotEmpty()) {
            extraLv2Dirs.add(localAppData + "\\MOD Desktop\\plugins");
            extraLv2Dirs.add(localAppData + "\\MOD Desktop\\mod-desktop\\plugins");
            extraLv2Dirs.add(localAppData + "\\MOD Desktop\\resources\\plugins");
            extraLv2Dirs.add(localAppData + "\\MOD Desktop");
        }
        extraLv2Dirs.add("C:\\Program Files\\Common Files\\LV2");
        extraLv2Dirs.add("C:\\Program Files\\MOD Desktop\\plugins");
        extraLv2Dirs.add("C:\\Program Files\\MOD Desktop");
    }

    extraVst3Dirs.add("C:\\Program Files\\Common Files\\VST3");
    if (localAppData.isNotEmpty())
        extraVst3Dirs.add(localAppData + "\\Programs\\Common\\VST3");

    // Override with user config.json if present
    juce::Array<juce::File> cfgCandidates;
    cfgCandidates.add(appDataDir.getChildFile("config.json"));

    for (const auto& f : cfgCandidates) {
        if (!f.existsAsFile())
            continue;
        auto v = juce::JSON::parse(f);
        if (auto* obj = v.getDynamicObject()) {
            if (obj->hasProperty("backend_url")) {
                const auto u = obj->getProperty("backend_url").toString();
                if (u.isNotEmpty() && !u.startsWithIgnoreCase("http://127.0.0.1:18765"))
                    backendUrl = u;
            }
            if (auto* lv2Arr = obj->getProperty("lv2_dirs").getArray()) {
                if (!lv2Arr->isEmpty()) {
                    extraLv2Dirs.clear();
                    for (const auto& item : *lv2Arr) {
                        const auto s = item.toString();
                        if (s.isNotEmpty() && !extraLv2Dirs.contains(s, true))
                            extraLv2Dirs.add(s);
                    }
                }
            }
            if (auto* vstArr = obj->getProperty("vst3_dirs").getArray()) {
                if (!vstArr->isEmpty()) {
                    extraVst3Dirs.clear();
                    for (const auto& item : *vstArr) {
                        const auto s = item.toString();
                        if (s.isNotEmpty() && !extraVst3Dirs.contains(s, true))
                            extraVst3Dirs.add(s);
                    }
                }
            }
            if (auto* custV3 = obj->getProperty("custom_vst3_dirs").getArray()) {
                for (const auto& item : *custV3) {
                    const auto s = item.toString();
                    if (s.isNotEmpty() && !extraVst3Dirs.contains(s, true))
                        extraVst3Dirs.add(s);
                }
            }
            if (auto* custLv = obj->getProperty("custom_lv2_dirs").getArray()) {
                for (const auto& item : *custLv) {
                    const auto s = item.toString();
                    if (s.isNotEmpty() && !extraLv2Dirs.contains(s, true))
                        extraLv2Dirs.add(s);
                }
            }
            break;
        }
    }

    // Always append auto-discovered DAW VST3/LV2 paths (Cubase/REAPER/Steinberg)
    discoverDawPluginPaths();
}

void PedaLMProcessor::initBaseGraph() {
    mainGraph.clear();
    mainGraph.setPlayConfigDetails(2, 2, currentSampleRate, currentBlockSize);
    audioInputNode = mainGraph.addNode(
        std::make_unique<juce::AudioProcessorGraph::AudioGraphIOProcessor>(
            juce::AudioProcessorGraph::AudioGraphIOProcessor::audioInputNode));
    audioOutputNode = mainGraph.addNode(
        std::make_unique<juce::AudioProcessorGraph::AudioGraphIOProcessor>(
            juce::AudioProcessorGraph::AudioGraphIOProcessor::audioOutputNode));

    auto trimU = std::make_unique<InputTrimNode>();
    trimProc = trimU.get();
    trimNode = mainGraph.addNode(std::move(trimU));

    auto safeU = std::make_unique<OutputSafetyNode>();
    safetyProc = safeU.get();
    safetyNode = mainGraph.addNode(std::move(safeU));

    connectStereo(audioInputNode->nodeID, trimNode->nodeID);
    connectStereo(trimNode->nodeID, safetyNode->nodeID);
    connectStereo(safetyNode->nodeID, audioOutputNode->nodeID);
}

// ---------------------------------------------------------------------------
// AudioProcessor Lifecycle
// ---------------------------------------------------------------------------
bool PedaLMProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const {
    const auto outSet = layouts.getMainOutputChannelSet();
    const auto inSet = layouts.getMainInputChannelSet();
    if (outSet != juce::AudioChannelSet::stereo() && outSet != juce::AudioChannelSet::mono())
        return false;
    if (inSet != juce::AudioChannelSet::stereo() && inSet != juce::AudioChannelSet::mono())
        return false;
    return true;
}

void PedaLMProcessor::prepareToPlay(double sampleRate, int samplesPerBlock) {
    currentSampleRate = sampleRate > 0.0 ? sampleRate : 48000.0;
    currentBlockSize = samplesPerBlock > 0 ? samplesPerBlock : 512;
    monoWorkBuffer.setSize(2, std::max(currentBlockSize, 4096), false, true, true);
    const int earCapMax = static_cast<int>(std::ceil(currentSampleRate * 4.2));
    earCaptureActive.store(false, std::memory_order_release);
    earCaptureReady.store(false, std::memory_order_release);
    earCaptureDryBuf.setSize(2, earCapMax, false, true, true);
    earCaptureWetBuf.setSize(2, earCapMax, false, true, true);
    mainGraph.setPlayConfigDetails(2, 2, currentSampleRate, currentBlockSize);
    mainGraph.prepareToPlay(currentSampleRate, currentBlockSize);
    setLatencySamples(std::max(0, mainGraph.getLatencySamples()));
    reapplyAllNodeParams();
    graphPrepared.store(true, std::memory_order_release);
}

void PedaLMProcessor::releaseResources() {
    mainGraph.releaseResources();
}

void PedaLMProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midiMessages) {
    juce::ScopedNoDenormals noDenormals;
    if (!graphPrepared.load(std::memory_order_acquire))
        return;

    const int numSamples = buffer.getNumSamples();
    if (numSamples <= 0 || buffer.getNumChannels() <= 0)
        return;

    auto processStereoWithEarHooks = [&](juce::AudioBuffer<float>& stereoBuf) {
        const bool capOn = earCaptureActive.load(std::memory_order_acquire);
        int capStartPos = -1;
        int capCopyN = 0;

        if (capOn && earCaptureDryBuf.getNumSamples() > 0) {
            const float* inL = stereoBuf.getReadPointer(0);
            const float* inR = stereoBuf.getNumChannels() > 1 ? stereoBuf.getReadPointer(1) : inL;
            double sumSq = 0.0;
            for (int i = 0; i < numSamples; ++i) {
                const float m = 0.5f * (inL[i] + inR[i]);
                sumSq += static_cast<double>(m) * static_cast<double>(m);
            }
            const float rms = static_cast<float>(std::sqrt(sumSq / std::max(1, numSamples)));
            const float prevLvl = earLiveInputLevel.load(std::memory_order_relaxed);
            earLiveInputLevel.store(prevLvl * 0.65f + std::min(1.0f, rms * 8.0f) * 0.35f, std::memory_order_relaxed);

            bool triggered = earCaptureTriggered.load(std::memory_order_relaxed);
            if (!triggered && rms > 0.0045f) {
                triggered = true;
                earCaptureTriggered.store(true, std::memory_order_release);
            }
            if (triggered) {
                const int wpos = earCaptureWritePos.load(std::memory_order_relaxed);
                const int targetN = std::min(earCaptureTargetSamples.load(std::memory_order_relaxed),
                                             earCaptureDryBuf.getNumSamples());
                if (wpos < targetN) {
                    capStartPos = wpos;
                    capCopyN = std::min(numSamples, targetN - wpos);
                    earCaptureDryBuf.copyFrom(0, capStartPos, stereoBuf, 0, 0, capCopyN);
                    earCaptureDryBuf.copyFrom(1, capStartPos, stereoBuf, stereoBuf.getNumChannels() > 1 ? 1 : 0, 0, capCopyN);
                }
            }
        }

        mainGraph.processBlock(stereoBuf, midiMessages);

        if (capStartPos >= 0 && capCopyN > 0) {
            earCaptureWetBuf.copyFrom(0, capStartPos, stereoBuf, 0, 0, capCopyN);
            earCaptureWetBuf.copyFrom(1, capStartPos, stereoBuf, stereoBuf.getNumChannels() > 1 ? 1 : 0, 0, capCopyN);
            const int newPos = capStartPos + capCopyN;
            earCaptureWritePos.store(newPos, std::memory_order_release);
            const int targetN = std::min(earCaptureTargetSamples.load(std::memory_order_relaxed),
                                         earCaptureDryBuf.getNumSamples());
            if (newPos >= targetN) {
                earCaptureReady.store(true, std::memory_order_release);
                earCaptureActive.store(false, std::memory_order_release);
            }
        }

        // Mix optional audition preview of separated guitar segment (non-blocking try_lock!)
        if (earPreviewPlaying.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(earPreviewMutex, std::try_to_lock);
            if (lk.owns_lock() && earPreviewBuf.getNumSamples() > 0) {
                const int rpos = earPreviewReadPos.load(std::memory_order_relaxed);
                const int rem = earPreviewBuf.getNumSamples() - rpos;
                if (rem <= 0) {
                    earPreviewPlaying.store(false, std::memory_order_release);
                } else {
                    const int nMix = std::min(numSamples, rem);
                    stereoBuf.addFrom(0, 0, earPreviewBuf, 0, rpos, nMix, 0.55f);
                    if (stereoBuf.getNumChannels() > 1)
                        stereoBuf.addFrom(1, 0, earPreviewBuf, earPreviewBuf.getNumChannels() > 1 ? 1 : 0, rpos, nMix, 0.55f);
                    earPreviewReadPos.store(rpos + nMix, std::memory_order_relaxed);
                    if (rpos + nMix >= earPreviewBuf.getNumSamples())
                        earPreviewPlaying.store(false, std::memory_order_release);
                }
            }
        }
    };

    // Adapt mono host buffers transparently into stereo using pre-allocated work buffer (zero RT heap allocation!)
    if (buffer.getNumChannels() == 1) {
        if (monoWorkBuffer.getNumChannels() >= 2 && monoWorkBuffer.getNumSamples() >= numSamples) {
            monoWorkBuffer.copyFrom(0, 0, buffer, 0, 0, numSamples);
            monoWorkBuffer.copyFrom(1, 0, buffer, 0, 0, numSamples);
            juce::AudioBuffer<float> stereoView(monoWorkBuffer.getArrayOfWritePointers(), 2, numSamples);
            processStereoWithEarHooks(stereoView);
            buffer.copyFrom(0, 0, stereoView, 0, 0, numSamples);
        } else {
            juce::AudioBuffer<float> stereoBuf(2, numSamples);
            stereoBuf.copyFrom(0, 0, buffer, 0, 0, numSamples);
            stereoBuf.copyFrom(1, 0, buffer, 0, 0, numSamples);
            processStereoWithEarHooks(stereoBuf);
            buffer.copyFrom(0, 0, stereoBuf, 0, 0, numSamples);
        }
    } else {
        if ((standaloneMonoIn.load(std::memory_order_relaxed) || getTotalNumInputChannels() == 1)
            && buffer.getNumChannels() >= 2) {
            buffer.copyFrom(1, 0, buffer, 0, 0, numSamples);
        }
        processStereoWithEarHooks(buffer);
    }
}

juce::AudioProcessorEditor* PedaLMProcessor::createEditor() {
    return new PedaLMEditor(*this);
}

void PedaLMProcessor::getStateInformation(juce::MemoryBlock& destData) {
    auto root = std::make_unique<juce::DynamicObject>();
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        root->setProperty("dsl", currentDsl);
        root->setProperty("think", lastThink);
        root->setProperty("graph", lastCompiledGraph);
    }
    root->setProperty("input_trim_db", getInputTrimDb());
    root->setProperty("output_gain_db", getOutputGainDb());
    const auto s = juce::JSON::toString(juce::var(root.release()), true);
    destData.replaceAll(s.toRawUTF8(), s.getNumBytesAsUTF8());
}

void PedaLMProcessor::setStateInformation(const void* data, int sizeInBytes) {
    if (data == nullptr || sizeInBytes <= 0)
        return;
    const auto s = juce::String::fromUTF8(static_cast<const char*>(data), sizeInBytes);
    const auto parsed = juce::JSON::parse(s);
    if (auto* obj = parsed.getDynamicObject()) {
        if (obj->hasProperty("input_trim_db"))
            setInputTrimDb(static_cast<float>(obj->getProperty("input_trim_db")));
        if (obj->hasProperty("output_gain_db"))
            setOutputGainDb(static_cast<float>(obj->getProperty("output_gain_db")));

        // Standalone ALWAYS opens cleanly into the empty Init preset (preserving user I/O trim/gain);
        // DAW VST3 hosts continue to restore saved per-track project chains cleanly.
        if (wrapperType == wrapperType_Standalone)
            return;

        if (obj->hasProperty("dsl") && obj->getProperty("dsl").toString().trim().isNotEmpty())
            initRigBootstrapped.store(true, std::memory_order_release);
        const auto dsl = obj->getProperty("dsl").toString();
        const auto think = obj->getProperty("think").toString();
        const auto graphV = obj->getProperty("graph");
        if (graphV.isObject()) {
            auto guard = aliveGuard;
            juce::MessageManager::callAsync([this, guard, graphV, dsl, think]() {
                {
                    std::lock_guard<std::mutex> lk(guard->mutex);
                    if (!guard->alive) return;
                }
                applyCompiledGraph(graphV, dsl, think);
            });
        }
    }
}

// ---------------------------------------------------------------------------
// Local Plugin Scanner (VST3 + MOD Desktop LV2)
// ---------------------------------------------------------------------------
int PedaLMProcessor::scanLocalPlugins(bool forceRescan) {
    // Prune stale entries whose VST3 file no longer exists on disk; avoid unloading & reloading
    // already-cached commercial VST3 DLLs (Neural DSP / Yamaha / iLok) in-process, which can
    // break DLL static state on subsequent LoadLibrary() calls!
    if (forceRescan) {
        juce::Array<juce::PluginDescription> toRemove;
        for (const auto& d : knownPlugins.getTypes()) {
            if (d.pluginFormatName.containsIgnoreCase("VST3")) {
                if (!juce::File(d.fileOrIdentifier).exists())
                    toRemove.add(d);
            }
        }
        for (const auto& d : toRemove)
            knownPlugins.removeType(d);
    }

    for (auto* fmt : formatManager.getFormats()) {
        juce::FileSearchPath searchPath;
        const bool isLv2 = fmt->getName().containsIgnoreCase("LV2");
        const bool isVst3 = fmt->getName().containsIgnoreCase("VST3");

        if (isLv2) {
            for (const auto& d : extraLv2Dirs) {
                juce::File dir(d);
                if (dir.isDirectory())
                    searchPath.add(dir);
            }
            if (!managedLv2Mode && searchPath.getNumPaths() == 0)
                searchPath = fmt->getDefaultLocationsToSearch();
        } else if (isVst3) {
            for (const auto& d : extraVst3Dirs) {
                juce::File dir(d);
                if (dir.isDirectory())
                    searchPath.add(dir);
            }
        } else {
            searchPath = fmt->getDefaultLocationsToSearch();
        }

        juce::StringArray candidates;
        if (searchPath.getNumPaths() > 0) {
            candidates = fmt->searchPathsForPlugins(searchPath, true, false);
            candidates.removeDuplicates(true);
        }

        // Pluggable LV2 live sync: prune any cached LV2 entries whose `.lv2` bundle was removed from
        // `%APPDATA%\PedaLM\lv2\` (or when switching Full -> Curated / None)!
        if (isLv2) {
            juce::Array<juce::PluginDescription> staleLv2;
            for (const auto& d : knownPlugins.getTypes()) {
                if (d.pluginFormatName.containsIgnoreCase("LV2") && !candidates.contains(d.fileOrIdentifier, false))
                    staleLv2.add(d);
            }
            for (const auto& d : staleLv2)
                knownPlugins.removeType(d);
        }
        for (const auto& id : candidates) {
            if (shutdownFlag->load(std::memory_order_acquire))
                break;
            // CRITICAL: Never scan ourselves, host-locked DAW factory bundles, or hardware-only DSP stubs!
            if (id.containsIgnoreCase("RigBot")
                || id.containsIgnoreCase("PedaLM Rack")
                || id.containsIgnoreCase("PedaLMRack")
                || id.containsIgnoreCase("Cubase Plug-in Set")
                || id.containsIgnoreCase("VST Connect")
                || id.containsIgnoreCase("LoopMash FX")
                || id.containsIgnoreCase("vstambiconverter")
                || id.containsIgnoreCase("\\Yamaha\\DSP\\dsp_"))
                continue;

            // Incremental scan: skip plugins already present in plugin_cache.xml
            if (knownPlugins.getTypeForFile(id) != nullptr)
                continue;

            juce::OwnedArray<juce::PluginDescription> descs;
            try {
                fmt->findAllTypesForFile(descs, id);
                for (auto* d : descs) {
                    if (d != nullptr && !d->name.containsIgnoreCase("RigBot") && !d->name.containsIgnoreCase("PedaLM Rack"))
                        knownPlugins.addType(*d);
                }
            } catch (...) {
                // Swallow faulty third-party plugin scan failures gracefully
            }
        }
    }

    // Persist scan cache
    const auto cacheFile = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                               .getChildFile("PedaLM")
                               .getChildFile("plugin_cache.xml");
    cacheFile.getParentDirectory().createDirectory();
    if (auto xml = knownPlugins.createXml())
        xml->writeTo(cacheFile);

    const int n = knownPlugins.getNumTypes();
    setStatusText("Scanned " + juce::String(n) + " local plugins (" + getScannedSummary() + ")");
    return n;
}

juce::var PedaLMProcessor::buildInventoryPayload() {
    auto root = std::make_unique<juce::DynamicObject>();
    juce::Array<juce::var> vst3Arr;
    juce::Array<juce::var> lv2Arr;

    for (const auto& desc : knownPlugins.getTypes()) {
        auto item = std::make_unique<juce::DynamicObject>();
        item->setProperty("name", desc.name);
        item->setProperty("manufacturer", desc.manufacturerName);
        item->setProperty("category", desc.category);
        item->setProperty("is_instrument", desc.isInstrument);
        item->setProperty("file", desc.fileOrIdentifier);
        item->setProperty("identifier", desc.createIdentifierString());

        if (desc.pluginFormatName.containsIgnoreCase("LV2")) {
            item->setProperty("uri", desc.fileOrIdentifier);
            lv2Arr.add(juce::var(item.release()));
        } else if (desc.pluginFormatName.containsIgnoreCase("VST3")) {
            // Do NOT instantiate every unknown third-party VST3 in-process during inventory sync
            // (hardware-DSP or host-locked plugins can block or show modal dialogs).
            // Parameter inspection & slicing run crash-isolated on demand in Gear Pool / Scanner!
            vst3Arr.add(juce::var(item.release()));
        }
    }

    root->setProperty("vst3", vst3Arr);
    root->setProperty("lv2", lv2Arr);
    return juce::var(root.release());
}

bool PedaLMProcessor::postInventoryToUrl(const juce::String& url, const juce::var& payload) {
    const auto res = httpPostJson(url + "/api/inventory", payload, 15000);
    return res.ok;
}

bool PedaLMProcessor::syncInventoryToBackend() {
    return postInventoryToUrl(backendUrl, buildInventoryPayload());
}

// ---------------------------------------------------------------------------
// Native C++20 PedaLMEngine.dll Lifecycle & Client (Zero Python, Zero Socket)
// ---------------------------------------------------------------------------
bool PedaLMProcessor::startNativeEngineAt(const juce::String& dllPath,
                                          const juce::String& resourcesDir,
                                          juce::String& statusOut) {
    if (dllPath.isNotEmpty() || resourcesDir.isNotEmpty())
        NativeEngineClient::get().configure(juce::File(dllPath), juce::File(resourcesDir));
    juce::String err;
    if (!NativeEngineClient::get().ensureLoaded(&err)) {
        statusOut = "Failed to load PedaLMEngine.dll: " + err;
        return false;
    }
    if (!NativeEngineClient::get().startLlm(&err)) {
        statusOut = "Failed to start local GPU inference: " + err;
        return false;
    }
    statusOut = "Engine active";
    return true;
}

bool PedaLMProcessor::startLocalBackend() {
    juce::String msg;
    const bool ok = startNativeEngineAt(nativeEngineDllPath, bundleResourcesDir, msg);
    if (msg.isNotEmpty())
        setStatusText(msg);
    return ok;
}

BackendStatus PedaLMProcessor::queryBackendHealthAt(const juce::String& url) {
    BackendStatus st;
    const auto res = httpGetJson(url + "/api/health", 2500);
    if (!res.ok || !res.json.isObject()) {
        st.error = res.error;
        return st;
    }
    st.reachable = true;
    auto* obj = res.json.getDynamicObject();
    st.modelReady = static_cast<bool>(obj->getProperty("ready"));
    st.modelLoading = static_cast<bool>(obj->getProperty("loading"));
    st.gpuName = obj->getProperty("gpu_name").toString();
    st.computeDevice = obj->getProperty("compute_device").toString();
    if (st.computeDevice.isEmpty())
        st.computeDevice = "gpu";
    st.temperature = static_cast<float>(obj->getProperty("temperature"));
    st.vramMb = static_cast<float>(obj->getProperty("vram_mb"));
    st.lastTtftMs = static_cast<float>(obj->getProperty("last_ttft_ms"));
    st.lastTokS = static_cast<float>(obj->getProperty("last_tok_s"));
    st.kvCacheStatus = obj->getProperty("kv_cache_status").toString();
    st.kvCacheTokens = static_cast<int>(obj->getProperty("kv_cache_tokens"));
    st.kvCacheRestoreMs = static_cast<float>(obj->getProperty("kv_cache_restore_ms"));
    st.kvBuildInProgress = static_cast<bool>(obj->getProperty("kv_build_in_progress"));
    st.kvBuildProgress = static_cast<int>(obj->getProperty("kv_build_progress"));
    st.kvCacheNeedsRefresh = static_cast<bool>(obj->getProperty("kv_cache_needs_refresh"));
    st.kvCacheNeedsFirstBuild = static_cast<bool>(obj->getProperty("kv_cache_needs_first_build"));
    st.prebaked121Available = static_cast<bool>(obj->getProperty("prebaked_121_available"));
    st.error = obj->getProperty("error").toString();

    if (auto* inv = obj->getProperty("inventory").getDynamicObject()) {
        if (auto* suites = inv->getProperty("ndsp_suites").getArray())
            st.ndspSuites = suites->size();
        st.ndspSlices = static_cast<int>(inv->getProperty("ndsp_slices"));
        st.lv2Matched = static_cast<int>(inv->getProperty("lv2_pedalm_matched"));
        st.lv2Total = static_cast<int>(inv->getProperty("lv2_installed_total_uris"));
        st.userSliced = static_cast<int>(inv->getProperty("user_sliced_count"));
        st.genericVst3 = static_cast<int>(inv->getProperty("generic_vst3_count"));
    }
    return st;
}

BackendStatus PedaLMProcessor::queryBackendHealth() {
    return queryBackendHealthAt(backendUrl);
}

OrchestrateOutcome PedaLMProcessor::requestOrchestrate(const juce::String& prompt,
                                                       const juce::String& poolMode,
                                                       bool multiTurnEdit) {
    OrchestrateOutcome out;
    out.prompt = prompt;

    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("prompt", prompt);
    req->setProperty("pool_mode", poolMode);
    req->setProperty("current_dsl", multiTurnEdit ? getCurrentDsl() : juce::String());
    req->setProperty("max_devices", 180);
    req->setProperty("max_new_tokens", 1024);
    req->setProperty("use_trie", true);

    const auto res = httpPostJson(backendUrl + "/api/orchestrate", juce::var(req.release()), 120000);
    if (!res.ok || !res.json.isObject()) {
        out.error = res.error.isNotEmpty() ? res.error : res.rawBody;
        return out;
    }

    auto* obj = res.json.getDynamicObject();
    out.ok = static_cast<bool>(obj->getProperty("ok"));
    out.think = obj->getProperty("think").toString();
    out.dsl = obj->getProperty("dsl").toString();
    out.error = obj->getProperty("error").toString();
    out.graphVar = obj->getProperty("graph");

    if (auto* m = obj->getProperty("metrics").getDynamicObject()) {
        const double elapsed = static_cast<double>(m->getProperty("elapsed_s"));
        const double tokS = static_cast<double>(m->getProperty("tok_s"));
        const double ttft = static_cast<double>(m->getProperty("ttft_ms"));
        const double vram = static_cast<double>(m->getProperty("vram_mb"));
        const int ptok = static_cast<int>(m->getProperty("prefix_tokens"));
        const bool hit = static_cast<bool>(m->getProperty("cache_hit"));
        out.metricsSummary = juce::String(elapsed, 2) + "s | "
                           + juce::String(tokS, 1) + " tok/s | TTFT "
                           + juce::String((int)ttft) + "ms | "
                           + juce::String(ptok) + " ctx (" + (hit ? "KV-HIT" : "PREFILL") + ") | VRAM "
                           + juce::String((int)vram) + "MB";
    }

    {
        std::lock_guard<std::mutex> lk(stateMutex);
        lastMetrics = out.metricsSummary;
    }
    return out;
}

bool PedaLMProcessor::orchestrateStreamAt(const juce::String& url,
                                          const juce::String& prompt,
                                          const juce::String& poolMode,
                                          const juce::String& dslToSend,
                                          const std::function<bool(const juce::var&)>& onEvent,
                                          const juce::Array<juce::var>& history,
                                          float temperature,
                                          bool regenerate) {
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("prompt", prompt);
    req->setProperty("pool_mode", poolMode);
    req->setProperty("current_dsl", dslToSend);
    if (!history.isEmpty())
        req->setProperty("history", history);
    if (temperature >= 0.0f)
        req->setProperty("temperature", static_cast<double>(temperature));
    if (regenerate)
        req->setProperty("regenerate", true);
    req->setProperty("max_devices", 180);
    req->setProperty("max_new_tokens", 768);
    req->setProperty("use_trie", true);

    return httpPostStreamLines(
        url + "/api/orchestrate_stream",
        juce::var(req.release()),
        [&onEvent](const juce::String& line) -> bool {
            const auto parsed = juce::JSON::parse(line);
            if (parsed.isObject() && onEvent)
                return onEvent(parsed);
            return true;
        },
        120000);
}

bool PedaLMProcessor::requestOrchestrateStream(const juce::String& prompt,
                                               const juce::String& poolMode,
                                               bool multiTurnEdit,
                                               const std::function<void(const juce::var&)>& onEvent,
                                               const juce::Array<juce::var>& history,
                                               const juce::String& currentDslOverride,
                                               float temperature) {
    const auto dslToSend = currentDslOverride.isNotEmpty()
                               ? currentDslOverride
                               : (multiTurnEdit ? getCurrentDsl() : juce::String());
    return orchestrateStreamAt(
        backendUrl, prompt, poolMode, dslToSend,
        [&onEvent](const juce::var& v) -> bool {
            if (onEvent) onEvent(v);
            return true;
        },
        history, temperature);
}

bool PedaLMProcessor::setComputeDeviceAt(const juce::String& url, const juce::String& device, juce::String& statusOut) {
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("device", device);
    const auto res = httpPostJson(url + "/api/compute_device", juce::var(req.release()), 45000);
    if (!res.ok || !res.json.isObject()) {
        statusOut = res.error.isNotEmpty() ? res.error : res.rawBody;
        return false;
    }
    auto* obj = res.json.getDynamicObject();
    const bool ok = static_cast<bool>(obj->getProperty("ok"));
    statusOut = obj->getProperty("gpu_name").toString();
    if (!ok && obj->hasProperty("error"))
        statusOut = obj->getProperty("error").toString();
    return ok;
}

bool PedaLMProcessor::requestSetComputeDevice(const juce::String& device, juce::String& statusOut) {
    return setComputeDeviceAt(backendUrl, device, statusOut);
}

void PedaLMProcessor::cancelStreamAt(const juce::String& url) {
    auto req = std::make_unique<juce::DynamicObject>();
    httpPostJson(url + "/api/cancel_stream", juce::var(req.release()), 2000);
}

bool PedaLMProcessor::setTemperatureAt(const juce::String& url, float temp) {
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("temperature", static_cast<double>(juce::jlimit(0.0f, 1.0f, temp)));
    const auto res = httpPostJson(url + "/api/settings", juce::var(req.release()), 5000);
    return res.ok;
}

bool PedaLMProcessor::requestSetTemperature(float temp) {
    return setTemperatureAt(backendUrl, temp);
}

bool PedaLMProcessor::refreshKvCacheAt(const juce::String& url, const juce::String& poolMode, juce::String& summaryOut) {
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("pool_mode", poolMode);
    req->setProperty("max_devices", 180);
    const auto res = httpPostJson(url + "/api/kv_cache/refresh", juce::var(req.release()), 600000);
    if (!res.ok || !res.json.isObject()) {
        summaryOut = res.error.isNotEmpty() ? res.error : res.rawBody;
        return false;
    }
    auto* obj = res.json.getDynamicObject();
    const bool ok = static_cast<bool>(obj->getProperty("ok"));
    if (ok) {
        const double ms = static_cast<double>(obj->getProperty("prefill_ms"));
        const int cnt = static_cast<int>(obj->getProperty("pool_count"));
        summaryOut = juce::String::formatted("%d gear (%.0f ms)", cnt, ms);
    } else {
        summaryOut = obj->getProperty("error").toString();
    }
    return ok;
}

bool PedaLMProcessor::requestRefreshKvCache(const juce::String& poolMode, juce::String& summaryOut) {
    return refreshKvCacheAt(backendUrl, poolMode, summaryOut);
}

float PedaLMProcessor::getAudioLatencyMs() const {
    const int graphLat = std::max(0, getLatencySamples());
    if (gStandaloneRealLatencyMsFn) {
        const float rtl = gStandaloneRealLatencyMsFn(graphLat);
        if (rtl > 0.0f)
            return rtl;
    }
    const double sr = std::max(8000.0, currentSampleRate);
    const int totalSamples = graphLat + std::max(0, currentBlockSize);
    return static_cast<float>(1000.0 * static_cast<double>(totalSamples) / sr);
}

OrchestrateOutcome PedaLMProcessor::compileDslAt(const juce::String& url, const juce::String& dslText) {
    OrchestrateOutcome out;
    out.dsl = dslText;
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("dsl", dslText);
    const auto res = httpPostJson(url + "/api/compile_dsl", juce::var(req.release()), 15000);
    if (!res.ok || !res.json.isObject()) {
        out.error = res.error.isNotEmpty() ? res.error : res.rawBody;
        return out;
    }
    auto* obj = res.json.getDynamicObject();
    out.ok = static_cast<bool>(obj->getProperty("ok"));
    out.dsl = obj->getProperty("dsl").toString();
    out.graphVar = obj->getProperty("graph");
    return out;
}

OrchestrateOutcome PedaLMProcessor::requestCompileDsl(const juce::String& dslText) {
    return compileDslAt(backendUrl, dslText);
}

// ---------------------------------------------------------------------------
// Real-Time Graph Builder (VST3 + MOD Desktop LV2 + Serial/Parallel SP-Tree)
// ---------------------------------------------------------------------------
juce::String PedaLMProcessor::toSnake(const juce::String& s) {
    juce::String out;
    bool prevUnderscore = true;
    for (int i = 0; i < s.length(); ++i) {
        const auto c = juce::CharacterFunctions::toLowerCase(s[i]);
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            out += c;
            prevUnderscore = false;
        } else if (!prevUnderscore) {
            out += '_';
            prevUnderscore = true;
        }
    }
    return out.trimCharactersAtEnd("_");
}

void PedaLMProcessor::applyParamsToInstance(juce::AudioPluginInstance& inst,
                                            const juce::var& resetParams,
                                            const juce::var& fixedParams,
                                            const juce::var& targetParams) {
    std::unordered_map<std::string, juce::AudioProcessorParameter*> bySnake;
    std::unordered_map<std::string, juce::AudioProcessorParameter*> byExactLower;
    std::unordered_map<std::string, juce::AudioProcessorParameter*> bySymbol;

    for (auto* p : inst.getParameters()) {
        if (p == nullptr) continue;
        const auto rawName = p->getName(256);
        byExactLower[rawName.toLowerCase().toStdString()] = p;
        bySnake[toSnake(rawName).toStdString()] = p;
        juce::String pid;
        if (auto* hp = dynamic_cast<juce::HostedAudioProcessorParameter*>(p))
            pid = hp->getParameterID();
        else if (auto* pwid = dynamic_cast<juce::AudioProcessorParameterWithID*>(p))
            pid = pwid->getParameterID();

        if (pid.isNotEmpty()) {
            bySymbol[pid.toStdString()] = p;
            if (pid.startsWith("sym:")) {
                auto stripped = pid.fromFirstOccurrenceOf("sym:", false, false);
                bySymbol[stripped.toStdString()] = p;
                bySnake[toSnake(stripped).toStdString()] = p;
            } else {
                bySnake[toSnake(pid).toStdString()] = p;
            }
        }
    }

    auto* bypassParam = inst.getBypassParameter();

    auto findParam = [&](const juce::String& sym, const juce::String& vstKey, const juce::String& juceName) -> juce::AudioProcessorParameter* {
        if (sym.isNotEmpty()) {
            auto it = bySymbol.find(sym.toStdString());
            if (it != bySymbol.end()) return it->second;
            auto it2 = bySymbol.find(("sym:" + sym).toStdString());
            if (it2 != bySymbol.end()) return it2->second;
        }
        if (juceName.isNotEmpty()) {
            auto it = byExactLower.find(juceName.toLowerCase().toStdString());
            if (it != byExactLower.end()) return it->second;
        }
        if (vstKey.isNotEmpty()) {
            auto it = bySnake.find(vstKey.toLowerCase().toStdString());
            if (it != bySnake.end()) return it->second;
            auto it2 = bySnake.find(toSnake(vstKey).toStdString());
            if (it2 != bySnake.end()) return it2->second;
        }
        if (sym.isNotEmpty()) {
            auto it = bySnake.find(toSnake(sym).toStdString());
            if (it != bySnake.end()) return it->second;
        }
        return nullptr;
    };

    auto applyList = [&](const juce::var& listVar) {
        if (auto* arr = listVar.getArray()) {
            for (const auto& item : *arr) {
                auto* obj = item.getDynamicObject();
                if (obj == nullptr) continue;
                const auto sym = obj->getProperty("symbol").toString();
                const auto vk = obj->getProperty("vst_key").toString();
                const auto jn = obj->getProperty("juce_name").toString();
                const float rawVal = juce::jlimit(0.0f, 1.0f, static_cast<float>(obj->getProperty("raw_value")));
                if (auto* param = findParam(sym, vk, jn)) {
                    // Never accidentally bypass a hosted LV2/VST3 via its inverted bypass param
                    if (param == bypassParam)
                        continue;
                    param->setValue(rawVal);
                }
            }
        }
    };

    applyList(resetParams);
    applyList(fixedParams);
    applyList(targetParams);

    // Ensure hosted plugin itself is ACTIVE (not bypassed; JUCE LV2BypassParameter uses 0.0f = active!)
    if (bypassParam != nullptr)
        bypassParam->setValue(0.0f);
}

std::optional<juce::PluginDescription> PedaLMProcessor::findDescriptionForFx(const juce::var& fxVar) const {
    auto* obj = fxVar.getDynamicObject();
    if (obj == nullptr) return std::nullopt;
    const auto fmt = obj->getProperty("format").toString();
    const auto fileStr = obj->getProperty("file").toString();
    const auto bundleStr = obj->getProperty("bundle").toString();
    const auto lv2Uri = obj->getProperty("lv2_uri").toString();
    const auto ident = obj->getProperty("identifier").toString();

    const auto types = knownPlugins.getTypes();
    for (const auto& desc : types) {
        if (fmt == "lv2") {
            if (lv2Uri.isNotEmpty() && desc.fileOrIdentifier == lv2Uri)
                return desc;
        } else {
            if (ident.isNotEmpty() && desc.createIdentifierString() == ident)
                return desc;
            if (fileStr.isNotEmpty() && desc.fileOrIdentifier.equalsIgnoreCase(fileStr))
                return desc;
            if (bundleStr.isNotEmpty() && juce::File(desc.fileOrIdentifier).getFileName().equalsIgnoreCase(bundleStr))
                return desc;
        }
    }
    return std::nullopt;
}

juce::AudioPluginInstance* PedaLMProcessor::unwrapNodeProcessor(juce::AudioProcessor* proc) {
    if (auto* borrowed = dynamic_cast<BorrowedPluginNode*>(proc))
        return borrowed->getTarget();
    return dynamic_cast<juce::AudioPluginInstance*>(proc);
}

static juce::String makeFxPoolKey(const juce::DynamicObject* obj) {
    if (obj == nullptr) return {};
    const auto fmt = obj->getProperty("format").toString();
    if (fmt == "lv2") {
        const auto uri = obj->getProperty("lv2_uri").toString();
        const auto asset = obj->getProperty("lv2_asset_path").toString().toLowerCase();
        if (asset.isNotEmpty())
            return "lv2::" + uri + "::" + asset;
        if (auto* fp = obj->getProperty("fixed_params").getArray(); fp != nullptr && !fp->isEmpty()) {
            const auto plug = obj->getProperty("plugin").toString().toLowerCase();
            if (plug.isNotEmpty())
                return "lv2::" + uri + "::" + plug;
        }
        return "lv2::" + uri;
    }
    return fmt + "::" + obj->getProperty("file").toString().toLowerCase();
}

PedaLMProcessor::PooledInstance* PedaLMProcessor::acquirePooledInstance(const juce::var& fxVar, juce::String& errOut, bool* wasNewlyCreatedOut) {
    if (wasNewlyCreatedOut != nullptr) *wasNewlyCreatedOut = false;
    auto* obj = fxVar.getDynamicObject();
    if (obj == nullptr) {
        errOut = "Invalid fx JSON object";
        return nullptr;
    }

    const auto fmt = obj->getProperty("format").toString();
    const auto poolKey = makeFxPoolKey(obj);

    // 1) Reuse an idle instance already resident in our process pool (0ms instant rig switch, zero NDSP unload!)
    for (auto& entry : instancePool) {
        if (entry && !entry->inUse && entry->poolKey == poolKey && entry->instance != nullptr) {
            entry->inUse = true;
            return entry.get();
        }
    }

    std::optional<juce::PluginDescription> found = findDescriptionForFx(fxVar);

    if (!found.has_value()) {
        const auto targetId = (fmt == "lv2") ? obj->getProperty("lv2_uri").toString()
                                             : obj->getProperty("file").toString();
        for (auto* pf : formatManager.getFormats()) {
            const bool wantLv2 = (fmt == "lv2");
            if (wantLv2 != pf->getName().containsIgnoreCase("LV2"))
                continue;
            juce::OwnedArray<juce::PluginDescription> descs;
            pf->findAllTypesForFile(descs, targetId);
            for (auto* d : descs) {
                if (d != nullptr) {
                    knownPlugins.addType(*d);
                    if (!wantLv2 || d->fileOrIdentifier == targetId) {
                        found = *d;
                        break;
                    }
                }
            }
            if (found.has_value()) break;
        }
    }

    if (!found.has_value()) {
        errOut = "Plugin not installed/found: " + obj->getProperty("plugin").toString();
        return nullptr;
    }

    auto inst = formatManager.createPluginInstance(*found, currentSampleRate, currentBlockSize, errOut);
    if (!inst)
        return nullptr;

    inst->enableAllBuses();
    const int nIn = std::min(2, std::max(1, inst->getTotalNumInputChannels()));
    const int nOut = std::min(2, std::max(1, inst->getTotalNumOutputChannels()));
    inst->setPlayConfigDetails(nIn, nOut, currentSampleRate, currentBlockSize);
    // Prepare right upon creation so swapping it into mainGraph never blocks audio later!
    inst->prepareToPlay(currentSampleRate, currentBlockSize);

    // If this is an asset-backed LV2 neural model (AIDA-X .json / NAM .nam / Cabinet IR),
    // restore its external model path cleanly using the standard LV2 Worker + Atom protocol:
    // 1) Pump one silent block FIRST so the plugin's notify atom forge is initialized and
    //    any default-state worker request settles safely;
    // 2) Call setStateInformation() in normal realtime worker mode (NOT setNonRealtime(true),
    //    because plugins like AIDA-X write notify atoms inside work_response() right after run());
    // 3) Pump silent blocks with short sleeps so the worker finishes loading the neural model
    //    and processResponses() swaps it cleanly into DSP before audio starts.
    const auto stateProp = obj->getProperty("lv2_state_prop").toString();
    const auto assetPath = obj->getProperty("lv2_asset_path").toString();
    if (fmt == "lv2" && stateProp.isNotEmpty() && assetPath.isNotEmpty()) {
        const int settleCh = std::max(1, std::max(nIn, nOut));
        juce::AudioBuffer<float> settleBuf(settleCh, std::max(64, currentBlockSize));
        juce::MidiBuffer settleMidi;

        // 1) Prime notify atom port & drain any default-state worker response
        for (int w = 0; w < 2; ++w) {
            settleBuf.clear();
            settleMidi.clear();
            inst->processBlock(settleBuf, settleMidi);
            juce::Thread::sleep(15);
        }

        // 2) Restore our exact .json / .nam model path via LV2 Turtle state
        const auto baseUri = obj->getProperty("lv2_uri").toString();
        const auto normPath = assetPath.replaceCharacter('\\', '/').replace("\"", "\\\"");
        juce::String ttl;
        ttl << "@prefix atom: <http://lv2plug.in/ns/ext/atom#> .\n"
            << "@prefix lv2: <http://lv2plug.in/ns/lv2core#> .\n"
            << "@prefix pset: <http://lv2plug.in/ns/ext/presets#> .\n"
            << "@prefix state: <http://lv2plug.in/ns/ext/state#> .\n\n"
            << "<urn:pedalm:state>\n"
            << "    a pset:Preset ;\n"
            << "    lv2:appliesTo <" << baseUri << "> ;\n"
            << "    state:state [\n"
            << "        <" << stateProp << "> \"" << normPath << "\"^^atom:Path\n"
            << "    ] .\n";
        inst->setStateInformation(ttl.toRawUTF8(), static_cast<int>(ttl.getNumBytesAsUTF8()));

        // 3) Let background LV2 worker finish loading & processResponses() swap model cleanly
        for (int w = 0; w < 12; ++w) {
            juce::Thread::sleep(15);
            settleBuf.clear();
            settleMidi.clear();
            inst->processBlock(settleBuf, settleMidi);
        }
    }

    auto pooled = std::make_unique<PooledInstance>();
    pooled->poolKey = poolKey;
    pooled->instance = std::move(inst);
    pooled->inUse = true;
    pooled->prepared = true;
    auto* rawPtr = pooled.get();
    instancePool.push_back(std::move(pooled));
    if (wasNewlyCreatedOut != nullptr) *wasNewlyCreatedOut = true;
    return rawPtr;
}

void PedaLMProcessor::prewarmFxNode(const juce::var& fxNodeVar) {
    auto* obj = fxNodeVar.getDynamicObject();
    if (obj == nullptr) return;
    const auto poolKey = makeFxPoolKey(obj);
    for (auto& entry : instancePool) {
        if (entry && entry->poolKey == poolKey && entry->instance != nullptr)
            return; // Already warm in pool
    }
    juce::String err;
    if (auto* pooled = acquirePooledInstance(fxNodeVar, err)) {
        // Leave idle in pool so applyCompiledGraph grabs it in 0ms!
        pooled->inUse = false;
    }
}

void PedaLMProcessor::reapplyAllNodeParams(bool vst3Only) {
    std::vector<std::pair<juce::AudioProcessorGraph::NodeID, juce::var>> specsCopy;
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        specsCopy = activeNodeParamSpecs;
    }
    for (const auto& kv : specsCopy) {
        if (auto* obj = kv.second.getDynamicObject()) {
            if (vst3Only && obj->getProperty("format").toString() == "lv2")
                continue;
            if (auto* node = mainGraph.getNodeForId(kv.first)) {
                if (auto* inst = unwrapNodeProcessor(node->getProcessor())) {
                    applyParamsToInstance(*inst,
                                          obj->getProperty("reset_params"),
                                          obj->getProperty("fixed_params"),
                                          obj->getProperty("params"));
                }
            }
        }
    }
}

void PedaLMProcessor::connectStereo(juce::AudioProcessorGraph::NodeID src, juce::AudioProcessorGraph::NodeID dst) {
    auto* srcNode = mainGraph.getNodeForId(src);
    auto* dstNode = mainGraph.getNodeForId(dst);
    if (srcNode == nullptr || dstNode == nullptr)
        return;

    const int sOut = srcNode->getProcessor()->getTotalNumOutputChannels();
    const int dIn = dstNode->getProcessor()->getTotalNumInputChannels();
    if (sOut <= 0 || dIn <= 0)
        return;

    if (sOut >= 2 && dIn >= 2) {
        const bool c0 = mainGraph.addConnection({ { src, 0 }, { dst, 0 } }, juce::AudioProcessorGraph::UpdateKind::sync);
        const bool c1 = mainGraph.addConnection({ { src, 1 }, { dst, 1 } }, juce::AudioProcessorGraph::UpdateKind::sync);
        juce::ignoreUnused(c0, c1);
    } else if (sOut == 1 && dIn >= 2) {
        mainGraph.addConnection({ { src, 0 }, { dst, 0 } }, juce::AudioProcessorGraph::UpdateKind::sync);
        mainGraph.addConnection({ { src, 0 }, { dst, 1 } }, juce::AudioProcessorGraph::UpdateKind::sync);
    } else if (sOut >= 2 && dIn == 1) {
        mainGraph.addConnection({ { src, 0 }, { dst, 0 } }, juce::AudioProcessorGraph::UpdateKind::sync);
        mainGraph.addConnection({ { src, 1 }, { dst, 0 } }, juce::AudioProcessorGraph::UpdateKind::sync);
    } else {
        mainGraph.addConnection({ { src, 0 }, { dst, 0 } }, juce::AudioProcessorGraph::UpdateKind::sync);
    }
}

juce::AudioProcessorGraph::NodeID PedaLMProcessor::buildSubTree(const juce::var& seqItems,
                                                                juce::AudioProcessorGraph::NodeID inputNodeId,
                                                                std::vector<ActiveBlockInfo>& blocksOut,
                                                                std::vector<std::pair<juce::AudioProcessorGraph::NodeID, juce::var>>& pendingParamSpecs,
                                                                int& colCursor,
                                                                int branchRow,
                                                                int totalBranches) {
    auto curNodeId = inputNodeId;
    auto* arr = seqItems.getArray();
    if (arr == nullptr)
        return curNodeId;

    for (const auto& item : *arr) {
        auto* obj = item.getDynamicObject();
        if (obj == nullptr) continue;
        const auto kind = obj->getProperty("type").toString();

        if (kind == "fx") {
            ActiveBlockInfo info;
            info.id = obj->getProperty("id").toString();
            info.pluginName = obj->getProperty("plugin").toString();
            info.displayName = obj->getProperty("display_name").toString();
            info.officialName = obj->getProperty("official_name").toString();
            if (info.displayName.isEmpty())
                info.displayName = info.officialName.isNotEmpty() ? info.officialName : info.pluginName;
            info.hardwareModel = obj->getProperty("hardware_model").toString();
            info.slot = obj->getProperty("slot").toString();
            info.format = obj->getProperty("format").toString();
            info.bundleOrUri = (info.format == "lv2") ? obj->getProperty("lv2_uri").toString()
                                                      : obj->getProperty("bundle").toString();
            info.imagePath = obj->getProperty("image_path").toString();
            info.colIndex = colCursor++;
            info.branchRow = branchRow;
            info.totalBranches = totalBranches;

            if (auto* pArr = obj->getProperty("params").getArray()) {
                for (const auto& pv : *pArr) {
                    if (auto* po = pv.getDynamicObject()) {
                        ActiveKnobState ks;
                        ks.symbol = po->getProperty("symbol").toString();
                        ks.vstKey = po->getProperty("vst_key").toString();
                        ks.juceName = po->getProperty("juce_name").toString();
                        ks.displayLabel = po->getProperty("display_label").toString();
                        ks.value = static_cast<float>(po->getProperty("value"));
                        ks.defaultVal = po->hasProperty("default") ? static_cast<float>(po->getProperty("default")) : ks.value;
                        ks.minVal = static_cast<float>(po->getProperty("min"));
                        ks.maxVal = static_cast<float>(po->getProperty("max"));
                        ks.rawValue = static_cast<float>(po->getProperty("raw_value"));
                        ks.isToggled = static_cast<bool>(po->getProperty("is_toggled"));
                        ks.tuned = static_cast<bool>(po->getProperty("tuned"));
                        info.params.push_back(std::move(ks));
                    }
                }
            }

            juce::String err;
            if (auto* pooled = acquirePooledInstance(item, err)) {
                auto wrapper = std::make_unique<BorrowedPluginNode>(pooled->instance.get(), pooled->prepared);
                auto nodePtr = mainGraph.addNode(std::move(wrapper), {}, juce::AudioProcessorGraph::UpdateKind::sync);
                if (nodePtr != nullptr) {
                    connectStereo(curNodeId, nodePtr->nodeID);
                    curNodeId = nodePtr->nodeID;
                    info.nodeId = nodePtr->nodeID;
                    info.loadOk = true;
                    pendingParamSpecs.emplace_back(nodePtr->nodeID, item);
                } else {
                    info.loadError = "AudioProcessorGraph::addNode failed";
                }
            } else {
                info.loadError = err;
            }
            blocksOut.push_back(std::move(info));
        } else if (kind == "split") {
            auto* branches = obj->getProperty("branches").getArray();
            if (branches == nullptr || branches->isEmpty())
                continue;

            auto sumNode = mainGraph.addNode(std::make_unique<BranchGainPanNode>(1.0f, 0.0f), {}, juce::AudioProcessorGraph::UpdateKind::sync);
            const int startCol = colCursor;
            int maxBranchCol = startCol;
            const int nBr = branches->size();
            for (int bi = 0; bi < nBr; ++bi) {
                auto* bo = (*branches)[bi].getDynamicObject();
                if (bo == nullptr) continue;
                const float w = static_cast<float>(bo->getProperty("w"));
                const float pan = static_cast<float>(bo->getProperty("pan"));
                int brCol = startCol;
                const auto branchTail = buildSubTree(bo->getProperty("items"), curNodeId, blocksOut, pendingParamSpecs, brCol, bi, nBr);
                maxBranchCol = std::max(maxBranchCol, brCol);
                auto gpNode = mainGraph.addNode(std::make_unique<BranchGainPanNode>(w, pan), {}, juce::AudioProcessorGraph::UpdateKind::sync);
                connectStereo(branchTail, gpNode->nodeID);
                connectStereo(gpNode->nodeID, sumNode->nodeID);
            }
            colCursor = maxBranchCol;
            curNodeId = sumNode->nodeID;
        }
    }
    return curNodeId;
}

bool PedaLMProcessor::applyCompiledGraph(const juce::var& graphVar,
                                         const juce::String& dslText,
                                         const juce::String& thinkText) {
    initRigBootstrapped.store(true, std::memory_order_release);
    // Fast-Path: If the new graph is a flat serial chain with the EXACT SAME plugin topology as the
    // currently loaded live graph (typical multi-turn surgical edit!), update all parameters IN-PLACE
    // with ZERO plugin reload, ZERO audio glitch, and keeping open native GUIs alive!
    if (auto* obj = graphVar.getDynamicObject()) {
        if (auto* items = obj->getProperty("items").getArray()) {
            bool flatMatch = false;
            {
                std::lock_guard<std::mutex> lk(stateMutex);
                if (!activeBlocks.empty() && static_cast<size_t>(items->size()) == activeBlocks.size()) {
                    flatMatch = true;
                    for (int i = 0; i < items->size(); ++i) {
                        auto* fx = (*items)[i].getDynamicObject();
                        if (fx == nullptr || fx->getProperty("type").toString() != "fx") {
                            flatMatch = false;
                            break;
                        }
                        const auto& cur = activeBlocks[(size_t)i];
                        const auto fmt = fx->getProperty("format").toString();
                        const auto key = (fmt == "lv2") ? fx->getProperty("lv2_uri").toString()
                                                        : fx->getProperty("bundle").toString();
                        if (!cur.loadOk || cur.format != fmt || cur.bundleOrUri != key
                            || cur.pluginName != fx->getProperty("plugin").toString()
                            || mainGraph.getNodeForId(cur.nodeId) == nullptr) {
                            flatMatch = false;
                            break;
                        }
                    }
                }
            }

            if (flatMatch) {
                std::vector<std::pair<juce::AudioProcessorGraph::NodeID, juce::var>> updatedSpecs;
                {
                    std::lock_guard<std::mutex> lk(stateMutex);
                    for (int i = 0; i < items->size(); ++i) {
                        auto* fx = (*items)[i].getDynamicObject();
                        auto& blk = activeBlocks[(size_t)i];
                        blk.params.clear();
                        if (auto* pArr = fx->getProperty("params").getArray()) {
                            for (const auto& pv : *pArr) {
                                if (auto* po = pv.getDynamicObject()) {
                                    ActiveKnobState ks;
                                    ks.symbol = po->getProperty("symbol").toString();
                                    ks.vstKey = po->getProperty("vst_key").toString();
                                    ks.juceName = po->getProperty("juce_name").toString();
                                    ks.displayLabel = po->getProperty("display_label").toString();
                                    ks.value = static_cast<float>(po->getProperty("value"));
                                    ks.defaultVal = po->hasProperty("default") ? static_cast<float>(po->getProperty("default")) : ks.value;
                                    ks.minVal = static_cast<float>(po->getProperty("min"));
                                    ks.maxVal = static_cast<float>(po->getProperty("max"));
                                    ks.rawValue = static_cast<float>(po->getProperty("raw_value"));
                                    ks.isToggled = static_cast<bool>(po->getProperty("is_toggled"));
                                    ks.tuned = static_cast<bool>(po->getProperty("tuned"));
                                    blk.params.push_back(std::move(ks));
                                }
                            }
                        }
                        updatedSpecs.emplace_back(blk.nodeId, (*items)[i]);
                    }
                    activeNodeParamSpecs = std::move(updatedSpecs);
                    currentDsl = dslText;
                    lastThink = thinkText;
                    lastCompiledGraph = graphVar;
                    statusText = juce::String::formatted("In-place tweaked %d live blocks (0ms reload!)", (int)activeBlocks.size());
                }
                reapplyAllNodeParams();
                if (onStateChanged)
                    onStateChanged();
                return true;
            }
        }
    }

    closeAllPluginWindows();

    // Pre-instantiate & prepare any un-pooled plugins BEFORE suspending audio processing
    // so mainGraph.suspendProcessing(true) lasts <1ms instead of 150-600ms!
    bool hasFreshThirdPartyVst3 = false;
    {
        std::unordered_map<std::string, int> needCount;
        std::vector<juce::var> fxToWarm;
        std::function<void(const juce::var&)> collectFx;
        collectFx = [&](const juce::var& seqItems) {
            if (auto* arr = seqItems.getArray()) {
                for (const auto& it : *arr) {
                    if (auto* o = it.getDynamicObject()) {
                        const auto kind = o->getProperty("type").toString();
                        if (kind == "fx") {
                            fxToWarm.push_back(it);
                        } else if (kind == "split") {
                            if (auto* brs = o->getProperty("branches").getArray())
                                for (const auto& br : *brs)
                                    if (auto* bo = br.getDynamicObject())
                                        collectFx(bo->getProperty("items"));
                        }
                    }
                }
            }
        };
        if (auto* obj = graphVar.getDynamicObject())
            collectFx(obj->getProperty("items"));

        std::unordered_map<std::string, int> existingCount;
        for (const auto& entry : instancePool)
            if (entry && entry->instance != nullptr)
                existingCount[entry->poolKey.toStdString()]++;

        for (const auto& fxItem : fxToWarm) {
            auto* o = fxItem.getDynamicObject();
            if (!o) continue;
            const auto fmt = o->getProperty("format").toString();
            const auto pk = makeFxPoolKey(o).toStdString();
            const int need = ++needCount[pk];
            if (existingCount[pk] < need) {
                juce::String warmErr;
                bool created = false;
                if (auto* pooled = acquirePooledInstance(fxItem, warmErr, &created)) {
                    pooled->inUse = false;
                    existingCount[pk]++;
                    if (created && fmt != "lv2")
                        hasFreshThirdPartyVst3 = true;
                }
            }
        }
    }

    const float savedTrim = getInputTrimDb();
    const float savedOut = getOutputGainDb();

    ++graphGeneration;
    mainGraph.suspendProcessing(true);
    for (auto& entry : instancePool)
        if (entry) entry->inUse = false;
    mainGraph.setPlayConfigDetails(2, 2, currentSampleRate, currentBlockSize);
    initBaseGraph();
    setInputTrimDb(savedTrim);
    setOutputGainDb(savedOut);
    setOutputMuted(outputMuted.load(std::memory_order_relaxed));

    // Disconnect default trim -> safety bypass link before inserting chain
    for (auto conn : mainGraph.getConnections()) {
        if (conn.source.nodeID == trimNode->nodeID && conn.destination.nodeID == safetyNode->nodeID)
            mainGraph.removeConnection(conn, juce::AudioProcessorGraph::UpdateKind::sync);
    }

    std::vector<ActiveBlockInfo> builtBlocks;
    std::vector<std::pair<juce::AudioProcessorGraph::NodeID, juce::var>> pendingSpecs;
    auto tailId = trimNode->nodeID;
    int colCursor = 0;
    if (auto* obj = graphVar.getDynamicObject()) {
        tailId = buildSubTree(obj->getProperty("items"), trimNode->nodeID, builtBlocks, pendingSpecs, colCursor, 0, 1);
    }
    connectStereo(tailId, safetyNode->nodeID);

    mainGraph.setPlayConfigDetails(2, 2, currentSampleRate, currentBlockSize);
    mainGraph.prepareToPlay(currentSampleRate, currentBlockSize);
    setLatencySamples(std::max(0, mainGraph.getLatencySamples()));

    {
        std::lock_guard<std::mutex> lk(stateMutex);
        activeNodeParamSpecs = std::move(pendingSpecs);
    }
    // Apply all parameters AFTER prepareToPlay so neither LV2 state reload nor VST3 setup overwrites them
    reapplyAllNodeParams(false);
    mainGraph.suspendProcessing(false);

    // ONLY schedule delayed +1.3s parameter re-lock when a brand-new third-party VST3 (e.g. Neural DSP X)
    // was just instantiated! Never re-apply to pure LV2 chains (which caused the +1.3s second stutter!).
    if (hasFreshThirdPartyVst3) {
        const auto genToken = ++graphGeneration;
        auto guard = aliveGuard;
        juce::Timer::callAfterDelay(1300, [this, guard, genToken]() {
            {
                std::lock_guard<std::mutex> lk(guard->mutex);
                if (!guard->alive) return;
            }
            if (graphGeneration.load(std::memory_order_acquire) == genToken)
                reapplyAllNodeParams(true);
        });
    }

    int okCount = 0;
    for (const auto& b : builtBlocks)
        if (b.loadOk) ++okCount;

    {
        std::lock_guard<std::mutex> lk(stateMutex);
        activeBlocks = std::move(builtBlocks);
        currentDsl = dslText;
        lastThink = thinkText;
        lastCompiledGraph = graphVar;
        statusText = juce::String::formatted("Loaded %d/%d blocks live in DSP graph", okCount, (int)activeBlocks.size());
    }

    if (onStateChanged)
        onStateChanged();

    return okCount > 0;
}

void PedaLMProcessor::clearChain() {
    initRigBootstrapped.store(true, std::memory_order_release);
    closeAllPluginWindows();
    const float savedTrim = getInputTrimDb();
    const float savedOut = getOutputGainDb();
    ++graphGeneration;
    mainGraph.suspendProcessing(true);
    for (auto& entry : instancePool)
        if (entry) entry->inUse = false;
    initBaseGraph();
    setInputTrimDb(savedTrim);
    setOutputGainDb(savedOut);
    setOutputMuted(outputMuted.load(std::memory_order_relaxed));
    mainGraph.prepareToPlay(currentSampleRate, currentBlockSize);
    setLatencySamples(std::max(0, mainGraph.getLatencySamples()));
    mainGraph.suspendProcessing(false);

    {
        std::lock_guard<std::mutex> lk(stateMutex);
        activeBlocks.clear();
        activeNodeParamSpecs.clear();
        currentDsl.clear();
        lastCompiledGraph = juce::var();
        statusText = "Chain cleared (Dry pass-through)";
    }
    if (onStateChanged)
        onStateChanged();
}

bool PedaLMProcessor::applyCustomDagEdges(const std::vector<std::pair<int, int>>& edges) {
    std::vector<juce::AudioProcessorGraph::NodeID> blockNodes;
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        blockNodes.reserve(activeBlocks.size());
        for (const auto& b : activeBlocks)
            blockNodes.push_back(b.nodeId);
    }

    const int n = static_cast<int>(blockNodes.size());
    if (n == 0 || trimNode == nullptr || safetyNode == nullptr)
        return false;

    // 1) Strict DAG Cycle Verification (Kahn's topological sort over blocks 0..n-1)
    std::vector<std::vector<int>> adj((size_t)n);
    std::vector<int> indeg((size_t)n, 0);
    for (const auto& e : edges) {
        const int u = e.first;
        const int v = e.second;
        if (u == v || v == -1 || u == -2)
            return false;
        if (u >= 0 && u < n && v >= 0 && v < n) {
            adj[(size_t)u].push_back(v);
            indeg[(size_t)v]++;
        }
    }
    std::vector<int> q;
    q.reserve((size_t)n);
    for (int i = 0; i < n; ++i)
        if (indeg[(size_t)i] == 0)
            q.push_back(i);
    int visited = 0;
    for (size_t qi = 0; qi < q.size(); ++qi) {
        const int u = q[qi];
        ++visited;
        for (int v : adj[(size_t)u]) {
            if (--indeg[(size_t)v] == 0)
                q.push_back(v);
        }
    }
    if (visited != n)
        return false; // Cycle detected! Refuse feedback loop unconditionally.

    auto resolveNodeId = [&](int idx) -> juce::AudioProcessorGraph::NodeID {
        if (idx == -1) return trimNode->nodeID;
        if (idx == -2) return safetyNode->nodeID;
        if (idx >= 0 && idx < n) return blockNodes[(size_t)idx];
        return {};
    };

    // 2) Re-wire live JUCE AudioProcessorGraph stereo connections cleanly (supports multi-output forks & parallel summing!)
    mainGraph.suspendProcessing(true);
    const auto existing = mainGraph.getConnections();
    for (const auto& c : existing) {
        const bool isInEdge = (audioInputNode != nullptr && c.source.nodeID == audioInputNode->nodeID && c.destination.nodeID == trimNode->nodeID);
        const bool isOutEdge = (audioOutputNode != nullptr && c.source.nodeID == safetyNode->nodeID && c.destination.nodeID == audioOutputNode->nodeID);
        if (!isInEdge && !isOutEdge)
            mainGraph.removeConnection(c, juce::AudioProcessorGraph::UpdateKind::sync);
    }

    int wiredCount = 0;
    for (const auto& e : edges) {
        const auto sId = resolveNodeId(e.first);
        const auto dId = resolveNodeId(e.second);
        if (sId.uid != 0 && dId.uid != 0 && sId != dId
            && mainGraph.getNodeForId(sId) != nullptr
            && mainGraph.getNodeForId(dId) != nullptr) {
            connectStereo(sId, dId);
            ++wiredCount;
        }
    }
    if (wiredCount == 0)
        connectStereo(trimNode->nodeID, safetyNode->nodeID);

    setLatencySamples(std::max(0, mainGraph.getLatencySamples()));
    mainGraph.suspendProcessing(false);
    return true;
}

// ---------------------------------------------------------------------------
// Live Block Control & Native Plugin Windows
// ---------------------------------------------------------------------------
void PedaLMProcessor::setBlockBypassed(int index, bool bypassed) {
    juce::AudioProcessorGraph::NodeID nid;
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        if (index < 0 || index >= static_cast<int>(activeBlocks.size()))
            return;
        activeBlocks[(size_t)index].bypassed = bypassed;
        nid = activeBlocks[(size_t)index].nodeId;
    }
    if (auto* node = mainGraph.getNodeForId(nid))
        node->setBypassed(bypassed);
}

namespace {

juce::String formatDslNumber(float v) {
    if (!std::isfinite(v) || std::abs(v) < 1e-4f)
        return "0";
    auto s = juce::String(v, 3);
    if (s.containsChar('.')) {
        while (s.endsWithChar('0'))
            s = s.dropLastCharacters(1);
        if (s.endsWithChar('.'))
            s = s.dropLastCharacters(1);
    }
    if (s == "-0" || s.isEmpty())
        return "0";
    return s;
}

juce::String formatBlockDslCall(const ActiveBlockInfo& blk) {
    juce::StringArray args;
    for (const auto& ks : blk.params) {
        if (ks.symbol.isEmpty())
            continue;
        const float span = std::max(std::abs(ks.maxVal - ks.minVal), 1e-5f);
        const bool deviates = std::abs(ks.value - ks.defaultVal) > (0.005f * span);
        if (ks.tuned || deviates)
            args.add(ks.symbol + "=" + formatDslNumber(ks.value));
    }
    return blk.pluginName + "(" + args.joinIntoString(", ") + ")";
}

juce::String replaceBlockCallInDsl(const juce::String& dsl, int targetIdx, const ActiveBlockInfo& blk) {
    const auto call = formatBlockDslCall(blk);
    const auto needle = blk.pluginName + "(";
    int seen = 0;
    int pos = 0;
    while (pos < dsl.length()) {
        const int openPos = dsl.indexOfChar(pos, '(');
        if (openPos < 0)
            break;
        const int closePos = dsl.indexOfChar(openPos + 1, ')');
        if (closePos < 0)
            break;
        // Walk backwards from '(' to capture plugin call token
        int tokStart = openPos;
        while (tokStart > 0) {
            const auto ch = dsl[tokStart - 1];
            if (ch == '\n' || ch == '\r' || ch == ':' || ch == '>')
                break;
            --tokStart;
        }
        const auto head = dsl.substring(tokStart, openPos).trim();
        if (head.isNotEmpty() && !head.equalsIgnoreCase("split") && !head.containsChar('=')) {
            if (seen == targetIdx) {
                const int leadWs = dsl.substring(tokStart, openPos).indexOf(head);
                const int replStart = tokStart + std::max(0, leadWs);
                return dsl.substring(0, replStart) + call + dsl.substring(closePos + 1);
            }
            ++seen;
        }
        pos = closePos + 1;
    }
    return dsl;
}

} // namespace

void PedaLMProcessor::setBlockParamRaw(int blockIndex, int paramIndex, float newRawValue) {
    juce::AudioProcessorGraph::NodeID nid;
    ActiveKnobState ks;
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        if (blockIndex < 0 || blockIndex >= static_cast<int>(activeBlocks.size()))
            return;
        auto& blk = activeBlocks[(size_t)blockIndex];
        if (paramIndex < 0 || paramIndex >= static_cast<int>(blk.params.size()))
            return;
        auto& p = blk.params[(size_t)paramIndex];
        p.rawValue = juce::jlimit(0.0f, 1.0f, newRawValue);
        p.value = p.isToggled
                      ? (p.rawValue >= 0.5f ? 1.0f : 0.0f)
                      : (p.minVal + p.rawValue * (p.maxVal - p.minVal));
        p.tuned = true;
        ks = p;
        nid = blk.nodeId;

        // Keep currentDsl continuously synchronized with live user knob edits!
        if (currentDsl.containsIgnoreCase("split")) {
            currentDsl = replaceBlockCallInDsl(currentDsl, blockIndex, blk);
        } else {
            juce::StringArray lines;
            for (const auto& ab : activeBlocks)
                lines.add(formatBlockDslCall(ab));
            currentDsl = lines.joinIntoString("\n");
        }
    }
    if (auto* node = mainGraph.getNodeForId(nid)) {
        if (auto* inst = unwrapNodeProcessor(node->getProcessor())) {
            juce::Array<juce::var> single;
            auto po = std::make_unique<juce::DynamicObject>();
            po->setProperty("symbol", ks.symbol);
            po->setProperty("vst_key", ks.vstKey);
            po->setProperty("juce_name", ks.juceName);
            po->setProperty("raw_value", ks.rawValue);
            single.add(juce::var(po.release()));
            applyParamsToInstance(*inst, juce::var(), juce::var(), juce::var(single));
        }
    }
}

void PedaLMProcessor::openNativePluginWindow(int blockIndex) {
    ActiveBlockInfo blk;
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        if (blockIndex < 0 || blockIndex >= static_cast<int>(activeBlocks.size()))
            return;
        blk = activeBlocks[(size_t)blockIndex];
    }
    auto* node = mainGraph.getNodeForId(blk.nodeId);
    if (node == nullptr || node->getProcessor() == nullptr)
        return;

    juce::AudioProcessor* proc = unwrapNodeProcessor(node->getProcessor());
    if (proc == nullptr) proc = node->getProcessor();
    juce::AudioProcessorEditor* ed = proc->createEditorIfNeeded();
    if (ed == nullptr)
        ed = new juce::GenericAudioProcessorEditor(*proc);

    const auto title = blk.pluginName + "  [" + blk.officialName + "]";
    auto* win = new HostedWindow(title, ed, [this](HostedWindow* w) {
        openWindows.removeObject(w, true);
    });
    openWindows.add(win);
}

void PedaLMProcessor::closeAllPluginWindows() {
    openWindows.clear(true);
}

// ---------------------------------------------------------------------------
// Trim, Meters & Snapshots
// ---------------------------------------------------------------------------
void PedaLMProcessor::setInputTrimDb(float db) {
    if (trimProc != nullptr) trimProc->setTrimDb(db);
}
float PedaLMProcessor::getInputTrimDb() const {
    return trimProc != nullptr ? trimProc->getTrimDb() : 0.0f;
}
void PedaLMProcessor::setOutputGainDb(float db) {
    preMuteOutputDb = db;
    if (safetyProc != nullptr)
        safetyProc->setOutputDb(db);
}
float PedaLMProcessor::getOutputGainDb() const {
    return safetyProc != nullptr ? safetyProc->getOutputDb() : preMuteOutputDb;
}
void PedaLMProcessor::setOutputMuted(bool m) {
    outputMuted.store(m, std::memory_order_relaxed);
    if (safetyProc != nullptr)
        safetyProc->setMuted(m);
}
float PedaLMProcessor::getInputPeak() const {
    return trimProc != nullptr ? trimProc->getLastPeak() : 0.0f;
}
float PedaLMProcessor::getOutputPeak() const {
    return safetyProc != nullptr ? safetyProc->getLastPeak() : 0.0f;
}

// ---------------------------------------------------------------------------
// Ear Tone Match: Lock-Free Live Dry+Wet Capture & Separated Preview Playback
// ---------------------------------------------------------------------------
void PedaLMProcessor::startEarLiveCapture(double targetSeconds) {
    const double sr = currentSampleRate > 0.0 ? currentSampleRate : 48000.0;
    const int want = std::max(static_cast<int>(sr * 1.5),
                              static_cast<int>(std::round(sr * juce::jlimit(1.5, 4.0, targetSeconds))));
    earCaptureActive.store(false, std::memory_order_release);
    if (earCaptureDryBuf.getNumSamples() < want) {
        earCaptureDryBuf.setSize(2, want, false, true, true);
        earCaptureWetBuf.setSize(2, want, false, true, true);
    }
    earCaptureDryBuf.clear();
    earCaptureWetBuf.clear();
    earCaptureTargetSamples.store(want, std::memory_order_relaxed);
    earCaptureWritePos.store(0, std::memory_order_relaxed);
    earCaptureTriggered.store(false, std::memory_order_relaxed);
    earCaptureReady.store(false, std::memory_order_relaxed);
    earLiveInputLevel.store(0.0f, std::memory_order_relaxed);
    earCaptureActive.store(true, std::memory_order_release);
}

void PedaLMProcessor::stopEarLiveCapture() {
    earCaptureActive.store(false, std::memory_order_release);
    earCaptureTriggered.store(false, std::memory_order_release);
    earLiveInputLevel.store(0.0f, std::memory_order_relaxed);
}

float PedaLMProcessor::getEarCaptureProgress() const {
    const int target = std::max(1, earCaptureTargetSamples.load(std::memory_order_relaxed));
    const int pos = earCaptureWritePos.load(std::memory_order_acquire);
    return juce::jlimit(0.0f, 1.0f, static_cast<float>(pos) / static_cast<float>(target));
}

bool PedaLMProcessor::exportEarCaptureBuffers(juce::AudioBuffer<float>& dryOut,
                                              juce::AudioBuffer<float>& wetOut,
                                              double& srOut) const {
    if (earCaptureActive.load(std::memory_order_acquire))
        return false;
    const int n = std::min(earCaptureWritePos.load(std::memory_order_acquire),
                           std::min(earCaptureDryBuf.getNumSamples(), earCaptureWetBuf.getNumSamples()));
    if (n < 4096)
        return false;
    srOut = currentSampleRate > 0.0 ? currentSampleRate : 48000.0;
    dryOut.setSize(2, n, false, true, false);
    wetOut.setSize(2, n, false, true, false);
    dryOut.copyFrom(0, 0, earCaptureDryBuf, 0, 0, n);
    dryOut.copyFrom(1, 0, earCaptureDryBuf, 1, 0, n);
    wetOut.copyFrom(0, 0, earCaptureWetBuf, 0, 0, n);
    wetOut.copyFrom(1, 0, earCaptureWetBuf, 1, 0, n);
    return true;
}

bool PedaLMProcessor::exportEarCaptureWavBase64(juce::String& dryB64Out, juce::String& wetB64Out, double& srOut) const {
    if (earCaptureActive.load(std::memory_order_acquire))
        return false;
    const int n = std::min(earCaptureWritePos.load(std::memory_order_acquire),
                           std::min(earCaptureDryBuf.getNumSamples(), earCaptureWetBuf.getNumSamples()));
    if (n < 4096)
        return false;

    const double sr = currentSampleRate > 0.0 ? currentSampleRate : 48000.0;
    srOut = sr;

    auto encodeBuf = [&](const juce::AudioBuffer<float>& buf) -> juce::String {
        juce::WavAudioFormat wav;
        juce::MemoryBlock mb;
        std::unique_ptr<juce::OutputStream> outStream = std::make_unique<juce::MemoryOutputStream>(mb, false);
        auto writer = wav.createWriterFor(
            outStream,
            juce::AudioFormatWriterOptions()
                .withSampleRate(sr)
                .withNumChannels(2)
                .withBitsPerSample(16));
        if (writer == nullptr)
            return {};
        writer->writeFromAudioSampleBuffer(buf, 0, n);
        writer.reset(); // flushes header & releases outStream
        return juce::Base64::toBase64(mb.getData(), mb.getSize());
    };

    dryB64Out = encodeBuf(earCaptureDryBuf);
    wetB64Out = encodeBuf(earCaptureWetBuf);
    return dryB64Out.isNotEmpty() && wetB64Out.isNotEmpty();
}

PedaLMProcessor::NativeEarRefineResult PedaLMProcessor::runNativeEarRefineStep(
    const juce::String& sessionId,
    const juce::String& instrument,
    float targetThreshold,
    bool useBuiltinProbe,
    std::shared_ptr<std::atomic<bool>> cancelFlag) {
    NativeEarRefineResult out;
    constexpr int kOptSr = 48000;
    constexpr int kOptActSamples = 144000; // 3.00s
    constexpr int kOptTotSamples = 184320; // 3.84s
    constexpr int kOptBlockSize = 512;

    auto isCancelled = [&]() -> bool {
        return (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire))
            || shutdownFlag->load(std::memory_order_acquire);
    };

    auto resampleTo48kFixed = [&](const juce::AudioBuffer<float>& src, double srcSr) -> juce::AudioBuffer<float> {
        juce::AudioBuffer<float> dst(2, kOptTotSamples);
        dst.clear();
        const int srcN = src.getNumSamples();
        if (srcN <= 0) return dst;
        const double ratio = (srcSr > 1000.0 ? srcSr : 48000.0) / static_cast<double>(kOptSr);
        const int copyN = std::min(kOptTotSamples, static_cast<int>(std::floor(static_cast<double>(srcN) / ratio)));
        for (int ch = 0; ch < 2; ++ch) {
            const float* sp = src.getReadPointer(std::min(ch, src.getNumChannels() - 1));
            float* dp = dst.getWritePointer(ch);
            for (int i = 0; i < copyN; ++i) {
                const double pos = static_cast<double>(i) * ratio;
                const int i0 = std::min(srcN - 1, static_cast<int>(pos));
                const int i1 = std::min(srcN - 1, i0 + 1);
                const float f = static_cast<float>(pos - i0);
                dp[i] = sp[i0] * (1.0f - f) + sp[i1] * f;
            }
        }
        return dst;
    };

    auto writeStereoWav = [](const juce::AudioBuffer<float>& buf, const juce::File& file) -> bool {
        file.getParentDirectory().createDirectory();
        juce::WavAudioFormat wav;
        std::unique_ptr<juce::OutputStream> os = std::make_unique<juce::FileOutputStream>(file);
        if (auto* fos = dynamic_cast<juce::FileOutputStream*>(os.get())) {
            if (!fos->openedOk()) return false;
            fos->setPosition(0);
            fos->truncate();
        }
        auto writer = wav.createWriterFor(
            os,
            juce::AudioFormatWriterOptions()
                .withSampleRate(static_cast<double>(kOptSr))
                .withNumChannels(2)
                .withBitsPerSample(16));
        if (!writer) return false;
        writer->writeFromAudioSampleBuffer(buf, 0, buf.getNumSamples());
        return true;
    };

    // 1. Resolve Dry DI (and live Wet if user played live!)
    juce::AudioBuffer<float> dry48(2, kOptTotSamples);
    juce::AudioBuffer<float> liveWet48;
    bool hasLiveWet = false;

    if (!useBuiltinProbe) {
        juce::AudioBuffer<float> capDry, capWet;
        double capSr = 48000.0;
        if (!exportEarCaptureBuffers(capDry, capWet, capSr)) {
            out.error = "No live guitar phrase captured yet";
            return out;
        }
        dry48 = resampleTo48kFixed(capDry, capSr);
        // Calibrate user DI active RMS to -26.0 dBFS matching LV2 nominal headroom
        double sumSq = 0.0;
        for (int i = 0; i < kOptActSamples; ++i) {
            const double m = 0.5 * (dry48.getSample(0, i) + dry48.getSample(1, i));
            sumSq += m * m;
        }
        const double rms = std::sqrt(sumSq / kOptActSamples + 1e-12);
        if (rms > 1e-5) {
            const float gain = static_cast<float>(std::min(std::pow(10.0, -26.0 / 20.0) / rms, 24.0));
            dry48.applyGain(gain);
        }
        liveWet48 = resampleTo48kFixed(capWet, capSr);
        hasLiveWet = true;
    } else {
        auto probeReq = std::make_unique<juce::DynamicObject>();
        probeReq->setProperty("instrument", instrument);
        auto pr = NativeEngineClient::get().callJson("POST", "/api/ear/probe_path", juce::var(probeReq.release()));
        const juce::File probeFile(pr.ok && pr.json.isObject() ? pr.json.getProperty("path", "").toString() : juce::String());
        if (!probeFile.existsAsFile()) {
            out.error = "Built-in offline guitar probe WAV not found";
            return out;
        }
        juce::AudioFormatManager fm;
        fm.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader(fm.createReaderFor(probeFile));
        if (!reader || reader->lengthInSamples <= 0) {
            out.error = "Failed to read built-in probe WAV";
            return out;
        }
        const int n = static_cast<int>(std::min<juce::int64>(reader->lengthInSamples, kOptTotSamples * 2));
        juce::AudioBuffer<float> raw(std::max(1, static_cast<int>(reader->numChannels)), n);
        reader->read(&raw, 0, n, 0, true, true);
        dry48 = resampleTo48kFixed(raw, reader->sampleRate);
    }

    // 2. Snapshot current active blocks & compile fresh graph specs for off-RT-thread cloning
    const auto blocksSnap = getActiveBlocksSnapshot();
    const auto curDsl = getCurrentDsl();
    if (blocksSnap.empty() || curDsl.isEmpty()) {
        out.error = "Active pedalboard chain is empty";
        return out;
    }
    auto compiled = compileDslAt(getBackendUrl(), curDsl);
    if (!compiled.ok || !compiled.graphVar.isObject()) {
        out.error = "Failed to compile active chain for offline refinement: " + compiled.error;
        return out;
    }

    // Flatten compiled FX nodes in order
    std::vector<juce::var> fxVars;
    std::function<void(const juce::var&)> collectFx = [&](const juce::var& items) {
        if (auto* arr = items.getArray()) {
            for (const auto& iv : *arr) {
                auto* o = iv.getDynamicObject();
                if (!o) continue;
                const auto kind = o->getProperty("kind").toString();
                if (kind == "fx") {
                    fxVars.push_back(iv);
                } else if (kind == "split") {
                    if (auto* brs = o->getProperty("branches").getArray()) {
                        for (const auto& bv : *brs)
                            if (auto* bo = bv.getDynamicObject())
                                collectFx(bo->getProperty("items"));
                    }
                }
            }
        }
    };
    if (auto* go = compiled.graphVar.getDynamicObject())
        collectFx(go->getProperty("items"));

    if (fxVars.size() != blocksSnap.size()) {
        out.error = "Chain block count mismatch during refinement";
        return out;
    }

    // 3. Instantiate isolated off-RT-thread clone of the LV2/AIDA-X chain (ZERO impact on live RT audio!)
    struct OfflineBlock {
        int blockIdx = 0;
        std::unique_ptr<juce::AudioPluginInstance> inst;
        juce::var resetParams;
        juce::var fixedParams;
    };
    std::vector<OfflineBlock> offChain;
    offChain.reserve(fxVars.size());

    for (size_t bi = 0; bi < fxVars.size(); ++bi) {
        if (isCancelled()) { out.error = "Cancelled"; return out; }
        const auto& fxVar = fxVars[bi];
        auto* fo = fxVar.getDynamicObject();
        auto desc = findDescriptionForFx(fxVar);
        if (!desc.has_value() || !fo) continue;

        juce::String ierr;
        auto inst = formatManager.createPluginInstance(*desc, static_cast<double>(kOptSr), kOptBlockSize, ierr);
        if (!inst) continue;

        inst->enableAllBuses();
        const int nIn = std::min(2, std::max(1, inst->getTotalNumInputChannels()));
        const int nOut = std::min(2, std::max(1, inst->getTotalNumOutputChannels()));
        inst->setPlayConfigDetails(nIn, nOut, static_cast<double>(kOptSr), kOptBlockSize);
        inst->prepareToPlay(static_cast<double>(kOptSr), kOptBlockSize);

        // Restore asset-backed LV2 neural model (AIDA-X .json / NAM .nam / Cab IR)
        const auto fmt = fo->getProperty("format").toString();
        const auto stateProp = fo->getProperty("lv2_state_prop").toString();
        const auto assetPath = fo->getProperty("lv2_asset_path").toString();
        if (fmt == "lv2" && stateProp.isNotEmpty() && assetPath.isNotEmpty()) {
            juce::AudioBuffer<float> settleBuf(std::max(1, std::max(nIn, nOut)), kOptBlockSize);
            juce::MidiBuffer settleMidi;
            for (int w = 0; w < 2; ++w) {
                settleBuf.clear();
                inst->processBlock(settleBuf, settleMidi);
                juce::Thread::sleep(12);
            }
            const auto baseUri = fo->getProperty("lv2_uri").toString();
            const auto normPath = assetPath.replaceCharacter('\\', '/').replace("\"", "\\\"");
            juce::String ttl;
            ttl << "@prefix atom: <http://lv2plug.in/ns/ext/atom#> .\n"
                << "@prefix lv2: <http://lv2plug.in/ns/lv2core#> .\n"
                << "@prefix pset: <http://lv2plug.in/ns/ext/presets#> .\n"
                << "@prefix state: <http://lv2plug.in/ns/ext/state#> .\n\n"
                << "<urn:pedalm:state>\n"
                << "    a pset:Preset ;\n"
                << "    lv2:appliesTo <" << baseUri << "> ;\n"
                << "    state:state [\n"
                << "        <" << stateProp << "> \"" << normPath << "\"^^atom:Path\n"
                << "    ] .\n";
            inst->setStateInformation(ttl.toRawUTF8(), static_cast<int>(ttl.getNumBytesAsUTF8()));
            for (int w = 0; w < 10; ++w) {
                juce::Thread::sleep(12);
                settleBuf.clear();
                inst->processBlock(settleBuf, settleMidi);
            }
        }

        // Apply base block params
        applyParamsToInstance(*inst, fo->getProperty("reset_params"), fo->getProperty("fixed_params"), fo->getProperty("params"));
        // Also mirror live user knob tweaks from blocksSnap
        for (const auto& kp : blocksSnap[bi].params) {
            auto* sp = new juce::DynamicObject();
            sp->setProperty("symbol", kp.symbol);
            sp->setProperty("raw_value", kp.rawValue);
            juce::Array<juce::var> single;
            single.add(juce::var(sp));
            applyParamsToInstance(*inst, juce::var(), juce::var(), juce::var(single));
        }

        offChain.push_back(OfflineBlock{ static_cast<int>(bi), std::move(inst),
                                         fo->getProperty("reset_params"), fo->getProperty("fixed_params") });
    }

    if (offChain.empty()) {
        out.error = "Unable to clone chain for offline refinement";
        return out;
    }

    // 4. Identify continuous tunable knobs (skip bypass/output/master/volume/discrete/toggled)
    struct TunableParam {
        size_t offChainIdx = 0;
        int blockIdx = 0;
        int paramIdx = 0;
        juce::String pluginName;
        juce::String symbol;
        float minVal = 0.0f;
        float maxVal = 1.0f;
        float baseRaw = 0.5f;
    };
    std::vector<TunableParam> tunables;
    for (size_t oi = 0; oi < offChain.size(); ++oi) {
        const int bi = offChain[oi].blockIdx;
        const auto& blk = blocksSnap[static_cast<size_t>(bi)];
        for (int pi = 0; pi < static_cast<int>(blk.params.size()); ++pi) {
            const auto& p = blk.params[static_cast<size_t>(pi)];
            if (p.isToggled || p.maxVal <= p.minVal) continue;
            const auto low = p.symbol.toLowerCase();
            if (low.contains("bypass") || low.contains("enable") || low.contains("switch")
                || low == "mode" || low == "type" || low == "model"
                || low == "master" || low == "out_level" || low == "output" || low == "dry_level")
                continue;
            tunables.push_back(TunableParam{ oi, bi, pi, blk.pluginName, p.symbol, p.minVal, p.maxVal,
                                             juce::jlimit(0.0f, 1.0f, p.rawValue) });
        }
    }

    // Helper: render dry48 through offChain with candidate vector `rawVec`
    auto renderCandidate = [&](const std::vector<float>& rawVec) -> juce::AudioBuffer<float> {
        for (size_t ti = 0; ti < tunables.size() && ti < rawVec.size(); ++ti) {
            const auto& tp = tunables[ti];
            auto* sp = new juce::DynamicObject();
            sp->setProperty("symbol", tp.symbol);
            sp->setProperty("raw_value", juce::jlimit(0.0f, 1.0f, rawVec[ti]));
            juce::Array<juce::var> single;
            single.add(juce::var(sp));
            applyParamsToInstance(*offChain[tp.offChainIdx].inst, juce::var(), juce::var(), juce::var(single));
        }

        juce::AudioBuffer<float> buf = dry48;
        juce::MidiBuffer emptyMidi;
        for (auto& ob : offChain) {
            ob.inst->reset();
            const int nCh = std::max(1, std::max(ob.inst->getTotalNumInputChannels(), ob.inst->getTotalNumOutputChannels()));
            juce::AudioBuffer<float> blkBuf(std::max(2, nCh), kOptBlockSize);
            for (int pos = 0; pos < kOptTotSamples; pos += kOptBlockSize) {
                const int cnt = std::min(kOptBlockSize, kOptTotSamples - pos);
                blkBuf.clear();
                if (ob.inst->getTotalNumInputChannels() == 1) {
                    for (int i = 0; i < cnt; ++i)
                        blkBuf.setSample(0, i, 0.5f * (buf.getSample(0, pos + i) + buf.getSample(1, pos + i)));
                } else {
                    blkBuf.copyFrom(0, 0, buf, 0, pos, cnt);
                    blkBuf.copyFrom(1, 0, buf, 1, pos, cnt);
                }
                emptyMidi.clear();
                ob.inst->processBlock(blkBuf, emptyMidi);
                if (ob.inst->getTotalNumOutputChannels() == 1) {
                    buf.copyFrom(0, pos, blkBuf, 0, 0, cnt);
                    buf.copyFrom(1, pos, blkBuf, 0, 0, cnt);
                } else {
                    buf.copyFrom(0, pos, blkBuf, 0, 0, cnt);
                    buf.copyFrom(1, pos, blkBuf, 1, 0, cnt);
                }
            }
        }
        return buf;
    };

    const auto tmpDir = juce::File::getSpecialLocation(juce::File::tempDirectory)
                            .getChildFile("rigbot_ear_opt_" + sessionId.substring(0, 8));
    tmpDir.createDirectory();

    auto scoreWavPaths = [&](const juce::StringArray& paths, std::vector<float>& simsOut,
                             std::vector<float>& fxOut, std::vector<float>& ltasOut, std::vector<float>& crestOut) -> bool {
        auto req = std::make_unique<juce::DynamicObject>();
        req->setProperty("session_id", sessionId);
        juce::Array<juce::var> arr;
        for (const auto& p : paths) arr.add(p);
        req->setProperty("wav_paths", arr);
        auto res = NativeEngineClient::get().callJson("POST", "/api/ear/score_batch", juce::var(req.release()));
        if (!res.ok || !res.json.isObject() || !static_cast<bool>(res.json.getProperty("ok", false))) {
            out.error = res.error.isNotEmpty() ? res.error : juce::String("score_batch failed");
            return false;
        }
        simsOut.clear(); fxOut.clear(); ltasOut.clear(); crestOut.clear();
        if (auto* sa = res.json.getProperty("scores", {}).getArray()) {
            for (const auto& sv : *sa) {
                if (auto* so = sv.getDynamicObject()) {
                    simsOut.push_back(static_cast<float>(so->getProperty("sim")));
                    fxOut.push_back(static_cast<float>(so->getProperty("fx_cos")));
                    ltasOut.push_back(static_cast<float>(so->getProperty("ltas_mae_db")));
                    crestOut.push_back(static_cast<float>(so->getProperty("crest_err_db")));
                }
            }
        }
        return static_cast<int>(simsOut.size()) == paths.size();
    };

    // 5. Evaluate baseline similarity
    std::vector<float> baseVec(tunables.size());
    for (size_t i = 0; i < tunables.size(); ++i) baseVec[i] = tunables[i].baseRaw;

    const auto baseWav = tmpDir.getChildFile("base.wav");
    writeStereoWav(hasLiveWet ? liveWet48 : renderCandidate(baseVec), baseWav);

    std::vector<float> s0, fx0, lt0, cr0;
    if (!scoreWavPaths({ baseWav.getFullPathName() }, s0, fx0, lt0, cr0)) {
        tmpDir.deleteRecursively();
        return out;
    }

    const float curSim = s0[0];
    out.ok = true;
    out.currentSim = curSim;
    out.newSim = curSim;
    out.fxCos = fx0[0];
    out.ltasMaeDb = lt0[0];
    out.crestErrDb = cr0[0];
    out.newDsl = curDsl;
    out.changedParams = juce::Array<juce::var>();

    if (curSim >= targetThreshold || tunables.empty()) {
        out.reachedThreshold = (curSim >= targetThreshold);
        tmpDir.deleteRecursively();
        return out;
    }

    // Also evaluate offline render of baseVec so comparisons against candidates are apples-to-apples
    float refOfflineSim = curSim;
    if (hasLiveWet) {
        const auto offBaseWav = tmpDir.getChildFile("off_base.wav");
        writeStereoWav(renderCandidate(baseVec), offBaseWav);
        std::vector<float> sb, fxb, ltb, crb;
        if (scoreWavPaths({ offBaseWav.getFullPathName() }, sb, fxb, ltb, crb))
            refOfflineSim = sb[0];
    }

    // 6. Fast Batched Antithetic Evolution Strategy (3 gens x 6 candidates = 18 evals, ~1.5-2.2s total!)
    std::vector<float> mean = baseVec;
    std::vector<float> bestVec = baseVec;
    float bestSim = refOfflineSim;
    float bestFx = fx0[0], bestLt = lt0[0], bestCr = cr0[0];
    float sigma = 0.12f;

    juce::Random rng(static_cast<juce::int64>(juce::Time::getHighResolutionTicks()));
    auto randNormal = [&]() -> float {
        const float u1 = std::max(1e-6f, rng.nextFloat());
        const float u2 = rng.nextFloat();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(2.0f * juce::MathConstants<float>::pi * u2);
    };

    constexpr int kGens = 3;
    constexpr int kPop = 6; // 3 antithetic pairs
    const size_t dim = tunables.size();

    for (int g = 0; g < kGens; ++g) {
        if (isCancelled()) break;
        std::vector<std::vector<float>> cands(kPop, std::vector<float>(dim));
        juce::StringArray wavPaths;

        for (int p = 0; p < kPop / 2; ++p) {
            for (size_t d = 0; d < dim; ++d) {
                const float z = randNormal() * sigma;
                cands[static_cast<size_t>(2 * p)][d]     = juce::jlimit(0.0f, 1.0f, mean[d] + z);
                cands[static_cast<size_t>(2 * p + 1)][d] = juce::jlimit(0.0f, 1.0f, mean[d] - z);
            }
        }

        for (int k = 0; k < kPop; ++k) {
            if (isCancelled()) break;
            const auto wf = tmpDir.getChildFile("cand_" + juce::String(k) + ".wav");
            writeStereoWav(renderCandidate(cands[static_cast<size_t>(k)]), wf);
            wavPaths.add(wf.getFullPathName());
        }
        if (isCancelled() || wavPaths.size() != kPop) break;

        std::vector<float> sims, fxs, lts, crs;
        if (!scoreWavPaths(wavPaths, sims, fxs, lts, crs))
            break;

        // Rank by proximal-regularized fitness so knobs stay natural across riffs
        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(kPop);
        for (int k = 0; k < kPop; ++k) {
            float l2 = 0.0f;
            for (size_t d = 0; d < dim; ++d) {
                const float diff = cands[static_cast<size_t>(k)][d] - baseVec[d];
                l2 += diff * diff;
            }
            const float proxPen = 0.08f * std::sqrt(l2 / static_cast<float>(std::max<size_t>(1, dim)));
            const float fit = sims[static_cast<size_t>(k)] - proxPen;
            ranked.emplace_back(fit, k);
            if (sims[static_cast<size_t>(k)] > bestSim) {
                bestSim = sims[static_cast<size_t>(k)];
                bestVec = cands[static_cast<size_t>(k)];
                bestFx = fxs[static_cast<size_t>(k)];
                bestLt = lts[static_cast<size_t>(k)];
                bestCr = crs[static_cast<size_t>(k)];
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

        // Elite-2 weighted mean update
        const int e0 = ranked[0].second;
        const int e1 = ranked[1].second;
        for (size_t d = 0; d < dim; ++d)
            mean[d] = juce::jlimit(0.0f, 1.0f, 0.65f * cands[static_cast<size_t>(e0)][d] + 0.35f * cands[static_cast<size_t>(e1)][d]);
        sigma *= 0.72f;

        if (bestSim >= targetThreshold)
            break;
    }

    tmpDir.deleteRecursively();

    // 7. Build changedParams & updated DSL if improved
    if (bestSim > refOfflineSim + 0.002f) {
        auto updatedBlocks = blocksSnap;
        juce::Array<juce::var> changedArr;
        for (size_t ti = 0; ti < dim; ++ti) {
            const auto& tp = tunables[ti];
            const float newRaw = bestVec[ti];
            if (std::abs(newRaw - tp.baseRaw) > 0.005f) {
                const float newVal = tp.minVal + newRaw * (tp.maxVal - tp.minVal);
                auto& pRef = updatedBlocks[static_cast<size_t>(tp.blockIdx)].params[static_cast<size_t>(tp.paramIdx)];
                pRef.rawValue = newRaw;
                pRef.value = newVal;
                pRef.tuned = true;

                auto* po = new juce::DynamicObject();
                po->setProperty("block_index", tp.blockIdx);
                po->setProperty("plugin", tp.pluginName);
                po->setProperty("symbol", tp.symbol);
                po->setProperty("value", std::round(newVal * 1000.0f) / 1000.0f);
                po->setProperty("raw_value", std::round(newRaw * 10000.0f) / 10000.0f);
                changedArr.add(juce::var(po));
            }
        }
        const float deltaSim = bestSim - refOfflineSim;
        out.newSim = juce::jlimit(0.0f, 1.0f, hasLiveWet ? std::max(curSim, curSim + deltaSim) : bestSim);
        out.fxCos = bestFx;
        out.ltasMaeDb = bestLt;
        out.crestErrDb = bestCr;
        out.changedParams = changedArr;
        juce::StringArray dslLines;
        for (const auto& ab : updatedBlocks)
            dslLines.add(formatBlockDslCall(ab));
        out.newDsl = dslLines.joinIntoString("\n");
    }
    out.reachedThreshold = (out.newSim >= targetThreshold);
    return out;
}

void PedaLMProcessor::playEarPreviewWavBase64(const juce::String& wavB64) {
    stopEarPreview();
    if (wavB64.isEmpty())
        return;

    juce::MemoryOutputStream decoded;
    if (!juce::Base64::convertFromBase64(decoded, wavB64) || decoded.getDataSize() < 44)
        return;

    juce::AudioFormatManager fm;
    fm.registerBasicFormats();
    auto* memIn = new juce::MemoryInputStream(decoded.getData(), decoded.getDataSize(), true);
    std::unique_ptr<juce::AudioFormatReader> reader(fm.createReaderFor(std::unique_ptr<juce::InputStream>(memIn)));
    if (reader == nullptr || reader->lengthInSamples <= 0)
        return;

    const int srcLen = static_cast<int>(std::min<juce::int64>(reader->lengthInSamples, 48000 * 10));
    juce::AudioBuffer<float> tmp(static_cast<int>(std::max<unsigned int>(2u, reader->numChannels)), srcLen);
    tmp.clear();
    reader->read(&tmp, 0, srcLen, 0, true, reader->numChannels > 1);
    if (reader->numChannels == 1)
        tmp.copyFrom(1, 0, tmp, 0, 0, srcLen);

    // Resample linearly if host sample rate differs from preview WAV SR (48kHz)
    const double hostSr = currentSampleRate > 0.0 ? currentSampleRate : 48000.0;
    juce::AudioBuffer<float> finalBuf;
    if (std::abs(reader->sampleRate - hostSr) > 10.0 && reader->sampleRate > 0.0) {
        const double ratio = reader->sampleRate / hostSr;
        const int dstLen = std::max(1, static_cast<int>(std::floor(static_cast<double>(srcLen) / ratio)));
        finalBuf.setSize(2, dstLen);
        for (int ch = 0; ch < 2; ++ch) {
            const float* src = tmp.getReadPointer(ch);
            float* dst = finalBuf.getWritePointer(ch);
            for (int i = 0; i < dstLen; ++i) {
                const double pos = i * ratio;
                const int i0 = std::min(srcLen - 1, static_cast<int>(pos));
                const int i1 = std::min(srcLen - 1, i0 + 1);
                const float frac = static_cast<float>(pos - i0);
                dst[i] = src[i0] * (1.0f - frac) + src[i1] * frac;
            }
        }
    } else {
        finalBuf.setSize(2, srcLen);
        finalBuf.copyFrom(0, 0, tmp, 0, 0, srcLen);
        finalBuf.copyFrom(1, 0, tmp, 1, 0, srcLen);
    }

    {
        std::lock_guard<std::mutex> lk(earPreviewMutex);
        earPreviewBuf = std::move(finalBuf);
        earPreviewReadPos.store(0, std::memory_order_relaxed);
    }
    earPreviewPlaying.store(true, std::memory_order_release);
}

void PedaLMProcessor::stopEarPreview() {
    earPreviewPlaying.store(false, std::memory_order_release);
    earPreviewReadPos.store(0, std::memory_order_relaxed);
}

std::vector<ActiveBlockInfo> PedaLMProcessor::getActiveBlocksSnapshot() const {
    std::lock_guard<std::mutex> lk(stateMutex);
    return activeBlocks;
}
juce::String PedaLMProcessor::getCurrentDsl() const {
    std::lock_guard<std::mutex> lk(stateMutex);
    return currentDsl;
}

juce::String PedaLMProcessor::exportLiveSpDsl(const std::vector<std::pair<int, int>>& customEdges) const {
    std::vector<ActiveBlockInfo> blocksCopy;
    juce::String fallbackDsl;
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        blocksCopy = activeBlocks;
        fallbackDsl = currentDsl;
    }
    if (blocksCopy.empty())
        return fallbackDsl.trim();
    if (customEdges.empty())
        return fallbackDsl.trim();

    const int n = static_cast<int>(blocksCopy.size());
    std::vector<std::vector<int>> adj((size_t)n);
    std::vector<bool> fromIn((size_t)n, false);
    for (const auto& e : customEdges) {
        if (e.first == -1 && e.second >= 0 && e.second < n) {
            fromIn[(size_t)e.second] = true;
        } else if (e.first >= 0 && e.first < n && e.second >= 0 && e.second < n && e.first != e.second) {
            adj[(size_t)e.first].push_back(e.second);
        }
    }

    // Collect nodes reachable from IN (-1)
    std::vector<bool> reachable((size_t)n, false);
    std::vector<int> bfs;
    for (int i = 0; i < n; ++i) {
        if (fromIn[(size_t)i]) {
            reachable[(size_t)i] = true;
            bfs.push_back(i);
        }
    }
    for (size_t bi = 0; bi < bfs.size(); ++bi) {
        for (int v : adj[(size_t)bfs[bi]]) {
            if (!reachable[(size_t)v]) {
                reachable[(size_t)v] = true;
                bfs.push_back(v);
            }
        }
    }

    // If user dropped blocks freely without wiring IN yet, include all blocks in placement order
    bool anyReachable = !bfs.empty();
    if (!anyReachable) {
        for (int i = 0; i < n; ++i)
            reachable[(size_t)i] = true;
    }

    std::vector<int> indeg((size_t)n, 0);
    for (int u = 0; u < n; ++u) {
        if (!reachable[(size_t)u]) continue;
        for (int v : adj[(size_t)u])
            if (reachable[(size_t)v])
                indeg[(size_t)v]++;
    }

    std::vector<int> ordered;
    ordered.reserve((size_t)n);
    std::vector<bool> emitted((size_t)n, false);
    for (int step = 0; step < n; ++step) {
        int pick = -1;
        for (int i = 0; i < n; ++i) {
            if (reachable[(size_t)i] && !emitted[(size_t)i] && indeg[(size_t)i] == 0) {
                pick = i;
                break;
            }
        }
        if (pick < 0)
            break;
        emitted[(size_t)pick] = true;
        ordered.push_back(pick);
        for (int v : adj[(size_t)pick])
            if (reachable[(size_t)v])
                indeg[(size_t)v]--;
    }
    // Append any remaining reachable nodes (defensive fallback)
    for (int i = 0; i < n; ++i)
        if (reachable[(size_t)i] && !emitted[(size_t)i])
            ordered.push_back(i);

    juce::StringArray lines;
    for (int idx : ordered)
        lines.add(formatBlockDslCall(blocksCopy[(size_t)idx]));
    return lines.joinIntoString("\n").trim();
}
juce::String PedaLMProcessor::getLastThink() const {
    std::lock_guard<std::mutex> lk(stateMutex);
    return lastThink;
}
juce::String PedaLMProcessor::getLastMetrics() const {
    std::lock_guard<std::mutex> lk(stateMutex);
    return lastMetrics;
}
juce::String PedaLMProcessor::getStatusText() const {
    std::lock_guard<std::mutex> lk(stateMutex);
    return statusText;
}
void PedaLMProcessor::setStatusText(const juce::String& s) {
    {
        std::lock_guard<std::mutex> lk(stateMutex);
        statusText = s;
    }
    if (onStateChanged) {
        auto guard = aliveGuard;
        juce::MessageManager::callAsync([this, guard]() {
            {
                std::lock_guard<std::mutex> lk(guard->mutex);
                if (!guard->alive) return;
            }
            if (onStateChanged) onStateChanged();
        });
    }
}
int PedaLMProcessor::getScannedPluginCount() const {
    return knownPlugins.getNumTypes();
}
juce::String PedaLMProcessor::getScannedSummary() const {
    int nVst3 = 0, nNdsp = 0, nLv2 = 0;
    for (const auto& d : knownPlugins.getTypes()) {
        if (d.pluginFormatName.containsIgnoreCase("LV2"))
            ++nLv2;
        else if (d.pluginFormatName.containsIgnoreCase("VST3")) {
            ++nVst3;
            if (d.fileOrIdentifier.containsIgnoreCase("Neural DSP"))
                ++nNdsp;
        }
    }
    return juce::String::formatted("VST3:%d (NDSP:%d) | LV2:%d", nVst3, nNdsp, nLv2);
}

juce::String PedaLMProcessor::debugDumpGraph() const {
    juce::String s;
    s << "Graph nodes=" << mainGraph.getNumNodes() << " conns=" << mainGraph.getConnections().size() << "\n";
    for (auto* node : mainGraph.getNodes()) {
        juce::AudioProcessor* p = unwrapNodeProcessor(node->getProcessor());
        if (p == nullptr) p = node->getProcessor();
        s << "  Node " << (int)node->nodeID.uid << " [" << p->getName() << "] in="
          << p->getTotalNumInputChannels() << " out=" << p->getTotalNumOutputChannels()
          << " bypassed=" << (node->isBypassed() ? 1 : 0)
          << " bypassParam=" << (p->getBypassParameter() ? juce::String(p->getBypassParameter()->getValue(), 2) : "null")
          << " nParams=" << p->getParameters().size() << "\n";
        int shown = 0;
        for (auto* pr : p->getParameters()) {
            const auto nm = pr->getName(64);
            const bool interesting = nm.containsIgnoreCase("amp") || nm.containsIgnoreCase("active")
                                  || nm.containsIgnoreCase("gain") || nm.containsIgnoreCase("master")
                                  || nm.containsIgnoreCase("volume") || nm.containsIgnoreCase("bypass")
                                  || nm.containsIgnoreCase("mode");
            if (p->getParameters().size() > 20 && !interesting) continue;
            if (shown++ >= 24) break;
            juce::String pid;
            if (auto* hp = dynamic_cast<juce::HostedAudioProcessorParameter*>(pr)) pid = hp->getParameterID();
            s << "    param[" << shown << "] id=" << pid << " name=" << nm
              << " val=" << juce::String(pr->getValue(), 3) << " txt=" << pr->getCurrentValueAsText() << "\n";
        }
    }
    for (auto c : mainGraph.getConnections()) {
        s << "  Conn " << (int)c.source.nodeID.uid << ":" << c.source.channelIndex
          << " -> " << (int)c.destination.nodeID.uid << ":" << c.destination.channelIndex << "\n";
    }
    return s;
}

} // namespace pedalm

#ifndef PEDALM_BUILD_SELFTEST
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() {
    return new pedalm::PedaLMProcessor();
}
#endif
