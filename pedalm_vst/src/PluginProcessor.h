#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_gui_extra/juce_gui_extra.h>
#include "GraphNodes.h"
#include "HttpClient.h"
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

namespace pedalm {

struct ActiveKnobState {
    juce::String symbol;
    juce::String vstKey;
    juce::String juceName;
    juce::String displayLabel;
    float value = 0.0f;
    float defaultVal = 0.0f;
    float minVal = 0.0f;
    float maxVal = 1.0f;
    float rawValue = 0.0f;
    bool isToggled = false;
    bool tuned = false;

    juce::String getDisplayLabel() const {
        if (displayLabel.isNotEmpty()) return displayLabel;
        if (juceName.isNotEmpty()) return juceName;
        return symbol;
    }
};

struct ActiveBlockInfo {
    juce::String id;
    juce::String pluginName;
    juce::String displayName;
    juce::String officialName;
    juce::String hardwareModel;
    juce::String slot;
    juce::String format; // ndsp_vst3_slice | user_vst3_slice | lv2 | generic_vst3
    juce::String bundleOrUri;
    juce::String imagePath;
    int colIndex = 0;
    int branchRow = 0;
    int totalBranches = 1;
    juce::AudioProcessorGraph::NodeID nodeId;
    bool bypassed = false;
    bool loadOk = false;
    juce::String loadError;
    std::vector<ActiveKnobState> params;

    juce::String getDisplayTitle() const {
        if (displayName.isNotEmpty()) return displayName;
        if (officialName.isNotEmpty()) return officialName;
        return pluginName;
    }
};

struct BackendStatus {
    bool reachable = false;
    bool modelReady = false;
    bool modelLoading = false;
    juce::String gpuName;
    juce::String computeDevice{ "gpu" }; // "gpu" | "cpu"
    float temperature = 0.0f;
    float vramMb = 0.0f;
    float lastTtftMs = 0.0f;
    float lastTokS = 0.0f;
    juce::String kvCacheStatus;
    int kvCacheTokens = 0;
    float kvCacheRestoreMs = 0.0f;
    bool kvBuildInProgress = false;
    int kvBuildProgress = 0;
    bool kvCacheNeedsRefresh = false;
    bool kvCacheNeedsFirstBuild = false;
    bool prebaked121Available = false;
    int ndspSuites = 0;
    int ndspSlices = 0;
    int lv2Matched = 0;
    int lv2Total = 0;
    int userSliced = 0;
    int genericVst3 = 0;
    juce::String error;
};

struct OrchestrateOutcome {
    bool ok = false;
    juce::String prompt;
    juce::String think;
    juce::String dsl;
    juce::String error;
    juce::String metricsSummary;
    juce::var graphVar;
};

class PedaLMProcessor final : public juce::AudioProcessor {
public:
    PedaLMProcessor();
    ~PedaLMProcessor() override;

    // AudioProcessor overrides
    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "RigBot"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    // --- Scanning & Inventory ---
    void reloadConfigAndDawPaths();
    int scanLocalPlugins(bool forceRescan = false);
    juce::var buildInventoryPayload();
    bool syncInventoryToBackend();

    // --- Local Inference Backend Management ---
    struct AliveGuard {
        std::mutex mutex;
        bool alive = true;
    };
    std::shared_ptr<AliveGuard> getAliveGuard() const { return aliveGuard; }
    std::shared_ptr<std::atomic<bool>> getShutdownFlag() const { return shutdownFlag; }
    void runBackgroundTask(std::function<void()> task);

    // Standalone-only ASIO/Audio device settings bridge (populated ONLY in RigBot.exe; VST3 stays DAW-native!)
    static void registerStandaloneAudioSettingsHook(std::function<void()> openDialogFn,
                                                    std::function<juce::String()> summaryFn = {},
                                                    std::function<bool()> isInputMutedFn = {},
                                                    std::function<void()> unmuteInputFn = {},
                                                    std::function<float(int)> realLatencyMsFn = {});
    static bool isStandaloneAudioSettingsAvailable();
    static void openStandaloneAudioSettings();
    static juce::String getStandaloneAudioSummary();
    static bool isStandaloneInputMuted();
    static void unmuteStandaloneInput();
    void setStandaloneMonoInput(bool monoIn) { standaloneMonoIn.store(monoIn, std::memory_order_relaxed); }

    bool startLocalBackend();
    BackendStatus queryBackendHealth();
    juce::String getBackendUrl() const { return backendUrl; }
    juce::String getEngineDllPath() const { return nativeEngineDllPath; }
    juce::String getResourcesDirPath() const { return bundleResourcesDir; }

    // Pure stateless native-DLL helpers safe to call on background pool threads (zero `this` touch!)
    static BackendStatus queryBackendHealthAt(const juce::String& url);
    static bool startNativeEngineAt(const juce::String& dllPath,
                                    const juce::String& resourcesDir,
                                    juce::String& statusOut);
    static bool postInventoryToUrl(const juce::String& url, const juce::var& payload);
    static OrchestrateOutcome compileDslAt(const juce::String& url, const juce::String& dslText);
    static bool setComputeDeviceAt(const juce::String& url, const juce::String& device, juce::String& statusOut);
    static bool setTemperatureAt(const juce::String& url, float temp);
    static bool refreshKvCacheAt(const juce::String& url, const juce::String& poolMode, juce::String& summaryOut);
    static bool orchestrateStreamAt(const juce::String& url,
                                    const juce::String& prompt,
                                    const juce::String& poolMode,
                                    const juce::String& dslToSend,
                                    const std::function<bool(const juce::var&)>& onEvent,
                                    const juce::Array<juce::var>& history = {},
                                    float temperature = -1.0f,
                                    bool regenerate = false);
    static void cancelStreamAt(const juce::String& url);
    bool hasBootstrappedInitRig() const { return initRigBootstrapped.load(std::memory_order_acquire); }
    void markInitRigBootstrapped() { initRigBootstrapped.store(true, std::memory_order_release); }

    // --- Orchestration (runs HTTP call; call from worker thread, apply graph on message thread!) ---
    OrchestrateOutcome requestOrchestrate(const juce::String& prompt,
                                          const juce::String& poolMode,
                                          bool multiTurnEdit);
    bool requestOrchestrateStream(const juce::String& prompt,
                                  const juce::String& poolMode,
                                  bool multiTurnEdit,
                                  const std::function<void(const juce::var&)>& onEvent,
                                  const juce::Array<juce::var>& history = {},
                                  const juce::String& currentDslOverride = {},
                                  float temperature = -1.0f);
    bool requestSetComputeDevice(const juce::String& device, juce::String& statusOut);
    bool requestSetTemperature(float temp);
    bool requestRefreshKvCache(const juce::String& poolMode, juce::String& summaryOut);
    float getAudioLatencyMs() const;
    OrchestrateOutcome requestCompileDsl(const juce::String& dslText);

    // --- Real-Time Audio Graph Application (MUST be called on Message Thread!) ---
    void prewarmFxNode(const juce::var& fxNodeVar);
    bool applyCompiledGraph(const juce::var& graphVar, const juce::String& dslText, const juce::String& thinkText);
    bool applyCustomDagEdges(const std::vector<std::pair<int, int>>& edges);
    void clearChain();

    // --- Live Block Control ---
    void setBlockBypassed(int index, bool bypassed);
    void setBlockParamRaw(int blockIndex, int paramIndex, float newRawValue);
    void openNativePluginWindow(int blockIndex);
    void closeAllPluginWindows();

    // --- Trim & Meters ---
    void setInputTrimDb(float db);
    float getInputTrimDb() const;
    void setOutputGainDb(float db);
    float getOutputGainDb() const;
    void setOutputMuted(bool m);
    bool isOutputMuted() const { return outputMuted.load(std::memory_order_relaxed); }
    float getInputPeak() const;
    float getOutputPeak() const;

    // --- Ear Tone Match: Lock-Free Live Dry+Wet Capture, Preview Playback & Native Offline LV2 Refinement ---
    struct NativeEarRefineResult {
        bool ok = false;
        bool reachedThreshold = false;
        float currentSim = 0.0f;
        float newSim = 0.0f;
        float fxCos = 0.0f;
        float ltasMaeDb = 0.0f;
        float crestErrDb = 0.0f;
        juce::String newDsl;
        juce::var changedParams;
        juce::String error;
    };

    void startEarLiveCapture(double targetSeconds = 3.2);
    void stopEarLiveCapture();
    bool isEarCaptureActive() const { return earCaptureActive.load(std::memory_order_acquire); }
    bool isEarCaptureReady() const { return earCaptureReady.load(std::memory_order_acquire); }
    bool isEarCaptureTriggered() const { return earCaptureTriggered.load(std::memory_order_acquire); }
    float getEarCaptureProgress() const;
    float getEarLiveInputLevel() const { return earLiveInputLevel.load(std::memory_order_relaxed); }
    bool exportEarCaptureBuffers(juce::AudioBuffer<float>& dryOut, juce::AudioBuffer<float>& wetOut, double& srOut) const;
    bool exportEarCaptureWavBase64(juce::String& dryB64Out, juce::String& wetB64Out, double& srOut) const;
    NativeEarRefineResult runNativeEarRefineStep(const juce::String& sessionId,
                                                 const juce::String& instrument,
                                                 float targetThreshold,
                                                 bool useBuiltinProbe,
                                                 std::shared_ptr<std::atomic<bool>> cancelFlag = nullptr);
    void playEarPreviewWavBase64(const juce::String& wavB64);
    void stopEarPreview();
    bool isEarPreviewPlaying() const { return earPreviewPlaying.load(std::memory_order_acquire); }

    // --- State inspection for UI ---
    std::vector<ActiveBlockInfo> getActiveBlocksSnapshot() const;
    juce::String getCurrentDsl() const;
    juce::String exportLiveSpDsl(const std::vector<std::pair<int, int>>& customEdges = {}) const;
    juce::String getLastThink() const;
    juce::String getLastMetrics() const;
    juce::String getStatusText() const;
    void setStatusText(const juce::String& s);
    int getScannedPluginCount() const;
    juce::String getScannedSummary() const;
    juce::String debugDumpGraph() const;

    // Listener callback invoked on Message Thread when graph/status changes
    std::function<void()> onStateChanged;

private:
    struct HostedWindow;
    struct PooledInstance {
        juce::String poolKey;
        std::unique_ptr<juce::AudioPluginInstance> instance;
        bool inUse = false;
        bool prepared = false;
    };

    void loadConfig();
    void discoverDawPluginPaths();
    void initBaseGraph();
    static juce::String toSnake(const juce::String& s);
    static juce::AudioPluginInstance* unwrapNodeProcessor(juce::AudioProcessor* proc);
    static void applyParamsToInstance(juce::AudioPluginInstance& inst,
                                      const juce::var& resetParams,
                                      const juce::var& fixedParams,
                                      const juce::var& targetParams);
    PooledInstance* acquirePooledInstance(const juce::var& fxVar, juce::String& errOut, bool* wasNewlyCreatedOut = nullptr);
    std::optional<juce::PluginDescription> findDescriptionForFx(const juce::var& fxVar) const;

    // Re-apply hosted node parameters AFTER prepareToPlay (optional filter: only VST3 nodes!)
    void reapplyAllNodeParams(bool vst3Only = false);
    juce::AudioProcessorGraph::NodeID buildSubTree(const juce::var& seqItems,
                                                   juce::AudioProcessorGraph::NodeID inputNodeId,
                                                   std::vector<ActiveBlockInfo>& blocksOut,
                                                   std::vector<std::pair<juce::AudioProcessorGraph::NodeID, juce::var>>& pendingParamSpecs,
                                                   int& colCursor,
                                                   int branchRow = 0,
                                                   int totalBranches = 1);
    void connectStereo(juce::AudioProcessorGraph::NodeID src, juce::AudioProcessorGraph::NodeID dst);

    juce::AudioPluginFormatManager formatManager;
    juce::KnownPluginList knownPlugins;

    juce::AudioProcessorGraph mainGraph;
    juce::AudioProcessorGraph::Node::Ptr audioInputNode;
    juce::AudioProcessorGraph::Node::Ptr audioOutputNode;
    juce::AudioProcessorGraph::Node::Ptr trimNode;
    juce::AudioProcessorGraph::Node::Ptr safetyNode;
    InputTrimNode* trimProc = nullptr;
    OutputSafetyNode* safetyProc = nullptr;

    double currentSampleRate = 48000.0;
    int currentBlockSize = 512;
    juce::AudioBuffer<float> monoWorkBuffer; // Pre-allocated in prepareToPlay for zero-alloc mono tracks
    std::shared_ptr<AliveGuard> aliveGuard = std::make_shared<AliveGuard>();
    std::shared_ptr<std::atomic<bool>> shutdownFlag = std::make_shared<std::atomic<bool>>(false);
    std::unique_ptr<juce::ThreadPool> backgroundPool;
    std::atomic<bool> graphPrepared{ false };
    std::atomic<uint64_t> graphGeneration{ 0 };
    std::atomic<bool> outputMuted{ false };
    std::atomic<bool> standaloneMonoIn{ false };
    std::atomic<bool> initRigBootstrapped{ false };
    float preMuteOutputDb = 0.0f;

    mutable std::mutex stateMutex;
    std::vector<ActiveBlockInfo> activeBlocks;
    juce::String currentDsl;
    juce::String lastThink;
    juce::String lastMetrics;
    juce::String statusText{ "Ready - Click 'Scan' or enter a tone prompt" };
    juce::var lastCompiledGraph;
    std::vector<std::pair<juce::AudioProcessorGraph::NodeID, juce::var>> activeNodeParamSpecs;

    // Config paths (100% Native C++ DLL — zero Python runtime!)
    juce::String backendUrl{ "native://pedalm" };
    juce::String nativeEngineDllPath;
    juce::String bundleResourcesDir;
    juce::StringArray extraLv2Dirs;
    juce::StringArray extraVst3Dirs;
    bool managedLv2Mode = false;

    juce::OwnedArray<juce::DocumentWindow> openWindows;
    std::vector<std::unique_ptr<PooledInstance>> instancePool;

    // Ear Tone Match lock-free live capture buffers (pre-allocated in prepareToPlay, zero RT alloc!)
    juce::AudioBuffer<float> earCaptureDryBuf;
    juce::AudioBuffer<float> earCaptureWetBuf;
    std::atomic<bool> earCaptureActive{ false };
    std::atomic<bool> earCaptureTriggered{ false };
    std::atomic<bool> earCaptureReady{ false };
    std::atomic<int> earCaptureWritePos{ 0 };
    std::atomic<int> earCaptureTargetSamples{ 153600 };
    std::atomic<float> earLiveInputLevel{ 0.0f };

    // Ear Tone Match separated guitar preview player (non-blocking try_lock on RT thread)
    mutable std::mutex earPreviewMutex;
    juce::AudioBuffer<float> earPreviewBuf;
    std::atomic<bool> earPreviewPlaying{ false };
    std::atomic<int> earPreviewReadPos{ 0 };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PedaLMProcessor)
};

} // namespace pedalm
