#pragma once

#include <juce_core/juce_core.h>
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace pedalm::engine {

class GearRegistry;

struct GenResult {
    bool ok = false;
    std::string rawText;
    std::string error;
    int prefixTokens = 0;
    bool cacheHit = false;
    double prefillMs = 0.0;
    double ttftMs = 0.0;
    double tokS = 0.0;
    int nGenToks = 0;
    double elapsedS = 0.0;
    double vramMb = 0.0;
};

class LlamaBridge {
public:
    LlamaBridge(const juce::File& assetsDir, int port = 18766);
    ~LlamaBridge();

    /** Bind parent GearRegistry so boot & recovery can auto-restore the exact content-addressed KV-Cache. */
    void bindRegistry(const GearRegistry* reg) { registryRef = reg; }

    /** Start booting `llama-server.exe` on a dedicated managed thread (idempotent). */
    bool startAsync();

    /** Synchronous boot or force-restart (called by `startAsync` and `switchDevice`). */
    void load(bool forceRestart = false);

    /** Cleanly join boot thread and optionally terminate `llama-server.exe`. */
    void shutdown(bool killLlamaServer);

    /** VRAM Load-Balancing: park Text LLM (100% OS VRAM release, KV-cache preserved on disk) while Ear runs. */
    void parkForEar();

    /** VRAM Load-Balancing: resume Text LLM after Ear releases VRAM (instant ~0.5s KV-cache restore). */
    bool resumeFromEar(bool asyncRestore);

    bool isParkedForEar() const { return parkedForEar.load(); }

    /** Hot-switch between `"gpu"` and `"cpu"`, persisting in settings.json. */
    juce::var switchDevice(const std::string& device);

    /** Update default sampling temperature and persist. */
    double setTemperature(double temp);

    /** Query health status JSON (matches `/api/health` schema). */
    juce::var getHealthJson(const GearRegistry& reg);

    /** KV-Cache management (content-addressed, shared across Standalone/VST3 & GPU/CPU) */
    bool hasSavedKvCacheOnDisk() const;
    bool hasValidKvCacheForKey(const std::string& kvKey) const;
    juce::var restoreKvCache(const std::string& filename, const std::string& kvKey = {});
    juce::var warmupAndSaveKvCache(const std::string& sysPrompt,
                                   const std::string& kvKey,
                                   const std::string& poolConfigName,
                                   const std::vector<std::string>& activeNames,
                                   bool forceRebuild = false);
    juce::var warmupAndSaveKvCacheLegacy(const std::string& sysPrompt, const std::string& filename, bool copyToAssets = false);
    void markKvCacheNeedsRefresh();
    std::string getModelFileName() const { return ggufPath.getFileName().toStdString(); }

    /** Synchronous completion with optional GBNF Prefix-Trie constraint. */
    GenResult generate(const std::string& sysPrompt,
                       const std::map<std::string, std::vector<std::string>>& pluginParams,
                       const std::vector<std::pair<std::string, std::string>>& messages,
                       int maxNewTokens = 512,
                       bool useTrie = true,
                       double temperatureOverride = -1.0,
                       double repeatPenalty = 1.05);

    /** Streaming completion (SSE -> raw token deltas). Returns false if cancelled or errored. */
    GenResult generateStream(const std::string& sysPrompt,
                             const std::map<std::string, std::vector<std::string>>& pluginParams,
                             const std::vector<std::pair<std::string, std::string>>& messages,
                             const std::function<bool(const std::string& delta)>& onDelta,
                             int maxNewTokens = 640,
                             bool useTrie = true,
                             double temperatureOverride = -1.0,
                             double repeatPenalty = 1.05,
                             int seed = -1);

    /** Immediately abort any in-flight streaming generation (even mid-prefill). */
    void cancelActiveStream();
    bool isStreamCancelled() const { return streamCancelRequested.load(); }

    bool isReady() const { return ready.load(); }
    bool isLoading() const { return loading.load(); }
    std::string getLoadError() const;
    double getTemperature() const { return temperature.load(); }
    std::string getComputeDevice() const;
    double queryVramMb();
    void setLastMetrics(double ttft, double toks) { lastTtftMs.store(ttft); lastTokS.store(toks); }

private:
    struct HttpResp {
        int statusCode = 0;
        std::string rawBody;
        juce::var json;
        std::string error;
    };

    HttpResp httpJson(const std::string& method, const std::string& path, const juce::var& body, int timeoutMs) const;
    bool httpPostSse(const std::string& path,
                     const juce::var& body,
                     const std::function<bool(const std::string& line)>& onLine,
                     int timeoutMs,
                     int& outStatus,
                     std::string& outErr) const;
    bool isLlamaHealthy() const;
    bool isSlot0Busy() const;
    bool isPeerBuildingKv() const;
    bool ensureServerAliveLocked();
    void deleteKvFilesForKey(const std::string& kvKey) const;
    void computeExpectedKv(const GearRegistry& reg,
                           std::string& outKey,
                           std::string& outBinFile,
                           std::vector<std::string>& outActiveDevs,
                           std::string* outSysPrompt = nullptr);
    void terminateOwnProcess();
    void killAnyListenerOnPort();
    std::string getOrBuildGbnf(const std::map<std::string, std::vector<std::string>>& pluginParams);
    static std::pair<std::string, double> queryNvidiaSmi();

    const GearRegistry* registryRef = nullptr;
    juce::File assetsDir;
    juce::File serverExe;
    juce::File ggufPath;
    juce::File kvCacheDir;
    int port = 18766;

    mutable std::mutex opMtx;
    mutable std::mutex stateMtx;
    std::thread bootThread;
    std::atomic<bool> bootStarted{ false };
    std::atomic<bool> stopRequested{ false };
    std::atomic<bool> ready{ false };
    std::atomic<bool> loading{ false };
    std::atomic<bool> parkedForEar{ false };

    std::string loadError;
    double loadSec = 0.0;
    std::string computeDevice = "gpu";
    std::atomic<double> temperature{ 0.0 };
    std::string backendName;
    std::string gpuName;
    double lastVramMb = 0.0;
    double lastSmiTs = 0.0;

    std::string kvCacheStatus = "uninitialized";
    std::string loadedKvKey;
    std::string cachedKvKey;
    std::vector<std::string> cachedActiveDevs;
    std::atomic<int> kvCacheTokens{ 0 };
    std::atomic<double> kvCacheRestoreMs{ 0.0 };
    std::atomic<bool> kvCacheNeedsRefresh{ false };
    std::atomic<bool> kvBuilding{ false };
    std::atomic<int> kvBuildProgressPct{ 0 };
    std::atomic<double> lastTtftMs{ 0.0 };
    std::atomic<double> lastTokS{ 0.0 };

    std::unordered_map<uint64_t, std::string> gbnfCache;

    void* childProcessHandle = nullptr;
    void* jobObjectHandle = nullptr;

    mutable std::mutex streamCancelMtx;
    mutable void* activeStreamReqHandle = nullptr;
    std::atomic<bool> streamCancelRequested{ false };
};

} // namespace pedalm::engine
