#pragma once

#include <juce_core/juce_core.h>
#include <atomic>
#include <mutex>
#include <string>

namespace pedalm::engine {

/**
 * Native C++20 Zero-Python Bridge to `PedaLMEarWorker.exe`.
 *
 * Enforces strict single-stage VRAM isolation via short-lived Win32-Job-Object worker processes:
 *   - `separate`    : spawns BS-RoFormer-SW worker -> exits -> 100% DirectML VRAM freed
 *   - `match_init`  : spawns Ear-0.6B-GRPO worker  -> exits -> 100% CUDA VRAM freed
 *   - `score_batch` : lightweight persistent fx_encoder_v2 (28.6 MB) daemon during LiveRefine only
 *   - `unloadAll()` : terminates all Ear workers so Text LLM gets 100% of GPU VRAM cleanly!
 */
class EarBridge {
public:
    EarBridge(const juce::File& assetsDir, const juce::File& resourcesDir);
    ~EarBridge();

    bool isAvailable() const;
    juce::File getSessionDir(const std::string& sessionId) const;
    juce::File getBuiltinProbeFile(const std::string& instrument, float targetCrestDb = 10.0f) const;

    juce::var getHealthJson(const std::string& computeDevice, const std::string& vramOwner) const;

    juce::var separate(const juce::var& reqPayload, bool useGpu);
    juce::var matchInit(const juce::var& reqPayload, const std::string& gbnfGrammar, bool useGpu);
    juce::var scoreBatch(const juce::var& reqPayload, bool useGpu);

    /** Abort any active separate/match_init worker AND shut down score_server (reclaims 100% Ear VRAM). */
    void unloadAll();

    /** Cancel in-flight one-shot worker without shutting down the whole engine. */
    void cancelActiveJob();

private:
    juce::File resolveWorkerExe() const;
    juce::File resolveEarModelsDir() const;
    juce::File resolveOrtDir() const;
    juce::File resolveLlamaDir() const;

    bool runOneShotWorker(const std::vector<std::wstring>& args,
                          const juce::File& respFile,
                          int timeoutMs,
                          juce::var& outJson,
                          std::string& errOut);

    bool ensureScoreServerLocked(bool useGpu, std::string& errOut);
    void stopScoreServerLocked();

    juce::File assetsDir;
    juce::File resourcesDir;
    juce::File sessionsRoot;

    mutable std::mutex jobMtx;
    void* jobObjectHandle = nullptr;
    void* activeOneShotHandle = nullptr;
    std::atomic<bool> cancelRequested{ false };

    // Lightweight persistent score_server (holds ONLY 28.6 MB fx_encoder_v2_fp16.onnx)
    std::mutex scoreMtx;
    void* scoreProcHandle = nullptr;
    void* scoreStdinWrite = nullptr;
    void* scoreStdoutRead = nullptr;
    bool scoreServerOnGpu = false;
};

} // namespace pedalm::engine
