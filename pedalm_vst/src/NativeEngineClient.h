#pragma once

#include "../engine/EngineApi.h"
#include <juce_core/juce_core.h>
#include <functional>
#include <mutex>
#include <string>

namespace pedalm {

struct NativeCallResult {
    bool ok = false;
    int statusCode = 0;
    juce::var json;
    juce::String error;
    juce::String rawBody;
};

/**
 * Dynamic in-process loader & C ABI client for `PedaLMEngine.dll`.
 * Zero Python runtime, zero local HTTP socket overhead (~0.05 ms per call).
 */
class NativeEngineClient {
public:
    static NativeEngineClient& get();

    /** Configure preferred DLL path & `Contents/Resources` directory (does not launch llama-server yet). */
    void configure(const juce::File& dllFile, const juce::File& resourcesDir);

    /** Load `PedaLMEngine.dll` and acquire engine handle (idempotent, ~15ms first call). */
    bool ensureLoaded(juce::String* errOut = nullptr);

    /** Start `llama-server.exe` asynchronously inside the native DLL. */
    bool startLlm(juce::String* errOut = nullptr);

    /** Synchronous JSON route invocation (`GET`/`POST`/`DELETE`). */
    NativeCallResult callJson(const juce::String& method,
                              const juce::String& path,
                              const juce::var& payload = {});

    /** Streaming route invocation (`/api/orchestrate_stream`). */
    bool streamLines(const juce::String& path,
                     const juce::var& payload,
                     const std::function<bool(const juce::String&)>& onLine);

    /** Release handle (optionally shutting down llama-server on final release). */
    void release(bool forceShutdownLlm = false);

    bool isLoaded() const;

private:
    NativeEngineClient() = default;
    ~NativeEngineClient();

    juce::File resolveDllFile() const;

    mutable std::mutex mtx;
    juce::File configuredDllFile;
    juce::File configuredResDir;

    void* moduleHandle = nullptr;
    PedaLMEngineHandle engineHandle = nullptr;

    using FnAcquire   = PedaLMEngineHandle (*)(const char*);
    using FnRelease   = void (*)(PedaLMEngineHandle, int);
    using FnStartLlm  = int (*)(PedaLMEngineHandle);
    using FnCall      = char* (*)(PedaLMEngineHandle, const char*, const char*, const char*, int*);
    using FnStream    = int (*)(PedaLMEngineHandle, const char*, const char*, PedaLMStreamCallback, void*);
    using FnFreeStr   = void (*)(char*);
    using FnVersion   = const char* (*)();

    FnAcquire  fnAcquire  = nullptr;
    FnRelease  fnRelease  = nullptr;
    FnStartLlm fnStartLlm = nullptr;
    FnCall     fnCall     = nullptr;
    FnStream   fnStream   = nullptr;
    FnFreeStr  fnFreeStr  = nullptr;
    FnVersion  fnVersion  = nullptr;
};

} // namespace pedalm
