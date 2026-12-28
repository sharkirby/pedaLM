#include "NativeEngineClient.h"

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
namespace {

juce::File getHostModuleFile() {
#if JUCE_WINDOWS
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&getHostModuleFile), &hm) && hm != nullptr) {
        wchar_t buf[MAX_PATH * 4]{};
        const DWORD len = GetModuleFileNameW(hm, buf, static_cast<DWORD>(std::size(buf)));
        if (len > 0 && len < std::size(buf))
            return juce::File(juce::String(buf, static_cast<size_t>(len)));
    }
#endif
    return juce::File::getSpecialLocation(juce::File::currentApplicationFile);
}

} // namespace

NativeEngineClient& NativeEngineClient::get() {
    static NativeEngineClient instance;
    return instance;
}

NativeEngineClient::~NativeEngineClient() {
    // NEVER call FreeLibrary() or join worker threads from DllMain(DLL_PROCESS_DETACH)
    // under the Windows OS Loader Lock — PedaLMProcessor::~PedaLMProcessor() already invokes
    // release(true) cleanly outside the Loader Lock when the final instance is destroyed.
}

void NativeEngineClient::configure(const juce::File& dllFile, const juce::File& resourcesDir) {
    std::lock_guard<std::mutex> lk(mtx);
    if (dllFile != juce::File()) configuredDllFile = dllFile;
    if (resourcesDir != juce::File()) configuredResDir = resourcesDir;
}

juce::File NativeEngineClient::resolveDllFile() const {
    if (configuredDllFile.existsAsFile())
        return configuredDllFile;

    const auto modFile = getHostModuleFile();
    const auto modDir = modFile.getParentDirectory();
    const juce::Array<juce::File> cands {
        configuredResDir.getChildFile("PedaLMEngine.dll"),
        modDir.getParentDirectory().getChildFile("Resources").getChildFile("PedaLMEngine.dll"),
        modDir.getChildFile("PedaLMEngine.dll"),
        modDir.getChildFile("Resources").getChildFile("PedaLMEngine.dll"),
        modDir.getParentDirectory().getParentDirectory().getParentDirectory().getChildFile("Release").getChildFile("PedaLMEngine.dll"),
        modDir.getParentDirectory().getParentDirectory().getChildFile("Release").getChildFile("PedaLMEngine.dll"),
#ifdef PEDALM_REPO_ROOT
        juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/build/Release/PedaLMEngine.dll"),
        juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/dist/RigBot.vst3/Contents/Resources/PedaLMEngine.dll"),
#endif
    };
    for (const auto& c : cands)
        if (c.existsAsFile()) return c;
    return {};
}

bool NativeEngineClient::isLoaded() const {
    std::lock_guard<std::mutex> lk(mtx);
    return engineHandle != nullptr && fnCall != nullptr;
}

bool NativeEngineClient::ensureLoaded(juce::String* errOut) {
    std::lock_guard<std::mutex> lk(mtx);
    if (engineHandle != nullptr && fnCall != nullptr)
        return true;

    const auto dll = resolveDllFile();
    if (!dll.existsAsFile()) {
        if (errOut) *errOut = "PedaLMEngine.dll not found";
        return false;
    }

#if JUCE_WINDOWS
    HMODULE hm = LoadLibraryW(dll.getFullPathName().toWideCharPointer());
    if (!hm) {
        if (errOut) *errOut = "LoadLibraryW failed for PedaLMEngine.dll (Win32 error " + juce::String((int)GetLastError()) + ")";
        return false;
    }
    auto loadSym = [&](const char* name) -> FARPROC { return GetProcAddress(hm, name); };
    fnAcquire  = reinterpret_cast<FnAcquire>(loadSym("pedalm_engine_acquire"));
    fnRelease  = reinterpret_cast<FnRelease>(loadSym("pedalm_engine_release"));
    fnStartLlm = reinterpret_cast<FnStartLlm>(loadSym("pedalm_engine_start_llm"));
    fnCall     = reinterpret_cast<FnCall>(loadSym("pedalm_engine_call"));
    fnStream   = reinterpret_cast<FnStream>(loadSym("pedalm_engine_stream"));
    fnFreeStr  = reinterpret_cast<FnFreeStr>(loadSym("pedalm_engine_free_str"));
    fnVersion  = reinterpret_cast<FnVersion>(loadSym("pedalm_engine_version"));

    if (!fnAcquire || !fnRelease || !fnStartLlm || !fnCall || !fnStream || !fnFreeStr) {
        FreeLibrary(hm);
        if (errOut) *errOut = "PedaLMEngine.dll missing required C ABI exports";
        return false;
    }
    moduleHandle = hm;
    const std::string resUtf8 = configuredResDir.isDirectory()
        ? configuredResDir.getFullPathName().toStdString()
        : dll.getParentDirectory().getFullPathName().toStdString();
    engineHandle = fnAcquire(resUtf8.c_str());
    if (!engineHandle) {
        if (errOut) *errOut = "pedalm_engine_acquire returned null";
        return false;
    }
    return true;
#else
    if (errOut) *errOut = "Native DLL loader only implemented on Windows";
    return false;
#endif
}

bool NativeEngineClient::startLlm(juce::String* errOut) {
    if (!ensureLoaded(errOut))
        return false;
    PedaLMEngineHandle h = nullptr;
    FnStartLlm fn = nullptr;
    {
        std::lock_guard<std::mutex> lk(mtx);
        h = engineHandle;
        fn = fnStartLlm;
    }
    if (!h || !fn) return false;
    const int ok = fn(h);
    if (!ok && errOut) *errOut = "Native engine failed to start llama-server";
    return ok != 0;
}

NativeCallResult NativeEngineClient::callJson(const juce::String& method,
                                              const juce::String& path,
                                              const juce::var& payload) {
    NativeCallResult res;
    juce::String loadErr;
    if (!ensureLoaded(&loadErr)) {
        res.error = loadErr;
        return res;
    }

    PedaLMEngineHandle h = nullptr;
    FnCall callFn = nullptr;
    FnFreeStr freeFn = nullptr;
    {
        std::lock_guard<std::mutex> lk(mtx);
        h = engineHandle;
        callFn = fnCall;
        freeFn = fnFreeStr;
    }
    if (!h || !callFn || !freeFn) {
        res.error = "Native engine handle unavailable";
        return res;
    }

    const std::string mUtf8 = method.toStdString();
    const std::string pUtf8 = path.toStdString();
    const std::string bodyUtf8 = payload.isVoid() ? std::string() : juce::JSON::toString(payload, true).toStdString();

    int status = 0;
    char* raw = callFn(h, mUtf8.c_str(), pUtf8.c_str(), bodyUtf8.empty() ? nullptr : bodyUtf8.c_str(), &status);
    res.statusCode = status;
    if (raw) {
        res.rawBody = juce::String::fromUTF8(raw);
        freeFn(raw);
        auto parsed = juce::JSON::parse(res.rawBody);
        if (!parsed.isVoid()) {
            res.json = parsed;
            res.ok = (status >= 200 && status < 300);
            if (!res.ok) {
                if (auto* o = parsed.getDynamicObject()) {
                    const auto d = o->getProperty("detail").toString();
                    const auto e = o->getProperty("error").toString();
                    res.error = d.isNotEmpty() ? d : (e.isNotEmpty() ? e : res.rawBody.substring(0, 200));
                }
            }
        } else {
            res.error = "Invalid JSON from native engine";
        }
    } else {
        res.error = "Null response from native engine";
    }
    return res;
}

bool NativeEngineClient::streamLines(const juce::String& path,
                                     const juce::var& payload,
                                     const std::function<bool(const juce::String&)>& onLine) {
    if (!ensureLoaded())
        return false;

    PedaLMEngineHandle h = nullptr;
    FnStream streamFn = nullptr;
    {
        std::lock_guard<std::mutex> lk(mtx);
        h = engineHandle;
        streamFn = fnStream;
    }
    if (!h || !streamFn) return false;

    const std::string pUtf8 = path.toStdString();
    const std::string bodyUtf8 = payload.isVoid() ? std::string() : juce::JSON::toString(payload, true).toStdString();

    struct Ctx {
        const std::function<bool(const juce::String&)>* cb;
    } ctx{ &onLine };

    auto thunk = [](const char* lineUtf8, void* ud) -> int {
        auto* c = static_cast<Ctx*>(ud);
        if (!c || !c->cb || !(*c->cb) || !lineUtf8) return 1;
        return (*c->cb)(juce::String::fromUTF8(lineUtf8)) ? 1 : 0;
    };

    const int status = streamFn(h, pUtf8.c_str(), bodyUtf8.c_str(), thunk, &ctx);
    return status >= 200 && status < 300;
}

void NativeEngineClient::release(bool forceShutdownLlm) {
    PedaLMEngineHandle h = nullptr;
    FnRelease relFn = nullptr;
    void* mod = nullptr;
    {
        std::lock_guard<std::mutex> lk(mtx);
        h = engineHandle;
        relFn = fnRelease;
        engineHandle = nullptr;
        if (forceShutdownLlm) {
            mod = moduleHandle;
            moduleHandle = nullptr;
            fnAcquire = nullptr;
            fnRelease = nullptr;
            fnStartLlm = nullptr;
            fnCall = nullptr;
            fnStream = nullptr;
            fnFreeStr = nullptr;
            fnVersion = nullptr;
        }
    }
    if (h && relFn)
        relFn(h, forceShutdownLlm ? 1 : 0);
#if JUCE_WINDOWS
    if (mod)
        FreeLibrary(static_cast<HMODULE>(mod));
#endif
}

} // namespace pedalm
