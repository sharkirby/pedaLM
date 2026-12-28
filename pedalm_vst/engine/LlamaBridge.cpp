#include "LlamaBridge.h"

#include "DawScanner.h"
#include "GearRegistry.h"
#include "SpDsl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#include <winhttp.h>
#include <iphlpapi.h>
#endif

namespace pedalm::engine {
namespace {

double steadyNowSec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

double round1(double v) { return std::round(v * 10.0) / 10.0; }
double round2(double v) { return std::round(v * 100.0) / 100.0; }

uint64_t fnv1aHashPluginParams(const std::map<std::string, std::vector<std::string>>& pp) {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const std::string& s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        h ^= 0xFF;
        h *= 1099511628211ULL;
    };
    for (const auto& [k, vs] : pp) {
        mix(k);
        for (const auto& v : vs) mix(v);
        h ^= 0xFE;
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

LlamaBridge::LlamaBridge(const juce::File& assetsDirIn, int portIn)
    : assetsDir(assetsDirIn), port(portIn) {
    const auto envPort = juce::SystemStats::getEnvironmentVariable("PEDALM_LLAMA_PORT", "");
    if (envPort.isNotEmpty()) port = std::max(1024, envPort.getIntValue());

    const auto envExe = juce::SystemStats::getEnvironmentVariable("PEDALM_LLAMA_SERVER", "");
    serverExe = envExe.isNotEmpty()
        ? juce::File(envExe)
        : assetsDir.getChildFile("llama_cpp").getChildFile("llama-server.exe");

    const auto envGguf = juce::SystemStats::getEnvironmentVariable("PEDALM_GGUF_PATH", "");
    if (envGguf.isNotEmpty()) {
        ggufPath = juce::File(envGguf);
    } else {
        const auto ggufDir = assetsDir.getChildFile("gguf");
        const std::vector<const char*> preferred = {
            "pedalm_psycho_v3_2_q8_0.gguf",
            "pedalm_psycho_v3_1_q8_0.gguf",
            "pedalm_v14_2_q8_0.gguf",
            "pedalm_v14_2_q4_k_m.gguf",
        };
        for (const char* nm : preferred) {
            auto cand = ggufDir.getChildFile(nm);
            if (cand.existsAsFile()) { ggufPath = cand; break; }
        }
        if (!ggufPath.existsAsFile() && ggufDir.isDirectory()) {
            auto found = ggufDir.findChildFiles(juce::File::findFiles, false, "*.gguf");
            if (!found.isEmpty()) ggufPath = found[0];
        }
    }

    kvCacheDir = GearRegistry::runtimeKvCacheDir();
    computeDevice = GearRegistry::loadSavedComputeDevice();
    temperature.store(GearRegistry::loadSavedTemperature());
    backendName = std::string("llama.cpp ") + (computeDevice == "gpu" ? "CUDA" : "CPU") + " (" + ggufPath.getFileNameWithoutExtension().toStdString() + ")";
    gpuName = (computeDevice == "gpu") ? "NVIDIA CUDA" : "CPU";

#ifdef _WIN32
    HANDLE hJob = CreateJobObjectW(nullptr, nullptr);
    if (hJob) {
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION jeli{};
        jeli.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(hJob, JobObjectExtendedLimitInformation, &jeli, sizeof(jeli));
        jobObjectHandle = hJob;
    }
#endif
}

LlamaBridge::~LlamaBridge() {
    shutdown(true);
#ifdef _WIN32
    if (jobObjectHandle) {
        CloseHandle(static_cast<HANDLE>(jobObjectHandle));
        jobObjectHandle = nullptr;
    }
#endif
}

bool LlamaBridge::startAsync() {
    if (ready.load()) return true;
    bool expected = false;
    if (!bootStarted.compare_exchange_strong(expected, true))
        return true;

    stopRequested.store(false);
    loading.store(true);
    bootThread = std::thread([this]() {
        load(false);
        loading.store(false);
    });
    return true;
}

void LlamaBridge::shutdown(bool killLlamaServer) {
    stopRequested.store(true);
    // Kill child llama-server FIRST so any in-flight WinHTTP / health / restoreKvCache call
    // inside bootThread fails immediately (<5ms) instead of blocking up to 35s before join()!
    if (killLlamaServer) {
        terminateOwnProcess();
        ready.store(false);
    }
    if (bootThread.joinable())
        bootThread.join();
    bootStarted.store(false);
    loading.store(false);
    if (killLlamaServer) {
        std::lock_guard<std::mutex> lk(opMtx);
        terminateOwnProcess();
        ready.store(false);
    }
}

void LlamaBridge::terminateOwnProcess() {
#ifdef _WIN32
    HANDLE hp = nullptr;
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        hp = static_cast<HANDLE>(childProcessHandle);
        childProcessHandle = nullptr;
    }
    if (hp) {
        DWORD code = 0;
        if (GetExitCodeProcess(hp, &code) && code == STILL_ACTIVE) {
            TerminateProcess(hp, 0);
            WaitForSingleObject(hp, 3000);
        }
        CloseHandle(hp);
    }
#endif
}

void LlamaBridge::killAnyListenerOnPort() {
#ifdef _WIN32
    constexpr ULONG kAfInet = 2; // AF_INET
    DWORD size = 0;
    if (GetExtendedTcpTable(nullptr, &size, FALSE, kAfInet, TCP_TABLE_OWNER_PID_LISTENER, 0) == ERROR_INSUFFICIENT_BUFFER && size > 0) {
        std::vector<BYTE> buf(size);
        if (GetExtendedTcpTable(buf.data(), &size, FALSE, kAfInet, TCP_TABLE_OWNER_PID_LISTENER, 0) == NO_ERROR) {
            auto* tbl = reinterpret_cast<MIB_TCPTABLE_OWNER_PID*>(buf.data());
            for (DWORD i = 0; i < tbl->dwNumEntries; ++i) {
                const auto& row = tbl->table[i];
                const uint16_t rawPort = static_cast<uint16_t>(row.dwLocalPort & 0xFFFFu);
                const int listenPort = static_cast<int>(((rawPort & 0xFFu) << 8) | ((rawPort >> 8) & 0xFFu));
                if (listenPort == port && row.dwOwningPid != 0 && row.dwOwningPid != GetCurrentProcessId()) {
                    HANDLE hp = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, row.dwOwningPid);
                    if (hp) {
                        TerminateProcess(hp, 0);
                        WaitForSingleObject(hp, 2000);
                        CloseHandle(hp);
                    }
                }
            }
        }
    }
#endif
}

std::pair<std::string, double> LlamaBridge::queryNvidiaSmi() {
#ifdef _WIN32
    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE hRead = nullptr, hWrite = nullptr;
    if (!CreatePipe(&hRead, &hWrite, &sa, 0)) return { "CUDA GPU", 0.0 };
    SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdOutput = hWrite;
    si.hStdError = hWrite;
    PROCESS_INFORMATION pi{};
    std::wstring cmd = L"nvidia-smi --query-gpu=name,memory.used --format=csv,noheader,nounits";
    BOOL ok = CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(hWrite);
    std::string out;
    if (ok) {
        char buf[512];
        DWORD n = 0;
        const double deadline = steadyNowSec() + 2.0;
        while (steadyNowSec() < deadline) {
            DWORD avail = 0;
            if (PeekNamedPipe(hRead, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
                if (ReadFile(hRead, buf, sizeof(buf), &n, nullptr) && n > 0)
                    out.append(buf, n);
            } else if (WaitForSingleObject(pi.hProcess, 20) == WAIT_OBJECT_0) {
                while (ReadFile(hRead, buf, sizeof(buf), &n, nullptr) && n > 0)
                    out.append(buf, n);
                break;
            }
        }
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
    }
    CloseHandle(hRead);

    const auto nl = out.find('\n');
    const std::string line = (nl != std::string::npos) ? out.substr(0, nl) : out;
    const auto comma = line.find(',');
    if (comma != std::string::npos) {
        auto trimS = [](std::string s) {
            while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) s.erase(s.begin());
            while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.pop_back();
            return s;
        };
        const std::string name = trimS(line.substr(0, comma));
        const std::string memStr = trimS(line.substr(comma + 1));
        try {
            return { name.empty() ? "CUDA GPU" : name, std::stod(memStr) };
        } catch (...) {}
    }
#endif
    return { "CUDA GPU", 0.0 };
}

double LlamaBridge::queryVramMb() {
    const double now = steadyNowSec();
    std::lock_guard<std::mutex> lk(stateMtx);
    if (computeDevice != "gpu") return 0.0;
    // Rate-limit nvidia-smi subprocess queries to 30s to avoid Windows WDDM/DWM micro-stutters
    if (now - lastSmiTs > 30.0) {
        auto [nm, mb] = queryNvidiaSmi();
        if (!nm.empty()) gpuName = nm;
        lastVramMb = mb;
        lastSmiTs = now;
    }
    return lastVramMb;
}

LlamaBridge::HttpResp LlamaBridge::httpJson(const std::string& method,
                                            const std::string& path,
                                            const juce::var& body,
                                            int timeoutMs) const {
    HttpResp res;
#ifdef _WIN32
    HINTERNET hSession = WinHttpOpen(L"PedaLMEngine/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    if (!hSession) { res.error = "WinHttpOpen failed"; return res; }
    WinHttpSetTimeouts(hSession, 3000, 3000, timeoutMs, timeoutMs);

    HINTERNET hConnect = WinHttpConnect(hSession, L"127.0.0.1", static_cast<INTERNET_PORT>(port), 0);
    if (!hConnect) { WinHttpCloseHandle(hSession); res.error = "WinHttpConnect failed"; return res; }

    std::wstring wMethod(method.begin(), method.end());
    std::wstring wPath = juce::String::fromUTF8(path.c_str()).toWideCharPointer();
    HINTERNET hReq = WinHttpOpenRequest(hConnect, wMethod.c_str(), wPath.c_str(), nullptr,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hReq) {
        WinHttpCloseHandle(hConnect);
        WinHttpCloseHandle(hSession);
        res.error = "WinHttpOpenRequest failed";
        return res;
    }

    std::string bodyUtf8;
    std::wstring headers = L"Accept: application/json\r\n";
    if (!body.isVoid()) {
        bodyUtf8 = juce::JSON::toString(body, true).toStdString();
        headers += L"Content-Type: application/json\r\n";
    }

    BOOL sent = WinHttpSendRequest(
        hReq,
        headers.c_str(), static_cast<DWORD>(headers.size()),
        bodyUtf8.empty() ? WINHTTP_NO_REQUEST_DATA : const_cast<char*>(bodyUtf8.data()),
        static_cast<DWORD>(bodyUtf8.size()),
        static_cast<DWORD>(bodyUtf8.size()),
        0);

    if (sent && WinHttpReceiveResponse(hReq, nullptr)) {
        DWORD status = 0, stSize = sizeof(status);
        WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &stSize, WINHTTP_NO_HEADER_INDEX);
        res.statusCode = static_cast<int>(status);

        DWORD avail = 0;
        while (WinHttpQueryDataAvailable(hReq, &avail) && avail > 0) {
            std::string chunk(avail, '\0');
            DWORD read = 0;
            if (WinHttpReadData(hReq, chunk.data(), avail, &read) && read > 0)
                res.rawBody.append(chunk.data(), read);
        }
        if (!res.rawBody.empty()) {
            res.json = juce::JSON::parse(juce::String::fromUTF8(res.rawBody.c_str()));
        }
    } else {
        res.error = "WinHTTP request failed (" + std::to_string(GetLastError()) + ")";
    }

    WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
#endif
    return res;
}

bool LlamaBridge::httpPostSse(const std::string& path,
                              const juce::var& body,
                              const std::function<bool(const std::string& line)>& onLine,
                              int timeoutMs,
                              int& outStatus,
                              std::string& outErr) const {
    outStatus = 0;
#ifdef _WIN32
    HINTERNET hSession = WinHttpOpen(L"PedaLMEngine/1.0", WINHTTP_ACCESS_TYPE_NO_PROXY, nullptr, nullptr, 0);
    if (!hSession) { outErr = "WinHttpOpen failed"; return false; }
    WinHttpSetTimeouts(hSession, 3000, 5000, timeoutMs, timeoutMs);

    HINTERNET hConnect = WinHttpConnect(hSession, L"127.0.0.1", static_cast<INTERNET_PORT>(port), 0);
    if (!hConnect) { WinHttpCloseHandle(hSession); outErr = "WinHttpConnect failed"; return false; }

    std::wstring wPath = juce::String::fromUTF8(path.c_str()).toWideCharPointer();
    HINTERNET hReq = WinHttpOpenRequest(hConnect, L"POST", wPath.c_str(), nullptr,
                                        WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, 0);
    if (!hReq) { WinHttpCloseHandle(hConnect); WinHttpCloseHandle(hSession); outErr = "WinHttpOpenRequest failed"; return false; }

    const std::string bodyUtf8 = juce::JSON::toString(body, true).toStdString();
    const std::wstring headers = L"Content-Type: application/json\r\nAccept: text/event-stream\r\n";

    BOOL sent = WinHttpSendRequest(
        hReq,
        headers.c_str(), static_cast<DWORD>(headers.size()),
        const_cast<char*>(bodyUtf8.data()),
        static_cast<DWORD>(bodyUtf8.size()),
        static_cast<DWORD>(bodyUtf8.size()),
        0);

    bool ok = false;
    if (sent && WinHttpReceiveResponse(hReq, nullptr)) {
        DWORD status = 0, stSize = sizeof(status);
        WinHttpQueryHeaders(hReq, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                            WINHTTP_HEADER_NAME_BY_INDEX, &status, &stSize, WINHTTP_NO_HEADER_INDEX);
        outStatus = static_cast<int>(status);
        if (outStatus == 200) {
            ok = true;
            std::string lineBuf;
            char chunk[2048];
            DWORD read = 0;
            bool keepGoing = true;
            while (keepGoing && WinHttpReadData(hReq, chunk, sizeof(chunk), &read) && read > 0) {
                for (DWORD i = 0; i < read; ++i) {
                    const char c = chunk[i];
                    if (c == '\n') {
                        if (!lineBuf.empty() && lineBuf.back() == '\r') lineBuf.pop_back();
                        if (!onLine(lineBuf)) { keepGoing = false; break; }
                        lineBuf.clear();
                    } else {
                        lineBuf.push_back(c);
                    }
                }
            }
            if (keepGoing && !lineBuf.empty()) {
                if (lineBuf.back() == '\r') lineBuf.pop_back();
                onLine(lineBuf);
            }
        } else {
            outErr = "llama-server stream HTTP status " + std::to_string(outStatus);
        }
    } else {
        outErr = "WinHTTP stream request failed (" + std::to_string(GetLastError()) + ")";
    }

    WinHttpCloseHandle(hReq);
    WinHttpCloseHandle(hConnect);
    WinHttpCloseHandle(hSession);
    return ok;
#else
    (void)path; (void)body; (void)onLine; (void)timeoutMs;
    outErr = "Unsupported platform";
    return false;
#endif
}

bool LlamaBridge::isLlamaHealthy() const {
    auto r = httpJson("GET", "/health", {}, 1500);
    if (r.statusCode == 200 && r.json.isObject())
        return r.json.getDynamicObject()->getProperty("status").toString() == "ok";
    return false;
}

bool LlamaBridge::hasSavedKvCacheOnDisk() const {
    for (const char* cand : { "pedalm_user_pool_kv.bin", "pedalm_default_121_kv.bin" }) {
        auto fp = kvCacheDir.getChildFile(cand);
        if (fp.existsAsFile() && fp.getSize() > 100000)
            return true;
    }
    return false;
}

juce::var LlamaBridge::restoreKvCache(const std::string& filename) {
    auto fp = kvCacheDir.getChildFile(juce::String::fromUTF8(filename.c_str()));
    if (!fp.existsAsFile()) {
        auto* e = new juce::DynamicObject();
        e->setProperty("ok", false);
        e->setProperty("error", "KV-Cache file missing: " + juce::String::fromUTF8(filename.c_str()));
        return juce::var(e);
    }

    const double t0 = steadyNowSec();
    auto* body = new juce::DynamicObject();
    body->setProperty("filename", juce::String::fromUTF8(filename.c_str()));
    auto r = httpJson("POST", "/slots/0?action=restore", juce::var(body), 35000);
    const double restoreMs = round1((steadyNowSec() - t0) * 1000.0);

    if (r.statusCode == 200) {
        int nRest = 0;
        if (auto* d = r.json.getDynamicObject()) {
            if (d->hasProperty("n_restored")) nRest = static_cast<int>(d->getProperty("n_restored"));
            else if (d->hasProperty("tokens_restored")) nRest = static_cast<int>(d->getProperty("tokens_restored"));
            else if (d->hasProperty("n_tokens")) nRest = static_cast<int>(d->getProperty("n_tokens"));
            else if (auto* tm = d->getProperty("timings").getDynamicObject(); tm && tm->hasProperty("n_restored"))
                nRest = static_cast<int>(tm->getProperty("n_restored"));
        }
        if (nRest <= 0) {
            const char* metaNm = (filename.find("user_pool") != std::string::npos) ? "user_pool_meta.json" : "default_121_meta.json";
            auto mp = kvCacheDir.getChildFile(metaNm);
            if (mp.existsAsFile()) {
                auto mv = juce::JSON::parse(mp.loadFileAsString());
                if (auto* mo = mv.getDynamicObject())
                    nRest = static_cast<int>(mo->getProperty("tokens"));
            }
        }
        kvCacheTokens.store(nRest);
        kvCacheRestoreMs.store(restoreMs);
        {
            std::lock_guard<std::mutex> lk(stateMtx);
            kvCacheStatus = "restored:" + filename;
        }
        auto* out = new juce::DynamicObject();
        out->setProperty("ok", true);
        out->setProperty("n_restored", nRest);
        out->setProperty("restore_ms", restoreMs);
        out->setProperty("filename", juce::String::fromUTF8(filename.c_str()));
        out->setProperty("timings", r.json);
        return juce::var(out);
    }

    auto* e = new juce::DynamicObject();
    e->setProperty("ok", false);
    e->setProperty("code", r.statusCode);
    e->setProperty("error", juce::String::fromUTF8((r.error.empty() ? r.rawBody : r.error).c_str()));
    return juce::var(e);
}

juce::var LlamaBridge::warmupAndSaveKvCache(const std::string& sysPrompt, const std::string& filename, bool copyToAssets) {
    std::lock_guard<std::mutex> lk(opMtx);
    if (!ready.load()) {
        auto* e = new juce::DynamicObject();
        e->setProperty("ok", false);
        e->setProperty("error", juce::String::fromUTF8((getLoadError().empty() ? "Engine not ready" : getLoadError()).c_str()));
        return juce::var(e);
    }

    const double t0 = steadyNowSec();
    const std::string sysPrefix = "<|im_start|>system\n" + sysPrompt + "<|im_end|>\n";
    auto* payload = new juce::DynamicObject();
    payload->setProperty("prompt", juce::String::fromUTF8(sysPrefix.c_str()));
    payload->setProperty("n_predict", 1);
    payload->setProperty("temperature", 0.0);
    payload->setProperty("top_k", 1);
    payload->setProperty("cache_prompt", true);
    payload->setProperty("id_slot", 0);

    auto r = httpJson("POST", "/completion", juce::var(payload), 90000);
    if (r.statusCode != 200) {
        auto* e = new juce::DynamicObject();
        e->setProperty("ok", false);
        e->setProperty("error", "KV warmup prefill failed (" + juce::String(r.statusCode) + "): " + juce::String::fromUTF8(r.rawBody.c_str()));
        return juce::var(e);
    }

    double prefillMs = (steadyNowSec() - t0) * 1000.0;
    int nToks = 0;
    if (auto* d = r.json.getDynamicObject()) {
        if (auto* tm = d->getProperty("timings").getDynamicObject()) {
            if (tm->hasProperty("prompt_ms")) prefillMs = static_cast<double>(tm->getProperty("prompt_ms"));
            nToks = static_cast<int>(tm->getProperty("prompt_n")) + static_cast<int>(tm->getProperty("cache_n"));
        }
    }

    const double tSave = steadyNowSec();
    auto* sBody = new juce::DynamicObject();
    sBody->setProperty("filename", juce::String::fromUTF8(filename.c_str()));
    auto sr = httpJson("POST", "/slots/0?action=save", juce::var(sBody), 30000);
    const double saveMs = round1((steadyNowSec() - tSave) * 1000.0);
    if (sr.statusCode != 200) {
        auto* e = new juce::DynamicObject();
        e->setProperty("ok", false);
        e->setProperty("error", "KV slot save failed (" + juce::String(sr.statusCode) + "): " + juce::String::fromUTF8(sr.rawBody.c_str()));
        return juce::var(e);
    }
    const double totalMs = round1((steadyNowSec() - t0) * 1000.0);

    auto savedPath = kvCacheDir.getChildFile(juce::String::fromUTF8(filename.c_str()));
    const double sizeMb = savedPath.existsAsFile() ? round2(static_cast<double>(savedPath.getSize()) / (1024.0 * 1024.0)) : 0.0;
    if (copyToAssets && savedPath.existsAsFile()) {
        auto bdir = assetsDir.getChildFile("kv_cache");
        bdir.createDirectory();
        savedPath.copyFileTo(bdir.getChildFile(juce::String::fromUTF8(filename.c_str())));
    }

    int nSaved = nToks;
    if (auto* sd = sr.json.getDynamicObject(); sd && sd->hasProperty("n_saved"))
        nSaved = static_cast<int>(sd->getProperty("n_saved"));
    kvCacheTokens.store(nSaved);
    kvCacheNeedsRefresh.store(false);
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        kvCacheStatus = "ready:" + filename;
    }

    auto* out = new juce::DynamicObject();
    out->setProperty("ok", true);
    out->setProperty("filename", juce::String::fromUTF8(filename.c_str()));
    out->setProperty("tokens", nSaved);
    out->setProperty("prefill_ms", round1(prefillMs));
    out->setProperty("save_ms", saveMs);
    out->setProperty("total_ms", totalMs);
    out->setProperty("size_mb", sizeMb);
    out->setProperty("path", savedPath.getFullPathName());
    return juce::var(out);
}

void LlamaBridge::load(bool forceRestart) {
    const double t0 = steadyNowSec();
    bool useGpu = true;
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        useGpu = (computeDevice == "gpu");
        backendName = std::string("llama.cpp ") + (useGpu ? "CUDA" : "CPU") + " (" + ggufPath.getFileNameWithoutExtension().toStdString() + ")";
        if (forceRestart) {
            ready.store(false);
            loadError.clear();
        }
    }

    if (forceRestart) {
        terminateOwnProcess();
        killAnyListenerOnPort();
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    if (stopRequested.load()) return;

    {
        std::string gName;
        double vram = 0.0;
        if (useGpu) {
            std::tie(gName, vram) = queryNvidiaSmi();
        } else {
            const int nCpu = std::max(1, juce::SystemStats::getNumCpus());
            gName = "CPU (" + std::to_string(nCpu) + "T)";
        }
        std::lock_guard<std::mutex> slk(stateMtx);
        gpuName = gName;
        lastVramMb = vram;
        lastSmiTs = steadyNowSec();
    }

    if (stopRequested.load()) return;

    if (forceRestart || !isLlamaHealthy()) {
        if (!serverExe.existsAsFile()) {
            std::lock_guard<std::mutex> slk(stateMtx);
            loadError = "llama-server.exe missing: " + serverExe.getFullPathName().toStdString();
            return;
        }
        if (!ggufPath.existsAsFile()) {
            std::lock_guard<std::mutex> slk(stateMtx);
            loadError = "GGUF weights missing: " + ggufPath.getFullPathName().toStdString();
            return;
        }

#ifdef _WIN32
        const auto logFile = getPedaLMAppDataDir().getChildFile("llama_server.log");
        SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
        HANDLE hLog = CreateFileW(logFile.getFullPathName().toWideCharPointer(),
                                  GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                  &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);

        const int cpuThreads = std::clamp(juce::SystemStats::getNumCpus() / 2, 2, 12);
        std::wostringstream cmd;
        cmd << L"\"" << serverExe.getFullPathName().toWideCharPointer() << L"\""
            << L" --model \"" << ggufPath.getFullPathName().toWideCharPointer() << L"\""
            << L" --host 127.0.0.1"
            << L" --port " << port
            << L" --ctx-size 24576"
            << L" --n-gpu-layers " << (useGpu ? 99 : 0)
            << L" --batch-size " << (useGpu ? 1024 : 512)
            << L" --ubatch-size " << (useGpu ? 512 : 256)
            << L" --parallel 1"
            << L" --cache-reuse 256"
            << L" --slot-save-path \"" << kvCacheDir.getFullPathName().toWideCharPointer() << L"\"";
        if (useGpu) {
            cmd << L" --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0";
        } else {
            cmd << L" --flash-attn auto --threads " << cpuThreads;
        }

        std::wstring cmdStr = cmd.str();
        std::wstring workDir(serverExe.getParentDirectory().getFullPathName().toWideCharPointer());
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_HIDE;
        if (hLog != INVALID_HANDLE_VALUE) {
            si.hStdOutput = hLog;
            si.hStdError = hLog;
        }
        PROCESS_INFORMATION pi{};
        BOOL created = CreateProcessW(nullptr, cmdStr.data(), nullptr, nullptr,
                                      (hLog != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
                                      CREATE_NO_WINDOW, nullptr, workDir.c_str(), &si, &pi);
        if (hLog != INVALID_HANDLE_VALUE) CloseHandle(hLog);
        if (!created) {
            std::lock_guard<std::mutex> slk(stateMtx);
            loadError = "Failed to spawn llama-server.exe (Win32 error " + std::to_string(GetLastError()) + ")";
            return;
        }
        CloseHandle(pi.hThread);
        if (jobObjectHandle)
            AssignProcessToJobObject(static_cast<HANDLE>(jobObjectHandle), pi.hProcess);
        {
            std::lock_guard<std::mutex> slk(stateMtx);
            childProcessHandle = pi.hProcess;
        }

        bool healthy = false;
        for (int i = 0; i < 160; ++i) {
            if (stopRequested.load()) return;
            DWORD exitCode = 0;
            bool exitedEarly = false;
            {
                std::lock_guard<std::mutex> slk(stateMtx);
                if (childProcessHandle != nullptr
                    && GetExitCodeProcess(static_cast<HANDLE>(childProcessHandle), &exitCode)
                    && exitCode != STILL_ACTIVE)
                    exitedEarly = true;
            }
            if (exitedEarly) {
                std::lock_guard<std::mutex> slk(stateMtx);
                loadError = "llama-server exited early with code " + std::to_string(exitCode);
                return;
            }
            if (isLlamaHealthy()) { healthy = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        if (!healthy) {
            std::lock_guard<std::mutex> slk(stateMtx);
            loadError = "llama-server did not become healthy within 24s";
            return;
        }
#endif
    }

    if (stopRequested.load()) return;

    // Auto-restore user's saved on-disk KV-Cache immediately (~230ms)
    for (const char* cand : { "pedalm_user_pool_kv.bin", "pedalm_default_121_kv.bin" }) {
        if (stopRequested.load()) return;
        if (kvCacheDir.getChildFile(cand).existsAsFile()) {
            auto rKv = restoreKvCache(cand);
            if (rKv.isObject() && static_cast<bool>(rKv.getDynamicObject()->getProperty("ok")))
                break;
        }
    }

    if (stopRequested.load()) return;

    {
        std::string gName;
        double vram = 0.0;
        if (useGpu) std::tie(gName, vram) = queryNvidiaSmi();
        else gName = "CPU (" + std::to_string(std::max(1, juce::SystemStats::getNumCpus())) + "T)";
        std::lock_guard<std::mutex> slk(stateMtx);
        loadSec = round2(steadyNowSec() - t0);
        gpuName = gName;
        lastVramMb = vram;
        lastSmiTs = steadyNowSec();
        loadError.clear();
    }
    ready.store(true);
}

juce::var LlamaBridge::switchDevice(const std::string& device) {
    std::string dev = device;
    for (char& c : dev) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    dev = (dev == "cpu") ? "cpu" : "gpu";

    std::lock_guard<std::mutex> lk(opMtx);
    GearRegistry::saveComputeDevice(dev);
    std::string curDev, curGpu;
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        curDev = computeDevice;
        curGpu = gpuName;
    }
    if (dev == curDev && ready.load()) {
        auto* o = new juce::DynamicObject();
        o->setProperty("ok", true);
        o->setProperty("compute_device", juce::String(curDev));
        o->setProperty("gpu_name", juce::String(curGpu));
        o->setProperty("vram_mb", round1(queryVramMb()));
        o->setProperty("restarted", false);
        return juce::var(o);
    }

    {
        std::lock_guard<std::mutex> slk(stateMtx);
        computeDevice = dev;
    }
    load(true);

    std::string gName, lErr;
    double vram = 0.0;
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        gName = gpuName;
        lErr = loadError;
        vram = (computeDevice == "gpu") ? lastVramMb : 0.0;
    }
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", ready.load());
    o->setProperty("compute_device", juce::String(dev));
    o->setProperty("gpu_name", juce::String(gName));
    o->setProperty("vram_mb", round1(vram));
    o->setProperty("restarted", true);
    o->setProperty("error", juce::String::fromUTF8(lErr.c_str()));
    return juce::var(o);
}

double LlamaBridge::setTemperature(double temp) {
    const double t = GearRegistry::saveTemperature(temp);
    temperature.store(t);
    return t;
}

std::string LlamaBridge::getLoadError() const {
    std::lock_guard<std::mutex> slk(stateMtx);
    return loadError;
}

std::string LlamaBridge::getComputeDevice() const {
    std::lock_guard<std::mutex> slk(stateMtx);
    return computeDevice;
}

juce::var LlamaBridge::getHealthJson(const GearRegistry& reg) {
    const double vram = queryVramMb();
    const bool hasSavedKv = hasSavedKvCacheOnDisk();
    std::string curDev, bName, gName, lErr, kvSt;
    double lSec = 0.0;
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        curDev = computeDevice;
        bName = backendName;
        gName = gpuName;
        lErr = loadError;
        kvSt = kvCacheStatus;
        lSec = loadSec;
    }

    auto* o = new juce::DynamicObject();
    o->setProperty("ok", true);
    o->setProperty("ready", ready.load());
    o->setProperty("loading", loading.load());
    o->setProperty("error", juce::String::fromUTF8(lErr.c_str()));
    o->setProperty("backend", juce::String::fromUTF8(("Native C++ DLL / " + bName).c_str()));
    o->setProperty("device", curDev == "gpu" ? "cuda" : "cpu");
    o->setProperty("compute_device", juce::String(curDev));
    o->setProperty("temperature", temperature.load());
    o->setProperty("gpu_name", juce::String::fromUTF8(gName.c_str()));
    o->setProperty("vram_mb", curDev == "gpu" ? round1(vram) : 0.0);
    const auto activeDevs = reg.getActivePoolDeviceNames({}, 180);
    const bool hasAnyGear = !activeDevs.empty();
    const bool poolMatchesSaved = hasSavedKv && (GearRegistry::loadSavedUserPoolNames() == activeDevs);
    const bool needsFirstOrPackRebuild = hasAnyGear && (!hasSavedKv || !poolMatchesSaved);
    o->setProperty("last_ttft_ms", lastTtftMs.load());
    o->setProperty("last_tok_s", lastTokS.load());
    o->setProperty("kv_cache_status", juce::String::fromUTF8(kvSt.c_str()));
    o->setProperty("kv_cache_tokens", kvCacheTokens.load());
    o->setProperty("kv_cache_restore_ms", kvCacheRestoreMs.load());
    o->setProperty("kv_cache_needs_refresh", hasAnyGear && (kvCacheNeedsRefresh.load() || !poolMatchesSaved));
    o->setProperty("kv_cache_needs_first_build", needsFirstOrPackRebuild);
    o->setProperty("prebaked_121_available", hasSavedKv && poolMatchesSaved);
    o->setProperty("model_dir", ggufPath.getFullPathName());
    o->setProperty("load_sec", lSec);
    o->setProperty("inventory", reg.inventorySummary());
    return juce::var(o);
}

std::string LlamaBridge::getOrBuildGbnf(const std::map<std::string, std::vector<std::string>>& pluginParams) {
    if (pluginParams.empty()) return {};
    const uint64_t h = fnv1aHashPluginParams(pluginParams);
    auto it = gbnfCache.find(h);
    if (it != gbnfCache.end()) return it->second;
    std::string g = buildSpDslGbnf(pluginParams);
    if (gbnfCache.size() > 16) gbnfCache.clear();
    gbnfCache[h] = g;
    return g;
}

GenResult LlamaBridge::generate(const std::string& sysPrompt,
                                const std::map<std::string, std::vector<std::string>>& pluginParams,
                                const std::vector<std::pair<std::string, std::string>>& messages,
                                int maxNewTokens,
                                bool useTrie,
                                double temperatureOverride,
                                double repeatPenalty) {
    std::lock_guard<std::mutex> lk(opMtx);
    GenResult out;
    if (!ready.load()) {
        out.error = getLoadError().empty() ? "llama-server still loading" : getLoadError();
        return out;
    }

    const double tAll = steadyNowSec();
    const std::string promptStr = formatQwen3Chat(sysPrompt, messages);
    const double effTemp = (temperatureOverride < 0.0) ? temperature.load() : std::clamp(temperatureOverride, 0.0, 1.0);

    auto* payload = new juce::DynamicObject();
    payload->setProperty("prompt", juce::String::fromUTF8(promptStr.c_str()));
    payload->setProperty("n_predict", maxNewTokens);
    payload->setProperty("temperature", effTemp <= 0.02 ? 0.0 : effTemp);
    payload->setProperty("top_k", effTemp <= 0.02 ? 1 : 40);
    payload->setProperty("top_p", effTemp <= 0.02 ? 1.0 : 0.92);
    payload->setProperty("repeat_penalty", repeatPenalty);
    payload->setProperty("cache_prompt", true);
    payload->setProperty("id_slot", 0);
    juce::Array<juce::var> stops;
    stops.add("<|im_end|>");
    stops.add("<|endoftext|>");
    payload->setProperty("stop", stops);

    if (useTrie && !pluginParams.empty()) {
        const std::string gbnf = getOrBuildGbnf(pluginParams);
        if (!gbnf.empty()) payload->setProperty("grammar", juce::String::fromUTF8(gbnf.c_str()));
    }

    auto r = httpJson("POST", "/completion", juce::var(payload), 90000);
    if (r.statusCode != 200 || !r.json.isObject() || !r.json.getDynamicObject()->hasProperty("content")) {
        out.error = "llama-server /completion error (" + std::to_string(r.statusCode) + "): " + (r.error.empty() ? r.rawBody : r.error);
        return out;
    }

    auto* d = r.json.getDynamicObject();
    const double elapsedS = steadyNowSec() - tAll;
    auto* tm = d->getProperty("timings").getDynamicObject();
    const int cacheN = tm ? static_cast<int>(tm->getProperty("cache_n")) : static_cast<int>(d->getProperty("tokens_cached"));
    const int promptN = tm ? static_cast<int>(tm->getProperty("prompt_n")) : static_cast<int>(d->getProperty("tokens_evaluated"));
    const double promptMs = tm ? static_cast<double>(tm->getProperty("prompt_ms")) : 0.0;
    const int predN = tm ? static_cast<int>(tm->getProperty("predicted_n")) : static_cast<int>(d->getProperty("tokens_predicted"));
    double tokS = tm ? static_cast<double>(tm->getProperty("predicted_per_second")) : 0.0;
    if (tokS <= 0.0 && predN > 0) {
        const double predMs = (tm && tm->hasProperty("predicted_ms")) ? static_cast<double>(tm->getProperty("predicted_ms")) : (elapsedS * 1000.0);
        tokS = static_cast<double>(predN) / std::max(predMs / 1000.0, 1e-6);
    }

    out.ok = true;
    out.rawText = d->getProperty("content").toString().trim().toStdString();
    out.prefixTokens = cacheN + promptN;
    out.cacheHit = cacheN > 512;
    out.prefillMs = round1(promptMs);
    out.ttftMs = round1(promptMs);
    out.tokS = round1(tokS);
    out.nGenToks = predN;
    out.elapsedS = round2(elapsedS);
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        out.vramMb = round1(computeDevice == "gpu" ? lastVramMb : 0.0);
    }
    lastTtftMs.store(out.ttftMs);
    lastTokS.store(out.tokS);
    return out;
}

GenResult LlamaBridge::generateStream(const std::string& sysPrompt,
                                      const std::map<std::string, std::vector<std::string>>& pluginParams,
                                      const std::vector<std::pair<std::string, std::string>>& messages,
                                      const std::function<bool(const std::string& delta)>& onDelta,
                                      int maxNewTokens,
                                      bool useTrie,
                                      double temperatureOverride,
                                      double repeatPenalty,
                                      int seed) {
    std::lock_guard<std::mutex> lk(opMtx);
    GenResult out;
    if (!ready.load()) {
        out.error = getLoadError().empty() ? "llama-server still loading" : getLoadError();
        return out;
    }

    const double tAll = steadyNowSec();
    const std::string promptStr = formatQwen3Chat(sysPrompt, messages);
    const double effTemp = (temperatureOverride < 0.0) ? temperature.load() : std::clamp(temperatureOverride, 0.0, 1.0);

    auto* payload = new juce::DynamicObject();
    payload->setProperty("prompt", juce::String::fromUTF8(promptStr.c_str()));
    payload->setProperty("n_predict", maxNewTokens);
    payload->setProperty("temperature", effTemp <= 0.02 ? 0.0 : effTemp);
    payload->setProperty("top_k", effTemp <= 0.02 ? 1 : 40);
    payload->setProperty("top_p", effTemp <= 0.02 ? 1.0 : 0.92);
    payload->setProperty("repeat_penalty", repeatPenalty);
    payload->setProperty("cache_prompt", true);
    payload->setProperty("id_slot", 0);
    payload->setProperty("stream", true);
    if (seed >= 0) payload->setProperty("seed", seed);
    juce::Array<juce::var> stops;
    stops.add("<|im_end|>");
    stops.add("<|endoftext|>");
    payload->setProperty("stop", stops);

    if (useTrie && !pluginParams.empty()) {
        const std::string gbnf = getOrBuildGbnf(pluginParams);
        if (!gbnf.empty()) payload->setProperty("grammar", juce::String::fromUTF8(gbnf.c_str()));
    }

    std::string fullText;
    int chunkCount = 0;
    juce::var lastTimings;
    int statusCode = 0;
    std::string err;

    const bool ok = httpPostSse(
        "/completion",
        juce::var(payload),
        [&](const std::string& line) -> bool {
            if (line.rfind("data:", 0) != 0) return true;
            std::string dataStr = line.substr(5);
            while (!dataStr.empty() && dataStr.front() == ' ') dataStr.erase(dataStr.begin());
            if (dataStr.empty() || dataStr == "[DONE]") return true;
            auto parsed = juce::JSON::parse(juce::String::fromUTF8(dataStr.c_str()));
            auto* chunk = parsed.getDynamicObject();
            if (!chunk) return true;
            const std::string tok = chunk->getProperty("content").toString().toStdString();
            if (!tok.empty()) {
                fullText += tok;
                ++chunkCount;
                if (onDelta && !onDelta(tok))
                    return false;
            }
            if (chunk->getProperty("timings").isObject())
                lastTimings = chunk->getProperty("timings");
            if (static_cast<bool>(chunk->getProperty("stop")))
                return false;
            return true;
        },
        120000, statusCode, err);

    if (!ok) {
        out.error = err.empty() ? ("llama-server stream error (" + std::to_string(statusCode) + ")") : err;
        return out;
    }

    const double elapsedS = steadyNowSec() - tAll;
    auto* tm = lastTimings.getDynamicObject();
    const int cacheN = tm ? static_cast<int>(tm->getProperty("cache_n")) : 0;
    const int promptN = tm ? static_cast<int>(tm->getProperty("prompt_n")) : 0;
    const double promptMs = tm ? static_cast<double>(tm->getProperty("prompt_ms")) : 0.0;
    const int predN = (tm && tm->hasProperty("predicted_n")) ? static_cast<int>(tm->getProperty("predicted_n")) : chunkCount;
    double tokS = tm ? static_cast<double>(tm->getProperty("predicted_per_second")) : 0.0;
    if (tokS <= 0.0 && predN > 0) {
        const double predMs = (tm && tm->hasProperty("predicted_ms")) ? static_cast<double>(tm->getProperty("predicted_ms")) : (elapsedS * 1000.0);
        tokS = static_cast<double>(predN) / std::max(predMs / 1000.0, 1e-6);
    }

    out.ok = true;
    out.rawText = juce::String::fromUTF8(fullText.c_str()).trim().toStdString();
    out.prefixTokens = cacheN + promptN;
    out.cacheHit = cacheN > 512;
    out.prefillMs = round1(promptMs);
    out.ttftMs = round1(promptMs);
    out.tokS = round1(tokS);
    out.nGenToks = predN;
    out.elapsedS = round2(elapsedS);
    {
        std::lock_guard<std::mutex> slk(stateMtx);
        out.vramMb = round1(computeDevice == "gpu" ? lastVramMb : 0.0);
    }
    lastTtftMs.store(out.ttftMs);
    lastTokS.store(out.tokS);
    return out;
}

} // namespace pedalm::engine
