#include "EarBridge.h"
#include "DawScanner.h"
#include "GearRegistry.h"

#include <chrono>
#include <sstream>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace pedalm::engine {
namespace {

std::wstring quoteArg(const std::wstring& s) {
    if (s.find(L' ') == std::wstring::npos && s.find(L'"') == std::wstring::npos)
        return s;
    std::wstring out = L"\"";
    for (wchar_t c : s) {
        if (c == L'"') out += L"\\\"";
        else out.push_back(c);
    }
    out.push_back(L'"');
    return out;
}

std::string makeSessionId() {
    return juce::Uuid().toString().substring(0, 12).toStdString();
}

juce::var makeEarErr(const std::string& msg) {
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", false);
    o->setProperty("error", juce::String::fromUTF8(msg.c_str()));
    return juce::var(o);
}

} // namespace

EarBridge::EarBridge(const juce::File& assetsDirIn, const juce::File& resourcesDirIn)
    : assetsDir(assetsDirIn), resourcesDir(resourcesDirIn) {
    sessionsRoot = getPedaLMAppDataDir().getChildFile("ear_sessions");
    sessionsRoot.createDirectory();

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

EarBridge::~EarBridge() {
    unloadAll();
#ifdef _WIN32
    if (jobObjectHandle) {
        CloseHandle(static_cast<HANDLE>(jobObjectHandle));
        jobObjectHandle = nullptr;
    }
#endif
}

juce::File EarBridge::resolveWorkerExe() const {
    const juce::Array<juce::File> cands {
        resourcesDir.getChildFile("PedaLMEarWorker.exe"),
        assetsDir.getParentDirectory().getChildFile("PedaLMEarWorker.exe"),
        assetsDir.getChildFile("PedaLMEarWorker.exe"),
#ifdef PEDALM_REPO_ROOT
        juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/build/PedaLMEarWorker_artefacts/Release/PedaLMEarWorker.exe"),
#endif
    };
    for (const auto& c : cands)
        if (c.existsAsFile()) return c;
    return {};
}

juce::File EarBridge::resolveEarModelsDir() const {
    const juce::Array<juce::File> cands {
        assetsDir.getChildFile("ear_models"),
        resourcesDir.getChildFile("local_assets/ear_models"),
#ifdef PEDALM_REPO_ROOT
        juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets/ear_models"),
#endif
    };
    for (const auto& c : cands)
        if (c.isDirectory()) return c;
    return {};
}

juce::File EarBridge::resolveOrtDir() const {
    const juce::Array<juce::File> cands {
        assetsDir.getChildFile("onnxruntime"),
        resourcesDir.getChildFile("local_assets/onnxruntime"),
        resourcesDir,
#ifdef PEDALM_REPO_ROOT
        juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/third_party/onnxruntime_dml/runtimes/win-x64/native"),
#endif
    };
    for (const auto& c : cands)
        if (c.getChildFile("onnxruntime.dll").existsAsFile()) return c;
    return {};
}

juce::File EarBridge::resolveLlamaDir() const {
    const juce::Array<juce::File> cands {
        assetsDir.getChildFile("llama_cpp"),
        resourcesDir.getChildFile("local_assets/llama_cpp"),
#ifdef PEDALM_REPO_ROOT
        juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets/llama_cpp"),
#endif
    };
    for (const auto& c : cands)
        if (c.getChildFile("llama.dll").existsAsFile()) return c;
    return {};
}

bool EarBridge::isAvailable() const {
    const auto worker = resolveWorkerExe();
    const auto models = resolveEarModelsDir();
    const auto ort = resolveOrtDir();
    const auto ll = resolveLlamaDir();
    if (!worker.existsAsFile() || !models.isDirectory() || !ort.isDirectory() || !ll.isDirectory())
        return false;
    const bool hasFe = models.getChildFile("ear_frontend_fp16.onnx").existsAsFile();
    const bool hasFx = models.getChildFile("fx_encoder_v2_fp16.onnx").existsAsFile();
    const bool hasGguf = !models.findChildFiles(juce::File::findFiles, false, "*.gguf").isEmpty();
    return hasFe && hasFx && hasGguf;
}

juce::File EarBridge::getSessionDir(const std::string& sessionId) const {
    return sessionsRoot.getChildFile(juce::String::fromUTF8(sessionId.c_str()));
}

juce::File EarBridge::getBuiltinProbeFile(const std::string& instrument, float targetCrestDb) const {
    const auto probesDir = resolveEarModelsDir().getChildFile("builtin_probes");
    if (juce::String(instrument).containsIgnoreCase("bass")) {
        auto b = probesDir.getChildFile("probe_bass.wav");
        if (b.existsAsFile()) return b;
    }
    if (targetCrestDb < 9.0f) {
        auto g = probesDir.getChildFile("probe_gibson.wav");
        if (g.existsAsFile()) return g;
    }
    auto s = probesDir.getChildFile("probe_strat.wav");
    if (s.existsAsFile()) return s;
    return {};
}

juce::var EarBridge::getHealthJson(const std::string& computeDevice, const std::string& vramOwner) const {
    const bool avail = isAvailable();
    const auto models = resolveEarModelsDir();
    const bool hasSep = models.getChildFile("bs_roformer_guitar_bass_fp16.onnx").existsAsFile();

    auto* o = new juce::DynamicObject();
    o->setProperty("ok", avail);
    o->setProperty("ready", avail);
    o->setProperty("native_offline", true);
    o->setProperty("model_tag", avail ? "PedaLM-Ear-0.6B-GRPO (Native Offline)" : "Ear models not installed");
    o->setProperty("device", juce::String(computeDevice == "gpu" ? "cuda+dml" : "cpu"));
    o->setProperty("vram_owner", juce::String(vramOwner));
    o->setProperty("has_separator", hasSep);
    return juce::var(o);
}

void EarBridge::cancelActiveJob() {
    cancelRequested.store(true);
#ifdef _WIN32
    HANDLE hp = nullptr;
    {
        std::lock_guard<std::mutex> lk(jobMtx);
        hp = static_cast<HANDLE>(activeOneShotHandle);
    }
    if (hp)
        TerminateProcess(hp, 1);
#endif
}

void EarBridge::unloadAll() {
    cancelActiveJob();
    {
        std::lock_guard<std::mutex> lk(scoreMtx);
        stopScoreServerLocked();
    }
}

bool EarBridge::runOneShotWorker(const std::vector<std::wstring>& args,
                                 const juce::File& respFile,
                                 int timeoutMs,
                                 juce::var& outJson,
                                 std::string& errOut) {
#ifdef _WIN32
    const auto worker = resolveWorkerExe();
    if (!worker.existsAsFile()) {
        errOut = "PedaLMEarWorker.exe not found";
        return false;
    }
    cancelRequested.store(false);
    respFile.deleteFile();

    std::wostringstream cmd;
    cmd << quoteArg(worker.getFullPathName().toWideCharPointer());
    for (const auto& a : args)
        cmd << L" " << quoteArg(a);
    std::wstring cmdStr = cmd.str();

    const auto logFile = getPedaLMAppDataDir().getChildFile("ear_worker.log");
    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE hLog = CreateFileW(logFile.getFullPathName().toWideCharPointer(),
                              GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                              &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    if (hLog != INVALID_HANDLE_VALUE) {
        si.hStdOutput = hLog;
        si.hStdError = hLog;
    }
    PROCESS_INFORMATION pi{};
    const std::wstring workDir(worker.getParentDirectory().getFullPathName().toWideCharPointer());
    BOOL ok = CreateProcessW(nullptr, cmdStr.data(), nullptr, nullptr,
                             (hLog != INVALID_HANDLE_VALUE) ? TRUE : FALSE,
                             CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, nullptr, workDir.c_str(), &si, &pi);
    if (hLog != INVALID_HANDLE_VALUE) CloseHandle(hLog);
    if (!ok) {
        errOut = "Failed to launch PedaLMEarWorker.exe (Win32 err=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(pi.hThread);
    if (jobObjectHandle)
        AssignProcessToJobObject(static_cast<HANDLE>(jobObjectHandle), pi.hProcess);
    {
        std::lock_guard<std::mutex> lk(jobMtx);
        activeOneShotHandle = pi.hProcess;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    DWORD exitCode = STILL_ACTIVE;
    bool timedOut = false;
    while (true) {
        const DWORD wr = WaitForSingleObject(pi.hProcess, 100);
        if (wr == WAIT_OBJECT_0) {
            GetExitCodeProcess(pi.hProcess, &exitCode);
            break;
        }
        if (cancelRequested.load()) {
            TerminateProcess(pi.hProcess, 1);
            WaitForSingleObject(pi.hProcess, 2000);
            exitCode = 1;
            break;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            TerminateProcess(pi.hProcess, 2);
            WaitForSingleObject(pi.hProcess, 2000);
            timedOut = true;
            break;
        }
    }

    {
        std::lock_guard<std::mutex> lk(jobMtx);
        if (activeOneShotHandle == pi.hProcess)
            activeOneShotHandle = nullptr;
    }
    CloseHandle(pi.hProcess);

    if (cancelRequested.load()) {
        errOut = "Cancelled";
        return false;
    }
    if (timedOut) {
        errOut = "Ear worker timed out";
        return false;
    }
    if (respFile.existsAsFile()) {
        outJson = juce::JSON::parse(respFile.loadFileAsString());
        if (outJson.isObject())
            return true;
    }
    errOut = "Ear worker exited with code " + std::to_string(exitCode) + " without response JSON";
    return false;
#else
    juce::ignoreUnused(args, respFile, timeoutMs, outJson);
    errOut = "Native Ear worker only supported on Windows";
    return false;
#endif
}

juce::var EarBridge::separate(const juce::var& reqPayload, bool useGpu) {
    // Ensure score_server is NOT holding any VRAM before launching BS-RoFormer-SW
    {
        std::lock_guard<std::mutex> lk(scoreMtx);
        stopScoreServerLocked();
    }

    if (!isAvailable())
        return makeEarErr("Native Ear models not found in local_assets/ear_models");

    const std::string sid = makeSessionId();
    const auto sdir = getSessionDir(sid);
    sdir.createDirectory();

    auto* reqCopy = new juce::DynamicObject();
    if (auto* ro = reqPayload.getDynamicObject()) {
        for (const auto& kv : ro->getProperties())
            reqCopy->setProperty(kv.name, kv.value);
    }
    reqCopy->setProperty("session_id", juce::String::fromUTF8(sid.c_str()));
    reqCopy->setProperty("session_dir", sdir.getFullPathName());

    const auto reqFile = sdir.getChildFile("sep_req.json");
    const auto respFile = sdir.getChildFile("sep_resp.json");
    reqFile.replaceWithText(juce::JSON::toString(juce::var(reqCopy), true));

    const std::vector<std::wstring> args = {
        L"--mode", L"separate",
        L"--models", resolveEarModelsDir().getFullPathName().toWideCharPointer(),
        L"--ort-dir", resolveOrtDir().getFullPathName().toWideCharPointer(),
        L"--device", useGpu ? L"gpu" : L"cpu",
        L"--req", reqFile.getFullPathName().toWideCharPointer(),
        L"--resp", respFile.getFullPathName().toWideCharPointer(),
    };

    juce::var out;
    std::string err;
    if (!runOneShotWorker(args, respFile, 240000, out, err))
        return makeEarErr(err);
    reqFile.deleteFile();
    return out;
}

juce::var EarBridge::matchInit(const juce::var& reqPayload, const std::string& gbnfGrammar, bool useGpu) {
    // Ensure score_server is NOT holding any VRAM before loading Ear-0.6B-GRPO GGUF
    {
        std::lock_guard<std::mutex> lk(scoreMtx);
        stopScoreServerLocked();
    }

    if (!isAvailable())
        return makeEarErr("Native Ear models not found in local_assets/ear_models");

    std::string sid;
    if (auto* ro = reqPayload.getDynamicObject())
        sid = ro->getProperty("session_id").toString().trim().toStdString();
    if (sid.empty())
        sid = makeSessionId();
    const auto sdir = getSessionDir(sid);
    sdir.createDirectory();

    auto* reqCopy = new juce::DynamicObject();
    if (auto* ro = reqPayload.getDynamicObject()) {
        for (const auto& kv : ro->getProperties())
            reqCopy->setProperty(kv.name, kv.value);
    }
    reqCopy->setProperty("session_id", juce::String::fromUTF8(sid.c_str()));
    reqCopy->setProperty("session_dir", sdir.getFullPathName());
    if (!gbnfGrammar.empty())
        reqCopy->setProperty("gbnf_grammar", juce::String::fromUTF8(gbnfGrammar.c_str()));

    const auto reqFile = sdir.getChildFile("init_req.json");
    const auto respFile = sdir.getChildFile("init_resp.json");
    reqFile.replaceWithText(juce::JSON::toString(juce::var(reqCopy), true));

    const std::vector<std::wstring> args = {
        L"--mode", L"match_init",
        L"--models", resolveEarModelsDir().getFullPathName().toWideCharPointer(),
        L"--ort-dir", resolveOrtDir().getFullPathName().toWideCharPointer(),
        L"--llama-dir", resolveLlamaDir().getFullPathName().toWideCharPointer(),
        L"--device", useGpu ? L"gpu" : L"cpu",
        L"--req", reqFile.getFullPathName().toWideCharPointer(),
        L"--resp", respFile.getFullPathName().toWideCharPointer(),
    };

    juce::var out;
    std::string err;
    if (!runOneShotWorker(args, respFile, 120000, out, err))
        return makeEarErr(err);
    reqFile.deleteFile();
    return out;
}

void EarBridge::stopScoreServerLocked() {
#ifdef _WIN32
    if (scoreStdinWrite) {
        const char* quitCmd = "{\"cmd\":\"quit\"}\n";
        DWORD nw = 0;
        WriteFile(static_cast<HANDLE>(scoreStdinWrite), quitCmd, static_cast<DWORD>(std::strlen(quitCmd)), &nw, nullptr);
        CloseHandle(static_cast<HANDLE>(scoreStdinWrite));
        scoreStdinWrite = nullptr;
    }
    if (scoreStdoutRead) {
        CloseHandle(static_cast<HANDLE>(scoreStdoutRead));
        scoreStdoutRead = nullptr;
    }
    if (scoreProcHandle) {
        HANDLE hp = static_cast<HANDLE>(scoreProcHandle);
        if (WaitForSingleObject(hp, 800) != WAIT_OBJECT_0) {
            TerminateProcess(hp, 0);
            WaitForSingleObject(hp, 1500);
        }
        CloseHandle(hp);
        scoreProcHandle = nullptr;
    }
#endif
}

bool EarBridge::ensureScoreServerLocked(bool useGpu, std::string& errOut) {
#ifdef _WIN32
    if (scoreProcHandle != nullptr) {
        DWORD code = 0;
        if (scoreServerOnGpu == useGpu && GetExitCodeProcess(static_cast<HANDLE>(scoreProcHandle), &code) && code == STILL_ACTIVE)
            return true;
        stopScoreServerLocked();
    }

    const auto worker = resolveWorkerExe();
    if (!worker.existsAsFile()) {
        errOut = "PedaLMEarWorker.exe not found";
        return false;
    }

    SECURITY_ATTRIBUTES sa{ sizeof(sa), nullptr, TRUE };
    HANDLE hInR = nullptr, hInW = nullptr, hOutR = nullptr, hOutW = nullptr;
    if (!CreatePipe(&hInR, &hInW, &sa, 0) || !CreatePipe(&hOutR, &hOutW, &sa, 0)) {
        errOut = "CreatePipe failed for score_server";
        return false;
    }
    SetHandleInformation(hInW, HANDLE_FLAG_INHERIT, 0);
    SetHandleInformation(hOutR, HANDLE_FLAG_INHERIT, 0);

    std::wostringstream cmd;
    cmd << quoteArg(worker.getFullPathName().toWideCharPointer())
        << L" --mode score_server"
        << L" --models " << quoteArg(resolveEarModelsDir().getFullPathName().toWideCharPointer())
        << L" --ort-dir " << quoteArg(resolveOrtDir().getFullPathName().toWideCharPointer())
        << L" --device " << (useGpu ? L"gpu" : L"cpu");
    std::wstring cmdStr = cmd.str();

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    si.hStdInput = hInR;
    si.hStdOutput = hOutW;
    si.hStdError = GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION pi{};
    const std::wstring workDir(worker.getParentDirectory().getFullPathName().toWideCharPointer());
    BOOL ok = CreateProcessW(nullptr, cmdStr.data(), nullptr, nullptr, TRUE,
                             CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS,
                             nullptr, workDir.c_str(), &si, &pi);
    CloseHandle(hInR);
    CloseHandle(hOutW);
    if (!ok) {
        CloseHandle(hInW);
        CloseHandle(hOutR);
        errOut = "Failed to spawn score_server (Win32 err=" + std::to_string(GetLastError()) + ")";
        return false;
    }
    CloseHandle(pi.hThread);
    if (jobObjectHandle)
        AssignProcessToJobObject(static_cast<HANDLE>(jobObjectHandle), pi.hProcess);

    scoreProcHandle = pi.hProcess;
    scoreStdinWrite = hInW;
    scoreStdoutRead = hOutR;
    scoreServerOnGpu = useGpu;

    // Wait for `{"ready":true}` banner line (up to 15s)
    std::string banner;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (std::chrono::steady_clock::now() < deadline) {
        DWORD avail = 0;
        if (PeekNamedPipe(hOutR, nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            char ch = 0;
            DWORD nr = 0;
            if (ReadFile(hOutR, &ch, 1, &nr, nullptr) && nr == 1) {
                if (ch == '\n') break;
                if (ch != '\r') banner.push_back(ch);
            }
        } else {
            DWORD code = 0;
            if (GetExitCodeProcess(pi.hProcess, &code) && code != STILL_ACTIVE) {
                stopScoreServerLocked();
                errOut = "score_server exited early during init";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    }
    auto bv = juce::JSON::parse(juce::String::fromUTF8(banner.c_str()));
    if (!bv.isObject() || !static_cast<bool>(bv.getDynamicObject()->getProperty("ready"))) {
        stopScoreServerLocked();
        errOut = "score_server failed readiness handshake: " + banner;
        return false;
    }
    return true;
#else
    juce::ignoreUnused(useGpu);
    errOut = "Unsupported platform";
    return false;
#endif
}

juce::var EarBridge::scoreBatch(const juce::var& reqPayload, bool useGpu) {
    std::lock_guard<std::mutex> lk(scoreMtx);
    std::string err;
    if (!ensureScoreServerLocked(useGpu, err))
        return makeEarErr(err);

    auto* ro = reqPayload.getDynamicObject();
    if (!ro) return makeEarErr("Invalid score_batch payload");
    const std::string sid = ro->getProperty("session_id").toString().toStdString();
    const auto sdir = getSessionDir(sid);
    if (!sdir.getChildFile("target_meta.json").existsAsFile())
        return makeEarErr("Unknown or expired ear session_id");

    auto* lineObj = new juce::DynamicObject();
    lineObj->setProperty("cmd", "score_wavs");
    lineObj->setProperty("session_dir", sdir.getFullPathName());
    if (ro->hasProperty("wav_paths"))
        lineObj->setProperty("wav_paths", ro->getProperty("wav_paths"));
    if (ro->hasProperty("wavs_b64"))
        lineObj->setProperty("wavs_b64", ro->getProperty("wavs_b64"));

    std::string reqLine = juce::JSON::toString(juce::var(lineObj), true).toStdString();
    reqLine.push_back('\n');

#ifdef _WIN32
    DWORD written = 0;
    if (!WriteFile(static_cast<HANDLE>(scoreStdinWrite), reqLine.data(),
                   static_cast<DWORD>(reqLine.size()), &written, nullptr) || written != reqLine.size()) {
        stopScoreServerLocked();
        return makeEarErr("Failed to write to score_server pipe");
    }

    std::string respLine;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (std::chrono::steady_clock::now() < deadline) {
        DWORD avail = 0;
        if (PeekNamedPipe(static_cast<HANDLE>(scoreStdoutRead), nullptr, 0, nullptr, &avail, nullptr) && avail > 0) {
            char ch = 0;
            DWORD nr = 0;
            if (ReadFile(static_cast<HANDLE>(scoreStdoutRead), &ch, 1, &nr, nullptr) && nr == 1) {
                if (ch == '\n') break;
                if (ch != '\r') respLine.push_back(ch);
            }
        } else {
            DWORD code = 0;
            if (GetExitCodeProcess(static_cast<HANDLE>(scoreProcHandle), &code) && code != STILL_ACTIVE) {
                stopScoreServerLocked();
                return makeEarErr("score_server crashed during scoring");
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    auto parsed = juce::JSON::parse(juce::String::fromUTF8(respLine.c_str()));
    if (!parsed.isObject()) {
        stopScoreServerLocked();
        return makeEarErr("Invalid JSON response from score_server");
    }
    return parsed;
#else
    return makeEarErr("Unsupported platform");
#endif
}

} // namespace pedalm::engine
