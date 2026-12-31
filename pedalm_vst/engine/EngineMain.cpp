#define PEDALM_ENGINE_EXPORTS 1
#include "EngineApi.h"

#include "DawScanner.h"
#include "EarBridge.h"
#include "GearRegistry.h"
#include "LlamaBridge.h"
#include "SpDsl.h"

#include <juce_core/juce_core.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace pedalm::engine {
namespace {

juce::File getThisDllDir() {
#ifdef _WIN32
    HMODULE hm = nullptr;
    if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           reinterpret_cast<LPCWSTR>(&getThisDllDir), &hm)) {
        wchar_t pathBuf[MAX_PATH * 4]{};
        const DWORD len = GetModuleFileNameW(hm, pathBuf, static_cast<DWORD>(std::size(pathBuf)));
        if (len > 0)
            return juce::File(juce::String(pathBuf, static_cast<int>(len))).getParentDirectory();
    }
#endif
    return juce::File::getCurrentWorkingDirectory();
}

std::string urlDecode(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            const int hi = hex(s[i + 1]), lo = hex(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        } else if (s[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(s[i]);
    }
    return out;
}

std::string getQueryParam(const std::string& query, const std::string& key, const std::string& defVal = "") {
    size_t start = 0;
    while (start < query.size()) {
        const auto amp = query.find('&', start);
        const std::string pair = (amp == std::string::npos) ? query.substr(start) : query.substr(start, amp - start);
        const auto eq = pair.find('=');
        if (eq != std::string::npos && pair.substr(0, eq) == key)
            return urlDecode(pair.substr(eq + 1));
        if (amp == std::string::npos) break;
        start = amp + 1;
    }
    return defVal;
}

std::string currentTimeStr() {
    const std::time_t now = std::time(nullptr);
    std::tm tmBuf{};
#ifdef _WIN32
    localtime_s(&tmBuf, &now);
#else
    localtime_r(&now, &tmBuf);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tmBuf);
    return buf;
}

char* allocUtf8Copy(const std::string& s) {
    char* p = static_cast<char*>(std::malloc(s.size() + 1));
    if (p) {
        std::memcpy(p, s.data(), s.size());
        p[s.size()] = '\0';
    }
    return p;
}

juce::var makeErrorObj(const std::string& detail) {
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", false);
    o->setProperty("detail", juce::String::fromUTF8(detail.c_str()));
    o->setProperty("error", juce::String::fromUTF8(detail.c_str()));
    return juce::var(o);
}

struct OrchestrateInputs {
    std::vector<std::string> activeNames;
    std::string sysPrompt;
    std::map<std::string, std::vector<std::string>> pluginParams;
    std::vector<std::pair<std::string, std::string>> messages;
};

struct EngineCore {
    std::unique_ptr<GearRegistry> registry;
    std::unique_ptr<LlamaBridge> llama;
    std::unique_ptr<EarBridge> ear;
    std::mutex vramArbiterMtx;
    std::atomic<int> vramOwner{ 0 }; // 0=none, 1=text, 2=ear

    EngineCore(const juce::File& resDir, const juce::File& dllDir) {
        registry = std::make_unique<GearRegistry>(resDir, dllDir);
        llama = std::make_unique<LlamaBridge>(registry->getAssetsDir(), 18766);
        llama->bindRegistry(registry.get());
        ear = std::make_unique<EarBridge>(registry->getAssetsDir(), resDir.isDirectory() ? resDir : dllDir);
    }

    std::string vramOwnerStr() const {
        const int o = vramOwner.load();
        if (o == 2) return "ear";
        if (o == 1 || llama->isReady()) return "text";
        return "none";
    }

    /** Strict VRAM Mutual-Exclusion: park Text LLM before ANY Ear model touches GPU VRAM. */
    void acquireVramForEar() {
        std::lock_guard<std::mutex> lk(vramArbiterMtx);
        if (vramOwner.load() != 2 || llama->isReady() || llama->isLoading()) {
            llama->parkForEar();
        }
        vramOwner.store(2);
    }

    /** Strict VRAM Mutual-Exclusion: unload all Ear workers before Text LLM loads/resumes. */
    void acquireVramForText(bool asyncRestore) {
        std::lock_guard<std::mutex> lk(vramArbiterMtx);
        const bool wasEar = (vramOwner.load() == 2) || llama->isParkedForEar();
        ear->unloadAll();
        vramOwner.store(1);
        if (wasEar) {
            llama->resumeFromEar(asyncRestore);
        }
    }

    std::string buildEarCatalogGbnf() {
        const auto allNames = registry->getActivePoolDeviceNames({}, 180);
        auto [_, pp] = registry->buildPromptAndParams(allNames, 8);
        return buildSpDslGbnf(pp);
    }

    OrchestrateInputs prepareOrchestrate(const juce::DynamicObject* req) {
        OrchestrateInputs out;
        const std::string prompt = req->getProperty("prompt").toString().trim().toStdString();
        const std::string curDsl = req->getProperty("current_dsl").toString().trim().toStdString();
        const int maxDevices = req->hasProperty("max_devices") ? static_cast<int>(req->getProperty("max_devices")) : 180;

        std::vector<std::string> mustInclude;
        if (!curDsl.empty()) {
            auto curBoard = parseSpDsl(curDsl);
            if (curBoard.ok) {
                if (auto* blks = curBoard.board.getDynamicObject()->getProperty("blocks").getArray()) {
                    for (const auto& bv : *blks) {
                        if (auto* bo = bv.getDynamicObject())
                            mustInclude.push_back(bo->getProperty("plugin").toString().toStdString());
                    }
                }
            }
        }

        out.activeNames = registry->getActivePoolDeviceNames(mustInclude, std::clamp(maxDevices, 1, 180));
        std::tie(out.sysPrompt, out.pluginParams) = registry->buildPromptAndParams(out.activeNames, 8);

        if (auto* hist = req->getProperty("history").getArray(); hist && !hist->isEmpty()) {
            const int start = std::max(0, hist->size() - 6);
            for (int i = start; i < hist->size(); ++i) {
                if (auto* hm = (*hist)[i].getDynamicObject()) {
                    out.messages.emplace_back(
                        hm->getProperty("role").toString().toStdString(),
                        hm->getProperty("content").toString().toStdString());
                }
            }
        }
        if (!curDsl.empty()) {
            out.messages.emplace_back(
                "user",
                "当前效果器链：\n```dsl\n" + curDsl + "\n```\n\n修改需求：" + prompt);
        } else {
            out.messages.emplace_back("user", prompt);
        }
        return out;
    }

    juce::var dispatchCall(const std::string& method, const std::string& fullPath, const std::string& bodyJson, int& status) {
        status = 200;
        std::string path = fullPath;
        std::string query;
        const auto qPos = fullPath.find('?');
        if (qPos != std::string::npos) {
            path = fullPath.substr(0, qPos);
            query = fullPath.substr(qPos + 1);
        }

        juce::var reqVar;
        if (!bodyJson.empty())
            reqVar = juce::JSON::parse(juce::String::fromUTF8(bodyJson.c_str()));
        auto* reqObj = reqVar.getDynamicObject();

        // GET /api/health
        if (method == "GET" && path == "/api/health") {
            return llama->getHealthJson(*registry);
        }

        // GET /api/catalog
        if (method == "GET" && path == "/api/catalog") {
            return registry->getCatalog(getQueryParam(query, "pool_mode", "hybrid"));
        }

        // POST /api/inventory
        if (method == "POST" && path == "/api/inventory") {
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("inventory", registry->updateInventory(reqVar));
            return juce::var(out);
        }

        // POST /api/compile_dsl
        if (method == "POST" && path == "/api/compile_dsl") {
            const std::string dsl = reqObj ? reqObj->getProperty("dsl").toString().toStdString() : std::string();
            auto parsed = parseSpDsl(dsl);
            if (!parsed.ok) {
                status = 400;
                return makeErrorObj("SP-DSL parse error: " + parsed.error);
            }
            std::string err;
            auto graph = registry->compileSpTree(parsed.board.getDynamicObject()->getProperty("sp_tree"), err);
            if (graph.isVoid()) {
                status = 400;
                return makeErrorObj(err);
            }
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("dsl", juce::String::fromUTF8(dsl.c_str()).trim());
            out->setProperty("graph", graph);
            return juce::var(out);
        }

        // POST /api/orchestrate
        if (method == "POST" && path == "/api/orchestrate") {
            acquireVramForText(false);
            if (!llama->isReady()) {
                status = 503;
                return makeErrorObj(llama->getLoadError().empty() ? "Model is still loading on GPU" : llama->getLoadError());
            }
            if (!reqObj || reqObj->getProperty("prompt").toString().trim().isEmpty()) {
                status = 400;
                return makeErrorObj("Empty prompt");
            }
            auto inp = prepareOrchestrate(reqObj);
            if (inp.activeNames.empty()) {
                status = 400;
                return makeErrorObj("No orchestratable plugins found in selected pool");
            }
            const int maxNew = std::max(768, reqObj->hasProperty("max_new_tokens") ? static_cast<int>(reqObj->getProperty("max_new_tokens")) : 1024);
            const bool useTrie = !reqObj->hasProperty("use_trie") || static_cast<bool>(reqObj->getProperty("use_trie"));
            const double baseTemp = reqObj->hasProperty("temperature") ? static_cast<double>(reqObj->getProperty("temperature")) : llama->getTemperature();

            GenResult gen;
            std::string think, dslCode, compErr;
            juce::var graph;
            SpDslParseResult board;
            for (int att = 1; att <= 3; ++att) {
                const double tAtt = (att == 1) ? baseTemp : std::min(0.75, std::max(0.25, baseTemp + 0.2 * (att - 1)));
                const double rpAtt = (att == 1) ? 1.05 : 1.12;
                gen = llama->generate(inp.sysPrompt, inp.pluginParams, inp.messages, maxNew, useTrie, tAtt, rpAtt);
                if (!gen.ok) continue;
                think = extractThinkText(gen.rawText);
                dslCode = extractSpDslCode(gen.rawText);
                board = extractBoardFromText(gen.rawText, false);
                if (!board.ok) continue;
                compErr.clear();
                graph = registry->compileSpTree(board.board.getDynamicObject()->getProperty("sp_tree"), compErr);
                if (!graph.isVoid()) break;
            }

            auto* mObj = new juce::DynamicObject();
            mObj->setProperty("prefix_tokens", gen.prefixTokens);
            mObj->setProperty("cache_hit", gen.cacheHit);
            mObj->setProperty("prefill_ms", gen.prefillMs);
            mObj->setProperty("ttft_ms", gen.ttftMs);
            mObj->setProperty("tok_s", gen.tokS);
            mObj->setProperty("n_gen_toks", gen.nGenToks);
            mObj->setProperty("elapsed_s", gen.elapsedS);
            mObj->setProperty("vram_mb", gen.vramMb);
            mObj->setProperty("pool_count", static_cast<int>(inp.activeNames.size()));

            if (!gen.ok) {
                status = 500;
                return makeErrorObj(gen.error);
            }
            if (!board.ok) {
                auto* out = new juce::DynamicObject();
                out->setProperty("ok", false);
                out->setProperty("error", juce::String::fromUTF8(("Failed to extract valid SP-DSL (" + board.error + ")").c_str()));
                out->setProperty("raw_text", juce::String::fromUTF8(gen.rawText.c_str()));
                out->setProperty("think", juce::String::fromUTF8(think.c_str()));
                out->setProperty("dsl", juce::String::fromUTF8(dslCode.c_str()));
                out->setProperty("metrics", juce::var(mObj));
                out->setProperty("pool_count", static_cast<int>(inp.activeNames.size()));
                return juce::var(out);
            }
            if (graph.isVoid()) {
                auto* out = new juce::DynamicObject();
                out->setProperty("ok", false);
                out->setProperty("error", juce::String::fromUTF8(("Compile graph failed: " + compErr).c_str()));
                out->setProperty("raw_text", juce::String::fromUTF8(gen.rawText.c_str()));
                out->setProperty("think", juce::String::fromUTF8(think.c_str()));
                out->setProperty("dsl", juce::String::fromUTF8(dslCode.c_str()));
                out->setProperty("metrics", juce::var(mObj));
                out->setProperty("pool_count", static_cast<int>(inp.activeNames.size()));
                return juce::var(out);
            }

            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("think", juce::String::fromUTF8(think.c_str()));
            out->setProperty("dsl", juce::String::fromUTF8(dslCode.c_str()).trim());
            out->setProperty("raw_text", juce::String::fromUTF8(gen.rawText.c_str()));
            out->setProperty("graph", graph);
            out->setProperty("metrics", juce::var(mObj));
            out->setProperty("inventory", registry->inventorySummary());
            return juce::var(out);
        }

        // POST /api/cancel_stream
        if (method == "POST" && path == "/api/cancel_stream") {
            llama->cancelActiveStream();
            auto* o = new juce::DynamicObject();
            o->setProperty("ok", true);
            return juce::var(o);
        }

        // POST /api/compute_device
        if (method == "POST" && path == "/api/compute_device") {
            const std::string dev = reqObj ? reqObj->getProperty("device").toString().toStdString() : "gpu";
            acquireVramForText(false);
            return llama->switchDevice(dev);
        }

        // POST /api/settings
        if (method == "POST" && path == "/api/settings") {
            if (reqObj && reqObj->hasProperty("temperature"))
                llama->setTemperature(static_cast<double>(reqObj->getProperty("temperature")));
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("temperature", llama->getTemperature());
            out->setProperty("compute_device", juce::String(llama->getComputeDevice()));
            return juce::var(out);
        }

        // POST /api/kv_cache/refresh
        if (method == "POST" && path == "/api/kv_cache/refresh") {
            acquireVramForText(false);
            if (!llama->isReady()) { status = 503; return makeErrorObj("llama.cpp engine not ready"); }
            const int maxDev = (reqObj && reqObj->hasProperty("max_devices")) ? static_cast<int>(reqObj->getProperty("max_devices")) : 180;
            const bool forceRebuild = (reqObj && reqObj->hasProperty("force") && static_cast<bool>(reqObj->getProperty("force")));
            const std::string cfgName = registry->getActivePoolConfigName();
            auto activeNames = registry->getActivePoolDeviceNames({}, std::clamp(maxDev, 1, 180));
            if (activeNames.empty()) {
                auto* o = new juce::DynamicObject();
                o->setProperty("ok", true);
                o->setProperty("skipped", true);
                o->setProperty("tokens", 0);
                o->setProperty("pool_count", 0);
                return juce::var(o);
            }
            auto [sysPrompt, _] = registry->buildPromptAndParams(activeNames, 8);
            const std::string kvKey = GearRegistry::computeKvCacheKey(llama->getModelFileName(), sysPrompt);
            return llama->warmupAndSaveKvCache(sysPrompt, kvKey, cfgName, activeNames, forceRebuild);
        }

        // POST /api/kv_cache/bake_default_121
        if (method == "POST" && path == "/api/kv_cache/bake_default_121") {
            if (!llama->isReady()) { status = 503; return makeErrorObj("llama.cpp engine not ready"); }
            auto default121 = registry->getAllLv2NamesSorted();
            auto [sysPrompt, _] = registry->buildPromptAndParams(default121, 8);
            auto res = llama->warmupAndSaveKvCacheLegacy(sysPrompt, "pedalm_default_121_kv.bin", true);
            if (auto* ro = res.getDynamicObject(); ro && static_cast<bool>(ro->getProperty("ok"))) {
                auto* meta = new juce::DynamicObject();
                meta->setProperty("device_count", static_cast<int>(default121.size()));
                meta->setProperty("tokens", ro->getProperty("tokens"));
                meta->setProperty("size_mb", ro->getProperty("size_mb"));
                meta->setProperty("prefill_ms", ro->getProperty("prefill_ms"));
                meta->setProperty("baked_at", juce::String(currentTimeStr()));
                const auto metaTxt = juce::JSON::toString(juce::var(meta), false);
                GearRegistry::runtimeKvCacheDir().getChildFile("default_121_meta.json").replaceWithText(metaTxt);
                auto bdir = registry->getAssetsDir().getChildFile("kv_cache");
                bdir.createDirectory();
                bdir.getChildFile("default_121_meta.json").replaceWithText(metaTxt);
                ro->setProperty("device_count", static_cast<int>(default121.size()));
            }
            return res;
        }

        // Presets
        if (method == "GET" && path == "/api/presets") {
            return registry->getPresetsJson();
        }
        if (method == "POST" && path == "/api/presets") {
            if (!reqObj) { status = 400; return makeErrorObj("Missing preset payload"); }
            return registry->savePreset(
                reqObj->getProperty("category").toString().toStdString(),
                reqObj->getProperty("name").toString().toStdString(),
                reqObj->getProperty("dsl").toString().toStdString());
        }

        // Gear Pool
        if (method == "GET" && path == "/api/gear_pool") {
            return registry->getGearPoolJson();
        }
        if (method == "POST" && path == "/api/gear_pool/toggle") {
            std::vector<std::string> names;
            bool enabled = true;
            if (reqObj) {
                if (auto* a = reqObj->getProperty("names").getArray())
                    for (const auto& v : *a) names.push_back(v.toString().toStdString());
                if (reqObj->hasProperty("enabled")) enabled = static_cast<bool>(reqObj->getProperty("enabled"));
            }
            registry->setDevicesEnabled(names, enabled);
            registry->rebuildUnifiedIndex();
            llama->markKvCacheNeedsRefresh();
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("kv_cache_needs_refresh", true);
            out->setProperty("inventory", registry->inventorySummary());
            return juce::var(out);
        }
        if (method == "DELETE" && path.rfind("/api/gear_pool/", 0) == 0) {
            const std::string devName = urlDecode(path.substr(15));
            const bool removed = registry->removeUserDevice(devName);
            registry->rebuildUnifiedIndex();
            llama->markKvCacheNeedsRefresh();
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("removed", removed);
            out->setProperty("kv_cache_needs_refresh", true);
            out->setProperty("inventory", registry->inventorySummary());
            return juce::var(out);
        }

        // Pool Configs (AI Accessibility Profiles) & Custom Categories
        if (method == "POST" && path == "/api/pool_configs/select") {
            const std::string nm = reqObj ? reqObj->getProperty("name").toString().toStdString() : "Default";
            auto res = registry->selectPoolConfig(nm);
            llama->markKvCacheNeedsRefresh();
            return res;
        }
        if (method == "POST" && path == "/api/pool_configs/save") {
            if (!reqObj) { status = 400; return makeErrorObj("Missing config payload"); }
            const std::string nm = reqObj->getProperty("name").toString().toStdString();
            std::vector<std::string> devs;
            if (auto* a = reqObj->getProperty("devices").getArray()) {
                for (const auto& v : *a) devs.push_back(v.toString().toStdString());
            }
            const bool makeActive = !reqObj->hasProperty("make_active") || static_cast<bool>(reqObj->getProperty("make_active"));
            auto res = registry->savePoolConfig(nm, devs, makeActive);
            llama->markKvCacheNeedsRefresh();
            return res;
        }
        if (method == "DELETE" && path.rfind("/api/pool_configs/", 0) == 0) {
            const std::string nm = urlDecode(path.substr(18));
            auto res = registry->deletePoolConfig(nm);
            llama->markKvCacheNeedsRefresh();
            return res;
        }
        if (method == "POST" && path == "/api/categories/add") {
            const std::string nm = reqObj ? reqObj->getProperty("name").toString().toStdString() : std::string();
            return registry->addCustomCategory(nm);
        }
        if (method == "POST" && path == "/api/gear_pool/set_category") {
            const std::string dev = reqObj ? reqObj->getProperty("name").toString().toStdString() : std::string();
            const std::string cat = reqObj ? reqObj->getProperty("category").toString().toStdString() : std::string("User");
            return registry->setDeviceCategory(dev, cat);
        }

        // Scanner
        if (method == "GET" && path == "/api/scanner/paths") {
            auto info = discoverAllPluginPaths();
            if (auto* o = info.getDynamicObject()) o->setProperty("ok", true);
            return info;
        }
        if (method == "POST" && path == "/api/scanner/paths/add") {
            const std::string p = reqObj ? reqObj->getProperty("path").toString().toStdString() : std::string();
            const std::string f = (reqObj && reqObj->hasProperty("format")) ? reqObj->getProperty("format").toString().toStdString() : "vst3";
            std::string err;
            auto info = addCustomPluginPath(p, f, err);
            if (!err.empty()) { status = 400; return makeErrorObj(err); }
            if (auto* o = info.getDynamicObject()) o->setProperty("ok", true);
            return info;
        }
        if (method == "POST" && path == "/api/scanner/paths/remove") {
            const std::string p = reqObj ? reqObj->getProperty("path").toString().toStdString() : std::string();
            auto info = removeCustomPluginPath(p);
            if (auto* o = info.getDynamicObject()) o->setProperty("ok", true);
            return info;
        }
        if (method == "GET" && path == "/api/scanner/plugins") {
            return registry->getScannerPluginsJson();
        }
        if (method == "POST" && path == "/api/scanner/inspect") {
            return registry->inspectPlugin(reqVar, status);
        }
        if (method == "POST" && path == "/api/scanner/slice_and_add") {
            return registry->sliceAndAdd(reqVar, [this]() { llama->markKvCacheNeedsRefresh(); }, status);
        }
        if (method == "GET" && path.rfind("/api/scanner/job/", 0) == 0) {
            const std::string jid = urlDecode(path.substr(17));
            bool found = false;
            auto res = registry->getProbeJob(jid, found);
            if (!found) { status = 404; return makeErrorObj("Job not found"); }
            return res;
        }

        // Native diagnostic endpoints so automated tests test the ACTUAL compiled C++ DLL directly!
        if (method == "POST" && path == "/api/debug/suitability_check") {
            if (!reqObj) { status = 400; return makeErrorObj("Missing payload"); }
            juce::Array<juce::var> params, props;
            if (auto* a = reqObj->getProperty("params").getArray()) params = *a;
            if (auto* a = reqObj->getProperty("proposals").getArray()) props = *a;
            return evaluatePluginGuitarFxSuitability(
                reqObj->getProperty("plugin_name").toString().toStdString(),
                reqObj->getProperty("manufacturer").toString().toStdString(),
                reqObj->getProperty("category").toString().toStdString(),
                params,
                static_cast<bool>(reqObj->getProperty("is_suite")),
                props,
                static_cast<bool>(reqObj->getProperty("is_curated")),
                static_cast<bool>(reqObj->getProperty("is_instrument")),
                reqObj->hasProperty("num_inputs") ? static_cast<int>(reqObj->getProperty("num_inputs")) : 2);
        }
        if (method == "POST" && path == "/api/debug/trie_check") {
            auto* out = new juce::DynamicObject();
            if (reqObj && reqObj->getProperty("plugin_params").isObject()) {
                std::map<std::string, std::vector<std::string>> pp;
                for (const auto& kv : reqObj->getProperty("plugin_params").getDynamicObject()->getProperties()) {
                    std::vector<std::string> syms;
                    if (auto* a = kv.value.getArray())
                        for (const auto& s : *a) syms.push_back(s.toString().toStdString());
                    pp[kv.name.toString().toStdString()] = std::move(syms);
                }
                out->setProperty("gbnf", juce::String::fromUTF8(buildSpDslGbnf(pp).c_str()));
            }
            if (reqObj && reqObj->hasProperty("buffer")) {
                auto [isLoop, rsn] = detectTrieLoopOrStall(reqObj->getProperty("buffer").toString().toStdString());
                out->setProperty("is_loop", isLoop);
                out->setProperty("reason", juce::String::fromUTF8(rsn.c_str()));
            }
            out->setProperty("ok", true);
            return juce::var(out);
        }

        // ===================================================================
        // Native Offline Ear Tone Match Routes (Strict VRAM Mutual Exclusion!)
        // ===================================================================
        if (method == "GET" && path == "/api/ear/health") {
            return ear->getHealthJson(llama->getComputeDevice(), vramOwnerStr());
        }
        if (method == "POST" && path == "/api/ear/separate") {
            acquireVramForEar();
            const bool useGpu = (llama->getComputeDevice() == "gpu");
            auto res = ear->separate(reqVar, useGpu);
            if (!res.isObject() || !static_cast<bool>(res.getDynamicObject()->getProperty("ok")))
                status = 400;
            return res;
        }
        if (method == "POST" && path == "/api/ear/match_init") {
            acquireVramForEar();
            const bool useGpu = (llama->getComputeDevice() == "gpu");
            const std::string gbnf = buildEarCatalogGbnf();
            auto res = ear->matchInit(reqVar, gbnf, useGpu);
            if (!res.isObject() || !static_cast<bool>(res.getDynamicObject()->getProperty("ok")))
                status = 400;
            return res;
        }
        if (method == "POST" && path == "/api/ear/score_batch") {
            acquireVramForEar();
            const bool useGpu = (llama->getComputeDevice() == "gpu");
            auto res = ear->scoreBatch(reqVar, useGpu);
            if (!res.isObject() || !static_cast<bool>(res.getDynamicObject()->getProperty("ok")))
                status = 400;
            return res;
        }
        if (method == "POST" && path == "/api/ear/probe_path") {
            const std::string inst = reqObj ? reqObj->getProperty("instrument").toString().toStdString() : "electric guitar";
            const float crest = (reqObj && reqObj->hasProperty("target_crest_db"))
                                    ? static_cast<float>(reqObj->getProperty("target_crest_db")) : 10.0f;
            const auto pf = ear->getBuiltinProbeFile(inst, crest);
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", pf.existsAsFile());
            out->setProperty("path", pf.getFullPathName());
            return juce::var(out);
        }
        if (method == "POST" && path == "/api/ear/cancel") {
            ear->cancelActiveJob();
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            return juce::var(out);
        }
        if (method == "POST" && path == "/api/ear/release") {
            const bool syncRestore = reqObj && static_cast<bool>(reqObj->getProperty("sync_restore_text"));
            acquireVramForText(!syncRestore);
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("vram_owner", juce::String(vramOwnerStr()));
            return juce::var(out);
        }

        status = 404;
        return makeErrorObj("Unknown native engine route: " + method + " " + path);
    }

    int dispatchStream(const std::string& path, const std::string& bodyJson, PedaLMStreamCallback cb, void* userData) {
        if (path != "/api/orchestrate_stream") return 404;
        acquireVramForText(false);
        if (!llama->isReady()) return 503;

        auto reqVar = juce::JSON::parse(juce::String::fromUTF8(bodyJson.c_str()));
        auto* reqObj = reqVar.getDynamicObject();
        if (!reqObj || reqObj->getProperty("prompt").toString().trim().isEmpty()) return 400;

        auto inp = prepareOrchestrate(reqObj);
        if (inp.activeNames.empty()) return 400;

        const int maxToks = std::max(1024, reqObj->hasProperty("max_new_tokens") ? static_cast<int>(reqObj->getProperty("max_new_tokens")) : 1024);
        const bool simLoop = static_cast<bool>(reqObj->getProperty("simulate_trie_loop"));
        const bool isRegen = static_cast<bool>(reqObj->getProperty("regenerate"));
        const double baseTemp = reqObj->hasProperty("temperature")
            ? std::clamp(static_cast<double>(reqObj->getProperty("temperature")), 0.0, 1.0)
            : llama->getTemperature();

        auto emit = [&](const juce::var& ev) -> bool {
            if (!cb) return true;
            const std::string line = juce::JSON::toString(ev, true).toStdString();
            return cb(line.c_str(), userData) != 0;
        };

        const int maxAttempts = 3;
        static const std::regex kDslOpenRe(R"(```(?:dsl)?[ \t]*\r?\n)");
        static const std::regex kBlockRe(R"(([A-Za-z][A-Za-z0-9_-]*)\s*\()");
        static const std::regex kParamRe(R"(([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?\d+(?:\.\d+)?)(?=[\s,)]))");

        for (int attempt = 1; attempt <= maxAttempts; ++attempt) {
            std::string buf;
            size_t thinkSent = 0;
            bool inDsl = false;
            size_t dslStartIdx = std::string::npos;
            std::vector<std::pair<size_t, std::string>> spawnedBlocks;
            std::set<std::pair<int, std::string>> sentParams;
            std::string loopErr;
            bool userCancelled = false;

            const double firstTemp = isRegen ? std::max(0.45, baseTemp) : baseTemp;
            const double attemptTemp = (attempt == 1) ? firstTemp : std::min(0.85, std::max(0.22, firstTemp + 0.18 * (attempt - 1)));
            const double attemptRp = (attempt == 1) ? (isRegen ? 1.08 : 1.05) : (1.12 + 0.04 * (attempt - 1));
            const int randSeed = static_cast<int>(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count() % 10000000) + attempt * 997;
            const int attemptSeed = (attempt == 1 && !isRegen) ? -1 : randSeed;

            if (simLoop && attempt == 1) {
                const std::string simBuf = "<think>Checking Trie loop watchdog...</think>\n```dsl\nKlonCentaur(gain=50, gain=50, gain=50";
                auto [isL, rsn] = detectTrieLoopOrStall(simBuf);
                loopErr = !rsn.empty() ? rsn : "Simulated Trie deadlock";
                auto* rn = new juce::DynamicObject();
                rn->setProperty("type", "retry_notice");
                rn->setProperty("attempt", attempt);
                rn->setProperty("max_attempts", maxAttempts);
                rn->setProperty("error", juce::String::fromUTF8(loopErr.c_str()));
                if (!emit(juce::var(rn))) return 200;
                continue;
            }

            auto gen = llama->generateStream(
                inp.sysPrompt, inp.pluginParams, inp.messages,
                [&](const std::string& delta) -> bool {
                    buf += delta;
                    auto [isLoop, rsn] = detectTrieLoopOrStall(buf);
                    if (isLoop) {
                        loopErr = rsn;
                        return false;
                    }

                    if (!inDsl) {
                        const auto thOpen = buf.find("<think>");
                        const auto thClose = buf.find("</think>");
                        if (thOpen != std::string::npos) {
                            const size_t cStart = thOpen + 7;
                            const size_t cEnd = (thClose != std::string::npos) ? thClose : buf.size();
                            const size_t from = std::max(cStart, thinkSent);
                            if (cEnd > from) {
                                const std::string chunkTxt = buf.substr(from, cEnd - from);
                                thinkSent = cEnd;
                                auto* ev = new juce::DynamicObject();
                                ev->setProperty("type", "think_delta");
                                ev->setProperty("text", juce::String::fromUTF8(chunkTxt.c_str()));
                                if (!emit(juce::var(ev))) { userCancelled = true; return false; }
                            }
                        }
                        std::smatch dm;
                        if (std::regex_search(buf, dm, kDslOpenRe)) {
                            inDsl = true;
                            dslStartIdx = static_cast<size_t>(dm.position() + dm.length());
                            auto* ev = new juce::DynamicObject();
                            ev->setProperty("type", "dsl_start");
                            if (!emit(juce::var(ev))) { userCancelled = true; return false; }
                        }
                    }

                    if (inDsl && dslStartIdx != std::string::npos && dslStartIdx <= buf.size()) {
                        const auto dslEnd = buf.find("```", dslStartIdx);
                        const std::string dslPart = (dslEnd != std::string::npos)
                            ? buf.substr(dslStartIdx, dslEnd - dslStartIdx)
                            : buf.substr(dslStartIdx);

                        struct MatchPos { size_t start, end; std::string name; };
                        std::vector<MatchPos> matches;
                        for (auto it = std::sregex_iterator(dslPart.begin(), dslPart.end(), kBlockRe);
                             it != std::sregex_iterator(); ++it) {
                            matches.push_back({
                                static_cast<size_t>((*it).position()),
                                static_cast<size_t>((*it).position() + (*it).length()),
                                (*it)[1].str()
                            });
                        }

                        while (spawnedBlocks.size() < matches.size()) {
                            const auto& m = matches[spawnedBlocks.size()];
                            std::string lowNm = m.name;
                            for (char& c : lowNm) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                            if (lowNm == "split") {
                                spawnedBlocks.emplace_back(m.end, "__split__");
                                continue;
                            }
                            const std::string resolved = registry->resolveCanonicalName(m.name);
                            if (!resolved.empty()) {
                                int bi = 0;
                                for (const auto& [_, rn] : spawnedBlocks) if (rn != "__split__") ++bi;
                                std::string cerr;
                                auto node = registry->compileFxNode("stream_" + std::to_string(bi), resolved, {}, cerr);
                                if (node.isObject()) {
                                    auto* ev = new juce::DynamicObject();
                                    ev->setProperty("type", "block_spawn");
                                    ev->setProperty("block_index", bi);
                                    ev->setProperty("plugin", juce::String::fromUTF8(resolved.c_str()));
                                    ev->setProperty("display_name", juce::String::fromUTF8(registry->getDisplayName(resolved).c_str()));
                                    ev->setProperty("slot", node.getDynamicObject()->getProperty("slot"));
                                    ev->setProperty("node", node);
                                    if (!emit(juce::var(ev))) { userCancelled = true; return false; }
                                }
                                spawnedBlocks.emplace_back(m.end, resolved);
                            } else {
                                spawnedBlocks.emplace_back(m.end, "__unknown__");
                            }
                        }

                        int realBi = -1;
                        for (size_t si = 0; si < spawnedBlocks.size(); ++si) {
                            const auto& [startPos, resolved] = spawnedBlocks[si];
                            if (resolved == "__split__" || resolved == "__unknown__") continue;
                            ++realBi;
                            const size_t segEnd = (si + 1 < matches.size()) ? matches[si + 1].start : dslPart.size();
                            if (startPos > segEnd || segEnd > dslPart.size()) continue;
                            std::string argSeg = dslPart.substr(startPos, segEnd - startPos);
                            const auto rp = argSeg.find(')');
                            if (rp != std::string::npos) argSeg = argSeg.substr(0, rp + 1);

                            for (auto pm = std::sregex_iterator(argSeg.begin(), argSeg.end(), kParamRe);
                                 pm != std::sregex_iterator(); ++pm) {
                                const std::string sym = (*pm)[1].str();
                                const auto key = std::make_pair(realBi, sym);
                                if (sentParams.count(key)) continue;
                                try {
                                    const double val = std::stod((*pm)[2].str());
                                    std::string cerr;
                                    auto node = registry->compileFxNode("stream_" + std::to_string(realBi), resolved, { { sym, val } }, cerr);
                                    if (auto* no = node.getDynamicObject()) {
                                        if (auto* pa = no->getProperty("params").getArray()) {
                                            for (const auto& pv : *pa) {
                                                if (auto* po = pv.getDynamicObject(); po && po->getProperty("symbol").toString().toStdString() == sym) {
                                                    sentParams.insert(key);
                                                    auto* ev = new juce::DynamicObject();
                                                    ev->setProperty("type", "param_delta");
                                                    ev->setProperty("block_index", realBi);
                                                    ev->setProperty("plugin", juce::String::fromUTF8(resolved.c_str()));
                                                    ev->setProperty("symbol", juce::String(sym));
                                                    ev->setProperty("value", po->getProperty("value"));
                                                    ev->setProperty("raw_value", po->getProperty("raw_value"));
                                                    if (!emit(juce::var(ev))) { userCancelled = true; return false; }
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                } catch (...) {}
                            }
                        }
                    }
                    return true;
                },
                maxToks, true, attemptTemp, attemptRp, attemptSeed);

            if (userCancelled || llama->isStreamCancelled()) return 200;

            if (!loopErr.empty()) {
                if (attempt < maxAttempts) {
                    auto* rn = new juce::DynamicObject();
                    rn->setProperty("type", "retry_notice");
                    rn->setProperty("attempt", attempt);
                    rn->setProperty("max_attempts", maxAttempts);
                    rn->setProperty("error", juce::String::fromUTF8(loopErr.c_str()));
                    if (!emit(juce::var(rn))) return 200;
                    continue;
                }
                auto* dn = new juce::DynamicObject();
                dn->setProperty("type", "done");
                dn->setProperty("ok", false);
                dn->setProperty("error", juce::String::fromUTF8(loopErr.c_str()));
                dn->setProperty("retries", attempt - 1);
                emit(juce::var(dn));
                return 200;
            }

            if (!gen.ok) {
                if (attempt < maxAttempts) {
                    auto* rn = new juce::DynamicObject();
                    rn->setProperty("type", "retry_notice");
                    rn->setProperty("attempt", attempt);
                    rn->setProperty("max_attempts", maxAttempts);
                    rn->setProperty("error", juce::String::fromUTF8(("Inference error (" + gen.error + "); retrying...").c_str()));
                    if (!emit(juce::var(rn))) return 200;
                    continue;
                }
                auto* dn = new juce::DynamicObject();
                dn->setProperty("type", "done");
                dn->setProperty("ok", false);
                dn->setProperty("error", juce::String::fromUTF8(gen.error.c_str()));
                dn->setProperty("retries", attempt - 1);
                emit(juce::var(dn));
                return 200;
            }

            const std::string rawText = !gen.rawText.empty() ? gen.rawText : buf;
            const std::string think = extractThinkText(rawText);
            const std::string dslCode = extractSpDslCode(rawText);
            auto board = extractBoardFromText(rawText, false);
            if (!board.ok) {
                const std::string perr = "Trie output parse failed (" + board.error + ")";
                if (attempt < maxAttempts) {
                    auto* rn = new juce::DynamicObject();
                    rn->setProperty("type", "retry_notice");
                    rn->setProperty("attempt", attempt);
                    rn->setProperty("max_attempts", maxAttempts);
                    rn->setProperty("error", juce::String::fromUTF8(perr.c_str()));
                    if (!emit(juce::var(rn))) return 200;
                    continue;
                }
                auto* dn = new juce::DynamicObject();
                dn->setProperty("type", "done");
                dn->setProperty("ok", false);
                dn->setProperty("error", juce::String::fromUTF8(perr.c_str()));
                dn->setProperty("think", juce::String::fromUTF8(think.c_str()));
                dn->setProperty("dsl", juce::String::fromUTF8(dslCode.c_str()));
                dn->setProperty("retries", attempt - 1);
                emit(juce::var(dn));
                return 200;
            }

            std::string compErr;
            auto graph = registry->compileSpTree(board.board.getDynamicObject()->getProperty("sp_tree"), compErr);
            if (graph.isVoid()) {
                if (attempt < maxAttempts) {
                    auto* rn = new juce::DynamicObject();
                    rn->setProperty("type", "retry_notice");
                    rn->setProperty("attempt", attempt);
                    rn->setProperty("max_attempts", maxAttempts);
                    rn->setProperty("error", juce::String::fromUTF8(("Graph compile error (" + compErr + "); retrying...").c_str()));
                    if (!emit(juce::var(rn))) return 200;
                    continue;
                }
                auto* dn = new juce::DynamicObject();
                dn->setProperty("type", "done");
                dn->setProperty("ok", false);
                dn->setProperty("error", juce::String::fromUTF8(compErr.c_str()));
                dn->setProperty("retries", attempt - 1);
                emit(juce::var(dn));
                return 200;
            }

            llama->setLastMetrics(gen.ttftMs, gen.tokS);
            auto* mObj = new juce::DynamicObject();
            mObj->setProperty("prefix_tokens", gen.prefixTokens);
            mObj->setProperty("cache_hit", gen.cacheHit);
            mObj->setProperty("prefill_ms", gen.prefillMs);
            mObj->setProperty("ttft_ms", gen.ttftMs);
            mObj->setProperty("tok_s", gen.tokS);
            mObj->setProperty("n_gen_toks", gen.nGenToks);
            mObj->setProperty("elapsed_s", gen.elapsedS);
            mObj->setProperty("vram_mb", gen.vramMb);
            mObj->setProperty("pool_count", static_cast<int>(inp.activeNames.size()));
            mObj->setProperty("temperature", attemptTemp);
            mObj->setProperty("retries", attempt - 1);

            auto* dn = new juce::DynamicObject();
            dn->setProperty("type", "done");
            dn->setProperty("ok", true);
            dn->setProperty("think", juce::String::fromUTF8(think.c_str()));
            dn->setProperty("dsl", juce::String::fromUTF8(dslCode.c_str()).trim());
            dn->setProperty("raw_text", juce::String::fromUTF8(rawText.c_str()));
            dn->setProperty("graph", graph);
            dn->setProperty("metrics", juce::var(mObj));
            emit(juce::var(dn));
            return 200;
        }
        return 200;
    }
};

struct SingletonHolder {
    std::mutex mtx;
    std::unique_ptr<EngineCore> core;
    int refCount = 0;
};

SingletonHolder& getSingleton() {
    static SingletonHolder s;
    return s;
}

} // namespace
} // namespace pedalm::engine

extern "C" {

PEDALM_API PedaLMEngineHandle pedalm_engine_acquire(const char* resources_dir_utf8) {
    auto& s = pedalm::engine::getSingleton();
    std::lock_guard<std::mutex> lk(s.mtx);
    if (!s.core) {
        juce::File resDir;
        if (resources_dir_utf8 && resources_dir_utf8[0] != '\0')
            resDir = juce::File(juce::String::fromUTF8(resources_dir_utf8));
        s.core = std::make_unique<pedalm::engine::EngineCore>(resDir, pedalm::engine::getThisDllDir());
    }
    ++s.refCount;
    return s.core.get();
}

PEDALM_API void pedalm_engine_release(PedaLMEngineHandle handle, int force_shutdown_llm) {
    if (!handle) return;
    auto& s = pedalm::engine::getSingleton();
    std::unique_ptr<pedalm::engine::EngineCore> toDestroy;
    {
        std::lock_guard<std::mutex> lk(s.mtx);
        if (s.core.get() != handle) return;
        if (s.refCount > 0) --s.refCount;
        if (s.refCount == 0 && force_shutdown_llm) {
            toDestroy = std::move(s.core);
        }
    }
    if (toDestroy) {
        if (toDestroy->ear) toDestroy->ear->unloadAll();
        toDestroy->llama->shutdown(true);
    }
}

PEDALM_API int pedalm_engine_start_llm(PedaLMEngineHandle handle) {
    if (!handle) return 0;
    auto* core = static_cast<pedalm::engine::EngineCore*>(handle);
    return core->llama->startAsync() ? 1 : 0;
}

PEDALM_API char* pedalm_engine_call(PedaLMEngineHandle handle,
                                    const char* method_utf8,
                                    const char* path_utf8,
                                    const char* body_json_utf8,
                                    int* out_http_status) {
    int status = 500;
    juce::var res;
    if (!handle || !method_utf8 || !path_utf8) {
        status = 400;
        res = pedalm::engine::makeErrorObj("Invalid null engine handle or route");
    } else {
        try {
            auto* core = static_cast<pedalm::engine::EngineCore*>(handle);
            res = core->dispatchCall(method_utf8, path_utf8, body_json_utf8 ? body_json_utf8 : "", status);
        } catch (const std::exception& e) {
            status = 500;
            res = pedalm::engine::makeErrorObj(e.what());
        } catch (...) {
            status = 500;
            res = pedalm::engine::makeErrorObj("Unknown native engine exception");
        }
    }
    if (out_http_status) *out_http_status = status;
    const std::string outJson = juce::JSON::toString(res, true).toStdString();
    return pedalm::engine::allocUtf8Copy(outJson);
}

PEDALM_API int pedalm_engine_stream(PedaLMEngineHandle handle,
                                    const char* path_utf8,
                                    const char* body_json_utf8,
                                    PedaLMStreamCallback callback,
                                    void* user_data) {
    if (!handle || !path_utf8) return 400;
    try {
        auto* core = static_cast<pedalm::engine::EngineCore*>(handle);
        return core->dispatchStream(path_utf8, body_json_utf8 ? body_json_utf8 : "", callback, user_data);
    } catch (...) {
        return 500;
    }
}

PEDALM_API void pedalm_engine_free_str(char* str) {
    if (str) std::free(str);
}

#ifndef RIGBOT_VERSION_STRING
#define RIGBOT_VERSION_STRING "1.0.0"
#endif

PEDALM_API const char* pedalm_engine_version(void) {
    return "PedaLMEngine C++20 Native DLL " RIGBOT_VERSION_STRING " (Zero-Python)";
}

} // extern "C"
