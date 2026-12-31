#include "GearRegistry.h"

#include "DawScanner.h"
#include "SpDsl.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <regex>
#include <sstream>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace pedalm::engine {
namespace {

const std::vector<std::string> kSlotOrder = {
    "amp", "cab", "drive", "comp", "gate", "eq_filter", "mod_pitch", "delay", "reverb"
};

const std::unordered_map<std::string, std::string> kSlotCn = {
    { "amp", "AMP/箱头" },
    { "cab", "CAB/箱体" },
    { "drive", "DRIVE/过载失真" },
    { "comp", "COMP/压缩" },
    { "gate", "GATE/噪声门" },
    { "eq_filter", "EQ/滤波均衡" },
    { "mod_pitch", "MOD/调制音高" },
    { "delay", "DELAY/延迟" },
    { "reverb", "REVERB/混响" },
};

const std::unordered_map<std::string, std::string> kAxShort = {
    { "饱和/过载", "饱和" },
    { "调制/声场宽度", "调制" },
    { "尾音/回声长度", "尾音" },
    { "空间湿润度", "湿润" },
    { "低频厚度", "低频" },
    { "动态压实", "压实" },
    { "明亮度", "亮度" },
    { "尾音明亮度", "尾亮" },
    { "释放恢复时间", "释放" },
    { "中频突出度", "中频" },
    { "音高/八度", "音高" },
    { "门限降噪", "门限" },
};

const std::unordered_set<std::string> kBassExclusive = {
    "GxSVT", "GxVBassPreAmp", "GxCabBass15", "GxAlembic",
    "AidaBassGK700", "AidaBassDarkglass"
};

const std::unordered_map<std::string, std::string> kFxSubgroup = {
    { "TapChorusFlanger", "合唱/镶边" }, { "CsChorus1", "合唱/镶边" }, { "TripleChorus", "合唱/镶边" },
    { "CapsPhaserII", "移相" }, { "CsPhaser1", "移相" }, { "InvadaPhaserStereo", "移相" },
    { "TapTremolo", "颤音/声像" }, { "PingPongPan", "颤音/声像" }, { "CapsWider", "声场展宽" },
    { "AutoWah", "哇音/包络滤波" }, { "GxQuack", "哇音/包络滤波" }, { "CapsAutoFilter", "哇音/包络滤波" },
    { "dm-Octaver", "移调/八度" }, { "Drop", "移调/八度" }, { "Capo", "移调/八度" },
    { "SuperWhammy", "移调/八度" }, { "Harmonizer2", "移调/八度" }, { "GxSlowGear", "起音包络" },
};

const char* kV13SystemPromptPrefix =
    "你是专业电吉他与电贝斯音色工程师，负责设计并多轮微调多平台效果器链（LV2 / VST3 等）。\n"
    "请先在 <think>...</think> 中给出简明声学推理，再输出 ```dsl ... ``` 格式的 SP-DSL 效果器链（仅写偏离默认值的核心旋钮，严禁编造卡片未列出的插件或旋钮符号）。\n"
    "核心规则：\n"
    "1. 意图对齐与完整链/单块路由：当用户描述完整吉他/贝斯音色需求时，通常只选 1 个主音箱头（勿串联多个音箱头，勿给吉他混用贝斯专用箱头），并按声学听感搭配合适箱体与所需效果器（清音/爵士/贝斯选纯净线性箱体；点名合唱/延迟/混响/压缩/噪声门/法兹时务必挂齐；要求不要混响/干爽贴脸时严禁挂混响）。但当用户明确只要求单个效果器块或特定槽位（如“给我放一个清亮的过载块”“来个长尾立体声混响”）时，仅输出符合目标听感的该单块，不要强行补全箱头或箱体。\n"
    "2. 显式硬件与听感检索：当用户点名具体品牌、硬件原型或经典型号（如 Marshall / JCM800 / Fender Twin / Mesa / Vox / Tube Screamer / Klon / Big Muff / RAT / SVT 等）时，优先在卡片简介中精确匹配对应原型设备并围绕其搭建；未点名硬件时依据实测心理声学标签与听感选型。\n"
    "3. 多轮微调时严格保持未涉及单块及其全部参数原样不动；直接调节目标槽位/最显著旋钮，注意带 !开1 标记的启用开关、标有 ↓反 的反向旋钮、标有 需调高... 的默认零湿声调制块与压缩器 (需低thr)/(需rat>1) 生效条件。\n"
    "4. 禁止挂接 100% 干声（零效果）的无效单块；如用户要求移除某效果器，必须从链中彻底删除。\n\n"
    "【实测心理声学速查索引（按槽位内主物理轴连续排序，括号内为 AudioCommons/心理声学实测活跃听感，便于先定型再查下方详卡）】：\n";

const char* kV13SystemPromptMid =
    "\n\n以下为全部可用效果器完整声学卡片库（格式：[插件名|M单/S双] 简介｜【实测听感标签】听感，下行为 旋钮=默认[最小..最大]声学轴方向）：\n";

struct FactoryPreset {
    const char* category;
    const char* name;
    const char* dsl;
};

// Fallback minimal built-in presets if bundled `factory_presets.json` is absent
const FactoryPreset kFallbackFactoryPresets[] = {
    {
        "Rock", "Marshall JCM800 Rock",
        "dm-SD1(drive=0.35, tone=0.56, level=0.68)\nGxJcm800Pre(P6v=0.68, Bass=0.52, Middle=0.62, Treble=0.58)\nGxCabMarshall()\nDragonflyHall(dry_level=82, early_level=16, late_level=30)"
    },
    {
        "Metal", "Modern High Gain",
        "abGate()\nCollisionDrive(DRIVE=0.25, LEVEL=0.0)\nAidaMesaDualRec(PREGAIN=1.0, BASS=1.0, MID=-1.5, TREBLE=1.5)\nGxCabMesa()"
    },
    {
        "Blues", "TS9 Texas Blues",
        "ZamComp(thr=-18, rat=2.5)\ndm-TubeScreamer(drive=0.45, tone=0.58, level=0.62)\nAidaFenderDeluxe(PREGAIN=2.5, BASS=1.0, MID=1.5, TREBLE=1.0, MASTER=5.0)\nGxCabBassman()\nDragonflyPlate(dry_level=84, early_level=20)"
    },
    {
        "Clean", "Fender Twin Ambient Clean",
        "ZamComp(thr=-20, rat=2.2)\nAidaFenderTwin(PREGAIN=0.0, BASS=1.0, TREBLE=1.5, MASTER=6.0)\nGxCabTwin()\nTapChorusFlanger(Depth=30)\nBollieDelay(mix=26, feedback=34)\nDragonflyHall(dry_level=80, early_level=18, late_level=32)"
    },
};

std::string toLowerAscii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trimUtf8(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string fmtClean(double v) {
    if (std::abs(v) < 1e-4) return "0";
    const double r = std::round(v);
    if (std::abs(v - r) < 1e-3) return std::to_string(static_cast<long long>(r));
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.2f", v);
    std::string s(buf);
    while (!s.empty() && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s.empty() ? "0" : s;
}

double roundN(double v, int decimals) {
    const double p = std::pow(10.0, decimals);
    return std::round(v * p) / p;
}

std::string utf8FirstNChars(const std::string& s, size_t n) {
    size_t i = 0, count = 0;
    while (i < s.size() && count < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        size_t step = 1;
        if ((c & 0xE0) == 0xC0) step = 2;
        else if ((c & 0xF0) == 0xE0) step = 3;
        else if ((c & 0xF8) == 0xF0) step = 4;
        i = std::min(s.size(), i + step);
        ++count;
    }
    return s.substr(0, i);
}

double interpCurve(const juce::Array<juce::var>* curve, double x) {
    if (!curve || curve->isEmpty()) return 0.5;
    std::vector<std::pair<double, double>> pts;
    pts.reserve(static_cast<size_t>(curve->size()));
    for (const auto& pt : *curve) {
        if (auto* a = pt.getArray(); a && a->size() >= 2)
            pts.emplace_back(static_cast<double>((*a)[0]), static_cast<double>((*a)[1]));
    }
    if (pts.empty()) return 0.5;
    if (pts.size() == 1) return std::clamp(pts[0].second, 0.0, 1.0);
    std::sort(pts.begin(), pts.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    if (x <= pts.front().first) return std::clamp(pts.front().second, 0.0, 1.0);
    if (x >= pts.back().first) return std::clamp(pts.back().second, 0.0, 1.0);
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        const double x0 = pts[i].first, y0 = pts[i].second;
        const double x1 = pts[i + 1].first, y1 = pts[i + 1].second;
        if (x0 <= x && x <= x1) {
            if (std::abs(x1 - x0) < 1e-12) return std::clamp(y0, 0.0, 1.0);
            const double t = (x - x0) / (x1 - x0);
            return std::clamp(y0 + t * (y1 - y0), 0.0, 1.0);
        }
    }
    return std::clamp(pts.back().second, 0.0, 1.0);
}

double lv2PhysToNorm(double val, double lo, double hi, bool isToggled) {
    if (isToggled) return val >= 0.5 ? 1.0 : 0.0;
    if (hi <= lo) return 0.0;
    const double v = std::clamp(val, lo, hi);
    return std::clamp((v - lo) / (hi - lo), 0.0, 1.0);
}

double nowSec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

juce::File settingsFile() {
    return getPedaLMAppDataDir().getChildFile("settings.json");
}

juce::File presetsFile() {
    return getPedaLMAppDataDir().getChildFile("presets.json");
}

double getProfileThd(const juce::var& prof) {
    if (auto* po = prof.getDynamicObject()) {
        if (auto* dp = po->getProperty("default_psycho").getDynamicObject()) {
            if (dp->hasProperty("_thd24")) return static_cast<double>(dp->getProperty("_thd24"));
            if (dp->hasProperty("_thd12")) return static_cast<double>(dp->getProperty("_thd12"));
            if (dp->hasProperty("saturation_thd")) return static_cast<double>(dp->getProperty("saturation_thd"));
        }
    }
    return 0.0;
}

bool containsAnyUtf8(const std::string& hay, const std::initializer_list<const char*>& needles) {
    for (const char* w : needles)
        if (hay.find(w) != std::string::npos) return true;
    return false;
}

std::string guessAxisCn(const std::string& sym) {
    if (containsAnyUtf8(sym, { "gain", "drive", "dist", "sat" })) return "饱和";
    if (containsAnyUtf8(sym, { "treble", "high", "bright", "tone", "pres" })) return "亮度";
    if (containsAnyUtf8(sym, { "bass", "low", "depth" })) return "低频";
    if (sym.find("mid") != std::string::npos) return "中频";
    if (containsAnyUtf8(sym, { "mix", "wet", "reverb" })) return "湿润";
    if (containsAnyUtf8(sym, { "time", "decay", "feedback", "delay" })) return "尾音";
    if (containsAnyUtf8(sym, { "comp", "thresh", "ratio" })) return "压实";
    return "电平";
}

} // namespace

std::string formatQwen3Chat(const std::string& sysPrompt,
                            const std::vector<std::pair<std::string, std::string>>& messages) {
    std::ostringstream oss;
    oss << "<|im_start|>system\n" << sysPrompt << "<|im_end|>\n";
    for (const auto& [role, rawContent] : messages) {
        std::string content = rawContent;
        if (role == "assistant") {
            const auto pos = content.rfind("</think>");
            if (pos != std::string::npos) {
                content = content.substr(pos + 8);
                while (!content.empty() && content.front() == '\n') content.erase(content.begin());
            }
        }
        oss << "<|im_start|>" << role << "\n" << content << "<|im_end|>\n";
    }
    oss << "<|im_start|>assistant\n";
    return oss.str();
}

std::string renderCardV12(const juce::var& profile, bool includeL0, int maxK) {
    auto* p = profile.getDynamicObject();
    if (!p) return {};

    const std::string dispNm = p->getProperty("name").toString().toStdString();
    int ioOut = 2;
    if (auto* io = p->getProperty("io").getDynamicObject(); io && io->hasProperty("out"))
        ioOut = static_cast<int>(io->getProperty("out"));
    const char* ch = (ioOut == 1) ? "M" : "S";

    std::string reqEn;
    if (auto* reObj = p->getProperty("requires_enable").getDynamicObject())
        reqEn = reObj->getProperty("symbol").toString().toStdString();

    std::unordered_set<std::string> coreSet;
    if (auto* ca = p->getProperty("core_knobs").getArray()) {
        for (const auto& s : *ca) coreSet.insert(toLowerAscii(s.toString().toStdString()));
    }

    struct KnobView {
        juce::DynamicObject* o = nullptr;
        std::string sym;
        int p0 = 1, p1 = 1, p2 = 0;
        double negSpan = 0.0;
        size_t origIdx = 0;
    };
    static const std::unordered_set<std::string> kHiddenBypass = {
        "lv2_enabled", "bypass", "enabled", "enable", "active"
    };
    std::vector<KnobView> act;
    if (auto* ka = p->getProperty("knobs").getArray()) {
        for (int i = 0; i < ka->size(); ++i) {
            auto* ko = (*ka)[i].getDynamicObject();
            if (!ko) continue;
            const std::string sym = ko->getProperty("symbol").toString().toStdString();
            const bool audible = static_cast<bool>(ko->getProperty("audible"));
            if (!audible && sym != reqEn) continue;
            if (static_cast<bool>(ko->getProperty("hidden_bypass"))) continue;
            if (kHiddenBypass.count(toLowerAscii(sym)) && sym != reqEn) continue;
            KnobView kv;
            kv.o = ko;
            kv.sym = sym;
            kv.p0 = (sym == reqEn && !reqEn.empty()) ? 0 : 1;
            kv.p1 = coreSet.count(toLowerAscii(sym)) ? 0 : 1;
            kv.p2 = static_cast<bool>(ko->getProperty("only_level")) ? 1 : 0;
            kv.negSpan = -static_cast<double>(ko->getProperty("span"));
            kv.origIdx = static_cast<size_t>(i);
            act.push_back(kv);
        }
    }
    std::stable_sort(act.begin(), act.end(), [](const KnobView& a, const KnobView& b) {
        if (a.p0 != b.p0) return a.p0 < b.p0;
        if (a.p1 != b.p1) return a.p1 < b.p1;
        if (a.p2 != b.p2) return a.p2 < b.p2;
        if (a.negSpan != b.negSpan) return a.negSpan < b.negSpan;
        return a.origIdx < b.origIdx;
    });

    std::vector<std::string> kparts;
    const size_t lim = std::min<size_t>(static_cast<size_t>(std::max(0, maxK)), act.size());
    for (size_t i = 0; i < lim; ++i) {
        auto* k = act[i].o;
        const std::string& sym = act[i].sym;
        const bool isToggle = k->getProperty("type").toString() == "toggle";
        const std::string rng = isToggle
            ? "0/1"
            : (fmtClean(static_cast<double>(k->getProperty("min"))) + ".." + fmtClean(static_cast<double>(k->getProperty("max"))));
        const int dir = static_cast<int>(k->getProperty("direction"));
        const char* d = (dir > 0) ? "↑" : (dir < 0 ? "↓反" : "↕");
        std::string rawAx = k->getProperty("axis_label").toString().toStdString();
        if (rawAx.empty() && static_cast<bool>(k->getProperty("only_level")))
            rawAx = "电平";
        std::string ax;
        auto itAx = kAxShort.find(rawAx);
        if (itAx != kAxShort.end()) ax = itAx->second;
        else ax = utf8FirstNChars(rawAx, 2);

        std::string note;
        if (!reqEn.empty() && sym == reqEn) {
            note = "!开1";
        } else if (k->hasProperty("cond_note")) {
            const std::string cn = k->getProperty("cond_note").toString().toStdString();
            const bool hasRat = cn.find("ratio") != std::string::npos;
            const bool hasThr = cn.find("thresh") != std::string::npos || cn.find("thr") != std::string::npos;
            if (hasRat && hasThr) note = "(需thr+rat)";
            else if (hasRat) note = "(需rat>1)";
            else if (hasThr) note = "(需低thr)";
        }
        const std::string dh = trimUtf8(k->getProperty("display_hint").toString().toStdString());
        if (!dh.empty()) note += "(" + dh + ")";
        kparts.push_back(sym + "=" + fmtClean(static_cast<double>(k->getProperty("default"))) + "[" + rng + "]" + ax + d + note);
    }

    auto* l0m = p->getProperty("l0_meta").getDynamicObject();
    const std::string l0Desc = trimUtf8(p->getProperty("l0_desc").toString().toStdString());
    const std::string prose = trimUtf8(p->getProperty("l1_audio_prose").toString().toStdString());
    std::string v3Str;
    if (auto* pv3 = p->getProperty("psycho_v3").getDynamicObject())
        v3Str = trimUtf8(pv3->getProperty("compact_str").toString().toStdString());
    const std::string dzNote = trimUtf8(p->getProperty("default_zero_note").toString().toStdString());
    std::string v3Pref;
    if (!dzNote.empty())
        v3Pref = v3Str.empty() ? ("【" + dzNote + "】") : ("【" + v3Str + "|" + dzNote + "】");
    else if (!v3Str.empty())
        v3Pref = "【" + v3Str + "】";
    const std::string tailTxt = prose.empty() ? v3Pref : (v3Pref + prose);

    auto joinBars = [](const std::vector<std::string>& parts) {
        std::string out;
        for (const auto& x : parts) {
            if (x.empty()) continue;
            if (!out.empty()) out += "｜";
            out += x;
        }
        return out;
    };

    std::string hdr;
    if (includeL0 && l0m && !l0m->getProperties().isEmpty()) {
        std::string arch = trimUtf8(l0m->getProperty("archetype").toString().toStdString());
        // Strip `（注意默认旁通...）`
        const std::string needle = "（注意默认旁通";
        const auto pA = arch.find(needle);
        if (pA != std::string::npos) {
            const auto pB = arch.find("）", pA);
            if (pB != std::string::npos) arch.erase(pA, pB + 3 - pA);
        }
        const std::string sty = trimUtf8(l0m->getProperty("styles").toString().toStdString());
        const std::string art = trimUtf8(l0m->getProperty("artists").toString().toStdString());
        std::vector<std::string> parts = { arch, sty };
        static const std::regex kAscii2(R"([A-Za-z]{2,})");
        if (std::regex_search(art, kAscii2)) parts.push_back(art);
        if (!tailTxt.empty()) parts.push_back(tailTxt);
        hdr = "[" + dispNm + "|" + ch + "] " + joinBars(parts);
    } else if (includeL0 && !l0Desc.empty()) {
        std::vector<std::string> parts = { l0Desc };
        if (!tailTxt.empty()) parts.push_back(tailTxt);
        hdr = "[" + dispNm + "|" + ch + "] " + joinBars(parts);
    } else {
        hdr = tailTxt.empty() ? ("[" + dispNm + "|" + ch + "]") : ("[" + dispNm + "|" + ch + "] " + tailTxt);
    }

    std::string joinedKnobs;
    for (size_t i = 0; i < kparts.size(); ++i) {
        if (i > 0) joinedKnobs += "; ";
        joinedKnobs += kparts[i];
    }
    return hdr + "\n  " + joinedKnobs;
}

// ---------------------------------------------------------------------------
// GearRegistry implementation
// ---------------------------------------------------------------------------

GearRegistry::GearRegistry(const juce::File& resourcesDir, const juce::File& dllDir)
    : probePool(std::make_unique<juce::ThreadPool>(2)) {
    const auto appData = getPedaLMAppDataDir();
    userPoolJsonFile = appData.getChildFile("user_gear_pool.json");
    userCardsJsonlFile = appData.getChildFile("user_cards.jsonl");
    inspectCacheFile = appData.getChildFile("vst3_inspect_cache.json");

    resolveAssetPaths(resourcesDir, dllDir);
    loadUserPoolDisk();
    loadStaticAssets();
    detectDefaultLocalBundles();
    rebuildUnifiedIndex();
    ensureDefaultUserConfigs();
}

GearRegistry::~GearRegistry() {
    if (probePool) probePool->removeAllJobs(true, 10000);
}

void GearRegistry::resolveAssetPaths(const juce::File& resourcesDir, const juce::File& dllDir) {
    std::vector<juce::File> assetCands;
    const auto envRes = juce::SystemStats::getEnvironmentVariable("PEDALM_BUNDLE_RESOURCES", "");
    if (envRes.isNotEmpty()) assetCands.push_back(juce::File(envRes).getChildFile("local_assets"));
    if (resourcesDir.isDirectory()) {
        assetCands.push_back(resourcesDir.getChildFile("local_assets"));
        assetCands.push_back(resourcesDir);
    }
    if (dllDir.isDirectory()) {
        assetCands.push_back(dllDir.getChildFile("local_assets"));
        assetCands.push_back(dllDir.getParentDirectory().getChildFile("Resources").getChildFile("local_assets"));
        assetCands.push_back(dllDir.getParentDirectory().getParentDirectory().getChildFile("local_assets"));
        assetCands.push_back(dllDir.getParentDirectory().getParentDirectory().getParentDirectory().getChildFile("local_assets"));
    }
#ifdef PEDALM_REPO_ROOT
    assetCands.push_back(juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets"));
#endif
    for (const auto& c : assetCands) {
        if (c.getChildFile("cards").isDirectory()
            || c.getChildFile("gguf").isDirectory()) {
            assetsDir = c;
            break;
        }
    }
    if (!assetsDir.isDirectory() && !assetCands.empty())
        assetsDir = assetCands.front();

    std::vector<juce::File> probeCands;
    if (resourcesDir.isDirectory()) probeCands.push_back(resourcesDir.getChildFile("PedaLMProbeWorker.exe"));
    if (dllDir.isDirectory()) {
        probeCands.push_back(dllDir.getChildFile("PedaLMProbeWorker.exe"));
        probeCands.push_back(dllDir.getParentDirectory().getChildFile("PedaLMProbeWorker_artefacts").getChildFile("Release").getChildFile("PedaLMProbeWorker.exe"));
    }
#ifdef PEDALM_REPO_ROOT
    probeCands.push_back(juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/build/PedaLMProbeWorker_artefacts/Release/PedaLMProbeWorker.exe"));
#endif
    for (const auto& c : probeCands) {
        if (c.existsAsFile()) { probeWorkerExe = c; break; }
    }
}

void GearRegistry::loadUserPoolDisk() {
    userProfiles.clear();
    userBindings.clear();
    disabledDevices.clear();
    poolConfigs.clear();
    customCategories.clear();
    deviceCategories.clear();
    activePoolConfigName = "Default";
    inspectCache.clear();

    if (userPoolJsonFile.existsAsFile()) {
        const auto d = juce::JSON::parse(userPoolJsonFile.loadFileAsString());
        if (auto* o = d.getDynamicObject()) {
            if (auto* dis = o->getProperty("disabled_devices").getArray()) {
                for (const auto& v : *dis) disabledDevices.insert(v.toString().toStdString());
            }
            auto* ub = o->getProperty("user_bindings").getDynamicObject();
            if (!ub) ub = o->getProperty("bindings").getDynamicObject();
            if (ub) {
                for (const auto& kv : ub->getProperties())
                    userBindings[kv.name.toString().toStdString()] = kv.value;
            }
            if (o->hasProperty("active_pool_config")) {
                const auto ac = trimUtf8(o->getProperty("active_pool_config").toString().toStdString());
                if (!ac.empty()) activePoolConfigName = ac;
            }
            if (auto* pcs = o->getProperty("pool_configs").getDynamicObject()) {
                for (const auto& kv : pcs->getProperties()) {
                    const std::string cfgName = trimUtf8(kv.name.toString().toStdString());
                    if (cfgName.empty() || cfgName == "Default") continue;
                    if (auto* co = kv.value.getDynamicObject()) {
                        PoolConfig pc;
                        pc.name = cfgName;
                        pc.builtin = false;
                        if (auto* da = co->getProperty("devices").getArray()) {
                            for (const auto& dv : *da) {
                                const auto dn = trimUtf8(dv.toString().toStdString());
                                if (!dn.empty()) pc.devices.push_back(dn);
                            }
                        }
                        poolConfigs[cfgName] = std::move(pc);
                    }
                }
            }
            if (auto* cats = o->getProperty("custom_categories").getArray()) {
                for (const auto& cv : *cats) {
                    const auto cn = trimUtf8(cv.toString().toStdString());
                    if (!cn.empty() && toLowerAscii(cn) != "user"
                        && std::find(customCategories.begin(), customCategories.end(), cn) == customCategories.end())
                        customCategories.push_back(cn);
                }
            }
            if (auto* dc = o->getProperty("device_categories").getDynamicObject()) {
                for (const auto& kv : dc->getProperties()) {
                    const auto cn = trimUtf8(kv.value.toString().toStdString());
                    if (!cn.empty()) {
                        deviceCategories[kv.name.toString().toStdString()] = cn;
                        if (toLowerAscii(cn) != "user"
                            && std::find(customCategories.begin(), customCategories.end(), cn) == customCategories.end())
                            customCategories.push_back(cn);
                    }
                }
            }
        }
    }
    if (activePoolConfigName != "Default" && !poolConfigs.count(activePoolConfigName))
        activePoolConfigName = "Default";

    if (userCardsJsonlFile.existsAsFile()) {
        juce::StringArray lines;
        userCardsJsonlFile.readLines(lines);
        for (const auto& line : lines) {
            if (line.trim().isEmpty()) continue;
            const auto p = juce::JSON::parse(line);
            if (auto* po = p.getDynamicObject()) {
                const std::string nm = po->getProperty("name").toString().toStdString();
                if (!nm.empty()) userProfiles[nm] = p;
            }
        }
    }

    if (inspectCacheFile.existsAsFile()) {
        const auto c = juce::JSON::parse(inspectCacheFile.loadFileAsString());
        if (auto* co = c.getDynamicObject()) {
            for (const auto& kv : co->getProperties())
                inspectCache[kv.name.toString().toStdString()] = kv.value;
        }
    }
}

void GearRegistry::saveUserPoolDisk() const {
    auto* poolObj = new juce::DynamicObject();
    juce::Array<juce::var> disArr;
    std::vector<std::string> disSorted(disabledDevices.begin(), disabledDevices.end());
    std::sort(disSorted.begin(), disSorted.end());
    for (const auto& s : disSorted) disArr.add(juce::String::fromUTF8(s.c_str()));
    poolObj->setProperty("disabled_devices", disArr);
    poolObj->setProperty("active_pool_config", juce::String::fromUTF8(activePoolConfigName.c_str()));

    auto* pcsObj = new juce::DynamicObject();
    for (const auto& [nm, pc] : poolConfigs) {
        if (pc.builtin || nm == "Default") continue;
        auto* co = new juce::DynamicObject();
        juce::Array<juce::var> da;
        for (const auto& d : pc.devices) da.add(juce::String::fromUTF8(d.c_str()));
        co->setProperty("devices", da);
        pcsObj->setProperty(juce::Identifier(juce::String::fromUTF8(nm.c_str())), juce::var(co));
    }
    poolObj->setProperty("pool_configs", juce::var(pcsObj));

    juce::Array<juce::var> catArr;
    for (const auto& c : customCategories) catArr.add(juce::String::fromUTF8(c.c_str()));
    poolObj->setProperty("custom_categories", catArr);

    auto* dcObj = new juce::DynamicObject();
    for (const auto& [k, v] : deviceCategories)
        dcObj->setProperty(juce::Identifier(juce::String::fromUTF8(k.c_str())), juce::String::fromUTF8(v.c_str()));
    poolObj->setProperty("device_categories", juce::var(dcObj));

    auto* ubObj = new juce::DynamicObject();
    for (const auto& [k, v] : userBindings)
        ubObj->setProperty(juce::Identifier(juce::String::fromUTF8(k.c_str())), v);
    poolObj->setProperty("user_bindings", juce::var(ubObj));
    userPoolJsonFile.replaceWithText(juce::JSON::toString(juce::var(poolObj), false));

    std::vector<std::string> profKeys;
    profKeys.reserve(userProfiles.size());
    for (const auto& [k, _] : userProfiles) profKeys.push_back(k);
    std::sort(profKeys.begin(), profKeys.end());
    juce::String jsonl;
    for (const auto& k : profKeys) {
        jsonl += juce::JSON::toString(userProfiles.at(k), true) + "\n";
    }
    userCardsJsonlFile.replaceWithText(jsonl);
}

void GearRegistry::loadStaticAssets() {
    const auto lv2IdxFile = assetsDir.getChildFile("lv2_port_index_linux.json");
    if (lv2IdxFile.existsAsFile())
        lv2PortIndex = juce::JSON::parse(lv2IdxFile.loadFileAsString());

    juce::File aliasesFile = assetsDir.getChildFile("canonical_aliases.json");
#ifdef PEDALM_REPO_ROOT
    if (!aliasesFile.existsAsFile())
        aliasesFile = juce::File(PEDALM_REPO_ROOT).getChildFile("lv2_env/canonical_aliases.json");
#endif
    if (aliasesFile.existsAsFile()) {
        const auto ca = juce::JSON::parse(aliasesFile.loadFileAsString());
        if (auto* co = ca.getDynamicObject()) {
            for (const char* secKey : { "canonical_to_uri", "virtual_presets", "plugins", "aliases", "entries", "devices" }) {
                if (auto* sec = co->getProperty(secKey).getDynamicObject()) {
                    for (const auto& kv : sec->getProperties()) {
                        const std::string k = kv.name.toString().toStdString();
                        if (kv.value.isString()) {
                            const std::string v = kv.value.toString().toStdString();
                            if (v.rfind("http", 0) == 0 || v.rfind("urn:", 0) == 0) {
                                canonicalToUri[k] = v;
                                knownLv2Uris.insert(v);
                            }
                        } else if (auto* vo = kv.value.getDynamicObject()) {
                            const std::string u = vo->getProperty("uri").toString().toStdString();
                            if (!u.empty()) {
                                canonicalToUri[k] = u;
                                knownLv2Uris.insert(u);
                                if (auto* fp = vo->getProperty("fixed_params").getDynamicObject()) {
                                    std::map<std::string, double> fm;
                                    for (const auto& fk : fp->getProperties())
                                        fm[fk.name.toString().toStdString()] = static_cast<double>(fk.value);
                                    canonicalToFixedLv2[k] = std::move(fm);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Prefer latest Psycho-Card v3.3 built-in LV2+AIDA-X cards (with verified HW prototypes & display_hint), fallback to v3_2 / v3 / v25
    auto cardsLv2 = assetsDir.getChildFile("cards/v3_3/profiles_psycho.jsonl");
    if (!cardsLv2.existsAsFile()) cardsLv2 = assetsDir.getChildFile("cards/v3_2/profiles_psycho.jsonl");
    if (!cardsLv2.existsAsFile()) cardsLv2 = assetsDir.getChildFile("cards/v3/profiles_psycho.jsonl");
    if (!cardsLv2.existsAsFile()) cardsLv2 = assetsDir.getChildFile("cards/v25/profiles_psycho.jsonl");
    if (cardsLv2.existsAsFile()) {
        juce::StringArray lines;
        cardsLv2.readLines(lines);
        for (const auto& line : lines) {
            if (line.trim().isEmpty()) continue;
            auto p = juce::JSON::parse(line);
            auto* po = p.getDynamicObject();
            if (!po) continue;
            const std::string nm = po->getProperty("name").toString().toStdString();
            if (nm.empty()) continue;
            po->setProperty("format", "lv2");
            lv2Profiles[nm] = p;
            std::string uri = po->getProperty("base_uri").toString().toStdString();
            if (uri.empty()) uri = po->getProperty("uri").toString().toStdString();
            if (uri.empty()) {
                const std::string did = po->getProperty("device_id").toString().toStdString();
                if (did.rfind("http://", 0) == 0 || did.rfind("https://", 0) == 0 || did.rfind("urn:", 0) == 0) {
                    const auto ps = did.find("#preset:");
                    uri = ps != std::string::npos ? did.substr(0, ps) : did;
                }
            }
            if (!uri.empty()) {
                canonicalToUri.try_emplace(nm, uri);
                uriToCanonical.try_emplace(uri, nm);
                knownLv2Uris.insert(uri);
            }
            if (auto* fp = po->getProperty("fixed_params").getDynamicObject(); fp && !fp->getProperties().isEmpty()) {
                std::map<std::string, double> fm;
                for (const auto& fk : fp->getProperties())
                    fm[fk.name.toString().toStdString()] = static_cast<double>(fk.value);
                canonicalToFixedLv2[nm] = std::move(fm);
            }
            const std::string sp = trimUtf8(po->getProperty("lv2_state_prop").toString().toStdString());
            const std::string ap = trimUtf8(po->getProperty("lv2_asset_path").toString().toStdString());
            if (!sp.empty() && !ap.empty()) {
                canonicalToLv2Asset[nm] = { sp, ap };
            }
        }
    }

    // Load verified original hardware prototype catalog (`gear_catalog.json`)
    canonicalToMeta.clear();
    displayNameLowToCanonical.clear();
    juce::File catalogFile = assetsDir.getChildFile("gear_catalog.json");
#ifdef PEDALM_REPO_ROOT
    if (!catalogFile.existsAsFile())
        catalogFile = juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/catalog/gear_catalog.json");
#endif
    if (catalogFile.existsAsFile()) {
        const auto parsedCat = juce::JSON::parse(catalogFile.loadFileAsString());
        if (auto* co = parsedCat.getDynamicObject()) {
            if (auto* ents = co->getProperty("entries").getArray()) {
                for (const auto& ev : *ents) {
                    auto* eo = ev.getDynamicObject();
                    if (!eo) continue;
                    const std::string canon = trimUtf8(eo->getProperty("canonical").toString().toStdString());
                    if (canon.empty()) continue;
                    GearCatalogMeta meta;
                    meta.displayName = trimUtf8(eo->getProperty("display_name").toString().toStdString());
                    meta.hardwareOrigin = trimUtf8(eo->getProperty("hardware_origin").toString().toStdString());
                    meta.pack = trimUtf8(eo->getProperty("pack").toString().toStdString());
                    meta.bundle = trimUtf8(eo->getProperty("bundle").toString().toStdString());
                    if (meta.displayName.empty()) meta.displayName = canon;
                    canonicalToMeta[canon] = meta;
                    displayNameLowToCanonical[toLowerAscii(meta.displayName)] = canon;
                    const std::string uri = trimUtf8(eo->getProperty("uri").toString().toStdString());
                    if (!uri.empty()) {
                        canonicalToUri.try_emplace(canon, uri);
                        uriToCanonical.try_emplace(uri, canon);
                        knownLv2Uris.insert(uri);
                    }
                    const std::string sp = trimUtf8(eo->getProperty("lv2_state_prop").toString().toStdString());
                    const std::string ap = trimUtf8(eo->getProperty("lv2_asset_path").toString().toStdString());
                    if (!sp.empty() && !ap.empty()) {
                        canonicalToLv2Asset.try_emplace(canon, Lv2AssetSpec{ sp, ap });
                    }
                }
            }
        }
    }

    // Load bundled initial factory presets (`local_assets/factory_presets.json`, pure built-in LV2)
    factoryPresets.clear();
    juce::File fpFile = assetsDir.getChildFile("factory_presets.json");
#ifdef PEDALM_REPO_ROOT
    if (!fpFile.existsAsFile())
        fpFile = juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/catalog/factory_presets.json");
#endif
    if (fpFile.existsAsFile()) {
        const auto parsed = juce::JSON::parse(fpFile.loadFileAsString());
        if (auto* arr = parsed.getArray()) {
            for (const auto& item : *arr) {
                if (auto* io = item.getDynamicObject()) {
                    if (io->getProperty("name").toString().isNotEmpty()
                        && io->getProperty("dsl").toString().isNotEmpty())
                        factoryPresets.add(item);
                }
            }
        } else if (auto* obj = parsed.getDynamicObject()) {
            if (auto* arr2 = obj->getProperty("presets").getArray()) {
                for (const auto& item : *arr2) {
                    if (auto* io = item.getDynamicObject()) {
                        if (io->getProperty("name").toString().isNotEmpty()
                            && io->getProperty("dsl").toString().isNotEmpty())
                            factoryPresets.add(item);
                    }
                }
            }
        }
    }
    if (factoryPresets.isEmpty()) {
        for (const auto& fp : kFallbackFactoryPresets) {
            auto* o = new juce::DynamicObject();
            o->setProperty("category", fp.category);
            o->setProperty("name", fp.name);
            o->setProperty("dsl", fp.dsl);
            o->setProperty("factory", true);
            factoryPresets.add(juce::var(o));
        }
    }
}

void GearRegistry::ensureDefaultUserConfigs() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    // 1) Materialize clean user gear/AI-accessibility config in %APPDATA%\PedaLM if absent
    if (!userPoolJsonFile.existsAsFile())
        saveUserPoolDisk();

    // 2) Sync bundled factory presets into `%APPDATA%\PedaLM\presets.json` while strictly preserving
    //    every user-created preset! `getPresetsJson()` dynamically filters factory presets to currently
    //    installed LV2 bundles so switching Curated <-> Full <-> None reacts instantaneously.
    const auto pf = presetsFile();
    juce::Array<juce::var> existingUser;
    std::unordered_set<std::string> userNamesLow;
    juce::String prevRaw;
    if (pf.existsAsFile()) {
        prevRaw = pf.loadFileAsString();
        const auto parsed = juce::JSON::parse(prevRaw);
        if (auto* arr = parsed.getArray()) {
            for (const auto& v : *arr) {
                if (auto* vo = v.getDynamicObject()) {
                    const auto nm = trimUtf8(vo->getProperty("name").toString().toStdString());
                    const auto dsl = trimUtf8(vo->getProperty("dsl").toString().toStdString());
                    if (nm.empty() || dsl.empty()) continue;
                    if (static_cast<bool>(vo->getProperty("factory")))
                        continue; // refreshed cleanly from bundled factoryPresets below
                    if (userNamesLow.insert(toLowerAscii(nm)).second)
                        existingUser.add(v);
                }
            }
        }
    }

    juce::Array<juce::var> merged;
    std::unordered_set<std::string> factoryNamesLow;
    for (const auto& fv : factoryPresets) {
        auto* fo = fv.getDynamicObject();
        if (!fo) continue;
        const std::string nm = trimUtf8(fo->getProperty("name").toString().toStdString());
        const std::string dsl = trimUtf8(fo->getProperty("dsl").toString().toStdString());
        if (nm.empty() || dsl.empty()) continue;
        const std::string low = toLowerAscii(nm);
        if (userNamesLow.count(low) || !factoryNamesLow.insert(low).second) continue;
        juce::var cloned = fv.clone();
        if (auto* co = cloned.getDynamicObject())
            co->setProperty("factory", true);
        merged.add(cloned);
    }
    for (const auto& uv : existingUser)
        merged.add(uv);

    const auto nextRaw = juce::JSON::toString(juce::var(merged), false);
    if (!pf.existsAsFile() || nextRaw != prevRaw)
        pf.replaceWithText(nextRaw);
}

void GearRegistry::detectDefaultLocalBundles() {
    std::error_code ec;
    installedLv2Uris.clear();
    lv2UriToImage.clear();

    const auto appDataDir = getPedaLMAppDataDir();
    userLv2Dir = appDataDir.getChildFile("lv2");
    const auto packMarker = appDataDir.getChildFile("installed_pack.json");

    // Portable first-boot auto-seed: when running a portable RigBot.vst3 / RigBot.exe copy on a fresh PC
    // (neither `%APPDATA%\PedaLM\lv2\` nor `installed_pack.json` exists yet), automatically unpack the
    // lightweight Curated Essentials `Resources/lv2_seed/` once into `%APPDATA%\PedaLM\lv2\`!
    if (!userLv2Dir.isDirectory() && !packMarker.existsAsFile() && assetsDir.isDirectory()) {
        juce::File seedDir;
        const juce::Array<juce::File> seedCands {
            assetsDir.getParentDirectory().getChildFile("lv2_seed"),
            assetsDir.getChildFile("lv2_seed")
        };
        for (const auto& sc : seedCands) {
            if (sc.isDirectory() && !sc.findChildFiles(juce::File::findDirectories, false, "*.lv2").isEmpty()) {
                seedDir = sc;
                break;
            }
        }
        if (seedDir.isDirectory()) {
            userLv2Dir.createDirectory();
            for (const auto& bdir : seedDir.findChildFiles(juce::File::findDirectories, false, "*.lv2")) {
                bdir.copyDirectoryTo(userLv2Dir.getChildFile(bdir.getFileName()));
            }
            auto* mObj = new juce::DynamicObject();
            mObj->setProperty("pack", "curated");
            mObj->setProperty("seeded_from", "portable");
            packMarker.replaceWithText(juce::JSON::toString(juce::var(mObj), false));
        }
    }

    managedLv2Mode = userLv2Dir.isDirectory() || packMarker.existsAsFile();
    if (packMarker.existsAsFile()) {
        const auto mv = juce::JSON::parse(packMarker.loadFileAsString());
        if (auto* mo = mv.getDynamicObject()) {
            const auto pk = trimUtf8(mo->getProperty("pack").toString().toStdString());
            installedPackName = pk.empty() ? "curated" : pk;
        } else {
            installedPackName = "curated";
        }
    } else if (userLv2Dir.isDirectory()) {
        installedPackName = "custom";
    } else {
        installedPackName = "unmanaged";
    }

    std::vector<fs::path> lv2Roots;
    auto pushUniqueRoot = [&](const fs::path& p) {
        if (p.empty()) return;
        const std::string key = toLowerAscii(p.lexically_normal().u8string());
        for (const auto& ex : lv2Roots) {
            if (toLowerAscii(ex.lexically_normal().u8string()) == key) return;
        }
        lv2Roots.push_back(p);
    };

    // Read explicit user config (`%APPDATA%\PedaLM\config.json`) LV2 dirs if any
    std::vector<fs::path> cfgLv2Dirs;
    std::vector<fs::path> cfgCustomLv2Dirs;
    const auto cfgFile = appDataDir.getChildFile("config.json");
    if (cfgFile.existsAsFile()) {
        const auto cv = juce::JSON::parse(cfgFile.loadFileAsString());
        if (auto* co = cv.getDynamicObject()) {
            if (auto* arr = co->getProperty("lv2_dirs").getArray()) {
                for (const auto& item : *arr) {
                    const auto s = item.toString().trim();
                    if (s.isNotEmpty()) cfgLv2Dirs.emplace_back(s.toWideCharPointer());
                }
            }
            if (auto* arr = co->getProperty("custom_lv2_dirs").getArray()) {
                for (const auto& item : *arr) {
                    const auto s = item.toString().trim();
                    if (s.isNotEmpty()) cfgCustomLv2Dirs.emplace_back(s.toWideCharPointer());
                }
            }
        }
    }

    if (managedLv2Mode) {
        // Pluggable user LV2 directory (`%APPDATA%\PedaLM\lv2\`) is the authoritative gear shelf!
        // Dropping or removing any `.lv2` folder here automatically plugs/unplugs that gear on boot.
        if (!cfgLv2Dirs.empty()) {
            for (const auto& p : cfgLv2Dirs) pushUniqueRoot(p);
        } else if (userLv2Dir.isDirectory()) {
            pushUniqueRoot(fs::path(userLv2Dir.getFullPathName().toWideCharPointer()));
        }
        for (const auto& p : cfgCustomLv2Dirs) pushUniqueRoot(p);
    } else {
        // Raw developer fallback ONLY when neither `%APPDATA%\PedaLM\lv2\` nor `installed_pack.json` exists
        const fs::path appData(juce::SystemStats::getEnvironmentVariable("APPDATA", "").toWideCharPointer());
        const fs::path localData(juce::SystemStats::getEnvironmentVariable("LOCALAPPDATA", "").toWideCharPointer());
        if (assetsDir.isDirectory()) {
            auto bundled1 = assetsDir.getParentDirectory().getChildFile("lv2");
            if (bundled1.isDirectory())
                pushUniqueRoot(fs::path(bundled1.getFullPathName().toWideCharPointer()));
            auto bundled2 = assetsDir.getChildFile("lv2");
            if (bundled2.isDirectory())
                pushUniqueRoot(fs::path(bundled2.getFullPathName().toWideCharPointer()));
        }
        pushUniqueRoot(appData / "LV2");
        pushUniqueRoot(localData / "MOD Desktop" / "app" / "plugins");
        pushUniqueRoot(fs::path(L"C:\\Program Files\\Common Files\\LV2"));
        for (const auto& p : cfgLv2Dirs) pushUniqueRoot(p);
        for (const auto& p : cfgCustomLv2Dirs) pushUniqueRoot(p);
    }
    static const std::regex kUriRe(R"(<((?:https?://|urn:)[^>]+)>)");
    static const std::regex kSsRe(R"(modgui:screenshot\s+<([^>]+)>)");
    static const std::regex kThRe(R"(modgui:thumbnail\s+<([^>]+)>)");

    for (const auto& root : lv2Roots) {
        if (!fs::is_directory(root, ec)) continue;
        for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            if (toLowerAscii(it->path().filename().u8string()) != "manifest.ttl") continue;
            const fs::path bdir = it->path().parent_path();
            juce::File mf(juce::String::fromUTF8(it->path().u8string().c_str()));
            std::string ttlBlob = mf.loadFileAsString().toStdString();
            std::string modguiBlob;
            for (const auto& xf : fs::directory_iterator(bdir, fs::directory_options::skip_permission_denied, ec)) {
                if (!xf.is_regular_file(ec)) continue;
                const std::string xfn = toLowerAscii(xf.path().filename().u8string());
                if (xfn != "manifest.ttl" && xfn.size() > 4 && xfn.substr(xfn.size() - 4) == ".ttl") {
                    juce::File tf(juce::String::fromUTF8(xf.path().u8string().c_str()));
                    const std::string content = tf.loadFileAsString().toStdString();
                    ttlBlob += "\n" + content;
                    if (xfn.find("modgui") != std::string::npos)
                        modguiBlob += "\n" + content;
                }
            }
            ec.clear();
            std::vector<std::string> uris;
            std::unordered_set<std::string> localSeen;
            for (auto m = std::sregex_iterator(ttlBlob.begin(), ttlBlob.end(), kUriRe); m != std::sregex_iterator(); ++m) {
                const std::string u = (*m)[1].str();
                if ((knownLv2Uris.count(u) || uriToCanonical.count(u)) && localSeen.insert(u).second) {
                    installedLv2Uris.insert(u);
                    uris.push_back(u);
                }
            }
            const fs::path mgDir = bdir / "modgui";
            if (!uris.empty() && fs::is_directory(mgDir, ec)) {
                std::vector<fs::path> hiResSs, ssPngs, thPngs;
                for (const auto& pf : fs::directory_iterator(mgDir, fs::directory_options::skip_permission_denied, ec)) {
                    if (!pf.is_regular_file(ec)) continue;
                    const std::string pfn = toLowerAscii(pf.path().filename().u8string());
                    if (pfn.size() > 4 && pfn.substr(pfn.size() - 4) == ".png") {
                        if (pfn.size() > 7 && pfn.substr(pfn.size() - 7) == "_ss.png")
                            hiResSs.push_back(pf.path());
                        else if (pfn.find("screenshot") != std::string::npos && pfn.find("thumb") == std::string::npos)
                            ssPngs.push_back(pf.path());
                        else if (pfn.find("thumb") != std::string::npos || (pfn.size() > 7 && pfn.substr(pfn.size() - 7) == "_tn.png"))
                            thPngs.push_back(pf.path());
                    }
                }
                std::sort(hiResSs.begin(), hiResSs.end());
                std::sort(ssPngs.begin(), ssPngs.end());
                std::sort(thPngs.begin(), thPngs.end());
                const auto& pngs = !ssPngs.empty() ? ssPngs : thPngs;

                for (const auto& u : uris) {
                    if (lv2UriToImage.count(u)) continue;
                    std::string foundImg;
                    // Prefer upgraded high-res photorealistic `*_ss.png` (e.g. Rickenbacker Supersonic tweed amp head,
                    // BK 911 Tube Driver cream pedal, TimRay pedal) over legacy 179px strip screenshots!
                    if (uris.size() == 1 && hiResSs.size() == 1) {
                        foundImg = hiResSs[0].u8string();
                    }
                    // Prefer classic olive-green Big Muff artwork when both screenshots exist in mod-bigmuff.lv2
                    if (foundImg.empty()) {
                        for (const auto& p : ssPngs) {
                            if (toLowerAscii(p.filename().u8string()) == "screenshot-big-muff.png") {
                                foundImg = p.u8string();
                                break;
                            }
                        }
                    }
                    if (foundImg.empty()) {
                        // Search modgui.ttl first, then ALL occurrences of `<uri>` in ttlBlob
                        // (manifest.ttl appears first and lacks modgui:screenshot, which broke multi-plugin bundles!)
                        const std::string needle = "<" + u + ">";
                        auto tryBlob = [&](const std::string& blob) -> bool {
                            size_t pos = 0;
                            while ((pos = blob.find(needle, pos)) != std::string::npos) {
                                // Stop at next top-level `<http` stanza or 2400 chars so we never bleed into a neighbor plugin!
                                size_t endPos = std::min(blob.size(), pos + 2400);
                                auto nextSubj = blob.find("\n<", pos + needle.size());
                                if (nextSubj != std::string::npos && nextSubj < endPos)
                                    endPos = nextSubj;
                                const std::string seg = blob.substr(pos, endPos - pos);
                                std::smatch sm;
                                if (std::regex_search(seg, sm, kSsRe) || std::regex_search(seg, sm, kThRe)) {
                                    std::error_code cec;
                                    const fs::path cand = fs::weakly_canonical(bdir / sm[1].str(), cec);
                                    if (!cec && fs::is_regular_file(cand, cec)) {
                                        foundImg = cand.u8string();
                                        return true;
                                    }
                                }
                                pos += needle.size();
                            }
                            return false;
                        };
                        if (modguiBlob.empty() || !tryBlob(modguiBlob))
                            tryBlob(ttlBlob);
                    }
                    if (foundImg.empty() && !pngs.empty()) {
                        if (pngs.size() == 1) {
                            foundImg = pngs[0].u8string();
                        } else {
                            auto slash = u.rfind('/');
                            auto hash = u.rfind('#');
                            auto pos = std::max(slash == std::string::npos ? 0 : slash + 1,
                                                hash == std::string::npos ? 0 : hash + 1);
                            std::string slug;
                            for (char c : toLowerAscii(u.substr(pos)))
                                if (std::isalnum(static_cast<unsigned char>(c))) slug.push_back(c);
                            foundImg = pngs[0].u8string();
                            for (const auto& p : pngs) {
                                std::string st;
                                for (char c : toLowerAscii(p.stem().u8string()))
                                    if (std::isalnum(static_cast<unsigned char>(c))) st.push_back(c);
                                if (!slug.empty() && st.find(slug) != std::string::npos) {
                                    foundImg = p.u8string();
                                    break;
                                }
                            }
                        }
                    }
                    if (!foundImg.empty())
                        lv2UriToImage[u] = foundImg;
                }
            }
        }
    }
}

juce::File GearRegistry::resolveLv2AssetFile(const std::string& canonicalName) const {
    auto it = canonicalToLv2Asset.find(canonicalName);
    if (it == canonicalToLv2Asset.end() || it->second.relPath.empty())
        return {};
    const auto rel = juce::String::fromUTF8(it->second.relPath.c_str());
    if (juce::File::isAbsolutePath(rel)) {
        juce::File af(rel);
        if (af.existsAsFile()) return af;
    }
    if (assetsDir.isDirectory()) {
        auto f1 = assetsDir.getChildFile(rel);
        if (f1.existsAsFile()) return f1;
        auto f2 = assetsDir.getParentDirectory().getChildFile("local_assets").getChildFile(rel);
        if (f2.existsAsFile()) return f2;
    }
#ifdef PEDALM_REPO_ROOT
    {
        auto f3 = juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile(rel);
        if (f3.existsAsFile()) return f3;
    }
#endif
    return {};
}

juce::File GearRegistry::resolveGearArtFile(const std::string& canonicalName) const {
    if (canonicalName.empty())
        return {};
    const auto rel = juce::String("gear_art/") + juce::String::fromUTF8(canonicalName.c_str()) + ".png";
    if (assetsDir.isDirectory()) {
        auto f1 = assetsDir.getChildFile(rel);
        if (f1.existsAsFile()) return f1;
        auto f2 = assetsDir.getParentDirectory().getChildFile("local_assets").getChildFile(rel);
        if (f2.existsAsFile()) return f2;
    }
#ifdef PEDALM_REPO_ROOT
    {
        auto f3 = juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets").getChildFile(rel);
        if (f3.existsAsFile()) return f3;
    }
#endif
    return {};
}

std::string GearRegistry::resolveGearImagePath(const std::string& canonicalName, const std::string& lv2Uri, bool isAssetBacked) const {
    if (const auto customArt = resolveGearArtFile(canonicalName); customArt.existsAsFile())
        return customArt.getFullPathName().toStdString();
    if (!isAssetBacked) {
        if (auto itImg = lv2UriToImage.find(lv2Uri); itImg != lv2UriToImage.end())
            return itImg->second;
    }
    return {};
}

void GearRegistry::rebuildUnifiedIndex() {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    allProfiles.clear();
    nameToKind.clear();
    lastPoolByMode.clear();

    // 1) User-imported & sliced VST3 modules (always available in user's manual gear library;
    //    AI accessibility is governed separately by activePoolConfigName!)
    for (const auto& [nm, prof] : userProfiles) {
        if (!userBindings.count(nm)) continue;
        allProfiles[nm] = prof;
        nameToKind[nm] = "user_vst3_slice";
    }

    // 2) Built-in MOD Desktop LV2 plugins (including asset-backed AIDA-X / NAM classic amps; zero NDSP prior!)
    for (const auto& [nm, prof] : lv2Profiles) {
        if (allProfiles.count(nm)) continue;
        auto itU = canonicalToUri.find(nm);
        if (itU != canonicalToUri.end() && installedLv2Uris.count(itU->second)) {
            if (canonicalToLv2Asset.count(nm) && !resolveLv2AssetFile(nm).existsAsFile())
                continue;
            allProfiles[nm] = prof;
            nameToKind[nm] = "lv2";
        }
    }
}

juce::var GearRegistry::updateInventory(const juce::var& invPayload) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    auto* inv = invPayload.getDynamicObject();
    if (!inv) return inventorySummary();

    if (auto* vst3List = inv->getProperty("vst3").getArray(); vst3List && !vst3List->isEmpty()) {
        scannedVst3Items = *vst3List;
        // Zero NDSP prior & zero un-imported generic VST3 clutter:
        // scanned DAW VST3s are exposed in Gear Settings -> Add new gear for explicit user import!
        genericVst3Devices.clear();
        genericVst3Profiles.clear();
    }

    // Refresh live LV2 bundles from `%APPDATA%\PedaLM\lv2\` (+ explicit custom LV2 dirs)
    detectDefaultLocalBundles();

    if (auto* lv2List = inv->getProperty("lv2").getArray()) {
        scannedLv2Items = *lv2List;
        // In unmanaged raw dev mode ONLY, union host-scanned LV2 URIs;
        // in managed pluggable mode (`%APPDATA%\PedaLM\lv2\`), disk scan is 100% authoritative!
        if (!managedLv2Mode) {
            for (const auto& itemVar : *lv2List) {
                if (auto* item = itemVar.getDynamicObject()) {
                    std::string uri = trimUtf8(item->getProperty("uri").toString().toStdString());
                    if (uri.empty()) uri = trimUtf8(item->getProperty("identifier").toString().toStdString());
                    if (!uri.empty()) installedLv2Uris.insert(uri);
                }
            }
        }
    }

    rebuildUnifiedIndex();
    return inventorySummary();
}

juce::var GearRegistry::inventorySummary() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    int nNdsp = 0, nLv2 = 0, nUser = 0, nGen = 0;
    std::vector<std::string> userNames, genNames;
    for (const auto& [nm, kind] : nameToKind) {
        if (kind == "ndsp") ++nNdsp;
        else if (kind == "lv2") ++nLv2;
        else if (kind == "user_vst3_slice") { ++nUser; userNames.push_back(nm); }
        else if (kind == "generic_vst3") ++nGen;
    }
    for (const auto& [gn, _] : genericVst3Devices) genNames.push_back(gn);
    std::sort(userNames.begin(), userNames.end());
    std::sort(genNames.begin(), genNames.end());

    juce::Array<juce::var> suitesArr, userArr, genArr;
    for (const auto& s : userNames) userArr.add(juce::String::fromUTF8(s.c_str()));
    for (const auto& s : genNames) genArr.add(juce::String::fromUTF8(s.c_str()));

    auto* o = new juce::DynamicObject();
    o->setProperty("ndsp_suites", suitesArr);
    o->setProperty("ndsp_slices", nNdsp);
    o->setProperty("lv2_installed_total_uris", static_cast<int>(installedLv2Uris.size()));
    o->setProperty("lv2_pedalm_matched", nLv2);
    o->setProperty("user_sliced_count", nUser);
    o->setProperty("user_sliced_names", userArr);
    o->setProperty("generic_vst3_count", nGen + nUser);
    o->setProperty("generic_vst3_names", genArr);
    o->setProperty("disabled_count", static_cast<int>(disabledDevices.size()));
    o->setProperty("total_orchestratable", static_cast<int>(allProfiles.size()));
    o->setProperty("installed_pack", juce::String::fromUTF8(installedPackName.c_str()));
    o->setProperty("user_lv2_dir", userLv2Dir.getFullPathName());
    return juce::var(o);
}

juce::var GearRegistry::getCatalog(const std::string& poolMode) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    std::vector<std::string> keys;
    keys.reserve(allProfiles.size());
    for (const auto& [k, _] : allProfiles) keys.push_back(k);
    std::sort(keys.begin(), keys.end());

    juce::Array<juce::var> items;
    for (const auto& nm : keys) {
        const auto& kind = nameToKind.at(nm);
        if (poolMode == "ndsp" && kind != "ndsp") continue;
        if (poolMode == "lv2" && kind != "lv2") continue;
        auto* po = allProfiles.at(nm).getDynamicObject();
        std::string desc = po ? po->getProperty("l0_desc").toString().toStdString() : std::string();
        if (desc.empty() && po) {
            if (auto* l0m = po->getProperty("l0_meta").getDynamicObject())
                desc = l0m->getProperty("archetype").toString().toStdString();
        }
        auto* it = new juce::DynamicObject();
        it->setProperty("name", juce::String::fromUTF8(nm.c_str()));
        it->setProperty("display_name", juce::String::fromUTF8(getDisplayName(nm).c_str()));
        it->setProperty("hardware_model", juce::String::fromUTF8(getHardwareOrigin(nm).c_str()));
        it->setProperty("pack", juce::String::fromUTF8(getPackName(nm).c_str()));
        it->setProperty("kind", juce::String(kind));
        it->setProperty("slot", po ? po->getProperty("slot") : juce::var(""));
        it->setProperty("desc", juce::String::fromUTF8(desc.c_str()));
        it->setProperty("bundle", (kind == "ndsp" && po) ? po->getProperty("ndsp_bundle") : juce::var(""));
        auto itU = canonicalToUri.find(nm);
        it->setProperty("uri", (kind == "lv2" && itU != canonicalToUri.end()) ? juce::var(juce::String::fromUTF8(itU->second.c_str())) : juce::var(""));
        items.add(juce::var(it));
    }

    auto* root = new juce::DynamicObject();
    root->setProperty("ok", true);
    root->setProperty("count", items.size());
    root->setProperty("items", items);
    return juce::var(root);
}

std::string GearRegistry::getDisplayName(const std::string& canonical) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    auto it = canonicalToMeta.find(canonical);
    if (it != canonicalToMeta.end() && !it->second.displayName.empty())
        return it->second.displayName;
    return canonical;
}

std::string GearRegistry::getHardwareOrigin(const std::string& canonical) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    auto it = canonicalToMeta.find(canonical);
    if (it != canonicalToMeta.end() && !it->second.hardwareOrigin.empty())
        return it->second.hardwareOrigin;
    auto itP = allProfiles.find(canonical);
    if (itP != allProfiles.end()) {
        if (auto* po = itP->second.getDynamicObject()) {
            if (auto* l0m = po->getProperty("l0_meta").getDynamicObject()) {
                const auto a = trimUtf8(l0m->getProperty("archetype").toString().toStdString());
                if (!a.empty()) return a;
            }
        }
    }
    return canonical;
}

std::string GearRegistry::getPackName(const std::string& canonical) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    auto it = canonicalToMeta.find(canonical);
    if (it != canonicalToMeta.end()) return it->second.pack;
    return {};
}

std::string GearRegistry::getInstalledPackName() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    return installedPackName;
}

juce::File GearRegistry::getUserLv2Dir() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    return userLv2Dir;
}

std::string GearRegistry::resolveCanonicalName(const std::string& rawName) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    const std::string nm = trimUtf8(rawName);
    if (allProfiles.count(nm)) return nm;
    const std::string low = toLowerAscii(nm);
    for (const auto& [k, _] : allProfiles) {
        if (toLowerAscii(k) == low) return k;
    }
    auto itDisp = displayNameLowToCanonical.find(low);
    if (itDisp != displayNameLowToCanonical.end() && allProfiles.count(itDisp->second))
        return itDisp->second;
    return {};
}

std::string GearRegistry::getActivePoolConfigName() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    return activePoolConfigName;
}

bool GearRegistry::isDeviceInActivePool(const std::string& name) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    if (!allProfiles.count(name)) return false;
    if (activePoolConfigName == "Default")
        return disabledDevices.count(name) == 0;
    auto it = poolConfigs.find(activePoolConfigName);
    if (it == poolConfigs.end())
        return disabledDevices.count(name) == 0;
    return std::find(it->second.devices.begin(), it->second.devices.end(), name) != it->second.devices.end();
}

std::vector<std::string> GearRegistry::getActivePoolDeviceNames(const std::vector<std::string>& mustInclude,
                                                                int maxDevices) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    std::vector<std::string> out;
    std::unordered_set<std::string> seen;

    // 1) Always preserve devices already on the board during multi-turn surgical edits
    for (const auto& m : mustInclude) {
        const std::string r = resolveCanonicalName(m);
        if (!r.empty() && allProfiles.count(r) && seen.insert(r).second)
            out.push_back(r);
    }

    // 2) Full deterministic list of every device enabled in the active AI Accessibility Pool Config
    std::vector<std::string> enabled;
    enabled.reserve(allProfiles.size());
    for (const auto& [nm, _] : allProfiles) {
        if (isDeviceInActivePool(nm))
            enabled.push_back(nm);
    }
    std::sort(enabled.begin(), enabled.end());
    for (const auto& nm : enabled) {
        if (static_cast<int>(out.size()) >= maxDevices) break;
        if (seen.insert(nm).second)
            out.push_back(nm);
    }
    std::sort(out.begin(), out.end());
    return out;
}

juce::var GearRegistry::selectPoolConfig(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    const std::string clean = trimUtf8(name);
    if (clean == "Default" || poolConfigs.count(clean)) {
        activePoolConfigName = clean;
        saveUserPoolDisk();
    }
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", true);
    o->setProperty("active_pool_config", juce::String::fromUTF8(activePoolConfigName.c_str()));
    o->setProperty("kv_cache_needs_refresh", true);
    return juce::var(o);
}

juce::var GearRegistry::savePoolConfig(const std::string& name, const std::vector<std::string>& devices, bool makeActive) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    const std::string clean = trimUtf8(name);
    if (clean.empty()) {
        auto* e = new juce::DynamicObject();
        e->setProperty("ok", false);
        e->setProperty("detail", "Empty config name");
        return juce::var(e);
    }

    std::unordered_set<std::string> devSet;
    std::vector<std::string> cleanDevs;
    for (const auto& d : devices) {
        if (allProfiles.count(d) && devSet.insert(d).second)
            cleanDevs.push_back(d);
    }
    std::sort(cleanDevs.begin(), cleanDevs.end());

    if (clean == "Default") {
        // Store exclusions from allProfiles into disabledDevices
        disabledDevices.clear();
        for (const auto& [nm, _] : allProfiles) {
            if (!devSet.count(nm))
                disabledDevices.insert(nm);
        }
        if (makeActive) activePoolConfigName = "Default";
    } else {
        PoolConfig pc;
        pc.name = clean;
        pc.builtin = false;
        pc.devices = cleanDevs;
        poolConfigs[clean] = std::move(pc);
        if (makeActive) activePoolConfigName = clean;
    }
    saveUserPoolDisk();

    auto* o = new juce::DynamicObject();
    o->setProperty("ok", true);
    o->setProperty("name", juce::String::fromUTF8(clean.c_str()));
    o->setProperty("active_pool_config", juce::String::fromUTF8(activePoolConfigName.c_str()));
    o->setProperty("count", static_cast<int>(cleanDevs.size()));
    o->setProperty("kv_cache_needs_refresh", true);
    return juce::var(o);
}

juce::var GearRegistry::deletePoolConfig(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    const std::string clean = trimUtf8(name);
    bool removed = false;
    if (clean != "Default") {
        removed = (poolConfigs.erase(clean) > 0);
        if (activePoolConfigName == clean)
            activePoolConfigName = "Default";
        if (removed) saveUserPoolDisk();
    }
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", true);
    o->setProperty("removed", removed);
    o->setProperty("active_pool_config", juce::String::fromUTF8(activePoolConfigName.c_str()));
    return juce::var(o);
}

juce::var GearRegistry::addCustomCategory(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    const std::string clean = trimUtf8(name);
    if (!clean.empty() && toLowerAscii(clean) != "user") {
        bool exists = false;
        for (const auto& c : customCategories)
            if (toLowerAscii(c) == toLowerAscii(clean)) { exists = true; break; }
        if (!exists) {
            customCategories.push_back(clean);
            saveUserPoolDisk();
        }
    }
    juce::Array<juce::var> cats;
    cats.add("User");
    for (const auto& c : customCategories) cats.add(juce::String::fromUTF8(c.c_str()));
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", true);
    o->setProperty("custom_categories", cats);
    return juce::var(o);
}

juce::var GearRegistry::setDeviceCategory(const std::string& deviceName, const std::string& category) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    const std::string cleanDev = trimUtf8(deviceName);
    const std::string cleanCat = trimUtf8(category).empty() ? std::string("User") : trimUtf8(category);
    if (!cleanDev.empty()) {
        deviceCategories[cleanDev] = cleanCat;
        if (toLowerAscii(cleanCat) != "user") {
            bool exists = false;
            for (const auto& c : customCategories)
                if (toLowerAscii(c) == toLowerAscii(cleanCat)) { exists = true; break; }
            if (!exists) customCategories.push_back(cleanCat);
        }
        saveUserPoolDisk();
    }
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", true);
    o->setProperty("name", juce::String::fromUTF8(cleanDev.c_str()));
    o->setProperty("category", juce::String::fromUTF8(cleanCat.c_str()));
    return juce::var(o);
}

std::vector<std::string> GearRegistry::getAllLv2NamesSorted() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    std::vector<std::string> out;
    out.reserve(lv2Profiles.size());
    for (const auto& [k, _] : lv2Profiles) out.push_back(k);
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<std::string> GearRegistry::selectActivePool(const std::string& query,
                                                        const std::string& poolMode,
                                                        const std::vector<std::string>& mustInclude,
                                                        int maxDevices) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    std::vector<std::string> cands;
    for (const auto& [nm, kind] : nameToKind) {
        if (poolMode == "ndsp" && kind != "ndsp" && kind != "user_vst3_slice") continue;
        if (poolMode == "lv2" && kind != "lv2") continue;
        if (poolMode == "vst3" && kind != "ndsp" && kind != "user_vst3_slice" && kind != "generic_vst3") continue;
        if (poolMode == "user" && kind != "user_vst3_slice" && kind != "ndsp" && kind != "lv2") continue;
        cands.push_back(nm);
    }
    if (cands.empty()) {
        for (const auto& [nm, _] : allProfiles) cands.push_back(nm);
    }
    if (static_cast<int>(cands.size()) <= maxDevices) {
        std::sort(cands.begin(), cands.end());
        return cands;
    }

    std::vector<std::string> chosen;
    std::unordered_set<std::string> chosenSet;
    auto add = [&](const std::string& nm) {
        if (allProfiles.count(nm) && chosenSet.insert(nm).second)
            chosen.push_back(nm);
    };

    for (const auto& m : mustInclude) {
        const std::string r = resolveCanonicalName(m);
        if (!r.empty()) add(r);
    }

    if (poolMode == "hybrid" || poolMode == "vst3" || poolMode == "user" || poolMode == "ndsp") {
        std::vector<std::string> userDevs;
        for (const auto& nm : cands)
            if (nameToKind.at(nm) == "user_vst3_slice") userDevs.push_back(nm);
        std::sort(userDevs.begin(), userDevs.end());
        const size_t limitU = static_cast<size_t>(poolMode == "user" ? maxDevices : std::min(12, maxDevices / 3));
        for (size_t i = 0; i < std::min(limitU, userDevs.size()); ++i) add(userDevs[i]);
    }

    const std::string qLow = toLowerAscii(query);
    std::vector<std::string> qTokens;
    {
        static const std::regex kAscRe(R"([a-z0-9]{2,})");
        for (auto it = std::sregex_iterator(qLow.begin(), qLow.end(), kAscRe); it != std::sregex_iterator(); ++it)
            qTokens.push_back(it->str());
    }
    const bool isMetal = containsAnyUtf8(qLow, { "metal", "djent", "重金属", "金属", "高增益", "闷音", "chug", "5150", "6505", "soldano", "slo", "mesa", "rectifier", "mark", "jp2c", "jvm", "jcm900" });
    const bool isClean = containsAnyUtf8(qLow, { "clean", "清音", "爵士", "jazz", "放克", "funk", "fender", "dumble", "twin", "princeton", "deluxe", "polytone", "hiwatt", "strat", "neo-soul" });
    const bool isBlues = containsAnyUtf8(qLow, { "blues", "布鲁斯", "微破", "过载", "klon", "人马", "ts", "crunch", "vintage", "复古", "英式", "英伦", "marshall", "plexi", "jmp", "jcm", "vox", "ac30", "ac15", "matchless", "orange", "champ", "friedman", "brit" });
    const bool isAmbient = containsAnyUtf8(qLow, { "ambient", "氛围", "后摇", "迷幻", "shimmer", "延迟", "delay", "混响", "reverb", "合唱", "chorus" });
    const bool isBass = containsAnyUtf8(qLow, { "bass", "贝斯", "darkglass", "ampeg", "svt", "gk700", "slap" });

    std::unordered_map<std::string, double> scoreCache;
    auto score = [&](const std::string& nm) -> double {
        auto itC = scoreCache.find(nm);
        if (itC != scoreCache.end()) return itC->second;
        const auto& prof = allProfiles.at(nm);
        auto* po = prof.getDynamicObject();
        const auto& kind = nameToKind.at(nm);
        std::string blob = nm + " ";
        if (po) {
            blob += po->getProperty("l0_desc").toString().toStdString() + " ";
            if (auto* l0m = po->getProperty("l0_meta").getDynamicObject()) {
                blob += l0m->getProperty("archetype").toString().toStdString() + " ";
                blob += l0m->getProperty("styles").toString().toStdString() + " ";
                blob += l0m->getProperty("artists").toString().toStdString() + " ";
            }
            blob += po->getProperty("l1_audio_prose").toString().toStdString() + " ";
            blob += po->getProperty("fx_subgroup").toString().toStdString();
        }
        const std::string blobLow = toLowerAscii(blob);
        const std::string nmLow = toLowerAscii(nm);
        double sc = 0.0;
        for (const auto& tok : qTokens) {
            if (blobLow.find(tok) != std::string::npos)
                sc += (nmLow.find(tok) != std::string::npos) ? 3.0 : 1.5;
        }
        const double thd = getProfileThd(prof);
        const std::string sl = po ? po->getProperty("slot").toString().toStdString() : std::string();
        if (isMetal && (sl == "amp" || sl == "drive") && thd >= 20.0) sc += 2.5;
        if (isClean && sl == "amp" && thd < 10.0) sc += 2.5;
        if (isBlues && (sl == "amp" || sl == "drive") && thd >= 3.0 && thd <= 35.0) sc += 2.0;
        if (isAmbient && (sl == "delay" || sl == "reverb" || sl == "mod_pitch")) sc += 1.5;
        if (!isBass && kBassExclusive.count(nm)) sc -= 10.0;
        if (poolMode == "hybrid" && kind == "lv2") sc += 0.35;
        scoreCache[nm] = sc;
        return sc;
    };

    std::unordered_map<std::string, std::vector<std::string>> bySlot;
    for (const auto& nm : cands) {
        auto* po = allProfiles.at(nm).getDynamicObject();
        std::string sl = po ? po->getProperty("slot").toString().toStdString() : "mod_pitch";
        if (sl.empty()) sl = "mod_pitch";
        bySlot[sl].push_back(nm);
    }
    for (auto& [sl, vec] : bySlot) {
        std::sort(vec.begin(), vec.end(), [&](const std::string& a, const std::string& b) {
            const double sa = score(a), sb = score(b);
            if (sa != sb) return sa > sb;
            return a < b;
        });
    }

    static const std::unordered_map<std::string, int> kQuotas = {
        { "amp", 8 }, { "cab", 6 }, { "drive", 6 }, { "comp", 3 }, { "gate", 2 },
        { "eq_filter", 3 }, { "mod_pitch", 4 }, { "delay", 3 }, { "reverb", 4 },
    };

    for (const auto& sl : kSlotOrder) {
        auto itS = bySlot.find(sl);
        if (itS == bySlot.end() || itS->second.empty()) continue;
        const auto& pool = itS->second;
        const int q = kQuotas.count(sl) ? kQuotas.at(sl) : 2;
        if (poolMode == "hybrid") {
            std::vector<std::string> lv2P, ndspP, genP;
            for (const auto& n : pool) {
                const auto& k = nameToKind.at(n);
                if (k == "lv2") lv2P.push_back(n);
                else if (k == "ndsp") ndspP.push_back(n);
                else if (k == "generic_vst3") genP.push_back(n);
            }
            int takeNdsp = !ndspP.empty() ? (q + 1) / 2 : 0;
            int takeLv2 = !lv2P.empty() ? (q - takeNdsp) : 0;
            if (lv2P.empty()) takeNdsp = q;
            for (int i = 0; i < std::min<int>(takeNdsp, static_cast<int>(ndspP.size())); ++i) add(ndspP[static_cast<size_t>(i)]);
            for (int i = 0; i < std::min<int>(takeLv2, static_cast<int>(lv2P.size())); ++i) add(lv2P[static_cast<size_t>(i)]);
            if (!genP.empty()) add(genP[0]);
            for (const auto& n : pool) {
                int curSlotCnt = 0;
                for (const auto& x : chosen) {
                    auto* xo = allProfiles.at(x).getDynamicObject();
                    if (xo && xo->getProperty("slot").toString().toStdString() == sl) ++curSlotCnt;
                }
                if (curSlotCnt >= q) break;
                add(n);
            }
        } else {
            for (int i = 0; i < std::min<int>(q, static_cast<int>(pool.size())); ++i) add(pool[static_cast<size_t>(i)]);
        }
    }

    std::vector<std::string> rest;
    for (const auto& n : cands) if (!chosenSet.count(n)) rest.push_back(n);
    std::sort(rest.begin(), rest.end(), [&](const std::string& a, const std::string& b) {
        const double sa = score(a), sb = score(b);
        if (sa != sb) return sa > sb;
        return a < b;
    });
    for (const auto& n : rest) {
        if (static_cast<int>(chosen.size()) >= maxDevices) break;
        add(n);
    }
    if (static_cast<int>(chosen.size()) > maxDevices)
        chosen.resize(static_cast<size_t>(maxDevices));
    return chosen;
}

void GearRegistry::setLastPool(const std::string& poolMode, const std::vector<std::string>& names) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    lastPoolByMode[poolMode] = names;
}

std::vector<std::string> GearRegistry::getLastOrSelectPool(const std::string& query,
                                                           const std::string& poolMode,
                                                           const std::vector<std::string>& mustInclude,
                                                           int maxDevices) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    if (poolMode == "lv2") {
        auto allLv2 = getAllLv2NamesSorted();
        lastPoolByMode[poolMode] = allLv2;
        return allLv2;
    }

    auto allMustPresent = [&](const std::vector<std::string>& pool) {
        std::unordered_set<std::string> s(pool.begin(), pool.end());
        for (const auto& m : mustInclude) {
            const std::string r = resolveCanonicalName(m);
            if (!r.empty() && !s.count(r)) return false;
        }
        return true;
    };

    auto itPrev = lastPoolByMode.find(poolMode);
    if (itPrev != lastPoolByMode.end() && !itPrev->second.empty() && allMustPresent(itPrev->second))
        return itPrev->second;

    if (poolMode == "hybrid") {
        std::vector<std::string> saved;
        for (const auto& n : loadSavedUserPoolNames())
            if (allProfiles.count(n)) saved.push_back(n);
        if (!saved.empty() && allMustPresent(saved)) {
            lastPoolByMode[poolMode] = saved;
            return saved;
        }
    }

    auto selected = selectActivePool(query, poolMode, mustInclude, std::clamp(maxDevices, 16, 48));
    lastPoolByMode[poolMode] = selected;
    return selected;
}

std::pair<std::string, std::map<std::string, std::vector<std::string>>> GearRegistry::buildPromptAndParams(
    const std::vector<std::string>& activeNames, int maxK) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);

    std::unordered_map<std::string, std::vector<std::string>> bySlot;
    for (const auto& nm : activeNames) {
        auto itP = allProfiles.find(nm);
        if (itP == allProfiles.end()) {
            // For LV2 default-121 bake even if some LV2 not installed
            auto itL = lv2Profiles.find(nm);
            if (itL != lv2Profiles.end()) {
                auto* po = itL->second.getDynamicObject();
                bySlot[po->getProperty("slot").toString().toStdString()].push_back(nm);
            }
            continue;
        }
        auto* po = itP->second.getDynamicObject();
        bySlot[po->getProperty("slot").toString().toStdString()].push_back(nm);
    }
    for (auto& [sl, vec] : bySlot) std::sort(vec.begin(), vec.end());

    auto getProf = [&](const std::string& nm) -> const juce::var& {
        auto it = allProfiles.find(nm);
        if (it != allProfiles.end()) return it->second;
        return lv2Profiles.at(nm);
    };

    auto getPsychoVecVal = [](const juce::var& p, const char* ax) -> double {
        if (auto* po = p.getDynamicObject()) {
            if (auto* pv3 = po->getProperty("psycho_v3").getDynamicObject()) {
                if (auto* vec = pv3->getProperty("vec").getDynamicObject()) {
                    if (vec->hasProperty(ax))
                        return static_cast<double>(vec->getProperty(ax));
                }
            }
        }
        return 0.0;
    };

    // Exact C++ port of `sort_slot_by_dominant_physical_axis` (audiocommons_psycho_v3.py / dense_catalog_v13.py)
    auto sortSlotByDominantAxis = [&](std::vector<std::string> nms) -> std::vector<std::string> {
        if (nms.size() <= 1) return nms;
        static const std::array<std::pair<const char*, double>, 8> kNormScales = {{
            { "sat", 1.8 }, { "space", 1.2 }, { "width", 0.30 }, { "comp", 2.0 },
            { "bright", 14.0 }, { "depth", 12.0 }, { "warm", 12.0 }, { "hard", 12.0 },
        }};
        const char* bestAx = "bright";
        double bestVar = -1.0;
        for (const auto& [ax, sc] : kNormScales) {
            double mean = 0.0;
            std::vector<double> vals;
            vals.reserve(nms.size());
            for (const auto& n : nms) {
                const double v = getPsychoVecVal(getProf(n), ax) / sc;
                vals.push_back(v);
                mean += v;
            }
            mean /= static_cast<double>(vals.size());
            double var = 0.0;
            for (double v : vals) { const double d = v - mean; var += d * d; }
            var /= static_cast<double>(vals.size());
            if (var > bestVar) {
                bestVar = var;
                bestAx = ax;
            }
        }
        std::sort(nms.begin(), nms.end(), [&](const std::string& a, const std::string& b) {
            const double va = getPsychoVecVal(getProf(a), bestAx);
            const double vb = getPsychoVecVal(getProf(b), bestAx);
            if (std::abs(va - vb) > 1e-6) return va < vb;
            return a < b;
        });
        return nms;
    };

    auto tagDispV13 = [&](const std::string& nm) -> std::string {
        const auto& p = getProf(nm);
        std::vector<std::string> tags;
        if (auto* po = p.getDynamicObject()) {
            if (auto* pv3 = po->getProperty("psycho_v3").getDynamicObject()) {
                if (auto* tlist = pv3->getProperty("compact_tags").getArray()) {
                    for (int i = 0; i < std::min(2, tlist->size()); ++i)
                        tags.push_back((*tlist)[i].toString().toStdString());
                }
            }
        }
        if (kBassExclusive.count(nm)) {
            if (tags.empty()) tags.push_back("贝斯");
            else tags = { "贝斯", tags[0] };
        }
        if (tags.empty()) return nm;
        std::string joined;
        for (size_t i = 0; i < tags.size(); ++i) {
            if (i > 0) joined.push_back('/');
            joined += tags[i];
        }
        return nm + "(" + joined + ")";
    };

    auto joinComma = [](const std::vector<std::string>& v) {
        std::string out;
        for (size_t i = 0; i < v.size(); ++i) {
            if (i > 0) out += ", ";
            out += v[i];
        }
        return out;
    };

    std::vector<std::string> idxLines, cardLines;
    std::map<std::string, std::vector<std::string>> pluginParams;

    for (const auto& sl : kSlotOrder) {
        auto itS = bySlot.find(sl);
        if (itS == bySlot.end() || itS->second.empty()) continue;
        const auto& nms = itS->second;

        // Universal slot-agnostic TopIndex sorted by each slot's dominant physical axis (`DenseCatalogV13`)
        const auto sortedTop = sortSlotByDominantAxis(nms);
        std::vector<std::string> entries;
        entries.reserve(sortedTop.size());
        for (const auto& n : sortedTop)
            entries.push_back(tagDispV13(n));
        auto itCn = kSlotCn.find(sl);
        const std::string slCn = (itCn != kSlotCn.end() ? itCn->second : sl);
        idxLines.push_back("- " + slCn + ": " + joinComma(entries));

        cardLines.push_back("## " + slCn);
        for (const auto& nm : nms) {
            const auto& p = getProf(nm);
            cardLines.push_back(renderCardV12(p, true, maxK));

            std::vector<std::string> pSyms;
            if (auto* po = p.getDynamicObject()) {
                if (auto* ka = po->getProperty("knobs").getArray()) {
                    for (const auto& kv : *ka) {
                        if (auto* ko = kv.getDynamicObject()) {
                            const std::string sym = ko->getProperty("symbol").toString().toStdString();
                            if (!sym.empty() && toLowerAscii(sym) != "bypass" && !static_cast<bool>(ko->getProperty("hidden_bypass")))
                                pSyms.push_back(sym);
                        }
                    }
                }
            }
            pluginParams[nm] = std::move(pSyms);
        }
    }

    std::ostringstream oss;
    oss << kV13SystemPromptPrefix;
    for (size_t i = 0; i < idxLines.size(); ++i) {
        if (i > 0) oss << "\n";
        oss << idxLines[i];
    }
    oss << kV13SystemPromptMid;
    for (size_t i = 0; i < cardLines.size(); ++i) {
        if (i > 0) oss << "\n";
        oss << cardLines[i];
    }
    return { oss.str(), std::move(pluginParams) };
}

namespace {

static bool isCodeLikeKnobLabel(const std::string& s) {
    if (s.empty()) return true;
    std::string low;
    low.reserve(s.size());
    for (char c : s) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    if (low.find("fslider") != std::string::npos || low.find("faslider") != std::string::npos) return true;
    if (low == "param1" || low == "param2" || low == "p6v" || low == "wet_dry" || low == "wetdry" || low == "fb") return true;
    if (low == "clevel" || low == "cbass" || low == "ctreble") return true;
    if (low.size() >= 2 && low[0] == 'g' && std::isdigit(static_cast<unsigned char>(low[1]))) return true; // G1..G11
    if (low.find('_') != std::string::npos) return true;
    if (low == "att" || low == "rel" || low == "kn" || low == "rat" || low == "thr" || low == "mak" || low == "sidech") return true;
    if (low == "hornlvl" || low == "drumlvl" || low == "drumwidth" || low == "hornrpmslow" || low == "hornrpmfast") return true;
    if (low == "crossf" || low == "gaterange" || low == "wetlevel" || low == "drylevel" || low == "hpf") return true;
    return false;
}

static std::string prettifyKnobLabel(const std::string& raw) {
    std::string s = raw;
    while (!s.empty() && s.back() == '_') s.pop_back();
    if (s.empty()) return raw;
    // Strip leading "lv2_" if any
    if (s.size() > 4 && (s.rfind("lv2_", 0) == 0 || s.rfind("LV2_", 0) == 0))
        s = s.substr(4);
    std::string out;
    out.reserve(s.size() + 4);
    for (size_t i = 0; i < s.size(); ++i) {
        const char c = s[i];
        if (c == '_' || c == '-') {
            if (!out.empty() && out.back() != ' ') out.push_back(' ');
            continue;
        }
        if (i > 0 && std::isupper(static_cast<unsigned char>(c))
            && std::islower(static_cast<unsigned char>(s[i - 1]))
            && !out.empty() && out.back() != ' ') {
            out.push_back(' ');
        }
        out.push_back(c);
    }
    // Title-case word starts when string is all-lower or all-upper (>4 chars)
    bool hasLower = false, hasUpper = false;
    for (char c : out) {
        if (std::islower(static_cast<unsigned char>(c))) hasLower = true;
        if (std::isupper(static_cast<unsigned char>(c))) hasUpper = true;
    }
    if (!hasLower || !hasUpper) {
        bool wordStart = true;
        for (char& c : out) {
            if (std::isspace(static_cast<unsigned char>(c)) || c == '/') {
                wordStart = true;
            } else {
                c = wordStart ? static_cast<char>(std::toupper(static_cast<unsigned char>(c)))
                              : static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                wordStart = false;
            }
        }
    }
    return out;
}

static std::string resolveHardwareKnobLabel(const std::string& canonical,
                                            const std::string& sym,
                                            const std::string& cardName,
                                            const std::string& portName) {
    using KMap = std::unordered_map<std::string, std::string>;
    static const std::unordered_map<std::string, KMap> kHwKnobMap = {
        // --- 23 Tunable AIDA-X Classic Amps (mapped honestly to each real hardware faceplate!) ---
        { "AidaFenderTwin",       { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaFenderDeluxe",     { {"pregain","Drive"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaFenderPrinceton",  { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaFenderChamp",      { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaVoxAC30",          { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Mid"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Top Cut"}, {"master","Master"} } },
        { "AidaMatchlessDC30",    { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Mid"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Cut"}, {"master","Master"} } },
        { "AidaMarshallJMP",      { {"pregain","Loudness"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaMarshallJVM",      { {"pregain","Gain"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Resonance"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaMarshallJCM900",   { {"pregain","Pre-Amp"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaFriedmanSmallBox", { {"param1","Gain"}, {"pregain","Input"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaBognerEcstasy",    { {"param1","Gain"}, {"pregain","Input"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Excursion"}, {"presence","Presence"}, {"master","Volume"} } },
        { "AidaMesaDualRec",      { {"pregain","Gain"}, {"bass","Bass"}, {"mid","Mid"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaMesaMarkIIC",      { {"pregain","Lead Drive"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaEVH5150",          { {"pregain","Pre-Gain"}, {"bass","Low"}, {"mid","Mid"}, {"treble","High"}, {"depth","Resonance"}, {"presence","Presence"}, {"master","Post-Gain"} } },
        { "AidaSoldanoSLO",       { {"pregain","Overdrive"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaOrangeRockerverb", { {"pregain","Gain"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Volume"} } },
        { "AidaDumbleODS",        { {"pregain","Ratio"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Deep"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaHiwattDR504",      { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaRevvG4",           { {"param1","Gain"}, {"pregain","Input"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Presence"}, {"master","Volume"} } },
        { "AidaBlackstarHT40",    { {"pregain","Gain"}, {"bass","Bass"}, {"mid","Middle"}, {"treble","Treble"}, {"depth","ISF / Depth"}, {"presence","Presence"}, {"master","Master"} } },
        { "AidaPolytoneJazz",     { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Mid"}, {"treble","Treble"}, {"depth","Depth"}, {"presence","Brite"}, {"master","Master"} } },
        { "AidaBassGK700",        { {"pregain","Volume"}, {"bass","Bass"}, {"mid","Lo-Mid"}, {"treble","Treble"}, {"depth","Contour"}, {"presence","Presence"}, {"master","Boost"} } },
        { "AidaBassDarkglass",    { {"pregain","Drive"}, {"bass","Bass"}, {"mid","Mid"}, {"treble","Treble"}, {"depth","Growl"}, {"presence","Bite"}, {"master","Master"} } },

        // --- Classic DSP Amps & Cabinets ---
        { "GxJcm800Pre",     { {"p6v","Pre-Amp"}, {"bass","Bass"}, {"middle","Middle"}, {"treble","Treble"}, {"wet_dry","Presence"}, {"gain","Master"} } },
        { "GxSVT",           { {"volume","Volume"}, {"bass","Bass"}, {"middle","Midrange"}, {"treble","Treble"}, {"lowswitch","Ultra Lo"}, {"midswitch","Mid Freq"}, {"highswitch","Ultra Hi"}, {"cabswitch","Cab Sim"} } },
        { "GxCabMarshall",   { {"clevel","Level"}, {"cbass","Bass"}, {"ctreble","Treble"} } },
        { "GxCabMesa",       { {"clevel","Level"}, {"cbass","Bass"}, {"ctreble","Treble"} } },
        { "GxCabTwin",       { {"clevel","Level"}, {"cbass","Bass"}, {"ctreble","Treble"} } },
        { "GxCabAC30",       { {"clevel","Level"}, {"cbass","Bass"}, {"ctreble","Treble"} } },
        { "GxCabBassman",    { {"clevel","Level"}, {"cbass","Bass"}, {"ctreble","Treble"} } },
        { "GxCabBass15",     { {"clevel","Level"}, {"cbass","Bass"}, {"ctreble","Treble"} } },
        { "GxCabHighGain",   { {"clevel","Level"}, {"cbass","Bass"}, {"ctreble","Treble"} } },
        { "GxUltraCab",      { {"gain","Drive"}, {"mids","Mids"}, {"punch","Punch"}, {"resonance","Resonance"}, {"size","Size"}, {"top","Top"} } },

        // --- Curated Dynamics, Drives & Fuzzes ---
        { "GxComp",          { {"threshold","Threshold"}, {"ratio","Ratio"}, {"attack","Attack"}, {"release","Release"}, {"knee","Knee"} } },
        { "ZamComp",         { {"att","Attack"}, {"rel","Release"}, {"kn","Knee"}, {"rat","Ratio"}, {"thr","Threshold"}, {"mak","Makeup"}, {"slew","Slew"}, {"sidech","Sidechain"} } },
        { "abGate",          { {"threshold","Threshold"}, {"attack","Attack"}, {"hold","Hold"}, {"decay","Decay"}, {"gaterange","Range"} } },
        { "dm-DS1",          { {"tone","Tone"}, {"level","Level"}, {"dist","Dist"} } },
        { "MetalTone",       { {"dist","Dist"}, {"level","Level"}, {"high","High"}, {"low","Low"}, {"middle","Middle"}, {"midfreq","Mid Freq"} } },
        { "dm-SD1",          { {"drive","Drive"}, {"tone","Tone"}, {"level","Level"} } },
        { "GxRangemaster",   { {"boost","Boost"}, {"wet_dry","Mix"} } },
        { "GxDOP250",        { {"gain","Gain"}, {"level","Level"} } },
        { "OpenBigMuff",     { {"sustain","Sustain"}, {"tone","Tone"}, {"level","Volume"} } },
        { "SchrammelOJD",    { {"drive","Drive"}, {"tone","Tone"}, {"volume","Volume"}, {"hp_lp","HP / LP"} } },
        { "dm-TubeScreamer", { {"drive","Drive"}, {"tone","Tone"}, {"level","Level"} } },
        { "ChowCentaur",     { {"gain","Gain"}, {"treble","Treble"}, {"level","Output"}, {"mode","Mode"}, {"mono","Mono"} } },
        { "GxMxrDist",       { {"drive","Distortion"}, {"volume","Output"} } },
        { "GxMicroAmp",      { {"gain","Gain"} } },
        { "dm-Rat",          { {"distortion","Distortion"}, {"filter","Filter"}, {"volume","Volume"} } },
        { "GxAxisFace",      { {"attack","Fuzz"}, {"smooth","Smooth"}, {"volume","Volume"} } },
        { "GxBooster",       { {"fslider0_","Treble"}, {"fslider1_","Bass"} } },

        // --- Curated EQ, Wah, Modulation, Pitch, Delay & Reverb ---
        { "GxGraphicEQ",     { {"g1","31Hz"}, {"g2","62Hz"}, {"g3","125Hz"}, {"g4","250Hz"}, {"g5","500Hz"}, {"g6","1kHz"}, {"g7","2kHz"}, {"g8","4kHz"}, {"g9","8kHz"}, {"g10","16kHz"}, {"g11","24kHz"} } },
        { "GxSwitchlessWah", { {"fslider1_","Wah"}, {"faslider0_","Attack"}, {"faslider1_","Release"}, {"faslider3_","Min"}, {"faslider4_","Max"} } },
        { "X42EqMono",       { {"gain","Gain"}, {"highpass","HPF On"}, {"hpfreq","HP Freq"}, {"hpq","HP Q"}, {"lowpass","LPF On"}, {"lpfreq","LP Freq"}, {"lpq","LP Q"},
                               {"lssec","Low On"}, {"lsfreq","Low Freq"}, {"lsq","Low Q"}, {"lsgain","Low Gain"},
                               {"sec1","B1 On"}, {"freq1","B1 Freq"}, {"q1","B1 Q"}, {"gain1","B1 Gain"},
                               {"sec2","B2 On"}, {"freq2","B2 Freq"}, {"q2","B2 Q"}, {"gain2","B2 Gain"},
                               {"sec3","B3 On"}, {"freq3","B3 Freq"}, {"q3","B3 Q"}, {"gain3","B3 Gain"},
                               {"sec4","B4 On"}, {"freq4","B4 Freq"}, {"q4","B4 Q"}, {"gain4","B4 Gain"},
                               {"hssec","Hi On"}, {"hsfreq","Hi Freq"}, {"hsq","Hi Q"}, {"hsgain","Hi Gain"} } },
        { "dm-Vibrato",      { {"freq","Rate"}, {"depth","Depth"}, {"shape","Shape"}, {"chance","Chance"} } },
        { "GxChorus",        { {"freq","Rate"}, {"depth","Depth"}, {"delay","Delay"}, {"level","Level"} } },
        { "GxOC2",           { {"direct","Direct"}, {"octave1","Oct 1"}, {"octave2","Oct 2"} } },
        { "GxFlanger",       { {"freq","Rate"}, {"depth","Depth"}, {"width","Width"}, {"feedback","Regen"}, {"dry_wet","Mix"}, {"mix","Phase"} } },
        { "Drop",            { {"step","Semitone"}, {"gain","Gain"}, {"fidelity","Fidelity"} } },
        { "SuperWhammy",     { {"step","Pedal"}, {"first","Start"}, {"last","End"}, {"clean","Dry Mix"}, {"gain","Gain"}, {"fidelity","Fidelity"} } },
        { "SetBfreeWhirl",   { {"rt_speed","Speed"}, {"hornlvl","Horn"}, {"drumlvl","Drum"}, {"drumwidth","Width"}, {"hornrpmslow","Slow RPM"}, {"hornrpmfast","Fast RPM"} } },
        { "GxVibe",          { {"tempo","Speed"}, {"depth","Intensity"}, {"width","Width"}, {"fb","Feedback"}, {"wetdry","Mix"} } },
        { "TapTremolo",      { {"frequency","Speed"}, {"depth","Intensity"}, {"gain","Level"} } },
        { "CapsPhaserII",    { {"rate","Rate"}, {"depth","Depth"}, {"resonance","Feedback"}, {"lfo","LFO"}, {"spread","Spread"} } },
        { "Modulay",         { {"time","Time"}, {"repeats","Repeats"}, {"mix","Mix"}, {"tone","Tone"}, {"rate","Rate"}, {"depth","Depth"}, {"morph","Morph"} } },
        { "dm-SpaceEcho",    { {"input","Input"}, {"time_link","Link"}, {"time_left","Echo Rate"}, {"time_right","Time R"}, {"feedback","Intensity"}, {"hold","Hold"},
                               {"wow_and_flutter","Wow/Flut"}, {"channel_mode","Mode"}, {"time_mode","Sync"}, {"highpass_freq","HPF"}, {"highpass_res","HPF Res"},
                               {"lowpass_freq","LPF"}, {"lowpass_res","LPF Res"}, {"reverb","Reverb"}, {"decay","Decay"}, {"stereo","Stereo"}, {"duck","Duck"},
                               {"output","Output"}, {"mix","Mix"}, {"limiter","Limiter"} } },
        { "BollieDelay",     { {"tempo_host","Host BPM"}, {"tempo_user","BPM"}, {"tempo_mode","Sync"}, {"tap","Tap"}, {"mix","Blend"}, {"feedback","Feedback"},
                               {"crossf","Crossfeed"}, {"low_on","Low On"}, {"low_f","Low Cut"}, {"low_q","Low Q"}, {"high_on","High On"}, {"high_f","High Cut"},
                               {"high_q","High Q"}, {"div_l","Div L"}, {"div_r","Div R"} } },
        { "SpringReverb",    { {"wetlevel","Mix"}, {"drylevel","Dry"}, {"hpf","Tone"}, {"trails","Trails"} } },
        { "DragonflyHall",   { {"dry_level","Dry"}, {"early_level","Early"}, {"late_level","Late"}, {"size","Size"}, {"width","Width"}, {"delay","Predelay"},
                               {"diffuse","Diffuse"}, {"low_cut","Low Cut"}, {"low_xo","Low Cross"}, {"low_mult","Low Mult"}, {"high_cut","High Cut"},
                               {"high_xo","High Cross"}, {"high_mult","High Mult"}, {"spin","Spin"}, {"wander","Wander"}, {"decay","Decay"},
                               {"early_send","Early Send"}, {"modulation","Mod"} } },
        { "DragonflyPlate",  { {"dry_level","Dry"}, {"early_level","Wet"}, {"algorithm","Type"}, {"width","Width"}, {"predelay","Predelay"},
                               {"decay","Decay"}, {"low_cut","Low Cut"}, {"high_cut","High Cut"}, {"early_damp","Dampen"} } },
        { "DragonflyRoom",   { {"dry_level","Dry"}, {"early_level","Early"}, {"early_send","Early Send"}, {"late_level","Late"}, {"size","Size"},
                               {"width","Width"}, {"predelay","Predelay"}, {"decay","Decay"}, {"diffuse","Diffuse"}, {"spin","Spin"}, {"wander","Wander"},
                               {"in_high_cut","High Cut"}, {"early_damp","Early Damp"}, {"late_damp","Late Damp"}, {"low_boost","Low Boost"},
                               {"boost_freq","Boost Freq"}, {"in_low_cut","Low Cut"} } },
        { "GxMultiBandDist", { {"crossover_b1_b2","XOver 1-2"}, {"crossover_b2_b3","XOver 2-3"}, {"crossover_b3_b4","XOver 3-4"}, {"crossover_b4_b5","XOver 4-5"} } },
    };

    std::string symLow;
    symLow.reserve(sym.size());
    for (char c : sym) symLow.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));

    if (auto itG = kHwKnobMap.find(canonical); itG != kHwKnobMap.end()) {
        if (auto itK = itG->second.find(symLow); itK != itG->second.end())
            return itK->second;
    }
    if (!cardName.empty() && !isCodeLikeKnobLabel(cardName))
        return cardName;
    if (!portName.empty() && !isCodeLikeKnobLabel(portName))
        return portName;
    if (!portName.empty())
        return prettifyKnobLabel(portName);
    return prettifyKnobLabel(sym);
}

} // namespace

juce::var GearRegistry::compileFxNode(const std::string& nodeId,
                                      const std::string& pluginName,
                                      const std::map<std::string, double>& userParams,
                                      std::string& errOut) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    const std::string resolved = resolveCanonicalName(pluginName);
    if (resolved.empty()) {
        errOut = "Unknown or uninstalled plugin: " + pluginName;
        return {};
    }
    const std::string kind = nameToKind.at(resolved);
    const auto& prof = allProfiles.at(resolved);
    auto* po = prof.getDynamicObject();

    if (kind == "lv2") {
        const std::string uri = canonicalToUri.at(resolved);
        auto* pinfo = (lv2PortIndex.isObject()) ? lv2PortIndex.getDynamicObject()->getProperty(juce::Identifier(uri)).getDynamicObject() : nullptr;

        std::map<std::string, double> fixedLv2;
        if (auto itF = canonicalToFixedLv2.find(resolved); itF != canonicalToFixedLv2.end())
            fixedLv2 = itF->second;
        std::unordered_set<std::string> hidePorts;
        if (auto* hp = po->getProperty("hide_ports").getArray()) {
            for (const auto& hv : *hp)
                hidePorts.insert(toLowerAscii(hv.toString().toStdString()));
        }
        static const std::unordered_set<std::string> kInternalHostPorts = {
            "bypass", "lv2_enabled", "lv2_freewheel", "enabled", "enable", "buffered"
        };
        std::unordered_map<std::string, double> cardKnobDefaults;
        std::unordered_map<std::string, std::string> cardKnobNames;
        if (auto* kaPre = po->getProperty("knobs").getArray()) {
            for (const auto& kv : *kaPre) {
                if (auto* k = kv.getDynamicObject()) {
                    const std::string sym = k->getProperty("symbol").toString().toStdString();
                    if (!sym.empty()) {
                        if (k->hasProperty("default"))
                            cardKnobDefaults[sym] = static_cast<double>(k->getProperty("default"));
                        const std::string kn = trimUtf8(k->getProperty("name").toString().toStdString());
                        if (!kn.empty())
                            cardKnobNames[sym] = kn;
                    }
                }
            }
        }
        std::string reqEnSymLow;
        double reqEnVal = 1.0;
        if (auto* reObj = po->getProperty("requires_enable").getDynamicObject()) {
            reqEnSymLow = toLowerAscii(reObj->getProperty("symbol").toString().toStdString());
            if (reObj->hasProperty("active_value"))
                reqEnVal = static_cast<double>(reObj->getProperty("active_value"));
        }
        auto merged = fixedLv2;
        for (const auto& [k, v] : userParams) merged[k] = v;

        juce::Array<juce::var> compiledParams;
        juce::Array<juce::var> fixedCompiledParams;
        std::unordered_set<std::string> seenSyms;
        if (pinfo) {
            if (auto* ports = pinfo->getProperty("ports").getArray()) {
                for (const auto& pv : *ports) {
                    auto* pm = pv.getDynamicObject();
                    if (!pm || static_cast<int>(pm->getProperty("kind")) != 3) continue;
                    const std::string sym = pm->getProperty("symbol").toString().toStdString();
                    const std::string symLow = toLowerAscii(sym);
                    if (sym.empty() || !seenSyms.insert(sym).second) continue;
                    const bool isInternalHost = kInternalHostPorts.count(symLow) > 0;
                    const bool isReqEnable = (!reqEnSymLow.empty() && symLow == reqEnSymLow);
                    if (isInternalHost && !isReqEnable && !fixedLv2.count(sym)) continue;

                    const double lo = pm->hasProperty("min") ? static_cast<double>(pm->getProperty("min")) : 0.0;
                    const double hi = pm->hasProperty("max") ? static_cast<double>(pm->getProperty("max")) : 1.0;
                    double df = pm->hasProperty("default") ? static_cast<double>(pm->getProperty("default")) : lo;
                    if (cardKnobDefaults.count(sym))
                        df = std::clamp(cardKnobDefaults.at(sym), lo, hi);
                    const bool isLog = static_cast<bool>(pm->getProperty("is_log"));
                    const bool isTog = static_cast<bool>(pm->getProperty("is_toggled"));
                    const double targetV = isReqEnable ? reqEnVal : (merged.count(sym) ? merged.at(sym) : df);
                    const double val = std::clamp(targetV, lo, hi);
                    const double rawVal = lv2PhysToNorm(val, lo, hi, isTog);
                    const std::string portNm = trimUtf8(pm->getProperty("name").toString().toStdString());
                    const std::string cardNm = cardKnobNames.count(sym) ? cardKnobNames.at(sym) : std::string{};
                    const std::string dispLbl = resolveHardwareKnobLabel(resolved, sym, cardNm, portNm);

                    auto* cp = new juce::DynamicObject();
                    cp->setProperty("symbol", juce::String(sym));
                    cp->setProperty("vst_key", juce::String(toSnakeAscii(sym)));
                    cp->setProperty("juce_name", !portNm.empty() ? juce::String::fromUTF8(portNm.c_str()) : juce::String(sym));
                    cp->setProperty("display_label", juce::String::fromUTF8(dispLbl.c_str()));
                    cp->setProperty("value", roundN(val, 4));
                    cp->setProperty("default", roundN(df, 4));
                    cp->setProperty("min", lo);
                    cp->setProperty("max", hi);
                    cp->setProperty("is_log", isLog);
                    cp->setProperty("is_toggled", isTog);
                    cp->setProperty("raw_value", roundN(rawVal, 6));
                    cp->setProperty("tuned", userParams.count(sym) > 0 || fixedLv2.count(sym) > 0);
                    if (isInternalHost || hidePorts.count(symLow)) {
                        if (fixedLv2.count(sym) || isReqEnable)
                            fixedCompiledParams.add(juce::var(cp));
                        else
                            delete cp;
                    } else {
                        compiledParams.add(juce::var(cp));
                    }
                }
            }
        }
        if (auto* ka = po->getProperty("knobs").getArray()) {
            for (const auto& kv : *ka) {
                auto* k = kv.getDynamicObject();
                if (!k) continue;
                const std::string sym = k->getProperty("symbol").toString().toStdString();
                const std::string symLow = toLowerAscii(sym);
                if (sym.empty() || kInternalHostPorts.count(symLow) || hidePorts.count(symLow) || !seenSyms.insert(sym).second) continue;
                const double lo = static_cast<double>(k->getProperty("min"));
                const double hi = static_cast<double>(k->getProperty("max"));
                const double df = static_cast<double>(k->getProperty("default"));
                const bool isTog = k->getProperty("type").toString() == "toggle";
                const double val = std::clamp(merged.count(sym) ? merged.at(sym) : df, lo, hi);
                const double rawVal = lv2PhysToNorm(val, lo, hi, isTog);
                const std::string cardNm = trimUtf8(k->getProperty("name").toString().toStdString());
                const std::string dispLbl = resolveHardwareKnobLabel(resolved, sym, cardNm, {});

                auto* cp = new juce::DynamicObject();
                cp->setProperty("symbol", juce::String(sym));
                cp->setProperty("vst_key", juce::String(toSnakeAscii(sym)));
                cp->setProperty("juce_name", !cardNm.empty() ? juce::String::fromUTF8(cardNm.c_str()) : juce::String(sym));
                cp->setProperty("display_label", juce::String::fromUTF8(dispLbl.c_str()));
                cp->setProperty("value", roundN(val, 4));
                cp->setProperty("default", roundN(df, 4));
                cp->setProperty("min", lo);
                cp->setProperty("max", hi);
                cp->setProperty("is_log", false);
                cp->setProperty("is_toggled", isTog);
                cp->setProperty("raw_value", roundN(rawVal, 6));
                cp->setProperty("tuned", userParams.count(sym) > 0);
                compiledParams.add(juce::var(cp));
            }
        }
        // Ensure any remaining hidden fixed_params (e.g. AIDA-X NETBYPASS/EQBYPASS/DCBLOCKER when absent from lv2_port_index) still apply!
        for (const auto& [sym, fval] : fixedLv2) {
            const std::string symLow = toLowerAscii(sym);
            if (sym.empty() || symLow == "bypass" || symLow == "enabled" || !seenSyms.insert(sym).second) continue;
            const double lo = 0.0;
            const double hi = (sym == "ANTIALIASING") ? 100.0 : 1.0;
            const bool isTog = (hi == 1.0 && (fval == 0.0 || fval == 1.0));
            const double val = std::clamp(fval, lo, hi);
            const double rawVal = lv2PhysToNorm(val, lo, hi, isTog);
            auto* cp = new juce::DynamicObject();
            cp->setProperty("symbol", juce::String(sym));
            cp->setProperty("vst_key", juce::String(toSnakeAscii(sym)));
            cp->setProperty("juce_name", juce::String(sym));
            cp->setProperty("value", roundN(val, 4));
            cp->setProperty("default", roundN(val, 4));
            cp->setProperty("min", lo);
            cp->setProperty("max", hi);
            cp->setProperty("is_log", false);
            cp->setProperty("is_toggled", isTog);
            cp->setProperty("raw_value", roundN(rawVal, 6));
            cp->setProperty("tuned", true);
            fixedCompiledParams.add(juce::var(cp));
        }

        const std::string dispName = getDisplayName(resolved);
        std::string hwModel = getHardwareOrigin(resolved);
        if (hwModel.empty() || hwModel == resolved) {
            hwModel = "MOD Desktop LV2";
            if (auto* l0m = po->getProperty("l0_meta").getDynamicObject()) {
                const auto a = l0m->getProperty("archetype").toString().toStdString();
                if (!a.empty()) hwModel = a;
            }
        }
        const bool isAssetBacked = canonicalToLv2Asset.count(resolved) > 0;
        auto* node = new juce::DynamicObject();
        node->setProperty("type", "fx");
        node->setProperty("id", juce::String(nodeId));
        node->setProperty("plugin", juce::String::fromUTF8(resolved.c_str()));
        node->setProperty("display_name", juce::String::fromUTF8(dispName.c_str()));
        node->setProperty("official_name", juce::String::fromUTF8(dispName.c_str()));
        node->setProperty("hardware_model", juce::String::fromUTF8(hwModel.c_str()));
        node->setProperty("slot", po->getProperty("slot").toString().isNotEmpty() ? po->getProperty("slot") : juce::var("drive"));
        node->setProperty("format", "lv2");
        node->setProperty("lv2_uri", juce::String::fromUTF8(uri.c_str()));
        if (isAssetBacked) {
            const auto& spec = canonicalToLv2Asset.at(resolved);
            const auto assetFile = resolveLv2AssetFile(resolved);
            node->setProperty("lv2_state_prop", juce::String::fromUTF8(spec.stateProp.c_str()));
            node->setProperty("lv2_asset_path", assetFile.getFullPathName().replaceCharacter('\\', '/'));
        }
        const auto resolvedImg = resolveGearImagePath(resolved, uri, isAssetBacked);
        node->setProperty("image_path", juce::String::fromUTF8(resolvedImg.c_str()));
        node->setProperty("reset_all_off", false);
        node->setProperty("reset_params", juce::Array<juce::var>());
        node->setProperty("fixed_params", fixedCompiledParams);
        node->setProperty("params", compiledParams);
        return juce::var(node);
    }

    if (kind == "user_vst3_slice") {
        auto* ub = userBindings.at(resolved).getDynamicObject();
        juce::Array<juce::var> compiledParams;
        if (auto* pObj = ub->getProperty("params").getDynamicObject()) {
            for (const auto& kv : pObj->getProperties()) {
                const std::string sym = kv.name.toString().toStdString();
                auto* pm = kv.value.getDynamicObject();
                if (!pm) continue;
                const double lo = pm->hasProperty("min") ? static_cast<double>(pm->getProperty("min")) : 0.0;
                const double hi = pm->hasProperty("max") ? static_cast<double>(pm->getProperty("max")) : 1.0;
                const double df = pm->hasProperty("default") ? static_cast<double>(pm->getProperty("default")) : lo;
                const bool tuned = userParams.count(sym) > 0;
                const double val = std::clamp(tuned ? userParams.at(sym) : df, lo, hi);
                const std::string pkind = pm->hasProperty("kind") ? pm->getProperty("kind").toString().toStdString() : "curve";
                double rawVal = 0.5;
                if (pkind == "bool") rawVal = val >= 0.5 ? 1.0 : 0.0;
                else if (pkind == "raw01") rawVal = std::clamp(val, 0.0, 1.0);
                else if (auto* curve = pm->getProperty("curve").getArray(); curve && !curve->isEmpty()) rawVal = interpCurve(curve, val);
                else rawVal = (hi > lo) ? std::clamp((val - lo) / (hi - lo), 0.0, 1.0) : 0.0;

                const auto jnVar = pm->hasProperty("juce_name") ? pm->getProperty("juce_name") : juce::var(juce::String(sym));
                const std::string dispLbl = prettifyKnobLabel(jnVar.toString().toStdString());
                auto* cp = new juce::DynamicObject();
                cp->setProperty("symbol", juce::String(sym));
                cp->setProperty("vst_key", pm->hasProperty("vst_key") ? pm->getProperty("vst_key") : juce::var(juce::String(sym)));
                cp->setProperty("juce_name", jnVar);
                cp->setProperty("display_label", juce::String::fromUTF8(dispLbl.c_str()));
                cp->setProperty("value", roundN(val, 4));
                cp->setProperty("default", roundN(df, 4));
                cp->setProperty("min", lo);
                cp->setProperty("max", hi);
                cp->setProperty("raw_value", roundN(std::clamp(rawVal, 0.0, 1.0), 6));
                cp->setProperty("tuned", tuned);
                compiledParams.add(juce::var(cp));
            }
        }
        auto* node = new juce::DynamicObject();
        node->setProperty("type", "fx");
        node->setProperty("id", juce::String(nodeId));
        node->setProperty("plugin", juce::String::fromUTF8(resolved.c_str()));
        node->setProperty("display_name", juce::String::fromUTF8(resolved.c_str()));
        node->setProperty("official_name", ub->hasProperty("official_name") ? ub->getProperty("official_name") : juce::var(juce::String::fromUTF8(resolved.c_str())));
        node->setProperty("hardware_model", ub->hasProperty("hardware_model") ? ub->getProperty("hardware_model") : juce::var("User Sliced VST3"));
        node->setProperty("slot", ub->hasProperty("slot") ? ub->getProperty("slot") : po->getProperty("slot"));
        node->setProperty("format", "user_vst3_slice");
        node->setProperty("bundle", ub->getProperty("bundle"));
        node->setProperty("file", ub->getProperty("file"));
        node->setProperty("reset_all_off", static_cast<bool>(ub->getProperty("reset_all_off")));
        node->setProperty("reset_params", ub->getProperty("reset_params").isArray() ? ub->getProperty("reset_params").clone() : juce::var(juce::Array<juce::var>()));
        node->setProperty("fixed_params", ub->getProperty("fixed_params").isArray() ? ub->getProperty("fixed_params").clone() : juce::var(juce::Array<juce::var>()));
        node->setProperty("params", compiledParams);
        return juce::var(node);
    }

    // generic_vst3
    auto* gdev = genericVst3Devices.at(resolved).getDynamicObject();
    juce::Array<juce::var> compiledParams;
    if (auto* pObj = gdev->getProperty("params").getDynamicObject()) {
        for (const auto& kv : pObj->getProperties()) {
            const std::string sym = kv.name.toString().toStdString();
            auto* pm = kv.value.getDynamicObject();
            if (!pm) continue;
            const double df = static_cast<double>(pm->getProperty("default"));
            const bool tuned = userParams.count(sym) > 0;
            const double val = std::clamp(tuned ? userParams.at(sym) : df, 0.0, 1.0);
            const auto jnVar = pm->getProperty("juce_name");
            const std::string dispLbl = jnVar.toString().isNotEmpty() ? jnVar.toString().toStdString() : prettifyKnobLabel(sym);
            auto* cp = new juce::DynamicObject();
            cp->setProperty("symbol", juce::String(sym));
            cp->setProperty("vst_key", juce::String(sym));
            cp->setProperty("juce_name", jnVar);
            cp->setProperty("display_label", juce::String::fromUTF8(dispLbl.c_str()));
            cp->setProperty("value", roundN(val, 4));
            cp->setProperty("default", roundN(df, 4));
            cp->setProperty("min", 0.0);
            cp->setProperty("max", 1.0);
            cp->setProperty("raw_value", roundN(val, 6));
            cp->setProperty("tuned", tuned);
            compiledParams.add(juce::var(cp));
        }
    }
    auto* node = new juce::DynamicObject();
    node->setProperty("type", "fx");
    node->setProperty("id", juce::String(nodeId));
    node->setProperty("plugin", juce::String::fromUTF8(resolved.c_str()));
    node->setProperty("official_name", gdev->getProperty("display_name"));
    node->setProperty("hardware_model", "Third-Party VST3 (" + gdev->getProperty("manufacturer").toString() + ")");
    node->setProperty("slot", gdev->getProperty("slot"));
    node->setProperty("format", "generic_vst3");
    node->setProperty("file", gdev->getProperty("file"));
    node->setProperty("identifier", gdev->getProperty("identifier"));
    node->setProperty("reset_all_off", false);
    node->setProperty("reset_params", juce::Array<juce::var>());
    node->setProperty("fixed_params", juce::Array<juce::var>());
    node->setProperty("params", compiledParams);
    return juce::var(node);
}

juce::var GearRegistry::compileSpTree(const juce::var& spTree, std::string& errOut) const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    int counter = 0;

    std::function<juce::var(const juce::var&, bool&)> walk;
    walk = [&](const juce::var& nodeVar, bool& ok) -> juce::var {
        auto* node = nodeVar.getDynamicObject();
        juce::Array<juce::var> outItems;
        if (node) {
            if (auto* items = node->getProperty("items").getArray()) {
                for (const auto& itVar : *items) {
                    auto* it = itVar.getDynamicObject();
                    if (!it) continue;
                    const auto kind = it->getProperty("type").toString();
                    if (kind == "fx" || kind.isEmpty()) {
                        const std::string nid = "fx_" + std::to_string(counter++);
                        std::map<std::string, double> params;
                        if (auto* po = it->getProperty("params").getDynamicObject()) {
                            for (const auto& kv : po->getProperties()) {
                                if (kv.value.isDouble() || kv.value.isInt() || kv.value.isInt64())
                                    params[kv.name.toString().toStdString()] = static_cast<double>(kv.value);
                            }
                        }
                        auto fx = compileFxNode(nid, it->getProperty("plugin").toString().toStdString(), params, errOut);
                        if (fx.isVoid()) { ok = false; return {}; }
                        outItems.add(fx);
                    } else if (kind == "split") {
                        juce::Array<juce::var> branches;
                        if (auto* brArr = it->getProperty("branches").getArray()) {
                            for (int bi = 0; bi < brArr->size(); ++bi) {
                                auto* br = (*brArr)[bi].getDynamicObject();
                                if (!br) continue;
                                const double w = br->hasProperty("w") ? static_cast<double>(br->getProperty("w"))
                                                                      : (1.0 / static_cast<double>(std::max(1, brArr->size())));
                                const double pan = br->hasProperty("pan") ? static_cast<double>(br->getProperty("pan")) : 0.0;
                                auto* subWrap = new juce::DynamicObject();
                                subWrap->setProperty("items", br->getProperty("items"));
                                auto subRes = walk(juce::var(subWrap), ok);
                                if (!ok) return {};

                                auto* bOut = new juce::DynamicObject();
                                std::string bn = br->getProperty("name").toString().toStdString();
                                if (bn.empty()) bn = std::string(1, static_cast<char>('A' + bi));
                                bOut->setProperty("name", juce::String(bn));
                                bOut->setProperty("w", roundN(w, 4));
                                bOut->setProperty("pan", roundN(std::clamp(pan, -1.0, 1.0), 4));
                                bOut->setProperty("items", subRes.getDynamicObject()->getProperty("items"));
                                branches.add(juce::var(bOut));
                            }
                        }
                        auto* sp = new juce::DynamicObject();
                        sp->setProperty("type", "split");
                        sp->setProperty("branches", branches);
                        outItems.add(juce::var(sp));
                    }
                }
            }
        }
        auto* seq = new juce::DynamicObject();
        seq->setProperty("type", "seq");
        seq->setProperty("items", outItems);
        return juce::var(seq);
    };

    bool ok = true;
    auto res = walk(spTree, ok);
    return ok ? res : juce::var();
}

// ---------------------------------------------------------------------------
// Gear Pool, Scanner, Probe Worker subprocess
// ---------------------------------------------------------------------------

juce::var GearRegistry::runProbeWorker(const std::vector<std::string>& args, int timeoutMs, std::string& errOut) const {
    if (!probeWorkerExe.existsAsFile()) {
        errOut = "Native probe worker missing: " + probeWorkerExe.getFullPathName().toStdString();
        return {};
    }
    juce::StringArray cmd;
    cmd.add(probeWorkerExe.getFullPathName());
    for (const auto& a : args) cmd.add(juce::String::fromUTF8(a.c_str()));

    juce::ChildProcess cp;
    if (!cp.start(cmd, juce::ChildProcess::wantStdOut | juce::ChildProcess::wantStdErr)) {
        errOut = "Failed to launch PedaLMProbeWorker.exe";
        return {};
    }

    const double deadline = nowSec() + static_cast<double>(timeoutMs) / 1000.0;
    std::string output;
    char buf[4096];
    while (true) {
        const int n = cp.readProcessOutput(buf, sizeof(buf));
        if (n > 0) output.append(buf, static_cast<size_t>(n));
        if (!cp.isRunning()) {
            // Drain remaining stdout
            while (true) {
                const int m = cp.readProcessOutput(buf, sizeof(buf));
                if (m <= 0) break;
                output.append(buf, static_cast<size_t>(m));
            }
            break;
        }
        if (nowSec() > deadline) {
            cp.kill();
            errOut = "Probe worker timed out";
            return {};
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }

    const std::string bMark = "__PEDALM_JSON_BEGIN__";
    const std::string eMark = "__PEDALM_JSON_END__";
    const auto pA = output.find(bMark);
    const auto pB = output.find(eMark);
    if (pA == std::string::npos || pB == std::string::npos || pB <= pA) {
        errOut = "Probe worker exited without valid JSON (code=" + std::to_string(cp.getExitCode())
               + "): " + (output.size() > 300 ? output.substr(output.size() - 300) : output);
        return {};
    }
    const std::string jsonTxt = trimUtf8(output.substr(pA + bMark.size(), pB - (pA + bMark.size())));
    auto parsed = juce::JSON::parse(juce::String::fromUTF8(jsonTxt.c_str()));
    if (!parsed.isObject()) {
        errOut = "Probe worker returned invalid JSON";
        return {};
    }
    if (!static_cast<bool>(parsed.getDynamicObject()->getProperty("ok"))) {
        errOut = parsed.getDynamicObject()->getProperty("error").toString().toStdString();
        return {};
    }
    return parsed;
}

juce::var GearRegistry::inspectVst3WithWorker(const std::string& filePath,
                                              const std::string& pluginName,
                                              const std::string& manufacturer,
                                              const std::string& category,
                                              bool force,
                                              std::string& errOut) {
    const std::string key = toLowerAscii(filePath);
    juce::var cached;
    {
        std::lock_guard<std::recursive_mutex> lk(mtx);
        if (!force && inspectCache.count(key)) cached = inspectCache[key];
    }

    juce::Array<juce::var> params;
    std::string pName = pluginName;
    std::string effCat = category;
    bool isInst = false;
    int numIn = 2;
    if (cached.isObject()) {
        auto* co = cached.getDynamicObject();
        if (auto* pa = co->getProperty("params").getArray()) params = *pa;
        if (pName.empty()) pName = co->getProperty("plugin_name").toString().toStdString();
        if (co->hasProperty("category") && co->getProperty("category").toString().isNotEmpty())
            effCat = co->getProperty("category").toString().toStdString();
        if (co->hasProperty("is_instrument"))
            isInst = static_cast<bool>(co->getProperty("is_instrument"));
        if (co->hasProperty("num_inputs"))
            numIn = static_cast<int>(co->getProperty("num_inputs"));
    } else {
        auto data = runProbeWorker({ "inspect", filePath }, 35000, errOut);
        if (!data.isObject()) return {};
        auto* doObj = data.getDynamicObject();
        if (auto* pa = doObj->getProperty("params").getArray()) params = *pa;
        if (pName.empty()) pName = doObj->getProperty("plugin_name").toString().toStdString();
        if (doObj->hasProperty("category") && doObj->getProperty("category").toString().isNotEmpty())
            effCat = doObj->getProperty("category").toString().toStdString();
        isInst = static_cast<bool>(doObj->getProperty("is_instrument"));
        numIn = doObj->hasProperty("num_inputs") ? static_cast<int>(doObj->getProperty("num_inputs")) : 2;

        std::lock_guard<std::recursive_mutex> lk(mtx);
        auto* cacheEntry = new juce::DynamicObject();
        cacheEntry->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
        cacheEntry->setProperty("plugin_name", juce::String::fromUTF8(pName.c_str()));
        cacheEntry->setProperty("category", juce::String::fromUTF8(effCat.c_str()));
        cacheEntry->setProperty("is_instrument", isInst);
        cacheEntry->setProperty("num_inputs", numIn);
        cacheEntry->setProperty("params", params);
        inspectCache[key] = juce::var(cacheEntry);
        auto* allC = new juce::DynamicObject();
        for (const auto& [k, v] : inspectCache) allC->setProperty(juce::Identifier(juce::String::fromUTF8(k.c_str())), v);
        inspectCacheFile.replaceWithText(juce::JSON::toString(juce::var(allC), false));
    }

    if (pName.empty())
        pName = fs::path(juce::String::fromUTF8(filePath.c_str()).toWideCharPointer()).stem().u8string();
    return proposeSlicesFromParams(pName, filePath, params, manufacturer, effCat, nullptr, isInst, numIn);
}

juce::var GearRegistry::probeAndAddSlicesSync(const std::string& filePath,
                                              const juce::Array<juce::var>& slices,
                                              bool fastMode,
                                              std::function<void()> onDone,
                                              std::string& errOut) {
    const auto tmpSpec = getPedaLMAppDataDir().getChildFile("probe_spec_" + juce::String::toHexString(juce::Random::getSystemRandom().nextInt64()) + ".json");
    auto* specObj = new juce::DynamicObject();
    specObj->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
    specObj->setProperty("fast_mode", fastMode);
    specObj->setProperty("assets_dir", assetsDir.getFullPathName());
    specObj->setProperty("slices", slices);
    tmpSpec.replaceWithText(juce::JSON::toString(juce::var(specObj), false));

    const int timeoutMs = std::max(60000, 20000 + slices.size() * 25000);
    auto data = runProbeWorker({ "probe", tmpSpec.getFullPathName().toStdString() }, timeoutMs, errOut);
    tmpSpec.deleteFile();
    if (!data.isObject()) return {};

    juce::Array<juce::var> added;
    {
        std::lock_guard<std::recursive_mutex> lk(mtx);
        // Map slice name -> user-selected category (default "User")
        std::unordered_map<std::string, std::string> sliceCatByName;
        for (const auto& sv : slices) {
            if (auto* so = sv.getDynamicObject()) {
                const auto sn = trimUtf8(so->getProperty("name").toString().toStdString());
                const auto sc = trimUtf8(so->getProperty("category").toString().toStdString());
                if (!sn.empty())
                    sliceCatByName[sn] = sc.empty() ? std::string("User") : sc;
            }
        }
        if (auto* results = data.getDynamicObject()->getProperty("results").getArray()) {
            for (const auto& rv : *results) {
                auto* ro = rv.getDynamicObject();
                if (!ro) continue;
                const std::string nm = ro->getProperty("name").toString().toStdString();
                if (nm.empty()) continue;
                userProfiles[nm] = ro->getProperty("profile");
                userBindings[nm] = ro->getProperty("binding");
                disabledDevices.erase(nm);

                const std::string cat = sliceCatByName.count(nm) ? sliceCatByName[nm] : std::string("User");
                deviceCategories[nm] = cat;
                if (toLowerAscii(cat) != "user") {
                    bool exists = false;
                    for (const auto& c : customCategories)
                        if (toLowerAscii(c) == toLowerAscii(cat)) { exists = true; break; }
                    if (!exists) customCategories.push_back(cat);
                }
                // Also auto-add newly imported gear to the active custom pool config if one is active
                if (activePoolConfigName != "Default" && poolConfigs.count(activePoolConfigName)) {
                    auto& vec = poolConfigs[activePoolConfigName].devices;
                    if (std::find(vec.begin(), vec.end(), nm) == vec.end())
                        vec.push_back(nm);
                }

                auto* a = new juce::DynamicObject();
                a->setProperty("name", juce::String::fromUTF8(nm.c_str()));
                a->setProperty("slot", ro->getProperty("slot"));
                a->setProperty("category", juce::String::fromUTF8(cat.c_str()));
                a->setProperty("n_audible_knobs", ro->getProperty("n_audible_knobs"));
                a->setProperty("elapsed_s", ro->getProperty("elapsed_s"));
                added.add(juce::var(a));
            }
        }
        saveUserPoolDisk();
    }
    if (onDone) onDone();

    auto* out = new juce::DynamicObject();
    out->setProperty("ok", true);
    out->setProperty("elapsed_s", data.getDynamicObject()->getProperty("elapsed_s"));
    out->setProperty("added", added);
    return juce::var(out);
}

juce::var GearRegistry::getGearPoolJson() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    juce::Array<juce::var> items;
    std::unordered_set<std::string> seen;
    int enabledCnt = 0;

    auto addItem = [&](const std::string& nm, const juce::var& prof, const char* kind, const std::string& bundle, bool removable, const std::string& imgPath = "") {
        if (!seen.insert(nm).second) return;
        auto* po = prof.getDynamicObject();
        std::string offName = po ? po->getProperty("official_name").toString().toStdString() : std::string();
        if (offName.empty() && po) {
            if (auto* l0m = po->getProperty("l0_meta").getDynamicObject())
                offName = l0m->getProperty("archetype").toString().toStdString();
        }
        if (offName.empty() && po) offName = po->getProperty("l0_desc").toString().toStdString();
        if (offName.empty()) offName = nm;

        int nKnobs = 0;
        if (po) {
            if (auto* ka = po->getProperty("knobs").getArray()) {
                for (const auto& kv : *ka) {
                    if (auto* ko = kv.getDynamicObject()) {
                        if (!ko->hasProperty("audible") || static_cast<bool>(ko->getProperty("audible")))
                            ++nKnobs;
                    }
                }
            }
        }
        const bool en = isDeviceInActivePool(nm);
        if (en) ++enabledCnt;

        std::string cat;
        auto itCat = deviceCategories.find(nm);
        if (itCat != deviceCategories.end()) cat = itCat->second;
        else if (removable) cat = "User";

        auto* it = new juce::DynamicObject();
        const std::string dispName = (std::string(kind) == "lv2") ? getDisplayName(nm) : nm;
        const std::string hwOrig = (std::string(kind) == "lv2") ? getHardwareOrigin(nm) : offName;
        const std::string pkName = (std::string(kind) == "lv2") ? getPackName(nm) : std::string("user");

        // Classify engine/format source cleanly for UI source filter (lv2 | aida | nam | vst)
        std::string srcTag = "lv2";
        if (std::string(kind) != "lv2") {
            srcTag = "vst";
        } else {
            auto toLow = [](std::string s) {
                std::transform(s.begin(), s.end(), s.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                return s;
            };
            auto itU = canonicalToUri.find(nm);
            const std::string uriLow = (itU != canonicalToUri.end()) ? toLow(itU->second) : std::string();
            auto itA = canonicalToLv2Asset.find(nm);
            const std::string assetLow = (itA != canonicalToLv2Asset.end()) ? toLow(itA->second.relPath) : std::string();
            if (uriLow.find("rt-neural-generic") != std::string::npos
                || uriLow.find("aida") != std::string::npos
                || assetLow.find("aidax/") != std::string::npos) {
                srcTag = "aida";
            } else if (uriLow.find("neural-amp-modeler") != std::string::npos
                       || assetLow.find(".nam") != std::string::npos) {
                srcTag = "nam";
            }
        }

        it->setProperty("name", juce::String::fromUTF8(nm.c_str()));
        it->setProperty("display_name", juce::String::fromUTF8(dispName.c_str()));
        it->setProperty("official_name", juce::String::fromUTF8(dispName.c_str()));
        it->setProperty("hardware_model", juce::String::fromUTF8(hwOrig.c_str()));
        it->setProperty("pack", juce::String::fromUTF8(pkName.c_str()));
        it->setProperty("source", juce::String::fromUTF8(srcTag.c_str()));
        it->setProperty("kind", kind);
        it->setProperty("slot", po ? po->getProperty("slot") : juce::var(""));
        it->setProperty("category", juce::String::fromUTF8(cat.c_str()));
        it->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
        it->setProperty("image_path", juce::String::fromUTF8(imgPath.c_str()));
        it->setProperty("enabled", en);
        it->setProperty("in_ai_pool", en);
        it->setProperty("removable", removable);
        it->setProperty("n_knobs", nKnobs);
        items.add(juce::var(it));
    };

    auto sortedKeys = [](const auto& m) {
        std::vector<std::string> ks;
        ks.reserve(m.size());
        for (const auto& [k, _] : m) ks.push_back(k);
        std::sort(ks.begin(), ks.end());
        return ks;
    };

    for (const auto& nm : sortedKeys(userProfiles)) {
        if (!userBindings.count(nm)) continue;
        std::string b;
        if (auto itB = userBindings.find(nm); itB != userBindings.end() && itB->second.isObject())
            b = itB->second.getDynamicObject()->getProperty("bundle").toString().toStdString();
        if (b.empty() && userProfiles.at(nm).isObject())
            b = userProfiles.at(nm).getDynamicObject()->getProperty("bundle").toString().toStdString();
        addItem(nm, userProfiles.at(nm), "user_vst3_slice", b, true);
    }

    for (const auto& nm : sortedKeys(lv2Profiles)) {
        auto itU = canonicalToUri.find(nm);
        if (itU != canonicalToUri.end() && installedLv2Uris.count(itU->second)) {
            const bool isAsset = canonicalToLv2Asset.count(nm) > 0;
            if (isAsset && !resolveLv2AssetFile(nm).existsAsFile())
                continue;
            const std::string img = resolveGearImagePath(nm, itU->second, isAsset);
            addItem(nm, lv2Profiles.at(nm), "lv2", "Built-in", false, img);
        }
    }

    // Pool configs list (Default + user-created configs)
    juce::Array<juce::var> cfgArr;
    {
        int defCnt = 0;
        juce::Array<juce::var> defDevs;
        for (const auto& nm : sortedKeys(allProfiles)) {
            if (!disabledDevices.count(nm)) {
                ++defCnt;
                defDevs.add(juce::String::fromUTF8(nm.c_str()));
            }
        }
        auto* dObj = new juce::DynamicObject();
        dObj->setProperty("name", "Default");
        dObj->setProperty("builtin", true);
        dObj->setProperty("count", defCnt);
        dObj->setProperty("devices", defDevs);
        cfgArr.add(juce::var(dObj));
    }
    for (const auto& [cname, pc] : poolConfigs) {
        if (pc.builtin || cname == "Default") continue;
        juce::Array<juce::var> cDevs;
        for (const auto& dn : pc.devices)
            if (allProfiles.count(dn)) cDevs.add(juce::String::fromUTF8(dn.c_str()));
        auto* cObj = new juce::DynamicObject();
        cObj->setProperty("name", juce::String::fromUTF8(cname.c_str()));
        cObj->setProperty("builtin", false);
        cObj->setProperty("count", cDevs.size());
        cObj->setProperty("devices", cDevs);
        cfgArr.add(juce::var(cObj));
    }

    juce::Array<juce::var> catsArr;
    catsArr.add("User");
    for (const auto& c : customCategories)
        catsArr.add(juce::String::fromUTF8(c.c_str()));

    auto* root = new juce::DynamicObject();
    root->setProperty("ok", true);
    root->setProperty("total", items.size());
    root->setProperty("enabled_count", enabledCnt);
    root->setProperty("installed_pack", juce::String::fromUTF8(installedPackName.c_str()));
    root->setProperty("user_lv2_dir", userLv2Dir.getFullPathName());
    root->setProperty("active_pool_config", juce::String::fromUTF8(activePoolConfigName.c_str()));
    root->setProperty("pool_configs", cfgArr);
    root->setProperty("custom_categories", catsArr);
    root->setProperty("items", items);
    root->setProperty("inventory", inventorySummary());
    return juce::var(root);
}

juce::var GearRegistry::getScannerPluginsJson() const {
    const auto pinfo = discoverAllPluginPaths();
    std::vector<std::string> vst3Dirs;
    if (auto* arr = pinfo.getDynamicObject()->getProperty("vst3_dirs").getArray()) {
        for (const auto& v : *arr) vst3Dirs.push_back(v.toString().toStdString());
    }
    const auto diskVst3 = scanVst3BundlesOnDisk(vst3Dirs);

    std::lock_guard<std::recursive_mutex> lk(mtx);
    std::unordered_map<std::string, std::vector<std::string>> userByFile;
    for (const auto& [nm, bind] : userBindings) {
        if (auto* bo = bind.getDynamicObject()) {
            const std::string fp = toLowerAscii(bo->getProperty("file").toString().toStdString());
            if (!fp.empty()) userByFile[fp].push_back(nm);
        }
    }

    std::unordered_map<std::string, juce::DynamicObject*> scannedMetaByFile;
    for (const auto& sv : scannedVst3Items) {
        if (auto* so = sv.getDynamicObject()) {
            const std::string fp = toLowerAscii(so->getProperty("file").toString().toStdString());
            if (!fp.empty()) scannedMetaByFile[fp] = so;
        }
    }

    juce::Array<juce::var> plugins;
    std::unordered_set<std::string> seenFiles;

    for (const auto& bv : diskVst3) {
        auto* b = bv.getDynamicObject();
        if (!b) continue;
        const std::string fp = b->getProperty("file").toString().toStdString();
        const std::string k = toLowerAscii(fp);
        if (!seenFiles.insert(k).second) continue;
        auto* meta = scannedMetaByFile.count(k) ? scannedMetaByFile[k] : nullptr;
        if (meta && static_cast<bool>(meta->getProperty("is_instrument"))) continue;
        if (static_cast<bool>(b->getProperty("is_instrument"))) continue;
        if (inspectCache.count(k)) {
            if (auto* co = inspectCache.at(k).getDynamicObject()) {
                if (static_cast<bool>(co->getProperty("is_instrument"))
                    || (co->hasProperty("num_inputs") && static_cast<int>(co->getProperty("num_inputs")) <= 0))
                    continue;
            }
        }
        const std::string dispName = (meta && meta->getProperty("name").toString().isNotEmpty())
            ? meta->getProperty("name").toString().toStdString()
            : b->getProperty("name").toString().toStdString();
        const std::string dispCat = (meta && meta->getProperty("category").toString().isNotEmpty())
            ? meta->getProperty("category").toString().toStdString()
            : b->getProperty("category_hint").toString().toStdString();
        if (isLikelyNonEffectName(dispName, dispCat)) continue;

        const std::string bname = b->getProperty("bundle").toString().toStdString();
        const auto& uNames = userByFile[k];

        std::string status = "available";
        int sliceCnt = 0, activeCnt = 0;
        if (!uNames.empty()) {
            status = "user_sliced";
            sliceCnt = static_cast<int>(uNames.size());
            for (const auto& n : uNames) if (isDeviceInActivePool(n)) ++activeCnt;
        }

        auto* p = new juce::DynamicObject();
        p->setProperty("name", (meta && meta->getProperty("name").toString().isNotEmpty()) ? meta->getProperty("name") : b->getProperty("name"));
        p->setProperty("bundle", juce::String::fromUTF8(bname.c_str()));
        p->setProperty("file", juce::String::fromUTF8(fp.c_str()));
        p->setProperty("uri", "");
        p->setProperty("format", "vst3");
        std::string mfg = (meta && meta->getProperty("manufacturer").toString().isNotEmpty())
            ? meta->getProperty("manufacturer").toString().toStdString()
            : b->getProperty("manufacturer_hint").toString().toStdString();
        p->setProperty("manufacturer", juce::String::fromUTF8((mfg.empty() ? "VST3" : mfg).c_str()));
        p->setProperty("category", (meta && meta->getProperty("category").toString().isNotEmpty()) ? meta->getProperty("category") : juce::var("Fx"));
        p->setProperty("source_dir", b->getProperty("source_dir"));
        p->setProperty("status", juce::String(status));
        p->setProperty("slice_count", sliceCnt);
        p->setProperty("active_slice_count", activeCnt);
        plugins.add(juce::var(p));
    }

    auto* root = new juce::DynamicObject();
    root->setProperty("ok", true);
    root->setProperty("paths", pinfo);
    root->setProperty("count", plugins.size());
    root->setProperty("plugins", plugins);
    return juce::var(root);
}

juce::var GearRegistry::inspectPlugin(const juce::var& req, int& httpStatusOut) {
    httpStatusOut = 200;
    auto* ro = req.getDynamicObject();
    if (!ro) {
        httpStatusOut = 400;
        auto* e = new juce::DynamicObject(); e->setProperty("detail", "Invalid inspect request"); return juce::var(e);
    }
    const std::string fmt = toLowerAscii(ro->getProperty("format").toString().toStdString());
    const std::string file = ro->getProperty("file").toString().toStdString();
    const std::string uri = ro->getProperty("uri").toString().toStdString();
    const std::string name = ro->getProperty("name").toString().toStdString();
    const std::string mfg = ro->getProperty("manufacturer").toString().toStdString();
    const std::string cat = ro->getProperty("category").toString().toStdString();
    const bool force = static_cast<bool>(ro->getProperty("force"));

    if (fmt == "lv2" || (!uri.empty() && file.empty())) {
        std::lock_guard<std::recursive_mutex> lk(mtx);
        std::string nm = !name.empty() ? name : (uriToCanonical.count(uri) ? uriToCanonical[uri] : std::string());
        auto itP = lv2Profiles.find(nm);
        if (itP == lv2Profiles.end()) {
            httpStatusOut = 404;
            auto* e = new juce::DynamicObject();
            e->setProperty("detail", "LV2 plugin not found in catalog: " + juce::String::fromUTF8((nm.empty() ? uri : nm).c_str()));
            return juce::var(e);
        }
        auto* po = itP->second.getDynamicObject();
        std::string pTags;
        if (auto* pv3 = po->getProperty("psycho_v3").getDynamicObject())
            pTags = pv3->getProperty("compact_str").toString().toStdString();
        std::string offName;
        if (auto* l0m = po->getProperty("l0_meta").getDynamicObject())
            offName = l0m->getProperty("archetype").toString().toStdString();
        if (offName.empty()) offName = po->getProperty("l0_desc").toString().toStdString();
        if (offName.empty()) offName = nm;

        juce::Array<juce::var> knobs;
        if (auto* ka = po->getProperty("knobs").getArray()) {
            for (int i = 0; i < std::min(12, ka->size()); ++i) {
                if (auto* ko = (*ka)[i].getDynamicObject()) {
                    const std::string kSym = ko->getProperty("symbol").toString().toStdString();
                    const std::string kLow = toLowerAscii(kSym);
                    if (kLow == "bypass" || kLow == "lv2_enabled" || kLow == "lv2_freewheel" || kLow == "enabled" || kLow == "enable" || kLow == "buffered")
                        continue;
                    const std::string kCardNm = trimUtf8(ko->getProperty("name").toString().toStdString());
                    const std::string kLbl = resolveHardwareKnobLabel(nm, kSym, kCardNm, {});
                    auto* kk = new juce::DynamicObject();
                    kk->setProperty("symbol", ko->getProperty("symbol"));
                    kk->setProperty("juce_name", juce::String::fromUTF8(kLbl.c_str()));
                    kk->setProperty("display_label", juce::String::fromUTF8(kLbl.c_str()));
                    knobs.add(juce::var(kk));
                }
            }
        }
        auto* sl = new juce::DynamicObject();
        sl->setProperty("slice_id", juce::String::fromUTF8(nm.c_str()));
        sl->setProperty("name", juce::String::fromUTF8(nm.c_str()));
        sl->setProperty("official_name", juce::String::fromUTF8(offName.c_str()));
        sl->setProperty("slot", po->getProperty("slot"));
        sl->setProperty("selected", !disabledDevices.count(nm));
        sl->setProperty("already_in_pool", !disabledDevices.count(nm));
        sl->setProperty("psycho_tags", juce::String::fromUTF8(pTags.c_str()));
        sl->setProperty("knobs", knobs);
        juce::Array<juce::var> slices; slices.add(juce::var(sl));

        auto* out = new juce::DynamicObject();
        out->setProperty("ok", true);
        out->setProperty("plugin_name", juce::String::fromUTF8(nm.c_str()));
        out->setProperty("bundle", juce::String::fromUTF8(nm.c_str()));
        out->setProperty("file", "");
        out->setProperty("uri", juce::String::fromUTF8((!uri.empty() ? uri : canonicalToUri[nm]).c_str()));
        out->setProperty("manufacturer", "MOD Desktop LV2");
        out->setProperty("is_multi_module", false);
        out->setProperty("source_kind", "curated_lv2");
        out->setProperty("eligible", true);
        out->setProperty("param_count", po->getProperty("knobs").isArray() ? po->getProperty("knobs").getArray()->size() : 0);
        out->setProperty("slices", slices);
        return juce::var(out);
    }

    if (file.empty()) {
        httpStatusOut = 400;
        auto* e = new juce::DynamicObject(); e->setProperty("detail", "Missing VST3 file path"); return juce::var(e);
    }

    // Zero NDSP prior: ALL third-party VST3 plugins (including Neural DSP) go through generic crash-isolated inspection & slicing!
    std::string err;
    auto res = inspectVst3WithWorker(file, name, mfg, cat, force, err);
    if (!res.isObject()) {
        httpStatusOut = 500;
        auto* e = new juce::DynamicObject(); e->setProperty("detail", juce::String::fromUTF8(err.c_str())); return juce::var(e);
    }
    auto* resObj = res.getDynamicObject();
    resObj->setProperty("ok", true);
    {
        std::lock_guard<std::recursive_mutex> lk(mtx);
        if (auto* slices = resObj->getProperty("slices").getArray()) {
            for (auto& sv : *slices) {
                if (auto* so = sv.getDynamicObject()) {
                    const std::string nm = so->getProperty("name").toString().toStdString();
                    if (userProfiles.count(nm)) {
                        so->setProperty("already_in_pool", !disabledDevices.count(nm));
                        so->setProperty("selected", !disabledDevices.count(nm));
                        std::string pTags;
                        if (auto* pv3 = userProfiles[nm].getDynamicObject()->getProperty("psycho_v3").getDynamicObject())
                            pTags = pv3->getProperty("compact_str").toString().toStdString();
                        so->setProperty("psycho_tags", juce::String::fromUTF8(pTags.c_str()));
                    } else {
                        so->setProperty("already_in_pool", false);
                        so->setProperty("psycho_tags", "");
                    }
                }
            }
        }
    }
    return res;
}

juce::var GearRegistry::sliceAndAdd(const juce::var& req, std::function<void()> onPoolChanged, int& httpStatusOut) {
    httpStatusOut = 200;
    auto* ro = req.getDynamicObject();
    if (!ro) {
        httpStatusOut = 400;
        auto* e = new juce::DynamicObject(); e->setProperty("detail", "Invalid request"); return juce::var(e);
    }
    const bool curatedToggle = static_cast<bool>(ro->getProperty("curated_toggle"));
    auto* slicesArr = ro->getProperty("slices").getArray();

    if (curatedToggle) {
        std::vector<std::string> enNames, disNames;
        if (slicesArr) {
            for (const auto& sv : *slicesArr) {
                if (auto* so = sv.getDynamicObject()) {
                    const std::string nm = so->getProperty("name").toString().toStdString();
                    if (nm.empty()) continue;
                    if (static_cast<bool>(so->getProperty("selected"))) enNames.push_back(nm);
                    else disNames.push_back(nm);
                }
            }
        }
        if (!enNames.empty()) setDevicesEnabled(enNames, true);
        if (!disNames.empty()) setDevicesEnabled(disNames, false);
        rebuildUnifiedIndex();
        if (onPoolChanged) onPoolChanged();

        auto* out = new juce::DynamicObject();
        out->setProperty("ok", true);
        out->setProperty("mode", "curated_toggle");
        out->setProperty("enabled_count", static_cast<int>(enNames.size()));
        out->setProperty("disabled_count", static_cast<int>(disNames.size()));
        out->setProperty("kv_cache_needs_refresh", true);
        out->setProperty("inventory", inventorySummary());
        return juce::var(out);
    }

    const std::string file = ro->getProperty("file").toString().toStdString();
    if (file.empty()) {
        httpStatusOut = 400;
        auto* e = new juce::DynamicObject(); e->setProperty("detail", "Missing VST3 file path"); return juce::var(e);
    }
    const std::string targetCategory = ro->hasProperty("category")
        ? trimUtf8(ro->getProperty("category").toString().toStdString())
        : std::string("User");
    juce::Array<juce::var> selectedSlices;
    if (slicesArr) {
        for (const auto& sv : *slicesArr) {
            if (auto* so = sv.getDynamicObject()) {
                if (!so->hasProperty("selected") || static_cast<bool>(so->getProperty("selected"))) {
                    juce::var cloned = sv.clone();
                    if (auto* co = cloned.getDynamicObject()) {
                        if (!co->hasProperty("category") || co->getProperty("category").toString().trim().isEmpty())
                            co->setProperty("category", juce::String::fromUTF8((targetCategory.empty() ? "User" : targetCategory).c_str()));
                    }
                    selectedSlices.add(cloned);
                }
            }
        }
    }
    if (selectedSlices.isEmpty()) {
        httpStatusOut = 400;
        auto* e = new juce::DynamicObject(); e->setProperty("detail", "No slices selected"); return juce::var(e);
    }

    // Server-side Guitar-FX Suitability & Complexity Gatekeeper enforcement
    auto* firstMeta = selectedSlices[0].getDynamicObject();
    std::string checkName = firstMeta->getProperty("official_name").toString().toStdString();
    if (checkName.empty())
        checkName = fs::path(juce::String::fromUTF8(file.c_str()).toWideCharPointer()).stem().u8string();
    const std::string checkMfg = firstMeta->getProperty("manufacturer").toString().toStdString();
    juce::Array<juce::var> checkParams;
    if (auto* ka = firstMeta->getProperty("knobs").getArray()) checkParams = *ka;
    bool anyModular = false;
    for (const auto& sv : selectedSlices)
        if (auto* so = sv.getDynamicObject(); so && !static_cast<bool>(so->getProperty("is_whole_plugin")))
            anyModular = true;
    const auto suit = evaluatePluginGuitarFxSuitability(checkName, checkMfg, "Fx", checkParams, anyModular, selectedSlices, false);
    if (!static_cast<bool>(suit.getDynamicObject()->getProperty("eligible"))) {
        httpStatusOut = 400;
        auto* e = new juce::DynamicObject();
        e->setProperty("detail", suit.getDynamicObject()->getProperty("reject_reason"));
        return juce::var(e);
    }

    const bool fastMode = static_cast<bool>(ro->getProperty("fast_mode"));
    const bool asyncJob = static_cast<bool>(ro->getProperty("async_job"));
    auto onDoneWrap = [this, onPoolChanged]() {
        rebuildUnifiedIndex();
        if (onPoolChanged) onPoolChanged();
    };

    if (asyncJob) {
        const std::string jid = "job_" + std::to_string(++jobCounter);
        {
            std::lock_guard<std::mutex> lk(jobsMtx);
            ProbeJobState st;
            st.id = jid;
            st.file = file;
            st.status = "running";
            st.totalSlices = selectedSlices.size();
            st.startedAt = nowSec();
            jobs[jid] = st;
        }
        probePool->addJob([this, jid, file, selectedSlices, fastMode, onDoneWrap]() {
            std::string err;
            auto res = probeAndAddSlicesSync(file, selectedSlices, fastMode, onDoneWrap, err);
            std::lock_guard<std::mutex> lk(jobsMtx);
            auto it = jobs.find(jid);
            if (it != jobs.end()) {
                it->second.finishedAt = nowSec();
                if (res.isObject()) {
                    it->second.status = "done";
                    it->second.doneSlices = selectedSlices.size();
                    it->second.result = res;
                } else {
                    it->second.status = "error";
                    it->second.error = err;
                }
            }
        });

        auto* out = new juce::DynamicObject();
        out->setProperty("ok", true);
        out->setProperty("async", true);
        out->setProperty("job_id", juce::String(jid));
        out->setProperty("total_slices", selectedSlices.size());
        out->setProperty("kv_cache_needs_refresh", true);
        return juce::var(out);
    }

    std::string err;
    auto res = probeAndAddSlicesSync(file, selectedSlices, fastMode, onDoneWrap, err);
    if (!res.isObject()) {
        httpStatusOut = 500;
        auto* e = new juce::DynamicObject(); e->setProperty("detail", juce::String::fromUTF8(err.c_str())); return juce::var(e);
    }
    res.getDynamicObject()->setProperty("kv_cache_needs_refresh", true);
    res.getDynamicObject()->setProperty("inventory", inventorySummary());
    return res;
}

juce::var GearRegistry::getProbeJob(const std::string& jobId, bool& foundOut) const {
    std::lock_guard<std::mutex> lk(jobsMtx);
    auto it = jobs.find(jobId);
    if (it == jobs.end()) {
        foundOut = false;
        return {};
    }
    foundOut = true;
    const auto& j = it->second;
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", true);
    o->setProperty("id", juce::String(j.id));
    o->setProperty("file", juce::String::fromUTF8(j.file.c_str()));
    o->setProperty("status", juce::String(j.status));
    o->setProperty("total_slices", j.totalSlices);
    o->setProperty("done_slices", j.doneSlices);
    o->setProperty("result", j.result);
    o->setProperty("error", juce::String::fromUTF8(j.error.c_str()));
    o->setProperty("inventory", inventorySummary());
    return juce::var(o);
}

void GearRegistry::setDevicesEnabled(const std::vector<std::string>& names, bool enabled) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    if (activePoolConfigName == "Default") {
        for (const auto& n : names) {
            if (enabled) disabledDevices.erase(n);
            else disabledDevices.insert(n);
        }
    } else if (poolConfigs.count(activePoolConfigName)) {
        auto& vec = poolConfigs[activePoolConfigName].devices;
        for (const auto& n : names) {
            auto it = std::find(vec.begin(), vec.end(), n);
            if (enabled && it == vec.end()) vec.push_back(n);
            else if (!enabled && it != vec.end()) vec.erase(it);
        }
        std::sort(vec.begin(), vec.end());
    }
    saveUserPoolDisk();
}

bool GearRegistry::removeUserDevice(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    bool removed = false;
    if (userProfiles.erase(name) > 0) removed = true;
    if (userBindings.erase(name) > 0) removed = true;
    disabledDevices.erase(name);
    deviceCategories.erase(name);
    for (auto& [_, pc] : poolConfigs) {
        pc.devices.erase(std::remove(pc.devices.begin(), pc.devices.end(), name), pc.devices.end());
    }
    if (removed) saveUserPoolDisk();
    return removed;
}

juce::var GearRegistry::getPresetsJson() const {
    std::lock_guard<std::recursive_mutex> lk(mtx);
    ensureDefaultUserConfigs();

    juce::Array<juce::var> out;
    const auto pf = presetsFile();
    if (pf.existsAsFile()) {
        const auto saved = juce::JSON::parse(pf.loadFileAsString());
        if (auto* arr = saved.getArray()) {
            for (const auto& sp : *arr) {
                if (auto* so = sp.getDynamicObject()) {
                    const auto nm = so->getProperty("name").toString();
                    const auto dsl = so->getProperty("dsl").toString();
                    if (nm.isEmpty() || dsl.isEmpty()) continue;
                    // For factory presets, verify all referenced LV2 plugins exist on this machine
                    if (static_cast<bool>(so->getProperty("factory"))) {
                        auto parsed = parseSpDsl(dsl.toStdString());
                        if (!parsed.ok) continue;
                        bool allFound = true;
                        if (auto* blks = parsed.board.getDynamicObject()->getProperty("blocks").getArray()) {
                            for (const auto& bv : *blks) {
                                if (auto* bo = bv.getDynamicObject()) {
                                    if (resolveCanonicalName(bo->getProperty("plugin").toString().toStdString()).empty()) {
                                        allFound = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if (!allFound) continue;
                    }
                    auto* o = new juce::DynamicObject();
                    const auto cat = so->getProperty("category").toString();
                    o->setProperty("category", cat.isNotEmpty() ? cat : juce::String("User"));
                    o->setProperty("name", nm);
                    o->setProperty("dsl", dsl);
                    if (so->hasProperty("factory"))
                        o->setProperty("factory", so->getProperty("factory"));
                    if (so->hasProperty("astra_score"))
                        o->setProperty("astra_score", so->getProperty("astra_score"));
                    out.add(juce::var(o));
                }
            }
        }
    }

    auto* root = new juce::DynamicObject();
    root->setProperty("ok", true);
    root->setProperty("presets", out);
    return juce::var(root);
}

juce::var GearRegistry::savePreset(const std::string& category, const std::string& name, const std::string& dsl) {
    const auto pf = presetsFile();
    juce::Array<juce::var> cur;
    if (pf.existsAsFile()) {
        const auto parsed = juce::JSON::parse(pf.loadFileAsString());
        if (auto* a = parsed.getArray()) {
            const std::string targetLow = toLowerAscii(trimUtf8(name));
            for (const auto& v : *a) {
                if (auto* vo = v.getDynamicObject()) {
                    if (toLowerAscii(vo->getProperty("name").toString().toStdString()) != targetLow)
                        cur.add(v);
                }
            }
        }
    }
    auto* entry = new juce::DynamicObject();
    const std::string cat = trimUtf8(category);
    entry->setProperty("category", juce::String::fromUTF8((cat.empty() ? "User" : cat).c_str()));
    entry->setProperty("name", juce::String::fromUTF8(trimUtf8(name).c_str()));
    entry->setProperty("dsl", juce::String::fromUTF8(trimUtf8(dsl).c_str()));
    cur.add(juce::var(entry));
    pf.replaceWithText(juce::JSON::toString(juce::var(cur), false));

    auto* out = new juce::DynamicObject();
    out->setProperty("ok", true);
    out->setProperty("count", cur.size());
    return juce::var(out);
}

bool GearRegistry::detectHasNvidiaCudaGpu() {
    static const bool kHasCuda = []() -> bool {
#ifdef _WIN32
        HMODULE hm = LoadLibraryW(L"nvcuda.dll");
        if (!hm) return false;
        using FnCuInit = int(__stdcall*)(unsigned int);
        using FnCuDeviceGetCount = int(__stdcall*)(int*);
        auto fnInit = reinterpret_cast<FnCuInit>(GetProcAddress(hm, "cuInit"));
        auto fnCount = reinterpret_cast<FnCuDeviceGetCount>(GetProcAddress(hm, "cuDeviceGetCount"));
        int cnt = 0;
        const bool ok = (fnInit && fnCount && fnInit(0) == 0 && fnCount(&cnt) == 0 && cnt > 0);
        FreeLibrary(hm);
        return ok;
#else
        return false;
#endif
    }();
    return kHasCuda;
}

std::string GearRegistry::loadSavedComputeDevice() {
    const std::string envDev = toLowerAscii(trimUtf8(juce::SystemStats::getEnvironmentVariable("PEDALM_COMPUTE_DEVICE", "").toStdString()));
    if (envDev == "gpu" || envDev == "cpu") return envDev;
    const auto sf = settingsFile();
    if (sf.existsAsFile()) {
        const auto d = juce::JSON::parse(sf.loadFileAsString());
        if (auto* o = d.getDynamicObject()) {
            const std::string dev = toLowerAscii(trimUtf8(o->getProperty("compute_device").toString().toStdString()));
            if (dev == "cpu") return "cpu";
            if (dev == "gpu") return detectHasNvidiaCudaGpu() ? "gpu" : "cpu";
        }
    }
    return detectHasNvidiaCudaGpu() ? "gpu" : "cpu";
}

void GearRegistry::saveComputeDevice(const std::string& dev) {
    const auto sf = settingsFile();
    juce::var cur = sf.existsAsFile() ? juce::JSON::parse(sf.loadFileAsString()) : juce::var();
    if (!cur.isObject()) cur = juce::var(new juce::DynamicObject());
    cur.getDynamicObject()->setProperty("compute_device", juce::String(dev));
    sf.replaceWithText(juce::JSON::toString(cur, false));
}

double GearRegistry::loadSavedTemperature() {
    const auto sf = settingsFile();
    if (sf.existsAsFile()) {
        const auto d = juce::JSON::parse(sf.loadFileAsString());
        if (auto* o = d.getDynamicObject(); o && o->hasProperty("temperature"))
            return std::clamp(static_cast<double>(o->getProperty("temperature")), 0.0, 1.0);
    }
    return 0.0;
}

double GearRegistry::saveTemperature(double temp) {
    const double t = roundN(std::clamp(temp, 0.0, 1.0), 2);
    const auto sf = settingsFile();
    juce::var cur = sf.existsAsFile() ? juce::JSON::parse(sf.loadFileAsString()) : juce::var();
    if (!cur.isObject()) cur = juce::var(new juce::DynamicObject());
    cur.getDynamicObject()->setProperty("temperature", t);
    sf.replaceWithText(juce::JSON::toString(cur, false));
    return t;
}

juce::File GearRegistry::runtimeKvCacheDir() {
    auto d = getPedaLMAppDataDir().getChildFile("kv_cache");
    if (!d.isDirectory()) d.createDirectory();
    return d;
}

std::string GearRegistry::computeKvCacheKey(const std::string& modelFileName, const std::string& sysPrompt) {
    // Format version tag "v3_q8_fa_ctx32k" guarantees unified GPU+CPU Q8_0 + Flash-Attn + 32K ctx binary compatibility
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const std::string& s) {
        for (unsigned char c : s) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        h ^= 0xFF;
        h *= 1099511628211ULL;
    };
    mix("v3_q8_fa_ctx32k");
    mix(modelFileName);
    mix(sysPrompt);
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << h;
    return oss.str();
}

std::string GearRegistry::kvBinFilenameForKey(const std::string& key) {
    return "kv_" + key + ".bin";
}

std::string GearRegistry::kvMetaFilenameForKey(const std::string& key) {
    return "kv_" + key + ".json";
}

void GearRegistry::pruneOldKvCaches(const std::string& keepKey, int maxKeep) {
    const auto dir = runtimeKvCacheDir();
    if (!dir.isDirectory()) return;

    // Clean up obsolete pre-v2 legacy single-file caches once a v2 content-addressed cache is stored
    for (const char* legacy : { "pedalm_user_pool_kv.bin", "user_pool_meta.json", "pedalm_default_121_kv.bin", "default_121_meta.json" }) {
        auto lf = dir.getChildFile(legacy);
        if (lf.existsAsFile()) lf.deleteFile();
    }

    auto bins = dir.findChildFiles(juce::File::findFiles, false, "kv_*.bin");
    std::vector<std::pair<juce::int64, juce::File>> entries;
    entries.reserve(static_cast<size_t>(bins.size()));
    const juce::String keepBin = juce::String::fromUTF8(kvBinFilenameForKey(keepKey).c_str());
    for (const auto& f : bins) {
        const juce::int64 ts = (f.getFileName() == keepBin) ? std::numeric_limits<juce::int64>::max()
                                                            : f.getLastModificationTime().toMilliseconds();
        entries.emplace_back(ts, f);
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    const int limit = std::max(1, maxKeep);
    for (size_t i = static_cast<size_t>(limit); i < entries.size(); ++i) {
        const auto& binF = entries[i].second;
        const auto metaF = dir.getChildFile(binF.getFileNameWithoutExtension() + ".json");
        binF.deleteFile();
        if (metaF.existsAsFile()) metaF.deleteFile();
    }
}

std::vector<std::string> GearRegistry::loadSavedUserPoolNames() {
    std::vector<std::string> out;
    const auto dir = runtimeKvCacheDir();
    juce::File mf = dir.getChildFile("user_pool_meta.json");
    if (!mf.existsAsFile()) {
        auto metas = dir.findChildFiles(juce::File::findFiles, false, "kv_*.json");
        juce::int64 bestTs = -1;
        for (const auto& cand : metas) {
            const auto ts = cand.getLastModificationTime().toMilliseconds();
            if (ts > bestTs) { bestTs = ts; mf = cand; }
        }
    }
    if (mf.existsAsFile()) {
        const auto d = juce::JSON::parse(mf.loadFileAsString());
        if (auto* o = d.getDynamicObject()) {
            if (auto* arr = o->getProperty("active_names").getArray()) {
                for (const auto& v : *arr) out.push_back(v.toString().toStdString());
            }
        }
    }
    return out;
}

} // namespace pedalm::engine
