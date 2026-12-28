#include "DawScanner.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#ifdef _WIN32
#include <windows.h>
#endif

namespace fs = std::filesystem;

namespace pedalm::engine {
namespace {

std::string toLower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n' || s[a] == '"' || s[a] == '\'')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n' || s[b - 1] == '"' || s[b - 1] == '\'')) --b;
    return s.substr(a, b - a);
}

std::string normDir(const std::string& raw) {
    std::string s = trim(raw);
    while (s.size() > 1 && (s.back() == '\\' || s.back() == '/')) s.pop_back();
    if (s.size() == 2 && s[1] == ':') s.push_back('\\');
    if (s.empty()) return {};
    try {
        return fs::path(juce::String::fromUTF8(s.c_str()).toWideCharPointer()).lexically_normal().u8string();
    } catch (...) {
        return s;
    }
}

bool dirExistsUtf8(const std::string& p) {
    if (p.empty()) return false;
    std::error_code ec;
    return fs::is_directory(fs::path(juce::String::fromUTF8(p.c_str()).toWideCharPointer()), ec);
}

bool dirHasAnyVst3(const std::string& p, bool recursive) {
    if (!dirExistsUtf8(p)) return false;
    std::error_code ec;
    const fs::path root(juce::String::fromUTF8(p.c_str()).toWideCharPointer());
    if (!recursive) {
        for (const auto& entry : fs::directory_iterator(root, fs::directory_options::skip_permission_denied, ec)) {
            const auto name = toLower(entry.path().filename().u8string());
            if (name.size() > 5 && name.compare(name.size() - 5, 5, ".vst3") == 0)
                return true;
        }
        return false;
    }
    int visited = 0;
    for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (++visited > 600) break;
        const auto name = toLower(it->path().filename().u8string());
        if (name.size() > 5 && name.compare(name.size() - 5, 5, ".vst3") == 0)
            return true;
        if (it.depth() >= 2) it.disable_recursion_pending();
    }
    return false;
}

std::string getEnvUtf8(const char* name, const char* fallback = "") {
    const auto s = juce::SystemStats::getEnvironmentVariable(name, fallback);
    return s.toStdString();
}

struct RawPathEntry {
    std::string path;
    std::string daw;
    std::string format; // "vst3" | "lv2" | "vst2_detected"
    bool hostable = false;
    bool exists = false;
    std::string source;
    bool custom = false;
};

void parseCubasePaths(const fs::path& roaming, std::vector<RawPathEntry>& out) {
    std::error_code ec;
    const fs::path steinberg = roaming / "Steinberg";
    if (fs::is_directory(steinberg, ec)) {
        for (const auto& entry : fs::directory_iterator(steinberg, fs::directory_options::skip_permission_denied, ec)) {
            if (!entry.is_directory(ec)) continue;
            const std::string dawName = entry.path().filename().u8string();
            const std::string low = toLower(dawName);
            if (low.find("cubase") == std::string::npos && low.find("nuendo") == std::string::npos && low.find("wavelab") == std::string::npos)
                continue;

            for (const auto& f : fs::directory_iterator(entry.path(), fs::directory_options::skip_permission_denied, ec)) {
                if (!f.is_regular_file(ec)) continue;
                const std::string fn = f.path().filename().u8string();
                const std::string fnLow = toLower(fn);

                // 1) Vst2xPlugin SearchPaths*.xml
                if (fnLow.rfind("vst2xplugin searchpaths", 0) == 0 && fnLow.size() > 4 && fnLow.substr(fnLow.size() - 4) == ".xml") {
                    juce::File jf(juce::String::fromUTF8(f.path().u8string().c_str()));
                    if (auto xml = juce::XmlDocument::parse(jf)) {
                        std::function<void(const juce::XmlElement*)> walk;
                        walk = [&](const juce::XmlElement* el) {
                            if (!el) return;
                            if (el->hasTagName("obj") && el->getStringAttribute("class") == "FNPath") {
                                std::string nameVal, pathVal;
                                for (auto* ch = el->getFirstChildElement(); ch != nullptr; ch = ch->getNextElement()) {
                                    if (ch->hasTagName("string")) {
                                        const auto k = ch->getStringAttribute("name");
                                        const auto v = ch->getStringAttribute("value").toStdString();
                                        if (k == "Name") nameVal = v;
                                        else if (k == "Path") pathVal = v;
                                    }
                                }
                                if (!pathVal.empty()) {
                                    std::string joined = nameVal.empty() ? pathVal : (pathVal + "\\" + nameVal);
                                    std::string full = normDir(joined);
                                    if (!full.empty()) {
                                        const bool isV3 = toLower(full).find("vst3") != std::string::npos;
                                        out.push_back({ full, dawName, isV3 ? "vst3" : "vst2_detected", isV3, dirExistsUtf8(full), fn, false });
                                    }
                                }
                            }
                            for (auto* ch = el->getFirstChildElement(); ch != nullptr; ch = ch->getNextElement())
                                walk(ch);
                        };
                        walk(xml.get());
                    }
                }
                // 2) VstPlugInfo*.xml
                else if (fnLow.rfind("vstpluginfo", 0) == 0 && fnLow.size() > 4 && fnLow.substr(fnLow.size() - 4) == ".xml") {
                    juce::File jf(juce::String::fromUTF8(f.path().u8string().c_str()));
                    const std::string txt = jf.loadFileAsString().toStdString();
                    static const std::regex kVst3Re(R"(([A-Za-z]:\\[^"<>\r\n]+?\.vst3))", std::regex::icase);
                    for (auto it = std::sregex_iterator(txt.begin(), txt.end(), kVst3Re); it != std::sregex_iterator(); ++it) {
                        const std::string m = (*it)[1].str();
                        if (toLower(m).find("cubase plug-in set") != std::string::npos) continue;
                        const auto pos = m.find_last_of("\\/");
                        if (pos != std::string::npos) {
                            const std::string parent = normDir(m.substr(0, pos));
                            if (!parent.empty())
                                out.push_back({ parent, dawName, "vst3", true, dirExistsUtf8(parent), fn, false });
                        }
                    }
                }
            }
        }
    }

    // 3) Steinberg Program Files VST3 dirs
    const fs::path pf(juce::String::fromUTF8(getEnvUtf8("ProgramFiles", R"(C:\Program Files)").c_str()).toWideCharPointer());
    for (const fs::path& stDir : { pf / "Common Files" / "Steinberg", pf / "Steinberg" }) {
        if (!fs::is_directory(stDir, ec)) continue;
        for (auto it = fs::recursive_directory_iterator(stDir, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (it->is_directory(ec) && toLower(it->path().filename().u8string()) == "vst3") {
                const std::string p = normDir(it->path().u8string());
                if (!p.empty())
                    out.push_back({ p, "Steinberg", "vst3", true, true, "Steinberg install", false });
                it.disable_recursion_pending();
            } else if (it.depth() >= 3) {
                it.disable_recursion_pending();
            }
        }
    }
}

void parseReaperPaths(const fs::path& roaming, std::vector<RawPathEntry>& out) {
    std::error_code ec;
    const fs::path ini = roaming / "REAPER" / "reaper.ini";
    if (!fs::is_regular_file(ini, ec)) return;
    juce::File jf(juce::String::fromUTF8(ini.u8string().c_str()));
    std::istringstream iss(jf.loadFileAsString().toStdString());
    std::string line;
    while (std::getline(iss, line)) {
        line = trim(line);
        const std::string low = toLower(line);
        if (low.rfind("vstpath=", 0) == 0 || low.rfind("vstpath64=", 0) == 0 || low.rfind("lv2path=", 0) == 0) {
            const auto eq = line.find('=');
            const bool isLv2 = low.rfind("lv2", 0) == 0;
            const std::string val = line.substr(eq + 1);
            size_t start = 0;
            while (start <= val.size()) {
                const auto semi = val.find(';', start);
                const std::string np = normDir(semi == std::string::npos ? val.substr(start) : val.substr(start, semi - start));
                if (!np.empty()) {
                    const bool exists = dirExistsUtf8(np);
                    const bool hasV3 = !isLv2 && exists && dirHasAnyVst3(np, true);
                    const std::string effFmt = isLv2 ? "lv2" : ((toLower(np).find("vst3") != std::string::npos || hasV3) ? "vst3" : "vst2_detected");
                    out.push_back({ np, "REAPER", effFmt, effFmt == "vst3" || effFmt == "lv2", exists, "reaper.ini", false });
                }
                if (semi == std::string::npos) break;
                start = semi + 1;
            }
        }
    }
}

void parseStudioOnePaths(const fs::path& roaming, std::vector<RawPathEntry>& out) {
    std::error_code ec;
    const fs::path psRoot = roaming / "PreSonus";
    if (!fs::is_directory(psRoot, ec)) return;
    static const std::regex kPathRe(R"(([A-Za-z]:\\[^"<>\r\n]{3,200}))");
    for (auto it = fs::recursive_directory_iterator(psRoot, fs::directory_options::skip_permission_denied, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string fn = it->path().filename().u8string();
        const std::string low = toLower(fn);
        if (low.size() < 9 || low.substr(low.size() - 9) != ".settings") continue;
        if (low.find("plugin") == std::string::npos && low.find("user") == std::string::npos) continue;
        juce::File jf(juce::String::fromUTF8(it->path().u8string().c_str()));
        const std::string txt = jf.loadFileAsString().toStdString();
        for (auto m = std::sregex_iterator(txt.begin(), txt.end(), kPathRe); m != std::sregex_iterator(); ++m) {
            const std::string np = normDir((*m)[1].str());
            const std::string cl = toLower(np);
            if (cl.find("vst") == std::string::npos || !dirExistsUtf8(np)) continue;
            const bool isV3 = cl.find("vst3") != std::string::npos || dirHasAnyVst3(np, false);
            out.push_back({ np, it->path().parent_path().filename().u8string(), isV3 ? "vst3" : "vst2_detected", isV3, true, fn, false });
        }
    }
}

void parseRegistryPaths(std::vector<RawPathEntry>& out) {
#ifdef _WIN32
    struct RegSpec { HKEY hive; const wchar_t* subkey; const wchar_t* valName; const char* dawLbl; const char* src; };
    const RegSpec specs[] = {
        { HKEY_LOCAL_MACHINE, L"SOFTWARE\\VST", L"VSTPluginsPath", "Windows Registry", "SOFTWARE\\VST" },
        { HKEY_CURRENT_USER,  L"SOFTWARE\\VST", L"VSTPluginsPath", "Windows Registry", "SOFTWARE\\VST" },
        { HKEY_CURRENT_USER,  L"SOFTWARE\\Image-Line\\Shared\\Paths", L"VSTPlugins", "FL Studio", "SOFTWARE\\Image-Line\\Shared\\Paths" },
    };
    for (const auto& sp : specs) {
        HKEY hKey = nullptr;
        if (RegOpenKeyExW(sp.hive, sp.subkey, 0, KEY_READ, &hKey) == ERROR_SUCCESS) {
            wchar_t buf[1024]{};
            DWORD sz = sizeof(buf);
            DWORD type = 0;
            if (RegQueryValueExW(hKey, sp.valName, nullptr, &type, reinterpret_cast<LPBYTE>(buf), &sz) == ERROR_SUCCESS
                && (type == REG_SZ || type == REG_EXPAND_SZ)) {
                const std::string np = normDir(juce::String(buf).toStdString());
                if (!np.empty()) {
                    const bool exists = dirExistsUtf8(np);
                    const bool isV3 = toLower(np).find("vst3") != std::string::npos || (exists && dirHasAnyVst3(np, false));
                    out.push_back({ np, sp.dawLbl, isV3 ? "vst3" : "vst2_detected", isV3, exists, sp.src, false });
                }
            }
            RegCloseKey(hKey);
        }
    }
#else
    (void)out;
#endif
}

static const std::vector<std::string> kHostLockedBlacklist = {
    "rigbot", "pedalm rack", "pedalmrack", "cubase plug-in set", "vst connect",
    "loopmash fx", "vstambiconverter", "dsp_chstrip", "dsp_ga_classics", "dsp_rev-x",
};

static const std::vector<std::string> kIgnoreParamPatterns = {
    "preset_", "_preset", "midi_", "_midi", "program", "vu", "meter",
    "visualization", "selected_band", "solo_band", "delta_audition",
    "key_root", "reference_pitch", "scale", "ui_", "gui_", "window_",
    "oversampl", "quality", "stereo_mode", "input_mode", "transpose_midi",
    "harmonies_midi", "sync_mode", "tempo_sync",
};

static const std::vector<std::string> kSubmoduleTokens = {
    "band_", "high_pass", "low_pass", "high_shelf", "low_shelf",
    "duck", "cab_l", "cab_r", "room_l", "room_r", "mic_",
    "voice_1", "voice_2", "voice_3", "voice_4", "lfo_", "sync",
    "tube_mode", "channel_", "bright_switch", "boost_switch",
};

static const std::vector<std::string> kNonGuitarHardReject = {
    "synth", "piano", "organ", "drum", "sampler", "kontakt", "serum", "omnisphere",
    "halion", "groove agent", "grooveagent", "retrologue", "padshop", "fluidsynth",
    "beatbox", "nekobi", "trilian", "keyscape", "addictive", "superior drummer",
    "ezdrummer", "ezbass", "ezkeys", "massive", "sylenth", "vital", "pigments",
    "arpeggiator", "stepseq", "midifilter", "midigen", "midifile", "audiofile",
    "midi-to-cv", "midi_to_cv", "mclk", "epiano", "jx10", "dx10", "subsynth",
    "meter", "analyzer", "analyser", "spectrum", "spectre", "oscilloscope",
    "loudness", "lufs", "truepeak", "true peak", "ozone", "neutron", "nectar",
    "rx ", "rx_", "pro-q", "pro-l", "pro-mb", "pro-ds", "pro-c", "auto-tune",
    "autotune", "melodyne", "vocalign", "clarity", "surround", "dolby", "atmos",
    "binaural", "spatial", "ambisonic", "recorder", "screcord", "neuralrecord",
    "testgenerator", "signal generator", "pinknoise", "brickwall", "maximizer",
    "dither", "de-noise", "denoise", "de-click", "declick", "de-reverb", "dereverb",
    "vocoder", "morphoder", "tuner", "tuna", "switchbox", "crossover", "mixer",
    "click", "notes", "logic-operators", "sooperlooper",
};

static const std::vector<std::string> kGuitarFxAllow = {
    "amp", "cab", "cabinet", "speaker", "ir", "drive", "overdrive", "dist", "fuzz",
    "saturat", "boost", "screamer", "klon", "centaur", "rat", "muff", "od", "ds1",
    "metal", "crunch", "lead", "clean", "tube", "valve", "preamp", "marshall",
    "fender", "soldano", "mesa", "peavey", "5150", "bogner", "friedman", "dumble",
    "vox", "orange", "neural", "ndsp", "nam", "aida", "gx", "guitarix", "ga_classics",
    "comp", "gate", "noisegate", "eq", "filter", "wah", "chorus", "flang", "phaser",
    "tremolo", "vibrato", "rotary", "whirl", "pitch", "octav", "whammy", "capo",
    "drop", "harmon", "doubler", "delay", "echo", "reverb", "rev-x", "rev_x",
    "hall", "plate", "room", "spring", "shimmer", "verb", "pedal", "stomp", "guitar",
    "bass", "mantra", "cory", "plini", "nolly", "gojira", "misha", "rabea", "petrucci",
    "tim henson", "morgan", "tone king", "fortin", "valhalla", "chow",
};

constexpr int kMaxSinglePluginKnobs = 36;

bool containsAny(const std::string& haystack, const std::initializer_list<const char*>& needles) {
    for (const char* w : needles)
        if (haystack.find(w) != std::string::npos) return true;
    return false;
}

std::string makeSuitePrefix(const std::string& pluginName) {
    static const std::regex kStripRe(R"(\b(?:archetype|neural|dsp|vst3?|x)\b)", std::regex::icase);
    const std::string clean = std::regex_replace(pluginName, kStripRe, "");
    static const std::regex kWordRe(R"([A-Za-z0-9]+)");
    std::vector<std::string> parts;
    for (auto it = std::sregex_iterator(clean.begin(), clean.end(), kWordRe); it != std::sregex_iterator(); ++it)
        parts.push_back(it->str());
    if (parts.empty()) {
        for (auto it = std::sregex_iterator(pluginName.begin(), pluginName.end(), kWordRe); it != std::sregex_iterator(); ++it)
            parts.push_back(it->str());
    }
    if (parts.empty()) return "Fx";
    auto cap = [](std::string s) {
        if (!s.empty()) {
            for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            s[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(s[0])));
        }
        return s;
    };
    if (parts.size() == 1) return cap(parts[0].substr(0, 8));
    return cap(parts[0].substr(0, 4) + parts[1].substr(0, 4));
}

juce::Array<juce::var> rankAndTrimKnobs(const juce::Array<juce::var>& knobs, int maxKnobs = 10) {
    static const std::vector<std::string> kPriority = {
        "gain", "drive", "sat", "dist", "fuzz", "amount", "comp", "thresh", "ratio",
        "mix", "wet", "dry", "time", "decay", "reverb", "delay", "feedback", "room",
        "size", "depth", "rate", "speed", "mod", "tone", "bass", "mid", "middle",
        "treble", "high", "low", "presence", "master", "level", "output", "volume",
        "attack", "release", "hpf", "lpf", "diffusion", "type", "mode",
    };

    struct Scored { int group; int rank; std::string sym; juce::var v; };
    std::vector<Scored> list;
    list.reserve(static_cast<size_t>(knobs.size()));
    for (const auto& kv : knobs) {
        auto* o = kv.getDynamicObject();
        if (!o) continue;
        std::string sym = toLower(o->getProperty("symbol").toString().toStdString());
        int grp = 1, rnk = 99;
        for (int i = 0; i < static_cast<int>(kPriority.size()); ++i) {
            if (sym.find(kPriority[static_cast<size_t>(i)]) != std::string::npos) {
                grp = 0; rnk = i; break;
            }
        }
        list.push_back({ grp, rnk, sym, kv });
    }
    std::sort(list.begin(), list.end(), [](const Scored& a, const Scored& b) {
        if (a.group != b.group) return a.group < b.group;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.sym < b.sym;
    });

    juce::Array<juce::var> out;
    std::unordered_set<std::string> seen;
    for (const auto& s : list) {
        if (seen.insert(s.sym).second) {
            out.add(s.v);
            if (out.size() >= maxKnobs) break;
        }
    }
    return out;
}

std::string guessParentSection(const std::string& modPrefix, const std::map<std::string, std::string>& sectionToggles) {
    if (sectionToggles.empty()) return {};
    const std::string sl = inferSlotFromMeta(modPrefix, {});
    for (const auto& [secNm, secVk] : sectionToggles) {
        if (secNm.find(modPrefix) != std::string::npos || modPrefix.find(secNm) != std::string::npos)
            return secVk;
    }
    static const std::unordered_map<std::string, std::vector<std::string>> kPref = {
        { "delay",     { "post_fx", "post", "fx", "time" } },
        { "reverb",    { "post_fx", "post", "fx", "time" } },
        { "mod_pitch", { "post_fx", "pre_fx", "harmonies", "fx", "mod" } },
        { "drive",     { "pre_fx", "pre", "stomp", "pedals" } },
        { "comp",      { "pre_fx", "pre", "correction", "dyn" } },
        { "amp",       { "amp" } },
        { "cab",       { "cab" } },
        { "eq_filter", { "eq", "pre_fx", "correction" } },
    };
    auto it = kPref.find(sl);
    if (it != kPref.end()) {
        for (const auto& hint : it->second) {
            for (const auto& [secNm, secVk] : sectionToggles) {
                if (secNm.find(hint) != std::string::npos) return secVk;
            }
        }
    }
    return {};
}

} // namespace

juce::File getPedaLMAppDataDir() {
    auto base = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory);
    auto d = base.getChildFile("PedaLM");
    if (!d.isDirectory()) d.createDirectory();
    return d;
}

juce::var loadUserConfig() {
    const auto f = getPedaLMAppDataDir().getChildFile("config.json");
    if (f.existsAsFile()) {
        auto v = juce::JSON::parse(f.loadFileAsString());
        if (v.isObject()) return v;
    }
    return juce::var(new juce::DynamicObject());
}

void saveUserConfig(const juce::var& cfg) {
    const auto f = getPedaLMAppDataDir().getChildFile("config.json");
    f.replaceWithText(juce::JSON::toString(cfg, false));
}

std::string toSnakeAscii(const std::string& s) {
    std::string out;
    bool prevUnd = true;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            out.push_back(static_cast<char>(std::tolower(c)));
            prevUnd = false;
        } else if (!prevUnd) {
            out.push_back('_');
            prevUnd = true;
        }
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    return out;
}

std::string toPascalAscii(const std::string& s) {
    std::string out;
    bool newWord = true;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            out.push_back(newWord ? static_cast<char>(std::toupper(c)) : static_cast<char>(c));
            newWord = false;
        } else {
            newWord = true;
        }
    }
    return out;
}

std::string sanitizeDslName(const std::string& raw, const std::string& prefix) {
    std::string base = toPascalAscii(raw);
    if (!prefix.empty()) {
        const std::string p = toPascalAscii(prefix);
        if (toLower(base).rfind(toLower(p), 0) != 0)
            base = p + base;
    }
    std::string clean;
    for (char c : base) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '_')
            clean.push_back(c);
    }
    if (clean.empty() || !std::isalpha(static_cast<unsigned char>(clean[0])))
        clean = "Fx" + clean;
    if (clean.size() > 30) clean.resize(30);
    return clean;
}

bool isIgnoredParamKey(const std::string& vstKey) {
    const std::string lk = toLower(vstKey);
    if (lk == "bypass" || lk == "program" || lk == "master_bypass" || lk == "active" || lk == "power" || lk == "enable")
        return true;
    for (const auto& pat : kIgnoreParamPatterns)
        if (lk.find(pat) != std::string::npos) return true;
    return false;
}

std::string inferSlotFromMeta(const std::string& name, const std::vector<std::string>& paramKeys, const std::string& category) {
    const std::string low = toLower(name + " " + category);
    std::string pstr;
    for (size_t i = 0; i < std::min<size_t>(32, paramKeys.size()); ++i) {
        if (i > 0) pstr.push_back(' ');
        pstr += toLower(paramKeys[i]);
    }
    if (containsAny(low, { "reverb", "rev_x", "rev-x", "hall", "plate", "room", "spring", "shimmer", "verb" })) return "reverb";
    if (containsAny(low, { "delay", "echo", "tape_echo", "slapback", "bucket" })) return "delay";
    if (containsAny(low, { "chorus", "flang", "phaser", "tremolo", "vibrato", "rotary", "pitch", "octav", "whammy", "harmon", "tune", "doubler", "mod", "synth" })) return "mod_pitch";
    if (containsAny(low, { "cab", "cabinet", "speaker", "ir_loader", "ir " })) return "cab";
    if (containsAny(low, { "gate", "noise_gate", "noisegate", "suppress" })) return "gate";
    if (containsAny(low, { "comp", "limit", "chstrip", "channel_strip", "de_ess", "deess", "sculpt", "leveler" })) return "comp";
    if (containsAny(low, { "eq", "filter", "wah", "graphic", "parametric", "tilt" })) return "eq_filter";
    if (containsAny(low, { "amp", "head", "ga_classics", "soldano", "plexi", "marshall", "fender", "mesa", "5150", "clean", "crunch", "lead", "preamp" })) return "amp";
    if (containsAny(low, { "drive", "overdrive", "dist", "fuzz", "saturat", "boost", "screamer", "klon", "rat", "muff", "od_", "od1", "od2" })) return "drive";

    if (containsAny(pstr, { "reverb_time", "room_size", "decay", "diffusion" })) return "reverb";
    if (containsAny(pstr, { "delay_time", "feedback", "ping_pong" })) return "delay";
    if (containsAny(pstr, { "threshold", "ratio", "compressor", "knee" })) return "comp";
    if (containsAny(pstr, { "treble", "middle", "presence", "master" }) && containsAny(pstr, { "gain", "drive" })) return "amp";
    if (containsAny(pstr, { "drive", "overdrive", "saturation", "fuzz", "distortion" })) return "drive";
    if (containsAny(pstr, { "chorus", "flanger", "phaser", "vibrato", "lfo_rate", "mod_depth" })) return "mod_pitch";
    if (containsAny(pstr, { "freq", "bandwidth", "q_factor", "low_shelf", "high_shelf" })) return "eq_filter";
    return "drive";
}

juce::var discoverAllPluginPaths() {
    const fs::path roaming(juce::String::fromUTF8(getEnvUtf8("APPDATA").c_str()).toWideCharPointer());
    const fs::path local(juce::String::fromUTF8(getEnvUtf8("LOCALAPPDATA").c_str()).toWideCharPointer());
    const fs::path pf(juce::String::fromUTF8(getEnvUtf8("ProgramFiles", R"(C:\Program Files)").c_str()).toWideCharPointer());

    std::vector<RawPathEntry> raw;

    // 1) Standard OS VST3 & LV2
    for (const auto& [p, lbl] : std::vector<std::pair<fs::path, std::string>>{
             { pf / "Common Files" / "VST3", "Standard VST3" },
             { local / "Programs" / "Common" / "VST3", "User VST3" } }) {
        const std::string np = normDir(p.u8string());
        if (!np.empty()) raw.push_back({ np, lbl, "vst3", true, dirExistsUtf8(np), "OS Standard", false });
    }
    for (const auto& [p, lbl] : std::vector<std::pair<fs::path, std::string>>{
             { roaming / "LV2", "Standard LV2" },
             { local / "MOD Desktop" / "app" / "plugins", "MOD Desktop" },
             { pf / "Common Files" / "LV2", "System LV2" } }) {
        const std::string np = normDir(p.u8string());
        if (!np.empty() && dirExistsUtf8(np))
            raw.push_back({ np, lbl, "lv2", true, true, "OS / MOD Desktop", false });
    }

    // 2) DAW configurations
    parseCubasePaths(roaming, raw);
    parseReaperPaths(roaming, raw);
    parseStudioOnePaths(roaming, raw);
    parseRegistryPaths(raw);

    // 3) User custom folders from config.json
    const auto cfg = loadUserConfig();
    juce::Array<juce::var> customVst3Arr, customLv2Arr;
    if (auto* co = cfg.getDynamicObject()) {
        if (auto* a = co->getProperty("custom_vst3_dirs").getArray()) {
            for (const auto& v : *a) {
                const std::string np = normDir(v.toString().toStdString());
                if (!np.empty()) {
                    customVst3Arr.add(juce::String::fromUTF8(np.c_str()));
                    raw.push_back({ np, "Custom Folder", "vst3", true, dirExistsUtf8(np), "User Custom", true });
                }
            }
        }
        if (auto* a = co->getProperty("custom_lv2_dirs").getArray()) {
            for (const auto& v : *a) {
                const std::string np = normDir(v.toString().toStdString());
                if (!np.empty()) {
                    customLv2Arr.add(juce::String::fromUTF8(np.c_str()));
                    raw.push_back({ np, "Custom Folder", "lv2", true, dirExistsUtf8(np), "User Custom", true });
                }
            }
        }
    }

    struct Merged {
        RawPathEntry base;
        std::vector<std::string> daws;
    };
    std::map<std::string, Merged> byKey;
    for (const auto& e : raw) {
        const std::string k = toLower(e.path);
        if (k.empty()) continue;
        auto it = byKey.find(k);
        if (it == byKey.end()) {
            byKey[k] = { e, { e.daw } };
        } else {
            auto& m = it->second;
            if (std::find(m.daws.begin(), m.daws.end(), e.daw) == m.daws.end())
                m.daws.push_back(e.daw);
            if (e.hostable && !m.base.hostable) {
                m.base.hostable = true;
                m.base.format = e.format;
            }
            if (e.custom) m.base.custom = true;
        }
    }

    std::vector<Merged> entries;
    entries.reserve(byKey.size());
    for (auto& [_, m] : byKey) entries.push_back(std::move(m));
    std::sort(entries.begin(), entries.end(), [](const Merged& a, const Merged& b) {
        const int ea = a.base.exists ? 0 : 1, eb = b.base.exists ? 0 : 1;
        if (ea != eb) return ea < eb;
        auto fmtOrd = [](const std::string& f) { return f == "vst3" ? 0 : (f == "lv2" ? 1 : 2); };
        const int fa = fmtOrd(a.base.format), fb = fmtOrd(b.base.format);
        if (fa != fb) return fa < fb;
        return toLower(a.base.path) < toLower(b.base.path);
    });

    juce::Array<juce::var> entriesVar, vst3Dirs, lv2Dirs, vst2Dirs;
    std::set<std::string> detectedDaws;
    static const std::unordered_set<std::string> kSkipDawLabels = {
        "OS Standard", "Standard VST3", "User VST3", "Standard LV2", "System LV2", "Custom Folder"
    };

    for (const auto& m : entries) {
        auto* eo = new juce::DynamicObject();
        eo->setProperty("path", juce::String::fromUTF8(m.base.path.c_str()));
        eo->setProperty("daw", juce::String::fromUTF8(m.base.daw.c_str()));
        eo->setProperty("format", juce::String::fromUTF8(m.base.format.c_str()));
        eo->setProperty("hostable", m.base.hostable);
        eo->setProperty("exists", m.base.exists);
        eo->setProperty("source", juce::String::fromUTF8(m.base.source.c_str()));
        if (m.base.custom) eo->setProperty("custom", true);
        juce::Array<juce::var> dawArr;
        for (const auto& d : m.daws) {
            dawArr.add(juce::String::fromUTF8(d.c_str()));
            if (kSkipDawLabels.find(d) == kSkipDawLabels.end())
                detectedDaws.insert(d);
        }
        eo->setProperty("daws", dawArr);
        entriesVar.add(juce::var(eo));

        if (m.base.exists) {
            if (m.base.format == "vst3") vst3Dirs.add(juce::String::fromUTF8(m.base.path.c_str()));
            else if (m.base.format == "lv2") lv2Dirs.add(juce::String::fromUTF8(m.base.path.c_str()));
            else if (m.base.format == "vst2_detected") vst2Dirs.add(juce::String::fromUTF8(m.base.path.c_str()));
        }
    }

    juce::Array<juce::var> dawOut;
    for (const auto& d : detectedDaws) dawOut.add(juce::String::fromUTF8(d.c_str()));

    auto* root = new juce::DynamicObject();
    root->setProperty("entries", entriesVar);
    root->setProperty("vst3_dirs", vst3Dirs);
    root->setProperty("lv2_dirs", lv2Dirs);
    root->setProperty("vst2_dirs", vst2Dirs);
    root->setProperty("custom_vst3_dirs", customVst3Arr);
    root->setProperty("custom_lv2_dirs", customLv2Arr);
    root->setProperty("detected_daws", dawOut);
    return juce::var(root);
}

juce::var addCustomPluginPath(const std::string& pathStr, const std::string& format, std::string& errOut) {
    const std::string np = normDir(pathStr);
    if (np.empty() || !dirExistsUtf8(np)) {
        errOut = "Directory does not exist: " + pathStr;
        return {};
    }
    juce::var cfg = loadUserConfig();
    auto* co = cfg.getDynamicObject();
    const bool isLv2 = toLower(format) == "lv2";
    const juce::Identifier customKey = isLv2 ? "custom_lv2_dirs" : "custom_vst3_dirs";
    const juce::Identifier baseKey = isLv2 ? "lv2_dirs" : "vst3_dirs";

    juce::Array<juce::var> cur;
    if (auto* a = co->getProperty(customKey).getArray()) cur = *a;
    bool exists = false;
    for (const auto& v : cur)
        if (toLower(v.toString().toStdString()) == toLower(np)) exists = true;
    if (!exists) cur.add(juce::String::fromUTF8(np.c_str()));
    co->setProperty(customKey, cur);

    const auto disc = discoverAllPluginPaths();
    juce::Array<juce::var> merged;
    if (auto* a = disc.getDynamicObject()->getProperty(baseKey).getArray()) merged = *a;
    bool inM = false;
    for (const auto& v : merged)
        if (toLower(v.toString().toStdString()) == toLower(np)) inM = true;
    if (!inM) merged.add(juce::String::fromUTF8(np.c_str()));
    co->setProperty(baseKey, merged);
    saveUserConfig(cfg);
    return discoverAllPluginPaths();
}

juce::var removeCustomPluginPath(const std::string& pathStr) {
    const std::string target = toLower(normDir(pathStr));
    juce::var cfg = loadUserConfig();
    auto* co = cfg.getDynamicObject();
    for (const char* k : { "custom_vst3_dirs", "custom_lv2_dirs", "vst3_dirs", "lv2_dirs" }) {
        if (auto* a = co->getProperty(k).getArray()) {
            juce::Array<juce::var> filtered;
            for (const auto& v : *a) {
                if (toLower(normDir(v.toString().toStdString())) != target)
                    filtered.add(v);
            }
            co->setProperty(k, filtered);
        }
    }
    saveUserConfig(cfg);
    return discoverAllPluginPaths();
}

struct ModuleInfoProbe {
    bool hasModuleInfo = false;
    bool isInstrumentOnly = false;
    std::string category;
    std::string vendor;
};

ModuleInfoProbe probeVst3ModuleInfo(const fs::path& bundlePath) {
    ModuleInfoProbe res;
    std::error_code ec;
    if (!fs::is_directory(bundlePath, ec)) return res;
    fs::path mi = bundlePath / "Contents" / "Resources" / "moduleinfo.json";
    if (!fs::is_regular_file(mi, ec))
        mi = bundlePath / "Contents" / "moduleinfo.json";
    if (!fs::is_regular_file(mi, ec)) return res;

    juce::File jf(juce::String::fromUTF8(mi.u8string().c_str()));
    auto parsed = juce::JSON::parse(jf.loadFileAsString());
    auto* root = parsed.getDynamicObject();
    if (!root) return res;
    res.hasModuleInfo = true;
    if (auto* fac = root->getProperty("Factory Info").getDynamicObject())
        res.vendor = fac->getProperty("Vendor").toString().toStdString();

    if (auto* classes = root->getProperty("Classes").getArray()) {
        int nAudio = 0, nFx = 0, nInst = 0;
        std::string firstSub;
        for (const auto& cv : *classes) {
            auto* co = cv.getDynamicObject();
            if (!co) continue;
            if (co->getProperty("Category").toString() != "Audio Module Class") continue;
            ++nAudio;
            bool thisFx = false, thisInst = false;
            std::string joined;
            if (auto* subs = co->getProperty("Sub Categories").getArray()) {
                for (const auto& sv : *subs) {
                    const std::string s = sv.toString().toStdString();
                    if (!joined.empty()) joined += "|";
                    joined += s;
                    const std::string sl = toLower(s);
                    if (sl == "fx" || sl.rfind("fx|", 0) == 0 || sl.find("effect") != std::string::npos)
                        thisFx = true;
                    if (sl == "instrument" || sl == "synth" || sl == "sampler" || sl == "drum"
                        || sl.find("instrument") != std::string::npos || sl.find("synth") != std::string::npos)
                        thisInst = true;
                }
            }
            if (firstSub.empty() && !joined.empty()) firstSub = joined;
            if (thisFx) ++nFx;
            else if (thisInst) ++nInst;
        }
        res.category = firstSub;
        if (nAudio > 0 && nFx == 0 && nInst > 0)
            res.isInstrumentOnly = true;
    }
    return res;
}

bool isLikelyNonEffectName(const std::string& pluginName, const std::string& category) {
    const std::string lowCat = toLower(category);
    if ((lowCat.find("instrument") != std::string::npos || lowCat.find("synth") != std::string::npos
         || lowCat.find("sampler") != std::string::npos || lowCat.find("generator") != std::string::npos)
        && lowCat.find("fx") == std::string::npos)
        return true;

    const std::string lowNm = toLower(pluginName);
    static const std::vector<std::string> kInstKeywords = {
        "synth", "piano", "organ", "drum", "sampler", "kontakt", "serum", "omnisphere",
        "halion", "groove agent", "grooveagent", "retrologue", "padshop", "fluidsynth",
        "beatbox", "nekobi", "trilian", "keyscape", "addictive", "superior drummer",
        "ezdrummer", "ezbass", "ezkeys", "massive", "sylenth", "vital", "pigments",
        "epiano", "subsynth", "vocaloid", "synthesizer", "orchestra", "strings",
        "brass", "choir", "cello", "violin", "trumpet", "saxophone", "marimba",
        "harpsichord", "accordi", "midi", "arpeggiator", "stepseq", "vsti",
        "modo bass", "ample guitar", "ample bass", "shreddage", "realguitar",
        "spitfire", "labs", "decent sampler", "sforzando", "surge", "helm", "dexed",
        "diva", "zebra", "repro", "spire", "nexus", "dune", "alchemy", "komplete kontrol",
    };
    for (const auto& kw : kInstKeywords) {
        if (lowNm.find(kw) != std::string::npos)
            return true;
    }
    return false;
}

juce::Array<juce::var> scanVst3BundlesOnDisk(const std::vector<std::string>& vst3Dirs) {
    struct Item {
        std::string bundle, name, file, sourceDir, mfgHint, catHint;
        bool isInstrument = false;
    };
    std::unordered_set<std::string> seen;
    std::vector<Item> items;

    auto isBlacklisted = [](const std::string& lowName) {
        for (const auto& blk : kHostLockedBlacklist)
            if (lowName.find(blk) != std::string::npos) return true;
        return false;
    };

    for (const auto& rootStr : vst3Dirs) {
        if (!dirExistsUtf8(rootStr)) continue;
        std::error_code ec;
        const fs::path root(juce::String::fromUTF8(rootStr.c_str()).toWideCharPointer());
        for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            const fs::path p = it->path();
            const std::string fn = p.filename().u8string();
            const std::string low = toLower(fn);
            const bool isVst3 = low.size() > 5 && low.compare(low.size() - 5, 5, ".vst3") == 0;
            if (isVst3) {
                if (it->is_directory(ec)) it.disable_recursion_pending();
                if (isBlacklisted(low)) continue;
                const std::string full = p.u8string();
                const std::string key = toLower(full);
                if (seen.insert(key).second) {
                    const fs::path parent = p.parent_path();
                    std::string mfg = (parent != root) ? parent.filename().u8string() : std::string();
                    const auto mi = probeVst3ModuleInfo(p);
                    if (mfg.empty() && !mi.vendor.empty()) mfg = mi.vendor;
                    const std::string stem = p.stem().u8string();
                    const bool isInst = mi.isInstrumentOnly || isLikelyNonEffectName(stem, mi.category);
                    if (isInst) continue; // Strict VST effects-only filter!
                    items.push_back({ fn, stem, full, rootStr, mfg, mi.category, false });
                }
            } else if (it->is_directory(ec) && it.depth() >= 3) {
                it.disable_recursion_pending();
            }
        }
    }

    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        const auto ma = toLower(a.mfgHint), mb = toLower(b.mfgHint);
        if (ma != mb) return ma < mb;
        return toLower(a.name) < toLower(b.name);
    });

    juce::Array<juce::var> out;
    for (const auto& it : items) {
        auto* o = new juce::DynamicObject();
        o->setProperty("bundle", juce::String::fromUTF8(it.bundle.c_str()));
        o->setProperty("name", juce::String::fromUTF8(it.name.c_str()));
        o->setProperty("file", juce::String::fromUTF8(it.file.c_str()));
        o->setProperty("source_dir", juce::String::fromUTF8(it.sourceDir.c_str()));
        o->setProperty("manufacturer_hint", juce::String::fromUTF8(it.mfgHint.c_str()));
        o->setProperty("category_hint", juce::String::fromUTF8(it.catHint.c_str()));
        o->setProperty("is_instrument", it.isInstrument);
        o->setProperty("format", "vst3");
        out.add(juce::var(o));
    }
    return out;
}

juce::var evaluatePluginGuitarFxSuitability(const std::string& pluginName,
                                            const std::string& manufacturer,
                                            const std::string& category,
                                            const juce::Array<juce::var>& params,
                                            bool isSuite,
                                            const juce::Array<juce::var>& proposals,
                                            bool isCurated,
                                            bool isInstrument,
                                            int numInputs) {
    auto makeRes = [](bool elig, const std::string& code, const std::string& reason, int nKnobs) {
        auto* o = new juce::DynamicObject();
        o->setProperty("eligible", elig);
        o->setProperty("reject_code", juce::String::fromUTF8(code.c_str()));
        o->setProperty("reject_reason", juce::String::fromUTF8(reason.c_str()));
        o->setProperty("active_knob_count", nKnobs);
        return juce::var(o);
    };

    std::vector<std::string> musicalKeys;
    for (const auto& pr : params) {
        if (auto* po = pr.getDynamicObject()) {
            std::string vk = po->getProperty("vst_key").toString().toStdString();
            if (vk.empty()) {
                std::string jn = po->getProperty("juce_name").toString().toStdString();
                if (jn.empty()) jn = po->getProperty("name").toString().toStdString();
                vk = toSnakeAscii(jn);
            }
            if (!isIgnoredParamKey(vk))
                musicalKeys.push_back(toLower(vk));
        }
    }
    const int nKnobs = static_cast<int>(musicalKeys.size());
    if (isCurated)
        return makeRes(true, "", "", nKnobs);

    const std::string lowCat = toLower(category);
    const std::string lowName = toLower(pluginName + " " + category);
    const std::string lowAll = toLower(pluginName + " " + manufacturer + " " + category);

    if (isInstrument || numInputs <= 0
        || lowCat.find("instrument") != std::string::npos
        || lowCat.find("synth") != std::string::npos
        || lowCat.find("sampler") != std::string::npos
        || lowCat.find("generator") != std::string::npos) {
        return makeRes(false, "non_guitar_instrument",
                       "Not supported: '" + pluginName + "' is an instrument plugin (VST audio effects only).",
                       nKnobs);
    }

    for (const auto& kw : kNonGuitarHardReject) {
        if (lowName.find(kw) != std::string::npos) {
            return makeRes(false, "non_guitar_fx",
                           "Not supported: '" + pluginName + "' is not a guitar effect.",
                           nKnobs);
        }
    }

    int modularSlices = 0;
    for (const auto& p : proposals) {
        if (auto* po = p.getDynamicObject())
            if (!static_cast<bool>(po->getProperty("is_whole_plugin")))
                ++modularSlices;
    }
    if ((!isSuite || modularSlices == 0) && nKnobs > kMaxSinglePluginKnobs) {
        return makeRes(false, "too_complex_ood",
                       "Not supported: '" + pluginName + "' has too many parameters ("
                           + std::to_string(nKnobs) + ", max "
                           + std::to_string(kMaxSinglePluginKnobs) + ").",
                       nKnobs);
    }

    std::string pkeysStr;
    for (size_t i = 0; i < std::min<size_t>(32, musicalKeys.size()); ++i) {
        if (i > 0) pkeysStr.push_back(' ');
        pkeysStr += musicalKeys[i];
    }
    bool domainHit = false;
    for (const auto& kw : kGuitarFxAllow) {
        if (lowAll.find(kw) != std::string::npos) { domainHit = true; break; }
    }
    if (!domainHit) {
        domainHit = containsAny(pkeysStr, {
            "gain", "drive", "overdrive", "reverb", "delay", "feedback", "treble", "bass",
            "middle", "presence", "comp", "thresh", "chorus", "flang", "phaser", "wah",
            "decay", "room_size", "saturation"
        });
    }
    if (!domainHit) {
        return makeRes(false, "not_guitar_pedal",
                       "Not supported: '" + pluginName + "' is not a recognized guitar effect.",
                       nKnobs);
    }

    return makeRes(true, "", "", nKnobs);
}

juce::var proposeSlicesFromParams(const std::string& pluginName,
                                  const std::string& filePath,
                                  const juce::Array<juce::var>& params,
                                  const std::string& manufacturer,
                                  const std::string& category,
                                  const juce::Array<juce::var>* curatedSlices,
                                  bool isInstrument,
                                  int numInputs) {
    const std::string bundle = !filePath.empty()
        ? fs::path(juce::String::fromUTF8(filePath.c_str()).toWideCharPointer()).filename().u8string()
        : pluginName;
    const std::string shortPrefix = makeSuitePrefix(pluginName);

    if (curatedSlices && !curatedSlices->isEmpty()) {
        auto* root = new juce::DynamicObject();
        root->setProperty("plugin_name", juce::String::fromUTF8(pluginName.c_str()));
        root->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
        root->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
        root->setProperty("manufacturer", juce::String::fromUTF8(manufacturer.c_str()));
        root->setProperty("is_multi_module", true);
        root->setProperty("source_kind", "curated_ndsp");
        root->setProperty("eligible", true);
        root->setProperty("reject_code", "");
        root->setProperty("reject_reason", "");
        root->setProperty("param_count", params.size());
        root->setProperty("slices", *curatedSlices);
        return juce::var(root);
    }

    struct ParamRec {
        std::string vstKey, juceName;
        double rawDefault = 0.5, mn = 0.0, mx = 1.0, df = 0.5;
        bool isBool = false;
    };
    std::unordered_map<std::string, ParamRec> paramByKey;
    std::vector<std::string> orderedKeys;
    for (const auto& pv : params) {
        auto* po = pv.getDynamicObject();
        if (!po) continue;
        std::string jn = po->getProperty("juce_name").toString().toStdString();
        if (jn.empty()) jn = po->getProperty("name").toString().toStdString();
        std::string vk = po->getProperty("vst_key").toString().toStdString();
        if (vk.empty()) vk = toSnakeAscii(jn);
        if (vk.empty() || paramByKey.count(vk)) continue;
        if (jn.empty()) jn = vk;
        ParamRec r;
        r.vstKey = vk;
        r.juceName = jn;
        r.rawDefault = po->hasProperty("raw_default") ? static_cast<double>(po->getProperty("raw_default")) : 0.5;
        r.mn = po->hasProperty("min") ? static_cast<double>(po->getProperty("min")) : 0.0;
        r.mx = po->hasProperty("max") ? static_cast<double>(po->getProperty("max")) : 1.0;
        r.df = po->hasProperty("default") ? static_cast<double>(po->getProperty("default")) : 0.5;
        r.isBool = static_cast<bool>(po->getProperty("is_bool"));
        paramByKey[vk] = r;
        orderedKeys.push_back(vk);
    }

    static const std::regex kSecRe(R"(^(?:active_(.+?)(?:_section)?|(.+?)_section_active)$)");
    static const std::regex kModRe(R"(^(.+?)_(active|enable|enabled|on|on_off|power|bypass)$)");

    std::map<std::string, std::string> sectionToggles;
    struct ModToggle { std::string modPref, vk, tkind, declSecVk; };
    std::vector<ModToggle> moduleToggles;
    std::string currentSecVk;

    for (const auto& vk : orderedKeys) {
        bool isSub = false;
        for (const auto& sub : kSubmoduleTokens)
            if (vk.find(sub) != std::string::npos) { isSub = true; break; }
        if (isSub) continue;

        std::smatch ms;
        if (std::regex_match(vk, ms, kSecRe)) {
            std::string secNm = ms[1].matched ? ms[1].str() : ms[2].str();
            while (!secNm.empty() && secNm.front() == '_') secNm.erase(secNm.begin());
            while (!secNm.empty() && secNm.back() == '_') secNm.pop_back();
            if (!secNm.empty()) {
                sectionToggles[secNm] = vk;
                currentSecVk = vk;
            }
            continue;
        }
        std::smatch mm;
        if (std::regex_match(vk, mm, kModRe)) {
            std::string modPref = mm[1].str();
            while (!modPref.empty() && modPref.front() == '_') modPref.erase(modPref.begin());
            while (!modPref.empty() && modPref.back() == '_') modPref.pop_back();
            const std::string tkind = mm[2].str();
            if (!modPref.empty() && modPref != "master" && modPref != "global" && modPref != "plugin" && modPref != "main")
                moduleToggles.push_back({ modPref, vk, tkind, currentSecVk });
        }
    }

    const bool isSuite = (moduleToggles.size() >= 2) || (sectionToggles.size() >= 2 && orderedKeys.size() >= 25);
    juce::Array<juce::var> proposals;

    auto makeKnobVar = [](const std::string& sym, const ParamRec& pr) {
        auto* o = new juce::DynamicObject();
        o->setProperty("symbol", juce::String::fromUTF8(sym.substr(0, 24).c_str()));
        o->setProperty("vst_key", juce::String::fromUTF8(pr.vstKey.c_str()));
        o->setProperty("juce_name", juce::String::fromUTF8(pr.juceName.c_str()));
        o->setProperty("raw_default", pr.rawDefault);
        o->setProperty("min", pr.mn);
        o->setProperty("max", pr.mx);
        o->setProperty("default", pr.df);
        o->setProperty("is_bool", pr.isBool);
        return juce::var(o);
    };

    if (isSuite) {
        auto* resetObj = new juce::DynamicObject();
        for (const auto& [_, secVk] : sectionToggles)
            resetObj->setProperty(juce::Identifier(secVk), 0.0);
        for (const auto& mt : moduleToggles)
            resetObj->setProperty(juce::Identifier(mt.vk), mt.tkind == "bypass" ? 1.0 : 0.0);
        if (paramByKey.count("bypass"))
            resetObj->setProperty("bypass", 0.0);
        juce::var resetAllOffVar(resetObj);

        std::unordered_set<std::string> usedPrefixes;
        for (const auto& mt : moduleToggles) {
            if (!usedPrefixes.insert(mt.modPref).second) continue;

            juce::Array<juce::var> modKnobs;
            std::vector<std::string> modSyms;
            const std::string pref = mt.modPref + "_";
            for (const auto& vk : orderedKeys) {
                if (vk == mt.vk || vk.rfind(pref, 0) != 0 || isIgnoredParamKey(vk)) continue;
                if (orderedKeys.size() > 40 && (vk.size() > 7 && (vk.rfind("_active") == vk.size() - 7 || vk.rfind("_bypass") == vk.size() - 7 || vk.rfind("_enable") == vk.size() - 7)))
                    continue;
                const std::string subSym = vk.substr(pref.size());
                if (subSym.empty()) continue;
                modKnobs.add(makeKnobVar(subSym, paramByKey[vk]));
                modSyms.push_back(subSym.substr(0, 24));
            }
            if (modKnobs.isEmpty() && mt.modPref != "doubler" && mt.modPref != "limiter" && mt.modPref != "gate")
                continue;

            const std::string slot = inferSlotFromMeta(mt.modPref, modSyms);
            const std::string dslName = sanitizeDslName(mt.modPref, shortPrefix);
            juce::Array<juce::var> fixedList;
            const std::string parentSecVk = !mt.declSecVk.empty() ? mt.declSecVk : guessParentSection(mt.modPref, sectionToggles);
            if (!parentSecVk.empty() && paramByKey.count(parentSecVk)) {
                auto* f = new juce::DynamicObject();
                f->setProperty("vst_key", juce::String::fromUTF8(parentSecVk.c_str()));
                f->setProperty("juce_name", juce::String::fromUTF8(paramByKey[parentSecVk].juceName.c_str()));
                f->setProperty("raw_value", 1.0);
                fixedList.add(juce::var(f));
            }
            {
                auto* f = new juce::DynamicObject();
                f->setProperty("vst_key", juce::String::fromUTF8(mt.vk.c_str()));
                f->setProperty("juce_name", juce::String::fromUTF8(paramByKey[mt.vk].juceName.c_str()));
                f->setProperty("raw_value", mt.tkind == "bypass" ? 0.0 : 1.0);
                fixedList.add(juce::var(f));
            }

            auto* sl = new juce::DynamicObject();
            sl->setProperty("slice_id", juce::String::fromUTF8((bundle + "#" + mt.modPref).c_str()));
            sl->setProperty("name", juce::String::fromUTF8(dslName.c_str()));
            sl->setProperty("official_name", juce::String::fromUTF8((pluginName + " - " + toPascalAscii(mt.modPref)).c_str()));
            sl->setProperty("module_prefix", juce::String::fromUTF8(mt.modPref.c_str()));
            sl->setProperty("slot", juce::String::fromUTF8(slot.c_str()));
            sl->setProperty("selected", mt.modPref != "limiter" && mt.modPref != "tune" && mt.modPref != "de_esser");
            sl->setProperty("is_whole_plugin", false);
            sl->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
            sl->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
            sl->setProperty("manufacturer", juce::String::fromUTF8(manufacturer.c_str()));
            sl->setProperty("reset_all_off", true);
            sl->setProperty("reset_all_off_raws", resetAllOffVar.clone());
            sl->setProperty("fixed_params", fixedList);
            sl->setProperty("knobs", rankAndTrimKnobs(modKnobs, 10));
            proposals.add(juce::var(sl));
        }

        for (const auto& [secNm, secVk] : sectionToggles) {
            bool already = false;
            for (const auto& up : usedPrefixes)
                if (up.find(secNm) != std::string::npos || secNm.find(up) != std::string::npos) { already = true; break; }
            if (already || secNm == "pre_fx" || secNm == "post_fx" || secNm == "correction" || secNm == "harmonies")
                continue;

            juce::Array<juce::var> secKnobs;
            std::vector<std::string> secSyms;
            const std::string pref = secNm + "_";
            for (const auto& vk : orderedKeys) {
                if (vk == secVk || isIgnoredParamKey(vk) || vk.rfind(pref, 0) != 0) continue;
                const std::string sym = vk.substr(pref.size());
                secKnobs.add(makeKnobVar(sym, paramByKey[vk]));
                secSyms.push_back(sym.substr(0, 24));
            }
            if (secKnobs.isEmpty()) continue;

            juce::Array<juce::var> fixedList;
            auto* f = new juce::DynamicObject();
            f->setProperty("vst_key", juce::String::fromUTF8(secVk.c_str()));
            f->setProperty("juce_name", juce::String::fromUTF8(paramByKey[secVk].juceName.c_str()));
            f->setProperty("raw_value", 1.0);
            fixedList.add(juce::var(f));

            auto* sl = new juce::DynamicObject();
            sl->setProperty("slice_id", juce::String::fromUTF8((bundle + "#" + secNm).c_str()));
            sl->setProperty("name", juce::String::fromUTF8(sanitizeDslName(secNm, shortPrefix).c_str()));
            sl->setProperty("official_name", juce::String::fromUTF8((pluginName + " - " + toPascalAscii(secNm)).c_str()));
            sl->setProperty("module_prefix", juce::String::fromUTF8(secNm.c_str()));
            sl->setProperty("slot", juce::String::fromUTF8(inferSlotFromMeta(secNm, secSyms).c_str()));
            sl->setProperty("selected", true);
            sl->setProperty("is_whole_plugin", false);
            sl->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
            sl->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
            sl->setProperty("manufacturer", juce::String::fromUTF8(manufacturer.c_str()));
            sl->setProperty("reset_all_off", true);
            sl->setProperty("reset_all_off_raws", resetAllOffVar.clone());
            sl->setProperty("fixed_params", fixedList);
            sl->setProperty("knobs", rankAndTrimKnobs(secKnobs, 10));
            proposals.add(juce::var(sl));
        }
    }

    // Whole-Plugin slice
    juce::Array<juce::var> wholeKnobs;
    std::vector<std::string> wholeSyms;
    for (const auto& vk : orderedKeys) {
        if (isIgnoredParamKey(vk)) continue;
        wholeKnobs.add(makeKnobVar(vk, paramByKey[vk]));
        wholeSyms.push_back(vk.substr(0, 24));
    }
    wholeKnobs = rankAndTrimKnobs(wholeKnobs, 10);
    juce::Array<juce::var> wholeFixed;
    if (paramByKey.count("bypass")) {
        auto* f = new juce::DynamicObject();
        f->setProperty("vst_key", "bypass");
        f->setProperty("juce_name", juce::String::fromUTF8(paramByKey["bypass"].juceName.c_str()));
        f->setProperty("raw_value", 0.0);
        wholeFixed.add(juce::var(f));
    }
    std::string wholeName = sanitizeDslName(pluginName, "Vst");
    for (const auto& p : proposals) {
        if (toLower(p.getDynamicObject()->getProperty("name").toString().toStdString()) == toLower(wholeName)) {
            wholeName = sanitizeDslName(pluginName + "Full", "Vst");
            break;
        }
    }
    {
        auto* sl = new juce::DynamicObject();
        sl->setProperty("slice_id", juce::String::fromUTF8((bundle + "#whole").c_str()));
        sl->setProperty("name", juce::String::fromUTF8(wholeName.c_str()));
        sl->setProperty("official_name", juce::String::fromUTF8((pluginName + " (Whole Plugin)").c_str()));
        sl->setProperty("module_prefix", "whole");
        sl->setProperty("slot", juce::String::fromUTF8(inferSlotFromMeta(pluginName, wholeSyms, category).c_str()));
        sl->setProperty("selected", !isSuite);
        sl->setProperty("is_whole_plugin", true);
        sl->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
        sl->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
        sl->setProperty("manufacturer", juce::String::fromUTF8(manufacturer.c_str()));
        sl->setProperty("reset_all_off", false);
        sl->setProperty("reset_all_off_raws", juce::var(new juce::DynamicObject()));
        sl->setProperty("fixed_params", wholeFixed);
        sl->setProperty("knobs", wholeKnobs);
        proposals.add(juce::var(sl));
    }

    // Ensure unique slice names
    std::unordered_set<std::string> seenNms;
    for (auto& pv : proposals) {
        auto* po = pv.getDynamicObject();
        std::string base = po->getProperty("name").toString().toStdString();
        std::string cand = base;
        int idx = 2;
        while (seenNms.count(toLower(cand)))
            cand = base.substr(0, 27) + std::to_string(idx++);
        po->setProperty("name", juce::String::fromUTF8(cand.c_str()));
        seenNms.insert(toLower(cand));
    }

    const auto suit = evaluatePluginGuitarFxSuitability(pluginName, manufacturer, category, params, isSuite, proposals, false, isInstrument, numInputs);
    auto* so = suit.getDynamicObject();
    const bool eligible = static_cast<bool>(so->getProperty("eligible"));

    auto* root = new juce::DynamicObject();
    root->setProperty("plugin_name", juce::String::fromUTF8(pluginName.c_str()));
    root->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
    root->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
    root->setProperty("manufacturer", juce::String::fromUTF8(manufacturer.c_str()));
    root->setProperty("is_multi_module", isSuite);
    root->setProperty("source_kind", isSuite ? "auto_sliced_suite" : "single_fx");
    root->setProperty("eligible", eligible);
    root->setProperty("reject_code", so->getProperty("reject_code"));
    root->setProperty("reject_reason", so->getProperty("reject_reason"));
    root->setProperty("active_knob_count", so->getProperty("active_knob_count"));
    root->setProperty("param_count", static_cast<int>(orderedKeys.size()));
    root->setProperty("slices", eligible ? proposals : juce::Array<juce::var>());
    return juce::var(root);
}

} // namespace pedalm::engine
