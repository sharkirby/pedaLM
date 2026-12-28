/**
 * Native C++ Crash-Isolated VST3 Parameter Inspector & Psycho-Card v3.0 Rule-Based Prober.
 * Replaces `probe_worker.py` + `audiocommons_psycho_v3.py` with ZERO Python/pedalboard/scipy dependency.
 *
 * Commands:
 *   PedaLMProbeWorker.exe inspect <vst3_path>
 *   PedaLMProbeWorker.exe probe   <spec_json_path>
 */
#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_core/juce_core.h>
#include <juce_dsp/juce_dsp.h>
#include <juce_events/juce_events.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <regex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kSR = 48000;
constexpr int kBlockSize = 512;
constexpr double kPi = 3.14159265358979323846;

double steadyNowSec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

double roundN(double v, int dec) {
    if (!std::isfinite(v)) return 0.0;
    const double p = std::pow(10.0, dec);
    return std::round(v * p) / p;
}

std::string toSnake(const std::string& s) {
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

std::string toLower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

void emitJson(const juce::var& obj) {
    std::cout << "\n__PEDALM_JSON_BEGIN__\n"
              << juce::JSON::toString(obj, true).toStdString()
              << "\n__PEDALM_JSON_END__\n"
              << std::flush;
}

void emitError(const std::string& msg) {
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", false);
    o->setProperty("error", juce::String::fromUTF8(msg.c_str()));
    emitJson(juce::var(o));
}

bool parseFirstFloat(const std::string& text, double& outVal) {
    static const std::regex kNumRe(R"([+-]?(?:\d+(?:\.\d+)?|\.\d+))");
    std::smatch m;
    if (std::regex_search(text, m, kNumRe)) {
        try {
            const double v = std::stod(m.str());
            if (std::isfinite(v)) { outVal = v; return true; }
        } catch (...) {}
    }
    return false;
}

struct ParamEntry {
    juce::AudioProcessorParameter* param = nullptr;
    std::string vstKey;
    std::string juceName;
    float rawDefault = 0.5f;
    bool isBool = false;
};

struct LoadedVst3 {
    juce::VST3PluginFormat format;
    std::unique_ptr<juce::AudioPluginInstance> instance;
    juce::PluginDescription desc;
    bool rejectedAsInstrument = false;
    std::vector<ParamEntry> params;
    std::unordered_map<std::string, size_t> keyToIndex;
    std::unordered_map<std::string, size_t> juceNameToIndex;
};

bool isEffectDescription(const juce::PluginDescription& d) {
    if (d.isInstrument) return false;
    if (d.numInputChannels <= 0 || d.numOutputChannels <= 0) return false;
    const std::string cat = toLower(d.category.toStdString());
    if ((cat.find("instrument") != std::string::npos || cat.find("synth") != std::string::npos)
        && cat.find("fx") == std::string::npos)
        return false;
    return true;
}

bool loadVst3Instance(const std::string& filePath, LoadedVst3& out, std::string& errOut, bool allowInspectReject = false) {
    juce::OwnedArray<juce::PluginDescription> types;
    out.format.findAllTypesForFile(types, juce::String::fromUTF8(filePath.c_str()));
    if (types.isEmpty()) {
        errOut = "No VST3 plugin types found in: " + filePath;
        return false;
    }
    const juce::PluginDescription* chosen = nullptr;
    for (auto* t : types) {
        if (t && isEffectDescription(*t)) { chosen = t; break; }
    }
    if (chosen == nullptr) {
        out.desc = *types[0];
        out.rejectedAsInstrument = true;
        if (allowInspectReject)
            return true;
        errOut = "Not supported: '" + out.desc.name.toStdString() + "' is an instrument or non-audio-effect VST3.";
        return false;
    }
    out.desc = *chosen;
    juce::String loadErr;
    out.instance = out.format.createInstanceFromDescription(*chosen, static_cast<double>(kSR), kBlockSize, loadErr);
    if (!out.instance) {
        errOut = "Failed to instantiate VST3 (" + chosen->name.toStdString() + "): " + loadErr.toStdString();
        return false;
    }
    out.instance->setPlayConfigDetails(2, 2, static_cast<double>(kSR), kBlockSize);
    out.instance->prepareToPlay(static_cast<double>(kSR), kBlockSize);

    const auto& plist = out.instance->getParameters();
    std::unordered_map<std::string, int> keyCounts;
    for (auto* p : plist) {
        if (!p) continue;
        const std::string jn = p->getName(128).toStdString();
        std::string baseKey = toSnake(jn);
        if (baseKey.empty()) baseKey = "param_" + std::to_string(p->getParameterIndex());
        int c = ++keyCounts[baseKey];
        const std::string vk = (c == 1) ? baseKey : (baseKey + "_" + std::to_string(c));
        const bool isB = p->isBoolean() || (p->isDiscrete() && p->getNumSteps() == 2);
        const size_t idx = out.params.size();
        out.params.push_back({ p, vk, jn, p->getValue(), isB });
        out.keyToIndex[vk] = idx;
        out.juceNameToIndex[toLower(jn)] = idx;
    }
    return true;
}

bool setRawSafe(LoadedVst3& lv, const std::string& vstKey, double rawVal) {
    auto it = lv.keyToIndex.find(vstKey);
    if (it == lv.keyToIndex.end()) return false;
    lv.params[it->second].param->setValue(static_cast<float>(std::clamp(rawVal, 0.0, 1.0)));
    return true;
}

// ---------------------------------------------------------------------------
// DSP Helpers (stereo float buffers, FFT spectrum, THD, RT60, AudioCommons proxy)
// ---------------------------------------------------------------------------

struct StereoBuf {
    std::vector<float> l, r;
    size_t size() const { return l.size(); }
    void resize(size_t n, float v = 0.0f) { l.assign(n, v); r.assign(n, v); }
};

StereoBuf renderStereo(LoadedVst3& lv, const StereoBuf& in, bool reset = true) {
    if (reset) lv.instance->reset();
    StereoBuf out;
    out.resize(in.size(), 0.0f);
    const int nCh = std::max(2, std::max(lv.instance->getTotalNumInputChannels(), lv.instance->getTotalNumOutputChannels()));
    juce::AudioBuffer<float> block(nCh, kBlockSize);
    juce::MidiBuffer midi;
    for (size_t pos = 0; pos < in.size(); pos += static_cast<size_t>(kBlockSize)) {
        const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(kBlockSize), in.size() - pos));
        block.clear();
        std::copy(in.l.begin() + static_cast<std::ptrdiff_t>(pos), in.l.begin() + static_cast<std::ptrdiff_t>(pos + n), block.getWritePointer(0));
        if (nCh > 1)
            std::copy(in.r.begin() + static_cast<std::ptrdiff_t>(pos), in.r.begin() + static_cast<std::ptrdiff_t>(pos + n), block.getWritePointer(1));
        midi.clear();
        lv.instance->processBlock(block, midi);
        const float* oL = block.getReadPointer(0);
        const float* oR = (nCh > 1) ? block.getReadPointer(1) : oL;
        for (int i = 0; i < n; ++i) {
            const float vl = std::isfinite(oL[i]) ? std::clamp(oL[i], -4.0f, 4.0f) : 0.0f;
            const float vr = std::isfinite(oR[i]) ? std::clamp(oR[i], -4.0f, 4.0f) : 0.0f;
            out.l[pos + static_cast<size_t>(i)] = vl;
            out.r[pos + static_cast<size_t>(i)] = vr;
        }
    }
    return out;
}

std::vector<float> toMono(const StereoBuf& b, size_t start = 0, size_t end = std::string::npos) {
    const size_t e = std::min(b.size(), end);
    const size_t s = std::min(start, e);
    std::vector<float> m(e - s);
    for (size_t i = s; i < e; ++i) m[i - s] = 0.5f * (b.l[i] + b.r[i]);
    return m;
}

double rmsDb(const float* x, size_t n) {
    if (n == 0) return -120.0;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const double r = std::sqrt(sum / static_cast<double>(n));
    return r < 1e-9 ? -120.0 : (20.0 * std::log10(r));
}

double stereoWidth(const StereoBuf& b, size_t start = 0, size_t end = std::string::npos) {
    const size_t e = std::min(b.size(), end);
    const size_t s = std::min(start, e);
    if (e <= s + 16) return 0.0;
    const size_t n = e - s;
    double ml = 0.0, mr = 0.0;
    for (size_t i = s; i < e; ++i) { ml += b.l[i]; mr += b.r[i]; }
    ml /= static_cast<double>(n);
    mr /= static_cast<double>(n);
    double cov = 0.0, vl = 0.0, vr = 0.0;
    for (size_t i = s; i < e; ++i) {
        const double dl = b.l[i] - ml, dr = b.r[i] - mr;
        cov += dl * dr;
        vl += dl * dl;
        vr += dr * dr;
    }
    if (vl < 1e-14 || vr < 1e-14) return 0.0;
    const double corr = cov / std::sqrt(vl * vr);
    return std::isfinite(corr) ? std::clamp(1.0 - corr, 0.0, 2.0) : 0.0;
}

// Compute real-input FFT magnitude spectrum for first power-of-2 window (Hann windowed)
void computeMagSpectrum(const float* x, size_t n, int fftOrder, std::vector<double>& magOut, std::vector<double>& freqOut) {
    const int fftSize = 1 << fftOrder;
    juce::dsp::FFT fft(fftOrder);
    std::vector<float> buf(static_cast<size_t>(fftSize * 2), 0.0f);
    const size_t useN = std::min<size_t>(n, static_cast<size_t>(fftSize));
    for (size_t i = 0; i < useN; ++i) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(std::max<size_t>(1, useN - 1))));
        buf[i] = static_cast<float>(x[i] * w);
    }
    fft.performRealOnlyForwardTransform(buf.data(), true);
    const size_t bins = static_cast<size_t>(fftSize / 2 + 1);
    magOut.resize(bins);
    freqOut.resize(bins);
    for (size_t k = 0; k < bins; ++k) {
        const double re = buf[2 * k], im = buf[2 * k + 1];
        magOut[k] = std::hypot(re, im);
        freqOut[k] = static_cast<double>(k) * static_cast<double>(kSR) / static_cast<double>(fftSize);
    }
}

std::pair<double, double> toneThdPct(const std::vector<float>& x, double f0 = 220.0) {
    if (x.size() < 2048) return { 0.0, 0.0 };
    std::vector<double> mag, freqs;
    computeMagSpectrum(x.data(), x.size(), 14, mag, freqs); // 16384-pt FFT (~2.9 Hz bin)
    const double df = static_cast<double>(kSR) / 16384.0;
    auto binPeak = [&](double f) -> double {
        const int c = static_cast<int>(std::round(f / df));
        const int lo = std::max(0, c - 3);
        const int hi = std::min<int>(static_cast<int>(mag.size()) - 1, c + 3);
        double pk = 0.0;
        for (int i = lo; i <= hi; ++i) pk = std::max(pk, mag[static_cast<size_t>(i)]);
        return pk;
    };
    const double fund = binPeak(f0);
    if (fund < 1e-6) return { 0.0, 0.0 };
    double hSumSq = 0.0, evenSq = 0.0, oddSq = 0.0;
    for (int h = 2; h <= 10; ++h) {
        const double pk = binPeak(f0 * h);
        hSumSq += pk * pk;
        if (h % 2 == 0) evenSq += pk * pk;
        else oddSq += pk * pk;
    }
    const double thd = 100.0 * std::sqrt(hSumSq) / fund;
    const double eo = (evenSq + oddSq > 1e-12) ? (evenSq / (evenSq + oddSq)) : 0.0;
    return { roundN(std::min(150.0, thd), 2), roundN(eo, 3) };
}

std::array<double, 3> bandEnergies(const std::vector<float>& x) {
    if (x.size() < 1024) return { -90.0, -90.0, -90.0 };
    std::vector<double> mag, freqs;
    computeMagSpectrum(x.data(), x.size(), 13, mag, freqs);
    double pLo = 1e-18, pMidRef = 1e-18, pMi = 1e-18, pHi = 1e-18, pTot = 1e-18;
    for (size_t i = 0; i < mag.size(); ++i) {
        const double p = mag[i] * mag[i];
        const double f = freqs[i];
        if (f >= 60.0 && f <= 12000.0) pTot += p;
        if (f >= 63.0 && f < 280.0) pLo += p;
        else if (f >= 280.0 && f < 1800.0) pMi += p;
        else if (f >= 1800.0 && f <= 8500.0) pHi += p;
        if (f >= 450.0 && f <= 1150.0) pMidRef += p;
    }
    // Psycho-Card v3.2: anchor Low and High tilts against neutral midrange pivot (450-1150 Hz)
    // so boosting treble never shifts broadband energy and fakes a low-frequency cut!
    const double loTilt = 10.0 * std::log10(pLo / pMidRef);
    const double midBump = 10.0 * std::log10(pMi / (0.5 * (pLo + pHi) + 1e-18));
    const double hiTilt = 10.0 * std::log10(pHi / pMidRef);
    (void)pTot;
    return { loTilt, midBump, hiTilt };
}

std::tuple<double, double, double> measureBurstTail(const StereoBuf& b) {
    const auto m = toMono(b);
    const size_t headEnd = std::min(m.size(), static_cast<size_t>(0.075 * kSR));
    const size_t tailStart = std::min(m.size(), static_cast<size_t>(0.095 * kSR));
    const double headDb = rmsDb(m.data(), headEnd);
    const double tailDb = rmsDb(m.data() + tailStart, m.size() - tailStart);
    const double spaceWet = std::clamp(tailDb - headDb + 45.0, 0.0, 45.0);

    const size_t win = static_cast<size_t>(0.03 * kSR);
    const size_t tailLen = m.size() - tailStart;
    const size_t nW = tailLen / win;
    if (nW < 5) return { 0.0, 0.0, roundN(spaceWet, 2) };

    std::vector<double> envDb(nW);
    for (size_t i = 0; i < nW; ++i)
        envDb[i] = rmsDb(m.data() + tailStart + i * win, win);

    // Distinct echo peak detection (>100ms after burst)
    double echoMs = 0.0;
    double bestJump = 0.0;
    for (size_t i = 3; i + 1 < nW; ++i) {
        if (envDb[i] > -65.0 && envDb[i] > envDb[i - 1] + 4.0 && envDb[i] >= envDb[i + 1]) {
            const double j = envDb[i] - envDb[i - 1];
            if (j > bestJump) {
                bestJump = j;
                echoMs = roundN((static_cast<double>(tailStart + i * win) / static_cast<double>(kSR) - 0.03) * 1000.0, 1);
            }
        }
    }

    // Linear regression for RT60
    const double peakTail = envDb[0];
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    int cnt = 0;
    for (size_t i = 0; i < nW; ++i) {
        if (envDb[i] > peakTail - 30.0 && envDb[i] > -75.0) {
            const double x = static_cast<double>(i) * 0.03;
            const double y = envDb[i];
            sx += x; sy += y; sxx += x * x; sxy += x * y;
            ++cnt;
        }
    }
    double rt60 = 0.0;
    if (cnt >= 4) {
        const double denom = cnt * sxx - sx * sx;
        if (std::abs(denom) > 1e-12) {
            const double slope = (cnt * sxy - sx * sy) / denom;
            if (slope < -2.0)
                rt60 = roundN(std::clamp(-60.0 / slope, 0.08, 8.0), 2);
        }
    }
    return { rt60, echoMs, roundN(spaceWet, 2) };
}

double percentileVec(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = std::clamp(p / 100.0, 0.0, 1.0) * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(v.size() - 1, lo + 1);
    const double t = idx - static_cast<double>(lo);
    return v[lo] * (1.0 - t) + v[hi] * t;
}

double measureModWidth(const StereoBuf& b) {
    const size_t s = static_cast<size_t>(0.15 * kSR);
    const size_t e = std::min(b.size(), static_cast<size_t>(0.95 * kSR));
    if (e <= s + 1024) return 0.0;
    const auto seg = toMono(b, s, e);
    const size_t win = static_cast<size_t>(0.015 * kSR);
    const size_t nW = seg.size() / win;
    if (nW < 8) return 0.0;
    std::vector<double> env(nW);
    for (size_t i = 0; i < nW; ++i) {
        double ss = 0.0;
        for (size_t j = 0; j < win; ++j) { const double v = seg[i * win + j]; ss += v * v; }
        env[i] = std::sqrt(ss / static_cast<double>(win));
    }
    const double amDb = 20.0 * std::log10((percentileVec(env, 90.0) + 1e-9) / (percentileVec(env, 10.0) + 1e-9));
    const double sw = stereoWidth(b, s, e);
    return roundN(std::max(0.0, amDb * 0.7 + sw * 4.5), 2);
}

std::pair<double, bool> measureDynComp(const StereoBuf& b) {
    const auto m = toMono(b);
    const size_t n1 = static_cast<size_t>(0.25 * kSR);
    const size_t n2 = std::min(m.size(), static_cast<size_t>(0.50 * kSR));
    const size_t a1 = static_cast<size_t>(0.08 * kSR);
    const size_t a2 = n1 + static_cast<size_t>(0.08 * kSR);
    if (n2 <= a2 || n1 <= a1) return { 0.0, false };
    const double loDb = rmsDb(m.data() + a1, n1 - a1);
    const double hiDb = rmsDb(m.data() + a2, n2 - a2);
    const double outDiff = hiDb - loDb;
    const bool gated = (loDb < -68.0 && hiDb > -45.0);
    const double comp = (!gated && outDiff > 1.0) ? std::clamp((22.0 - outDiff) * 0.85, 0.0, 18.0) : 0.0;
    return { roundN(comp, 2), gated };
}

StereoBuf convolveStereoIr(const StereoBuf& in, const std::vector<float>& ir) {
    if (ir.empty() || in.size() == 0) return in;
    const size_t n = in.size();
    const size_t convLen = n + ir.size() - 1;
    int order = 10;
    while ((1ULL << order) < convLen && order < 20) ++order;
    const size_t fftN = 1ULL << order;
    juce::dsp::FFT fft(order);

    std::vector<float> irF(fftN * 2, 0.0f);
    for (size_t i = 0; i < std::min(ir.size(), fftN); ++i) irF[i] = ir[i];
    fft.performRealOnlyForwardTransform(irF.data(), true);

    auto convChannel = [&](const std::vector<float>& ch) {
        std::vector<float> xF(fftN * 2, 0.0f);
        for (size_t i = 0; i < std::min(ch.size(), fftN); ++i) xF[i] = ch[i];
        fft.performRealOnlyForwardTransform(xF.data(), true);
        for (size_t k = 0; k <= fftN / 2; ++k) {
            const float xr = xF[2 * k], xi = xF[2 * k + 1];
            const float hr = irF[2 * k], hi = irF[2 * k + 1];
            xF[2 * k] = xr * hr - xi * hi;
            xF[2 * k + 1] = xr * hi + xi * hr;
        }
        fft.performRealOnlyInverseTransform(xF.data());
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = xF[i];
        return out;
    };

    StereoBuf out;
    out.l = convChannel(in.l);
    out.r = convChannel(in.r);
    return out;
}

std::vector<float> loudnessNormMono(const StereoBuf& b, double actSec, double targetRmsDb = -18.0) {
    auto m = toMono(b);
    const size_t nAct = std::min(m.size(), static_cast<size_t>(actSec * kSR));
    const size_t fr = std::max<size_t>(1, static_cast<size_t>(0.02 * kSR));
    const size_t nFr = nAct / fr;
    double actRms = 0.0;
    if (nFr >= 4) {
        std::vector<double> frRms(nFr);
        for (size_t i = 0; i < nFr; ++i) {
            double ss = 0.0;
            for (size_t j = 0; j < fr; ++j) { const double v = m[i * fr + j]; ss += v * v; }
            frRms[i] = std::sqrt(ss / static_cast<double>(fr) + 1e-18);
        }
        const double thr = percentileVec(frRms, 30.0);
        double ss = 0.0;
        int cnt = 0;
        for (double r : frRms) if (r >= thr) { ss += r * r; ++cnt; }
        actRms = cnt > 0 ? std::sqrt(ss / cnt) : 0.0;
    } else if (nAct > 0) {
        double ss = 0.0;
        for (size_t i = 0; i < nAct; ++i) ss += static_cast<double>(m[i]) * m[i];
        actRms = std::sqrt(ss / static_cast<double>(nAct));
    }
    if (actRms < 1e-6 || !std::isfinite(actRms)) {
        std::fill(m.begin(), m.end(), 0.0f);
        return m;
    }
    const double gain = std::pow(10.0, targetRmsDb / 20.0) / actRms;
    for (float& v : m) v = static_cast<float>(std::clamp(static_cast<double>(v) * gain, -0.99, 0.99));
    return m;
}

struct Psycho7 {
    double brightness = 0, warmth = 0, hardness = 0, depth = 0, roughness = 0, sharpness = 0, boominess = 0;
    double crestDb = 0, stereoWidth = 0, diTailDb = -60.0;
};

// Native C++ Psychoacoustic 7-Attribute Feature Extractor (spectral centroid, Zwicker sharpness,
// warmth/depth/booming bands, Vassilakis-style modulation roughness, attack hardness)
Psycho7 extractPsycho7AndAux(const StereoBuf& yLr, double actSec) {
    Psycho7 out;
    const size_t nAct = std::min(yLr.size(), static_cast<size_t>(actSec * kSR));
    if (nAct < 2048) return out;

    const auto normM = loudnessNormMono(yLr, actSec, -18.0);
    // Short-time spectral averaging across active region
    constexpr int kFftOrd = 11; // 2048
    constexpr size_t kFftN = 1 << kFftOrd;
    constexpr size_t kHop = 1024;
    juce::dsp::FFT fft(kFftOrd);

    std::vector<double> avgPow(kFftN / 2 + 1, 0.0);
    std::vector<float> fbuf(kFftN * 2, 0.0f);
    std::vector<double> fluxList;
    std::vector<double> prevMag(kFftN / 2 + 1, 0.0);
    int nFrames = 0;
    for (size_t pos = 0; pos + kFftN <= nAct; pos += kHop) {
        std::fill(fbuf.begin(), fbuf.end(), 0.0f);
        for (size_t i = 0; i < kFftN; ++i) {
            const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kFftN - 1)));
            fbuf[i] = static_cast<float>(normM[pos + i] * w);
        }
        fft.performRealOnlyForwardTransform(fbuf.data(), true);
        double flux = 0.0;
        for (size_t k = 0; k <= kFftN / 2; ++k) {
            const double mag = std::hypot(static_cast<double>(fbuf[2 * k]), static_cast<double>(fbuf[2 * k + 1]));
            avgPow[k] += mag * mag;
            if (nFrames > 0) flux += std::max(0.0, mag - prevMag[k]);
            prevMag[k] = mag;
        }
        if (nFrames > 0) fluxList.push_back(flux);
        ++nFrames;
    }
    if (nFrames == 0) return out;
    for (double& p : avgPow) p /= static_cast<double>(nFrames);

    double sumP = 1e-18, centroidNum = 0.0, sharpNum = 0.0;
    double pBoom = 0, pDepth = 0, pWarm = 0, pHi = 0, pVeryHi = 0;
    for (size_t k = 1; k < avgPow.size(); ++k) {
        const double f = static_cast<double>(k) * static_cast<double>(kSR) / static_cast<double>(kFftN);
        const double p = avgPow[k];
        sumP += p;
        centroidNum += f * p;
        // Bark scale approx for Zwicker sharpness weighting
        const double z = 13.0 * std::atan(0.00076 * f) + 3.5 * std::atan(std::pow(f / 7500.0, 2.0));
        const double g = (z <= 15.8) ? 1.0 : (0.15 * std::exp(0.42 * (z - 15.8)) + 0.85);
        sharpNum += p * g * z;

        if (f >= 40.0 && f < 160.0) pBoom += p;
        if (f >= 60.0 && f < 250.0) pDepth += p;
        if (f >= 120.0 && f < 500.0) pWarm += p;
        if (f >= 2000.0 && f <= 10000.0) pHi += p;
        if (f >= 3500.0 && f <= 12000.0) pVeryHi += p;
    }

    const double centroid = centroidNum / sumP;
    const double hiRatio = pHi / sumP;
    const double sharpRaw = sharpNum / (sumP * 12.0);
    const double warmRatio = pWarm / sumP;
    const double depthRatio = pDepth / sumP;
    const double boomRatio = pBoom / sumP;

    // Spectral roughness proxy from upper-mid harmonic density & high-freq envelope modulation
    const double meanFlux = fluxList.empty() ? 0.0 : (std::accumulate(fluxList.begin(), fluxList.end(), 0.0) / static_cast<double>(fluxList.size()));
    const double p95Flux = percentileVec(fluxList, 95.0);

    out.brightness = roundN(std::clamp(25.0 * std::log10(std::max(100.0, centroid) / 180.0) + 35.0 * hiRatio, 0.0, 100.0), 2);
    out.sharpness = roundN(std::clamp(sharpRaw * 55.0 + 40.0 * (pVeryHi / sumP), 0.0, 100.0), 2);
    out.warmth = roundN(std::clamp(60.0 * std::sqrt(warmRatio) + 18.0 * std::sqrt(depthRatio), 0.0, 100.0), 2);
    out.depth = roundN(std::clamp(75.0 * std::sqrt(depthRatio) + 20.0 * std::sqrt(boomRatio), 0.0, 100.0), 2);
    out.boominess = roundN(std::clamp(95.0 * std::sqrt(boomRatio), 0.0, 100.0), 2);
    out.hardness = roundN(std::clamp(22.0 * std::log1p(p95Flux / 30.0) + 18.0 * hiRatio, 0.0, 100.0), 2);
    out.roughness = roundN(std::clamp(20.0 * std::log1p(meanFlux / 18.0) + 25.0 * (pVeryHi / sumP), 0.0, 100.0), 2);

    // Auxiliary physics: crest, stereo width, DI tail ratio
    const auto mono = toMono(yLr);
    double rmsSum = 0.0;
    std::vector<double> absBody(nAct);
    for (size_t i = 0; i < nAct; ++i) {
        const double v = std::abs(mono[i]);
        absBody[i] = v;
        rmsSum += v * v;
    }
    const double rms = std::sqrt(rmsSum / static_cast<double>(nAct)) + 1e-12;
    const double pk995 = percentileVec(absBody, 99.5) + 1e-12;
    out.crestDb = roundN(20.0 * std::log10(pk995 / rms), 2);
    out.stereoWidth = roundN(stereoWidth(yLr, 0, nAct), 3);

    double tailDb = -60.0;
    if (yLr.size() > nAct + static_cast<size_t>(0.15 * kSR)) {
        const size_t tStart = nAct + static_cast<size_t>(0.10 * kSR);
        double eT = 1e-18;
        for (size_t i = tStart; i < mono.size(); ++i) eT += static_cast<double>(mono[i]) * mono[i];
        eT /= static_cast<double>(std::max<size_t>(1, mono.size() - tStart));
        const double eB = (rmsSum / static_cast<double>(nAct)) + 1e-18;
        tailDb = std::clamp(10.0 * std::log10(eT / eB), -60.0, 6.0);
    }
    out.diTailDb = roundN(tailDb, 2);
    return out;
}

juce::var compileUniversalPsychoTags(const std::string& slot,
                                     const Psycho7& delta,
                                     double thd24, double thd12,
                                     double rt60, double echoMs, double spaceWet,
                                     double modW, double comp, bool gated,
                                     double width, double dTail, double dCrest) {
    const double dBr = delta.brightness, dWm = delta.warmth, dHd = delta.hardness;
    const double dDp = delta.depth, dRg = delta.roughness, dSh = delta.sharpness, dBm = delta.boominess;

    const double thdEff = 0.65 * thd24 + 0.35 * thd12;
    // Cross-ecosystem affine saturation calibration (`calibrate_catalog_psycho_v3`)
    double satScale = 1.0;
    if (slot == "amp") satScale = 0.84;
    else if (slot == "drive") satScale = 0.92;
    double satIdx = 0.0;
    if (thdEff >= 1.2)
        satIdx = std::min(10.0, (2.40 * std::log1p(thdEff / 1.8) + 0.035 * std::max(0.0, dRg) * std::min(1.0, thdEff / 4.0)) * satScale);
    // Psycho-Card v3.2 smooth physical gate suppressing nonlinear distortion hiss masquerading as reverb tail
    const double cleanTail = 1.0 / (1.0 + std::pow(std::max(0.0, thdEff - 4.0) / 7.0, 2.0));
    const double effSpaceWet = spaceWet * cleanTail;
    const double effRt60 = (cleanTail > 0.35) ? rt60 : 0.0;

    struct Cand { double sc; std::string grp; std::string lbl; };
    std::vector<Cand> cands;

    // Axis A: Texture / Saturation
    if (satIdx >= 1.2) {
        std::string lbl;
        if (satIdx < 3.3) lbl = "轻暖微破";
        else if (satIdx < 5.3) lbl = "颗粒过载";
        else if (satIdx < 7.2) lbl = "浓密失真";
        else if (satIdx < 8.4) lbl = (slot == "amp") ? "重饱和失真" : "重饱和粗粝";
        else lbl = (slot == "amp") ? "极高增益" : "极重法兹";
        cands.push_back({ satIdx * 1.15, "texture", lbl + std::to_string(static_cast<int>(std::round(satIdx))) });
    } else if (slot == "amp" || slot == "cab") {
        cands.push_back({ 4.2, "texture", slot == "amp" ? "纯净清音" : "线性洁净" });
    }

    // Axis B: Space / Reverberation / Echo
    const bool allowSpace = (slot == "reverb" || slot == "delay" || slot == "mod_pitch") || (satIdx < 3.0 && dTail >= 6.0 && cleanTail > 0.4);
    if (allowSpace) {
        if (echoMs >= 90.0) {
            cands.push_back({ 7.5 + std::min(3.0, echoMs / 250.0), "space", "回声" + std::to_string(static_cast<int>(std::round(echoMs))) + "ms" });
        } else if (effRt60 >= 0.25 && (effSpaceWet >= 3.0 || dTail >= 2.5 || slot == "reverb" || slot == "delay")) {
            char rbuf[32];
            std::snprintf(rbuf, sizeof(rbuf), "%.1fs", effRt60);
            if (effRt60 >= 2.8) cands.push_back({ 8.5 + std::min(2.0, effRt60 / 3.0), "space", std::string("长混响") + rbuf });
            else if (effRt60 >= 1.1) cands.push_back({ 7.5, "space", std::string("中混响") + rbuf });
            else cands.push_back({ 6.5, "space", std::string("短空间") + rbuf });
        } else if (dTail >= 4.0 || ((slot == "reverb" || slot == "delay") && effSpaceWet >= 6.0)) {
            cands.push_back({ 6.0, "space", "带空间尾音" });
        }
    }

    // Axis C: Envelopment / Modulation / Width
    const double effWidth = std::max(width, std::min(1.5, modW / 5.0));
    if (slot == "mod_pitch" && modW >= 1.5)
        cands.push_back({ 6.8 + std::min(2.5, modW / 4.0), "envelop", modW >= 4.5 ? "宽幅调制" : "柔幅摇曳" });
    else if (effWidth >= 0.45)
        cands.push_back({ 4.5 + std::min(2.5, effWidth * 2.0), "envelop", "立体宽展" });

    // Axis D: Luminance
    const double lumScore = 0.65 * dBr + 0.35 * dSh;
    if (std::abs(lumScore) >= 3.0 || std::abs(dSh) >= 4.5) {
        if (dSh >= 6.5 && dBr >= 4.0) cands.push_back({ std::abs(lumScore) * 0.55, "luminance", "尖锐穿透" });
        else if (lumScore >= 3.0) cands.push_back({ std::abs(lumScore) * 0.50, "luminance", "明亮透脆" });
        else if (dSh <= -7.0 || lumScore <= -7.0) cands.push_back({ std::abs(lumScore) * 0.55, "luminance", "暗暖收刺" });
        else cands.push_back({ std::abs(lumScore) * 0.45, "luminance", "偏暗柔和" });
    }

    // Axis E: Mass
    const double massScore = 0.55 * dDp + 0.45 * dWm;
    if (dBm >= 6.0) cands.push_back({ dBm * 0.48, "mass", "低频丰厚略轰" });
    else if (massScore >= 3.5) cands.push_back({ massScore * 0.48, "mass", dDp >= dWm + 1.5 ? "低频厚重" : "温暖饱满" });
    else if (massScore <= -3.5) cands.push_back({ std::abs(massScore) * 0.48, "mass", "收紧轻薄" });

    // Axis F: Dynamics
    if (slot == "comp" || (comp >= 1.5 && satIdx < 3.5) || (dCrest <= -2.5 && satIdx < 3.0))
        cands.push_back({ std::max({ comp * 2.2, std::abs(dCrest) * 1.4, 5.0 }), "dynamics", "动态压实" });
    else if (std::abs(dHd) >= 4.0)
        cands.push_back({ std::abs(dHd) * 0.45, "dynamics", dHd > 0 ? "起音硬朗" : "音头柔和" });
    if (gated || slot == "gate")
        cands.push_back({ 7.0, "dynamics", "门限截噪" });

    std::unordered_map<std::string, std::pair<double, std::string>> bestByGrp;
    for (const auto& c : cands) {
        if (!bestByGrp.count(c.grp) || c.sc > bestByGrp[c.grp].first)
            bestByGrp[c.grp] = { c.sc, c.lbl };
    }
    std::vector<std::pair<double, std::string>> chosen;
    for (const auto& [_, p] : bestByGrp) chosen.push_back(p);
    std::sort(chosen.begin(), chosen.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (chosen.size() > 3) chosen.resize(3);

    juce::Array<juce::var> tagsArr;
    std::string compactStr;
    if (chosen.empty()) {
        tagsArr.add(juce::String::fromUTF8("中性透明"));
        compactStr = "中性透明";
    } else {
        for (size_t i = 0; i < chosen.size(); ++i) {
            tagsArr.add(juce::String::fromUTF8(chosen[i].second.c_str()));
            if (i > 0) compactStr += "/";
            compactStr += chosen[i].second;
        }
    }

    auto* vec = new juce::DynamicObject();
    vec->setProperty("sat", roundN(satIdx, 3));
    vec->setProperty("bright", roundN(dBr, 2));
    vec->setProperty("warm", roundN(dWm, 2));
    vec->setProperty("hard", roundN(dHd, 2));
    vec->setProperty("depth", roundN(dDp, 2));
    vec->setProperty("rough", roundN(dRg, 2));
    vec->setProperty("sharp", roundN(dSh, 2));
    vec->setProperty("boom", roundN(dBm, 2));
    vec->setProperty("space", allowSpace ? roundN(rt60 > 0 ? rt60 : (echoMs > 0 ? echoMs / 1000.0 : std::max(0.0, dTail / 10.0)), 3) : 0.0);
    vec->setProperty("width", roundN(effWidth, 3));
    vec->setProperty("comp", roundN(std::max(comp, std::max(0.0, -dCrest)), 2));

    auto* out = new juce::DynamicObject();
    out->setProperty("compact_tags", tagsArr);
    out->setProperty("compact_str", juce::String::fromUTF8(compactStr.c_str()));
    out->setProperty("vec", juce::var(vec));
    return juce::var(out);
}

bool loadWavStereo(const juce::File& file, StereoBuf& out) {
    juce::WavAudioFormat wav;
    std::unique_ptr<juce::AudioFormatReader> reader(wav.createReaderFor(file.createInputStream().release(), true));
    if (!reader || reader->lengthInSamples <= 0) return false;
    const int n = static_cast<int>(std::min<juce::int64>(reader->lengthInSamples, kSR * 6));
    juce::AudioBuffer<float> buf(static_cast<int>(std::max<unsigned int>(2, reader->numChannels)), n);
    reader->read(&buf, 0, n, 0, true, true);
    out.resize(static_cast<size_t>(n));
    const float* c0 = buf.getReadPointer(0);
    const float* c1 = (reader->numChannels >= 2) ? buf.getReadPointer(1) : c0;
    std::copy(c0, c0 + n, out.l.begin());
    std::copy(c1, c1 + n, out.r.begin());
    return true;
}

// ---------------------------------------------------------------------------
// Command: inspect <vst3_path>
// ---------------------------------------------------------------------------
int cmdInspect(const std::string& vst3Path) {
    LoadedVst3 lv;
    std::string err;
    if (!loadVst3Instance(vst3Path, lv, err, true)) {
        emitError(err);
        return 1;
    }

    if (lv.rejectedAsInstrument) {
        auto* out = new juce::DynamicObject();
        out->setProperty("ok", true);
        out->setProperty("file", juce::String::fromUTF8(vst3Path.c_str()));
        out->setProperty("plugin_name", lv.desc.name.isNotEmpty() ? lv.desc.name : juce::File(juce::String::fromUTF8(vst3Path.c_str())).getFileNameWithoutExtension());
        out->setProperty("manufacturer", lv.desc.manufacturerName);
        out->setProperty("category", lv.desc.category.isNotEmpty() ? lv.desc.category : juce::String("Instrument"));
        out->setProperty("is_instrument", true);
        out->setProperty("num_inputs", lv.desc.numInputChannels);
        out->setProperty("num_outputs", lv.desc.numOutputChannels);
        out->setProperty("param_count", 0);
        out->setProperty("params", juce::Array<juce::var>());
        emitJson(juce::var(out));
        return 0;
    }

    juce::Array<juce::var> paramsArr;
    for (const auto& pe : lv.params) {
        double lo = 0.0, hi = 1.0, df = static_cast<double>(pe.rawDefault);
        if (!pe.isBool) {
            double v0 = 0, v1 = 1, vd = df;
            if (parseFirstFloat(pe.param->getText(0.0f, 64).toStdString(), v0)
                && parseFirstFloat(pe.param->getText(1.0f, 64).toStdString(), v1)
                && std::abs(v1 - v0) > 1e-5) {
                lo = std::min(v0, v1);
                hi = std::max(v0, v1);
                if (parseFirstFloat(pe.param->getText(pe.rawDefault, 64).toStdString(), vd))
                    df = std::clamp(vd, lo, hi);
                else
                    df = lo + (hi - lo) * static_cast<double>(pe.rawDefault);
            }
        } else {
            df = pe.rawDefault >= 0.5f ? 1.0 : 0.0;
        }

        auto* po = new juce::DynamicObject();
        po->setProperty("vst_key", juce::String(pe.vstKey));
        po->setProperty("juce_name", juce::String::fromUTF8(pe.juceName.c_str()));
        po->setProperty("raw_default", roundN(pe.rawDefault, 6));
        po->setProperty("min", roundN(lo, 4));
        po->setProperty("max", roundN(hi, 4));
        po->setProperty("default", roundN(df, 4));
        po->setProperty("is_bool", pe.isBool);
        paramsArr.add(juce::var(po));
    }

    auto* out = new juce::DynamicObject();
    out->setProperty("ok", true);
    out->setProperty("file", juce::String::fromUTF8(vst3Path.c_str()));
    out->setProperty("plugin_name", lv.desc.name.isNotEmpty() ? lv.desc.name : juce::File(juce::String::fromUTF8(vst3Path.c_str())).getFileNameWithoutExtension());
    out->setProperty("manufacturer", lv.desc.manufacturerName);
    out->setProperty("category", lv.desc.category.isNotEmpty() ? lv.desc.category : juce::String("Fx"));
    out->setProperty("is_instrument", false);
    out->setProperty("num_inputs", lv.desc.numInputChannels);
    out->setProperty("num_outputs", lv.desc.numOutputChannels);
    out->setProperty("param_count", paramsArr.size());
    out->setProperty("params", paramsArr);
    emitJson(juce::var(out));
    return 0;
}

// ---------------------------------------------------------------------------
// Command: probe <spec_json_path>
// ---------------------------------------------------------------------------
int cmdProbe(const std::string& specPath) {
    const double t0 = steadyNowSec();
    const juce::File sf(juce::String::fromUTF8(specPath.c_str()));
    auto spec = juce::JSON::parse(sf.loadFileAsString());
    auto* so = spec.getDynamicObject();
    if (!so) { emitError("Invalid probe spec JSON"); return 1; }

    const std::string filePath = so->getProperty("file").toString().toStdString();
    const bool fastMode = static_cast<bool>(so->getProperty("fast_mode"));
    const juce::File assetsDir(so->getProperty("assets_dir").toString());
    auto* slicesArr = so->getProperty("slices").getArray();
    if (!slicesArr || slicesArr->isEmpty()) { emitError("No slices in probe spec"); return 1; }

    LoadedVst3 lv;
    std::string err;
    if (!loadVst3Instance(filePath, lv, err)) { emitError(err); return 1; }

    std::vector<float> origRaws(lv.params.size());
    for (size_t i = 0; i < lv.params.size(); ++i) origRaws[i] = lv.params[i].rawDefault;

    // Build synthetic probe signals
    auto makeSine = [](double freq, double db, double sec) {
        const size_t n = static_cast<size_t>(sec * kSR);
        const double amp = std::pow(10.0, db / 20.0);
        const size_t ramp = static_cast<size_t>(0.01 * kSR);
        StereoBuf b; b.resize(n);
        for (size_t i = 0; i < n; ++i) {
            double w = 1.0;
            if (i < ramp) w = static_cast<double>(i) / static_cast<double>(ramp);
            else if (i + ramp >= n) w = static_cast<double>(n - 1 - i) / static_cast<double>(ramp);
            const float v = static_cast<float>(std::sin(2.0 * kPi * freq * static_cast<double>(i) / kSR) * amp * w);
            b.l[i] = b.r[i] = v;
        }
        return b;
    };
    const StereoBuf s36 = makeSine(220.0, -36.0, 0.45);
    const StereoBuf s24 = makeSine(220.0, -24.0, 0.45);
    const StereoBuf s12 = makeSine(220.0, -12.0, 0.45);
    const StereoBuf sus = makeSine(440.0, -20.0, 1.0);
    StereoBuf warm; warm.resize(static_cast<size_t>(0.20 * kSR), 0.0f);

    StereoBuf burst;
    {
        const size_t nb = static_cast<size_t>(0.06 * kSR);
        const size_t nt = static_cast<size_t>(1.80 * kSR);
        burst.resize(nb + nt, 0.0f);
        std::mt19937 rng(1234);
        std::normal_distribution<double> nd(0.0, 1.0);
        double ss = 0.0;
        std::vector<double> tmp(nb);
        for (size_t i = 0; i < nb; ++i) { tmp[i] = nd(rng); ss += tmp[i] * tmp[i]; }
        const double scale = std::pow(10.0, -18.0 / 20.0) / (std::sqrt(ss / static_cast<double>(nb)) + 1e-9);
        for (size_t i = 0; i < nb; ++i) burst.l[i] = burst.r[i] = static_cast<float>(tmp[i] * scale);
    }

    StereoBuf dyn;
    {
        const size_t n1 = static_cast<size_t>(0.25 * kSR);
        const size_t n2 = static_cast<size_t>(0.30 * kSR);
        dyn.resize(n1 + n2);
        const double a1 = std::pow(10.0, -36.0 / 20.0), a2 = std::pow(10.0, -14.0 / 20.0);
        for (size_t i = 0; i < n1 + n2; ++i) {
            const float v = static_cast<float>(std::sin(2.0 * kPi * 220.0 * static_cast<double>(i) / kSR) * (i < n1 ? a1 : a2));
            dyn.l[i] = dyn.r[i] = v;
        }
    }

    // Load optional real DI probe bank + ref cab IR
    struct DiClip { StereoBuf lr; double actSec; Psycho7 dryRef; Psycho7 cabRef; };
    std::vector<DiClip> guitarClips, bassClips;
    std::vector<float> refCabIr;
    const auto bankDir = assetsDir.getChildFile("probe_bank_v3");
    if (bankDir.getChildFile("manifest.json").existsAsFile() && bankDir.getChildFile("neutral_ref_cab_ir.wav").existsAsFile()) {
        StereoBuf irBuf;
        if (loadWavStereo(bankDir.getChildFile("neutral_ref_cab_ir.wav"), irBuf))
            refCabIr = toMono(irBuf);
        auto man = juce::JSON::parse(bankDir.getChildFile("manifest.json").loadFileAsString());
        if (auto* mo = man.getDynamicObject()) {
            auto loadRole = [&](const char* key, int maxCnt, bool withCab, std::vector<DiClip>& dest) {
                if (auto* arr = mo->getProperty(key).getArray()) {
                    for (int i = 0; i < std::min(maxCnt, arr->size()); ++i) {
                        auto* it = (*arr)[i].getDynamicObject();
                        if (!it) continue;
                        DiClip c;
                        c.actSec = static_cast<double>(it->getProperty("act_sec"));
                        if (loadWavStereo(bankDir.getChildFile(it->getProperty("file").toString()), c.lr)) {
                            c.dryRef = extractPsycho7AndAux(c.lr, c.actSec);
                            if (withCab && !refCabIr.empty())
                                c.cabRef = extractPsycho7AndAux(convolveStereoIr(c.lr, refCabIr), c.actSec);
                            dest.push_back(std::move(c));
                        }
                    }
                }
            };
            loadRole("guitar", fastMode ? 2 : 4, true, guitarClips);
            loadRole("bass", fastMode ? 1 : 2, false, bassClips);
        }
    }

    auto subBuf = [](const StereoBuf& src, double sec) {
        const size_t n = std::min(src.size(), static_cast<size_t>(sec * kSR));
        StereoBuf b;
        b.l.assign(src.l.begin(), src.l.begin() + static_cast<std::ptrdiff_t>(n));
        b.r.assign(src.r.begin(), src.r.begin() + static_cast<std::ptrdiff_t>(n));
        return b;
    };
    const StereoBuf diShort = !guitarClips.empty() ? subBuf(guitarClips[0].lr, 0.45) : subBuf(s24, 0.35);
    const StereoBuf s24Short = subBuf(s24, 0.28);
    const StereoBuf burstShort = subBuf(burst, 0.85);

    const std::string bundle = juce::File(juce::String::fromUTF8(filePath.c_str())).getFileName().toStdString();
    static const std::unordered_map<std::string, std::string> kAxisLabel = {
        { "saturation", "饱和/过载" }, { "brightness", "明亮度" }, { "low_weight", "低频厚度" },
        { "mid_presence", "中频突出度" }, { "compression", "动态压实" }, { "space_wet", "空间湿润度" },
        { "mod_width", "调制/声场宽度" }, { "level", "电平" },
    };

    juce::Array<juce::var> resultsArr;
    for (const auto& slVar : *slicesArr) {
        auto* sl = slVar.getDynamicObject();
        if (!sl) continue;
        const double ts = steadyNowSec();
        const std::string name = sl->getProperty("name").toString().trim().toStdString();
        const std::string slot = sl->getProperty("slot").toString().isNotEmpty() ? sl->getProperty("slot").toString().toStdString() : "drive";
        const std::string offName = sl->getProperty("official_name").toString().isNotEmpty() ? sl->getProperty("official_name").toString().toStdString() : name;
        const std::string mfg = sl->getProperty("manufacturer").toString().toStdString();
        const bool resetAllOff = static_cast<bool>(sl->getProperty("reset_all_off"));

        // 1) Reset + isolate slice
        for (size_t i = 0; i < lv.params.size(); ++i) lv.params[i].param->setValue(origRaws[i]);
        juce::Array<juce::var> compiledReset;
        if (resetAllOff) {
            if (auto* rr = sl->getProperty("reset_all_off_raws").getDynamicObject()) {
                for (const auto& kv : rr->getProperties()) {
                    const std::string vk = kv.name.toString().toStdString();
                    const double rv = static_cast<double>(kv.value);
                    if (setRawSafe(lv, vk, rv)) {
                        auto* r = new juce::DynamicObject();
                        r->setProperty("vst_key", juce::String(vk));
                        r->setProperty("juce_name", juce::String::fromUTF8(lv.params[lv.keyToIndex[vk]].juceName.c_str()));
                        r->setProperty("raw_value", roundN(rv, 6));
                        compiledReset.add(juce::var(r));
                    }
                }
            }
        }
        juce::Array<juce::var> compiledFixed;
        if (auto* fl = sl->getProperty("fixed_params").getArray()) {
            for (const auto& fv : *fl) {
                if (auto* fo = fv.getDynamicObject()) {
                    const std::string vk = fo->getProperty("vst_key").toString().toStdString();
                    const double rv = fo->hasProperty("raw_value") ? static_cast<double>(fo->getProperty("raw_value")) : 1.0;
                    if (setRawSafe(lv, vk, rv)) {
                        auto* f = new juce::DynamicObject();
                        f->setProperty("vst_key", juce::String(vk));
                        f->setProperty("juce_name", juce::String::fromUTF8(lv.params[lv.keyToIndex[vk]].juceName.c_str()));
                        f->setProperty("raw_value", roundN(rv, 6));
                        compiledFixed.add(juce::var(f));
                    }
                }
            }
        }
        renderStereo(lv, warm, true);

        // 2) Calibrate knob curves + 2-point Jacobian
        auto* bindingParamsObj = new juce::DynamicObject();
        juce::Array<juce::var> cardKnobsArr;
        bool hasBuiltinCab = false;

        if (auto* ka = sl->getProperty("knobs").getArray()) {
            for (int ki = 0; ki < std::min(10, ka->size()); ++ki) {
                auto* ks = (*ka)[ki].getDynamicObject();
                if (!ks) continue;
                const std::string vk = ks->getProperty("vst_key").toString().toStdString();
                if (!lv.keyToIndex.count(vk)) continue;
                const auto& pe = lv.params[lv.keyToIndex[vk]];
                const std::string sym = (ks->getProperty("symbol").toString().isNotEmpty()
                    ? ks->getProperty("symbol").toString().toStdString() : vk).substr(0, 24);
                const float rawDef = pe.param->getValue();
                const bool isBool = static_cast<bool>(ks->getProperty("is_bool")) || pe.isBool;
                const std::string vkLow = toLower(vk);
                if (vkLow.find("sp_type") != std::string::npos || vkLow.find("cab") != std::string::npos
                    || vkLow.find("speaker") != std::string::npos || vkLow.find("mic_pos") != std::string::npos)
                    hasBuiltinCab = true;

                // Curve calibration
                std::string kind = isBool ? "bool" : "raw01";
                double lo = 0.0, hi = 1.0, df = isBool ? (rawDef >= 0.5f ? 1.0 : 0.0) : static_cast<double>(rawDef);
                juce::Array<juce::var> curveArr;
                if (!isBool) {
                    std::map<double, double> pts;
                    bool numOk = true;
                    for (float rv : { 0.0f, 0.25f, 0.5f, 0.75f, 1.0f }) {
                        double pv = 0.0;
                        if (!parseFirstFloat(pe.param->getText(rv, 64).toStdString(), pv)) { numOk = false; break; }
                        pts[roundN(pv, 5)] = rv;
                    }
                    if (numOk && pts.size() >= 2 && (pts.rbegin()->first - pts.begin()->first) > 1e-5) {
                        kind = "curve";
                        lo = roundN(pts.begin()->first, 4);
                        hi = roundN(pts.rbegin()->first, 4);
                        double curPv = (lo + hi) * 0.5;
                        if (parseFirstFloat(pe.param->getText(rawDef, 64).toStdString(), curPv))
                            df = roundN(std::clamp(curPv, lo, hi), 4);
                        else df = roundN(curPv, 4);
                        for (const auto& [xv, rv] : pts) {
                            juce::Array<juce::var> pair;
                            pair.add(roundN(xv, 4));
                            pair.add(roundN(rv, 5));
                            curveArr.add(pair);
                        }
                    }
                }
                if (curveArr.isEmpty()) {
                    juce::Array<juce::var> p0, p1;
                    p0.add(0.0); p0.add(0.0);
                    p1.add(1.0); p1.add(1.0);
                    curveArr.add(p0); curveArr.add(p1);
                }

                // Suppress default-enabled hidden bypass toggles (Psycho-Card v3.2)
                const std::string symLow = toLower(sym);
                const bool isHiddenBypass = (symLow == "lv2_enabled" || symLow == "bypass" || symLow == "enabled"
                                             || symLow == "enable" || symLow == "active");

                // Jacobian
                bool audible = !isHiddenBypass, onlyLevel = false;
                std::string primAx = isHiddenBypass ? "" : "level", axLbl = isHiddenBypass ? "" : "电平";
                double span = isHiddenBypass ? 0.0 : 2.0;
                int dir = isHiddenBypass ? 0 : 1;
                if (isHiddenBypass) {
                    // Hidden bypass toggle excluded from card knobs
                } else if (fastMode) {
                    onlyLevel = (symLow.find("level") != std::string::npos || symLow.find("volume") != std::string::npos
                                 || symLow.find("output") != std::string::npos || symLow.find("master") != std::string::npos);
                } else {
                    auto evalAt = [&](double rv) {
                        pe.param->setValue(static_cast<float>(rv));
                        const auto yDi = renderStereo(lv, diShort, true);
                        const auto mDi = toMono(yDi);
                        const double lvl = rmsDb(mDi.data(), mDi.size());
                        const auto be = bandEnergies(mDi);
                        double pk = 1e-9, ss = 0.0;
                        for (float v : mDi) { pk = std::max<double>(pk, std::abs(v)); ss += static_cast<double>(v) * v; }
                        const double crest = 20.0 * std::log10(pk / (std::sqrt(ss / std::max<size_t>(1, mDi.size())) + 1e-9));
                        const double sw = stereoWidth(yDi);
                        double sat = 0.0;
                        if (slot == "amp" || slot == "drive" || slot == "cab" || slot == "comp") {
                            const auto ys = renderStereo(lv, s24Short, true);
                            const auto ms = toMono(ys, static_cast<size_t>(0.10 * kSR), static_cast<size_t>(0.24 * kSR));
                            sat = toneThdPct(ms).first;
                        }
                        double spWet = 0.0;
                        if (slot == "reverb" || slot == "delay") {
                            const auto yb = renderStereo(lv, burstShort, true);
                            const auto mb = toMono(yb);
                            const size_t hEnd = std::min(mb.size(), static_cast<size_t>(0.07 * kSR));
                            const size_t tSt = std::min(mb.size(), static_cast<size_t>(0.10 * kSR));
                            const double cleanG = 1.0 / (1.0 + std::pow(std::max(0.0, sat - 4.0) / 7.0, 2.0));
                            spWet = cleanG * std::max(0.0, rmsDb(mb.data() + tSt, mb.size() - tSt) - rmsDb(mb.data(), hEnd) + 45.0);
                        }
                        return std::array<double, 8>{ sat, be[2], be[0], be[1], -crest, spWet, sw * 10.0, lvl };
                    };
                    const auto a = evalAt(isBool ? 0.0 : 0.12);
                    const auto b = evalAt(isBool ? 1.0 : 0.88);
                    pe.param->setValue(rawDef);

                    const std::array<const char*, 7> axNames = { "saturation", "brightness", "low_weight", "mid_presence", "compression", "space_wet", "mod_width" };
                    const std::array<double, 7> divs = { 7.5, 3.2, 3.2, 3.0, 2.2, 3.5, 1.8 };
                    std::array<double, 7> deltas{};
                    for (int i = 0; i < 7; ++i)
                        deltas[static_cast<size_t>(i)] = (b[static_cast<size_t>(i)] - a[static_cast<size_t>(i)]) / divs[static_cast<size_t>(i)];

                    // Psycho-Card v3.2 clean-to-distorted regime disambiguation:
                    // When a gain knob crosses from linear (<6% THD) to clipping (>=15% THD), newly generated upper harmonics are saturation!
                    const double minT24 = std::min(a[0], b[0]);
                    const double maxT24 = std::max(a[0], b[0]);
                    if (minT24 < 6.0 && maxT24 >= 15.0 && std::abs(deltas[0]) >= 1.2)
                        deltas[0] *= 1.45;
                    if (slot == "eq_filter")
                        deltas[5] = 0.0;

                    int bestIdx = 0;
                    double bestVal = 0.0;
                    for (int i = 0; i < 7; ++i) {
                        if (std::abs(deltas[static_cast<size_t>(i)]) > std::abs(bestVal)) {
                            bestVal = deltas[static_cast<size_t>(i)];
                            bestIdx = i;
                        }
                    }
                    const double lvlDelta = b[7] - a[7];
                    const double bestNorm = std::abs(bestVal);
                    if (std::max(bestNorm, std::abs(lvlDelta) / 3.0) < 0.18) {
                        audible = false; onlyLevel = false; primAx.clear(); axLbl.clear(); span = 0.0; dir = 1;
                    } else if (bestNorm < 0.35 && std::abs(lvlDelta) >= 2.5) {
                        audible = true; onlyLevel = true; primAx = "level"; axLbl = "电平";
                        span = roundN(std::abs(lvlDelta), 2); dir = lvlDelta >= 0 ? 1 : -1;
                    } else {
                        if ((slot == "reverb" || slot == "delay") && std::abs(deltas[5]) >= 0.45) {
                            bestIdx = 5; bestVal = deltas[5];
                        }
                        audible = true; onlyLevel = false;
                        primAx = axNames[static_cast<size_t>(bestIdx)];
                        axLbl = kAxisLabel.at(primAx);
                        span = roundN(std::abs(bestVal) * 4.0, 2);
                        dir = bestVal >= 0 ? 1 : -1;
                    }
                }

                auto* bp = new juce::DynamicObject();
                bp->setProperty("symbol", juce::String(sym));
                bp->setProperty("vst_key", juce::String(vk));
                bp->setProperty("juce_name", juce::String::fromUTF8(pe.juceName.c_str()));
                bp->setProperty("kind", juce::String(kind));
                bp->setProperty("min", lo);
                bp->setProperty("max", hi);
                bp->setProperty("default", df);
                bp->setProperty("raw_default", roundN(rawDef, 6));
                bp->setProperty("curve", curveArr);
                bindingParamsObj->setProperty(juce::Identifier(sym), juce::var(bp));

                auto* ck = new juce::DynamicObject();
                ck->setProperty("symbol", juce::String(sym));
                ck->setProperty("name", juce::String::fromUTF8(pe.juceName.c_str()));
                ck->setProperty("min", lo);
                ck->setProperty("max", hi);
                ck->setProperty("default", df);
                ck->setProperty("type", isBool ? "toggle" : "lin");
                ck->setProperty("audible", audible);
                ck->setProperty("hidden_bypass", isHiddenBypass);
                ck->setProperty("only_level", onlyLevel);
                ck->setProperty("primary_axis", juce::String(primAx));
                ck->setProperty("axis_label", juce::String::fromUTF8(axLbl.c_str()));
                ck->setProperty("span", span);
                ck->setProperty("direction", dir);
                cardKnobsArr.add(juce::var(ck));
            }
        }

        // Guarantee at least top 4 knobs audible if all fell below threshold
        bool anyAud = false;
        for (const auto& kv : cardKnobsArr) if (static_cast<bool>(kv.getDynamicObject()->getProperty("audible"))) anyAud = true;
        if (!anyAud) {
            for (int i = 0; i < std::min(4, cardKnobsArr.size()); ++i)
                cardKnobsArr[i].getDynamicObject()->setProperty("audible", true);
        }

        // 2b) Psycho-Card v3.2 Default-Zero Activation Detection for mod_pitch / reverb / delay
        std::string defaultZeroNote;
        std::vector<std::pair<size_t, float>> dzRestores;
        if (slot == "mod_pitch" || slot == "reverb" || slot == "delay") {
            const auto yTest = renderStereo(lv, diShort, true);
            double diffSq = 0.0;
            const size_t nCmp = std::min(yTest.size(), diShort.size());
            for (size_t i = 0; i < nCmp; ++i) {
                const double dl = yTest.l[i] - diShort.l[i];
                const double dr = yTest.r[i] - diShort.r[i];
                diffSq += 0.5 * (dl * dl + dr * dr);
            }
            const double rmsDiff = std::sqrt(diffSq / static_cast<double>(std::max<size_t>(1, nCmp)));
            if (rmsDiff < 1e-4) {
                std::vector<std::string> nudged;
                for (const auto& kv : cardKnobsArr) {
                    auto* ko = kv.getDynamicObject();
                    if (!ko || !static_cast<bool>(ko->getProperty("audible")) || static_cast<bool>(ko->getProperty("only_level")))
                        continue;
                    const std::string sym = ko->getProperty("symbol").toString().toStdString();
                    auto* bp = bindingParamsObj->getProperty(juce::Identifier(sym)).getDynamicObject();
                    if (!bp) continue;
                    const std::string vk = bp->getProperty("vst_key").toString().toStdString();
                    if (!lv.keyToIndex.count(vk)) continue;
                    const size_t pidx = lv.keyToIndex[vk];
                    const float curR = lv.params[pidx].param->getValue();
                    if (curR < 0.03f) {
                        const std::string ls = toLower(sym);
                        const float targetR = (ls.find("mix") != std::string::npos || ls.find("wet") != std::string::npos) ? 0.55f : 0.40f;
                        dzRestores.emplace_back(pidx, curR);
                        lv.params[pidx].param->setValue(targetR);
                        nudged.push_back(sym);
                    }
                }
                if (!nudged.empty()) {
                    defaultZeroNote = "需调高";
                    for (size_t i = 0; i < std::min<size_t>(3, nudged.size()); ++i) {
                        if (i > 0) defaultZeroNote += "/";
                        defaultZeroNote += nudged[i];
                    }
                }
            }
        }

        // 3) Default physics
        const auto y36 = renderStereo(lv, s36, true);
        const auto y24 = renderStereo(lv, s24, true);
        const auto y12 = renderStereo(lv, s12, true);
        const size_t sA = static_cast<size_t>(0.15 * kSR), sB = static_cast<size_t>(0.38 * kSR);
        const double thd36 = toneThdPct(toMono(y36, sA, sB)).first;
        const auto [thd24, eo24] = toneThdPct(toMono(y24, sA, sB));
        const double thd12 = toneThdPct(toMono(y12, sA, sB)).first;
        const auto m24 = toMono(y24, sA, sB);
        const double gainDb = roundN(rmsDb(m24.data(), m24.size()) - (-24.0), 2);

        const auto [rt60, echoMs, spaceWet] = measureBurstTail(renderStereo(lv, burst, true));
        const double modW = measureModWidth(renderStereo(lv, sus, true));
        const auto [compVal, gated] = measureDynComp(renderStereo(lv, dyn, true));

        // 4) Real DI Psycho-Card v3.2 perceptual deltas
        const bool isBass = (toLower(name).find("bass") != std::string::npos) && (slot == "amp" || slot == "cab");
        const bool useRefCab = (slot == "amp" || slot == "drive") && !isBass && !hasBuiltinCab && !refCabIr.empty();
        const auto& clips = isBass ? bassClips : guitarClips;

        Psycho7 meanDelta;
        double meanWidth = 0.0, meanDTail = 0.0, meanDCrest = 0.0;
        if (!clips.empty()) {
            for (const auto& c : clips) {
                auto yw = renderStereo(lv, c.lr, true);
                if (useRefCab) yw = convolveStereoIr(yw, refCabIr);
                const auto wetP = extractPsycho7AndAux(yw, c.actSec);
                const auto& refP = useRefCab ? c.cabRef : c.dryRef;
                meanDelta.brightness += wetP.brightness - refP.brightness;
                meanDelta.warmth += wetP.warmth - refP.warmth;
                meanDelta.hardness += wetP.hardness - refP.hardness;
                meanDelta.depth += wetP.depth - refP.depth;
                meanDelta.roughness += wetP.roughness - refP.roughness;
                meanDelta.sharpness += wetP.sharpness - refP.sharpness;
                meanDelta.boominess += wetP.boominess - refP.boominess;
                meanWidth += wetP.stereoWidth;
                meanDTail += wetP.diTailDb - refP.diTailDb;
                meanDCrest += wetP.crestDb - refP.crestDb;
            }
            const double inv = 1.0 / static_cast<double>(clips.size());
            meanDelta.brightness *= inv; meanDelta.warmth *= inv; meanDelta.hardness *= inv;
            meanDelta.depth *= inv; meanDelta.roughness *= inv; meanDelta.sharpness *= inv; meanDelta.boominess *= inv;
            meanWidth *= inv; meanDTail *= inv; meanDCrest *= inv;
        }

        // Restore any temporarily activated default-zero knobs
        for (const auto& [pidx, origR] : dzRestores)
            lv.params[pidx].param->setValue(origR);

        const auto psychoV3 = compileUniversalPsychoTags(
            slot, meanDelta, thd24, thd12, rt60, echoMs, spaceWet, modW, compVal, gated, meanWidth, meanDTail, meanDCrest);

        auto* dp = new juce::DynamicObject();
        dp->setProperty("saturation", roundN(std::min(10.0, thd24 / 10.0), 3));
        dp->setProperty("compression", compVal);
        dp->setProperty("space_wet", spaceWet);
        dp->setProperty("tail_length", roundN(rt60 * 3.0, 2));
        dp->setProperty("mod_width", modW);
        dp->setProperty("level", gainDb);
        dp->setProperty("_thd36", thd36);
        dp->setProperty("_thd24", thd24);
        dp->setProperty("_thd12", thd12);
        dp->setProperty("_even_odd", eo24);
        dp->setProperty("_rt60", rt60);
        dp->setProperty("_echo", echoMs);
        dp->setProperty("_gated", gated);

        juce::Array<juce::var> coreKnobs, topoHints;
        int nAudible = 0;
        for (const auto& kv : cardKnobsArr) {
            if (static_cast<bool>(kv.getDynamicObject()->getProperty("audible"))) {
                ++nAudible;
                if (coreKnobs.size() < 8) coreKnobs.add(kv.getDynamicObject()->getProperty("symbol"));
            }
        }
        if (hasBuiltinCab) topoHints.add(juce::String::fromUTF8("自带箱体模拟"));

        auto* prof = new juce::DynamicObject();
        prof->setProperty("card_version", "psycho-v3.2-native-cpp");
        prof->setProperty("device_id", juce::String::fromUTF8(("user_vst3://" + name).c_str()));
        prof->setProperty("base_uri", juce::String::fromUTF8(("vst3://" + bundle + "#" + sl->getProperty("module_prefix").toString().toStdString()).c_str()));
        prof->setProperty("name", juce::String::fromUTF8(name.c_str()));
        prof->setProperty("slot", juce::String(slot));
        prof->setProperty("format", "user_vst3_slice");
        prof->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
        prof->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
        prof->setProperty("manufacturer", juce::String::fromUTF8(mfg.c_str()));
        prof->setProperty("official_name", juce::String::fromUTF8(offName.c_str()));
        auto* ioObj = new juce::DynamicObject(); ioObj->setProperty("in", 2); ioObj->setProperty("out", 2);
        prof->setProperty("io", juce::var(ioObj));
        prof->setProperty("l0_desc", juce::String::fromUTF8((offName + " (" + (mfg.empty() ? "VST3" : mfg) + ")").c_str()));
        prof->setProperty("l1_audio_prose", "");
        prof->setProperty("l1_best_role", "");
        prof->setProperty("l1_source", "rule_based_psycho_v3_2_cpp");
        if (!defaultZeroNote.empty())
            prof->setProperty("default_zero_note", juce::String::fromUTF8(defaultZeroNote.c_str()));
        prof->setProperty("core_knobs", coreKnobs);
        prof->setProperty("topology_hints", topoHints);
        prof->setProperty("default_psycho", juce::var(dp));
        prof->setProperty("knobs", cardKnobsArr);
        prof->setProperty("psycho_v3", psychoV3);

        auto* binding = new juce::DynamicObject();
        binding->setProperty("name", juce::String::fromUTF8(name.c_str()));
        binding->setProperty("official_name", juce::String::fromUTF8(offName.c_str()));
        binding->setProperty("hardware_model", juce::String::fromUTF8(("User Sliced VST3 (" + (mfg.empty() ? bundle : mfg) + ")").c_str()));
        binding->setProperty("slot", juce::String(slot));
        binding->setProperty("format", "user_vst3_slice");
        binding->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
        binding->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
        binding->setProperty("manufacturer", juce::String::fromUTF8(mfg.c_str()));
        binding->setProperty("reset_all_off", resetAllOff);
        binding->setProperty("reset_params", compiledReset);
        binding->setProperty("fixed_params", compiledFixed);
        binding->setProperty("params", juce::var(bindingParamsObj));

        auto* resItem = new juce::DynamicObject();
        resItem->setProperty("name", juce::String::fromUTF8(name.c_str()));
        resItem->setProperty("slot", juce::String(slot));
        resItem->setProperty("psycho_tags", psychoV3.getDynamicObject()->getProperty("compact_str"));
        resItem->setProperty("thd24", thd24);
        resItem->setProperty("rt60", rt60);
        resItem->setProperty("n_audible_knobs", nAudible);
        resItem->setProperty("elapsed_s", roundN(steadyNowSec() - ts, 2));
        resItem->setProperty("profile", juce::var(prof));
        resItem->setProperty("binding", juce::var(binding));
        resultsArr.add(juce::var(resItem));
    }

    auto* out = new juce::DynamicObject();
    out->setProperty("ok", true);
    out->setProperty("bundle", juce::String::fromUTF8(bundle.c_str()));
    out->setProperty("file", juce::String::fromUTF8(filePath.c_str()));
    out->setProperty("elapsed_s", roundN(steadyNowSec() - t0, 2));
    out->setProperty("results", resultsArr);
    emitJson(juce::var(out));
    return 0;
}

} // namespace

int main(int argc, char* argv[]) {
    juce::ScopedJuceInitialiser_GUI juceInit;
    if (argc < 3) {
        emitError("Usage: PedaLMProbeWorker.exe <inspect|probe> <path>");
        return 1;
    }
    const std::string cmd = toLower(argv[1]);
    const std::string arg = argv[2];
    try {
        if (cmd == "inspect") return cmdInspect(arg);
        if (cmd == "probe") return cmdProbe(arg);
        emitError("Unknown command: " + cmd);
        return 1;
    } catch (const std::exception& e) {
        emitError(e.what());
        return 1;
    } catch (...) {
        emitError("Unhandled exception in PedaLMProbeWorker");
        return 1;
    }
}
