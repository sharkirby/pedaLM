#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace pedalm::ear {

constexpr int kEarSr = 48000;
constexpr double kEarActSec = 3.00;
constexpr double kEarTailSec = 0.84;
constexpr double kEarTotSec = kEarActSec + kEarTailSec; // 3.84s
constexpr int kEarActSamples = 144000;                  // 3.00 * 48000
constexpr int kEarTotSamples = 184320;                  // 3.84 * 48000
constexpr int kEarNFft = 2048;
constexpr int kEarHop = 512;
constexpr int kEarNMels = 128;
constexpr int kEarMaxFrames = 360;                      // 184320 / 512
constexpr float kEarFMin = 30.0f;
constexpr float kEarFMax = 16000.0f;

constexpr int kRoformerSr = 44100;
constexpr int kRoformerNFft = 2048;
constexpr int kRoformerHop = 512;
constexpr int kRoformerNBins = kRoformerNFft / 2 + 1;   // 1025
constexpr int kRoformerFlatDim = kRoformerNBins * 4;    // 4100

constexpr double kPi = 3.14159265358979323846;

struct StereoAudio {
    std::vector<float> L;
    std::vector<float> R;
    int sampleRate = kEarSr;

    int numSamples() const { return static_cast<int>(std::min(L.size(), R.size())); }
    bool empty() const { return numSamples() == 0; }
};

// ---------------------------------------------------------------------------
// In-place Radix-2 Cooley-Tukey Complex FFT (N must be power of 2, e.g. 2048)
// ---------------------------------------------------------------------------
inline void fftRadix2(std::vector<std::complex<float>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2.0 * kPi / static_cast<double>(len) * (inverse ? 1.0 : -1.0);
        const std::complex<float> wlen(static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang)));
        const size_t half = len >> 1;
        for (size_t i = 0; i < n; i += len) {
            std::complex<float> w(1.0f, 0.0f);
            for (size_t j = 0; j < half; ++j) {
                const auto u = a[i + j];
                const auto v = a[i + j + half] * w;
                a[i + j] = u + v;
                a[i + j + half] = u - v;
                w *= wlen;
            }
        }
    }
    if (inverse) {
        const float invN = 1.0f / static_cast<float>(n);
        for (auto& x : a) x *= invN;
    }
}

inline std::vector<float> makeHannSymmetric(int n) {
    // Matches np.hanning(n)
    std::vector<float> w(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i)
        w[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / (n - 1)));
    return w;
}

inline std::vector<float> makeHannPeriodic(int n) {
    // Matches torch.hann_window(n, periodic=True) used by BS-RoFormer-SW
    std::vector<float> w(static_cast<size_t>(n), 0.0f);
    for (int i = 0; i < n; ++i)
        w[static_cast<size_t>(i)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / n));
    return w;
}

// ---------------------------------------------------------------------------
// Cubic-Hermite Stereo Resampler (zero external dependency, crisp HF response)
// ---------------------------------------------------------------------------
inline std::vector<float> resampleMonoCubic(const std::vector<float>& in, int srcSr, int dstSr) {
    if (in.empty() || srcSr <= 0 || dstSr <= 0) return {};
    if (srcSr == dstSr) return in;
    const double ratio = static_cast<double>(srcSr) / static_cast<double>(dstSr);
    const int outLen = std::max(1, static_cast<int>(std::llround(static_cast<double>(in.size()) / ratio)));
    std::vector<float> out(static_cast<size_t>(outLen), 0.0f);
    const int n = static_cast<int>(in.size());
    auto at = [&](int idx) -> float {
        return in[static_cast<size_t>(std::clamp(idx, 0, n - 1))];
    };
    for (int i = 0; i < outLen; ++i) {
        const double pos = static_cast<double>(i) * ratio;
        const int idx = static_cast<int>(std::floor(pos));
        const float t = static_cast<float>(pos - idx);
        const float y0 = at(idx - 1), y1 = at(idx), y2 = at(idx + 1), y3 = at(idx + 2);
        const float c0 = y1;
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        out[static_cast<size_t>(i)] = ((c3 * t + c2) * t + c1) * t + c0;
    }
    return out;
}

inline StereoAudio resampleStereo(const StereoAudio& in, int dstSr) {
    if (in.sampleRate == dstSr) return in;
    StereoAudio out;
    out.sampleRate = dstSr;
    out.L = resampleMonoCubic(in.L, in.sampleRate, dstSr);
    out.R = resampleMonoCubic(in.R, in.sampleRate, dstSr);
    return out;
}

inline StereoAudio ensureStereoLength(const StereoAudio& in, int targetLen) {
    StereoAudio out;
    out.sampleRate = in.sampleRate;
    const int srcN = in.numSamples();
    const int n = (targetLen > 0) ? targetLen : srcN;
    out.L.assign(static_cast<size_t>(n), 0.0f);
    out.R.assign(static_cast<size_t>(n), 0.0f);
    const int copyN = std::min(srcN, n);
    for (int i = 0; i < copyN; ++i) {
        const float l = std::isfinite(in.L[static_cast<size_t>(i)]) ? in.L[static_cast<size_t>(i)] : 0.0f;
        const float r = std::isfinite(in.R[static_cast<size_t>(i)]) ? in.R[static_cast<size_t>(i)] : 0.0f;
        out.L[static_cast<size_t>(i)] = l;
        out.R[static_cast<size_t>(i)] = r;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Active-Body Loudness Normalization (-18 dBFS wet / -26 dBFS dry DI)
// ---------------------------------------------------------------------------
inline StereoAudio loudnessNormBodyStereo(const StereoAudio& in,
                                          double actSec = kEarActSec,
                                          double targetRmsDb = -18.0,
                                          double maxGain = 20.0) {
    StereoAudio y = ensureStereoLength(in, 0);
    const int n = y.numSamples();
    if (n == 0) return y;
    const int actN = std::min(n, static_cast<int>(std::max(actSec, 0.5) * y.sampleRate));
    double sumSq = 0.0;
    for (int i = 0; i < actN; ++i) {
        const double m = 0.5 * (static_cast<double>(y.L[static_cast<size_t>(i)]) +
                                static_cast<double>(y.R[static_cast<size_t>(i)]));
        sumSq += m * m;
    }
    const double rms = std::sqrt(sumSq / std::max(1, actN) + 1e-12);
    const double gain = std::min(std::pow(10.0, targetRmsDb / 20.0) / rms, maxGain);
    float pk = 1e-12f;
    for (int i = 0; i < n; ++i) {
        y.L[static_cast<size_t>(i)] = static_cast<float>(y.L[static_cast<size_t>(i)] * gain);
        y.R[static_cast<size_t>(i)] = static_cast<float>(y.R[static_cast<size_t>(i)] * gain);
        pk = std::max(pk, std::max(std::abs(y.L[static_cast<size_t>(i)]), std::abs(y.R[static_cast<size_t>(i)])));
    }
    const float ceilLim = static_cast<float>(std::pow(10.0, -1.0 / 20.0));
    if (pk > ceilLim) {
        const float sc = ceilLim / pk;
        for (int i = 0; i < n; ++i) {
            y.L[static_cast<size_t>(i)] = std::clamp(y.L[static_cast<size_t>(i)] * sc, -1.0f, 1.0f);
            y.R[static_cast<size_t>(i)] = std::clamp(y.R[static_cast<size_t>(i)] * sc, -1.0f, 1.0f);
        }
    } else {
        for (int i = 0; i < n; ++i) {
            y.L[static_cast<size_t>(i)] = std::clamp(y.L[static_cast<size_t>(i)], -1.0f, 1.0f);
            y.R[static_cast<size_t>(i)] = std::clamp(y.R[static_cast<size_t>(i)], -1.0f, 1.0f);
        }
    }
    return y;
}

// ---------------------------------------------------------------------------
// Reflect-padded STFT (matches np.pad(..., mode='reflect') & torch.stft center=True)
// ---------------------------------------------------------------------------
inline std::vector<float> reflectPad(const std::vector<float>& x, int pad) {
    const int n = static_cast<int>(x.size());
    if (n == 0) return std::vector<float>(static_cast<size_t>(2 * pad), 0.0f);
    std::vector<float> out(static_cast<size_t>(n + 2 * pad), 0.0f);
    auto reflectIdx = [n](int idx) -> int {
        if (n <= 1) return 0;
        while (idx < 0 || idx >= n) {
            if (idx < 0) idx = -idx;
            if (idx >= n) idx = 2 * (n - 1) - idx;
        }
        return idx;
    };
    for (int i = 0; i < pad; ++i)
        out[static_cast<size_t>(i)] = x[static_cast<size_t>(reflectIdx(i - pad))];
    for (int i = 0; i < n; ++i)
        out[static_cast<size_t>(pad + i)] = x[static_cast<size_t>(i)];
    for (int i = 0; i < pad; ++i)
        out[static_cast<size_t>(pad + n + i)] = x[static_cast<size_t>(reflectIdx(n + i))];
    return out;
}

struct ComplexStft {
    int nBins = 0;
    int nFrames = 0;
    // Layout: [frame * nBins + bin]
    std::vector<std::complex<float>> data;
};

inline ComplexStft computeStftComplex(const std::vector<float>& x, int nFft, int hop, bool periodicWindow) {
    const auto win = periodicWindow ? makeHannPeriodic(nFft) : makeHannSymmetric(nFft);
    const auto xp = reflectPad(x, nFft / 2);
    const int nFrames = std::max(1, 1 + (static_cast<int>(xp.size()) - nFft) / hop);
    const int nBins = nFft / 2 + 1;

    ComplexStft stft;
    stft.nBins = nBins;
    stft.nFrames = nFrames;
    stft.data.resize(static_cast<size_t>(nFrames) * static_cast<size_t>(nBins));

    std::vector<std::complex<float>> buf(static_cast<size_t>(nFft));
    for (int t = 0; t < nFrames; ++t) {
        const int off = t * hop;
        for (int i = 0; i < nFft; ++i)
            buf[static_cast<size_t>(i)] = std::complex<float>(xp[static_cast<size_t>(off + i)] * win[static_cast<size_t>(i)], 0.0f);
        fftRadix2(buf, false);
        auto* dst = &stft.data[static_cast<size_t>(t) * static_cast<size_t>(nBins)];
        for (int f = 0; f < nBins; ++f)
            dst[f] = buf[static_cast<size_t>(f)];
    }
    return stft;
}

inline std::vector<float> computeIstftComplex(const ComplexStft& stft, int nFft, int hop, int targetLen, bool periodicWindow) {
    const auto win = periodicWindow ? makeHannPeriodic(nFft) : makeHannSymmetric(nFft);
    const int pad = nFft / 2;
    const int paddedLen = nFft + (stft.nFrames - 1) * hop;
    std::vector<float> y(static_cast<size_t>(paddedLen), 0.0f);
    std::vector<float> wsum(static_cast<size_t>(paddedLen), 0.0f);
    std::vector<std::complex<float>> buf(static_cast<size_t>(nFft));

    for (int t = 0; t < stft.nFrames; ++t) {
        const auto* src = &stft.data[static_cast<size_t>(t) * static_cast<size_t>(stft.nBins)];
        buf[0] = std::complex<float>(src[0].real(), 0.0f);
        for (int f = 1; f < stft.nBins - 1; ++f) {
            buf[static_cast<size_t>(f)] = src[f];
            buf[static_cast<size_t>(nFft - f)] = std::conj(src[f]);
        }
        buf[static_cast<size_t>(nFft / 2)] = std::complex<float>(src[stft.nBins - 1].real(), 0.0f);
        fftRadix2(buf, true);

        const int off = t * hop;
        for (int i = 0; i < nFft; ++i) {
            const float w = win[static_cast<size_t>(i)];
            y[static_cast<size_t>(off + i)] += buf[static_cast<size_t>(i)].real() * w;
            wsum[static_cast<size_t>(off + i)] += w * w;
        }
    }
    const int outN = (targetLen > 0) ? targetLen : std::max(0, paddedLen - 2 * pad);
    std::vector<float> out(static_cast<size_t>(outN), 0.0f);
    for (int i = 0; i < outN; ++i) {
        const int pi = i + pad;
        if (pi >= 0 && pi < paddedLen && wsum[static_cast<size_t>(pi)] > 1e-8f)
            out[static_cast<size_t>(i)] = y[static_cast<size_t>(pi)] / wsum[static_cast<size_t>(pi)];
    }
    return out;
}

// ---------------------------------------------------------------------------
// Exact 128-bin Slaney Mel Filterbank + 48 kHz Stereo (Mid, Side) Log-Mel
// Matches audio_features.py::audio_to_stereo_logmel() bit-for-bit!
// ---------------------------------------------------------------------------
inline const std::vector<float>& getSlaneyMelFilterbank() {
    static const std::vector<float> fb = []() {
        const int nFreqs = kEarNFft / 2 + 1;
        std::vector<float> mat(static_cast<size_t>(kEarNMels * nFreqs), 0.0f);
        auto hzToMel = [](double f) { return 2595.0 * std::log10(1.0 + f / 700.0); };
        auto melToHz = [](double m) { return 700.0 * (std::pow(10.0, m / 2595.0) - 1.0); };

        const double mLo = hzToMel(kEarFMin);
        const double mHi = hzToMel(std::min<double>(kEarFMax, kEarSr * 0.5));
        std::vector<double> fPts(static_cast<size_t>(kEarNMels + 2));
        for (int i = 0; i < kEarNMels + 2; ++i) {
            const double alpha = static_cast<double>(i) / static_cast<double>(kEarNMels + 1);
            fPts[static_cast<size_t>(i)] = melToHz(mLo + alpha * (mHi - mLo));
        }
        const double df = (kEarSr * 0.5) / static_cast<double>(nFreqs - 1);
        for (int m = 0; m < kEarNMels; ++m) {
            const double fl = fPts[static_cast<size_t>(m)];
            const double fc = fPts[static_cast<size_t>(m + 1)];
            const double fr = fPts[static_cast<size_t>(m + 2)];
            const double scale = 2.0 / std::max(fr - fl, 1e-12);
            for (int f = 0; f < nFreqs; ++f) {
                const double hz = f * df;
                const double up = (hz - fl) / std::max(fc - fl, 1e-12);
                const double dn = (fr - hz) / std::max(fr - fc, 1e-12);
                const double tri = std::max(0.0, std::min(up, dn)) * scale;
                mat[static_cast<size_t>(m * nFreqs + f)] = static_cast<float>(tri);
            }
        }
        return mat;
    }();
    return fb;
}

// Output shape: (2, 128, 360) contiguous float32 (C-order: [ch][mel][frame])
inline std::vector<float> computeStereoLogMel(const StereoAudio& audio48k) {
    StereoAudio srAud = (audio48k.sampleRate != kEarSr) ? resampleStereo(audio48k, kEarSr) : audio48k;
    StereoAudio fixed = ensureStereoLength(srAud, kEarTotSamples);
    StereoAudio normed = loudnessNormBodyStereo(fixed, kEarActSec, -18.0);

    std::vector<float> mid(static_cast<size_t>(kEarTotSamples));
    std::vector<float> side(static_cast<size_t>(kEarTotSamples));
    for (int i = 0; i < kEarTotSamples; ++i) {
        mid[static_cast<size_t>(i)] = 0.5f * (normed.L[static_cast<size_t>(i)] + normed.R[static_cast<size_t>(i)]);
        side[static_cast<size_t>(i)] = 0.5f * (normed.L[static_cast<size_t>(i)] - normed.R[static_cast<size_t>(i)]);
    }

    const auto stM = computeStftComplex(mid, kEarNFft, kEarHop, false);
    const auto stS = computeStftComplex(side, kEarNFft, kEarHop, false);
    const auto& fb = getSlaneyMelFilterbank();
    const int nBins = kEarNFft / 2 + 1;

    std::vector<float> feat(static_cast<size_t>(2 * kEarNMels * kEarMaxFrames), 0.0f);
    auto fillCh = [&](const ComplexStft& st, int ch) {
        const int T = std::min(st.nFrames, kEarMaxFrames);
        std::vector<float> mag(static_cast<size_t>(nBins));
        for (int t = 0; t < T; ++t) {
            const auto* row = &st.data[static_cast<size_t>(t) * static_cast<size_t>(nBins)];
            for (int f = 0; f < nBins; ++f) mag[static_cast<size_t>(f)] = std::abs(row[f]);
            for (int m = 0; m < kEarNMels; ++m) {
                const float* fbw = &fb[static_cast<size_t>(m * nBins)];
                float acc = 0.0f;
                for (int f = 0; f < nBins; ++f) acc += fbw[f] * mag[static_cast<size_t>(f)];
                feat[static_cast<size_t>((ch * kEarNMels + m) * kEarMaxFrames + t)] = std::log1p(10.0f * acc);
            }
        }
    };
    fillCh(stM, 0);
    fillCh(stS, 1);
    return feat;
}

// ---------------------------------------------------------------------------
// Acoustic Profile (Crest dB, Centroid Hz, 32-Band Centered LTAS)
// ---------------------------------------------------------------------------
struct AcousticStats {
    float crestDb = 10.0f;
    float centroidHz = 1500.0f;
    std::array<float, 32> ltas32{};
    std::string gainTag = "Crunch";
};

inline AcousticStats computeAcousticStats(const StereoAudio& audio48k) {
    AcousticStats st;
    StereoAudio srAud = (audio48k.sampleRate != kEarSr) ? resampleStereo(audio48k, kEarSr) : audio48k;
    StereoAudio normed = loudnessNormBodyStereo(srAud, kEarActSec, -18.0);
    const int n = normed.numSamples();
    if (n == 0) return st;
    const int actN = std::min(n, kEarActSamples);

    std::vector<float> mid(static_cast<size_t>(actN));
    std::vector<float> absMid(static_cast<size_t>(actN));
    double sumSq = 0.0;
    for (int i = 0; i < actN; ++i) {
        const float m = 0.5f * (normed.L[static_cast<size_t>(i)] + normed.R[static_cast<size_t>(i)]);
        mid[static_cast<size_t>(i)] = m;
        absMid[static_cast<size_t>(i)] = std::abs(m);
        sumSq += static_cast<double>(m) * static_cast<double>(m);
    }
    const double rms = std::sqrt(sumSq / std::max(1, actN) + 1e-12);
    const size_t pIdx = std::min(absMid.size() - 1, static_cast<size_t>(0.995 * static_cast<double>(absMid.size() - 1)));
    std::nth_element(absMid.begin(), absMid.begin() + static_cast<ptrdiff_t>(pIdx), absMid.end());
    const double p995 = static_cast<double>(absMid[pIdx]) + 1e-12;
    st.crestDb = static_cast<float>(20.0 * std::log10(p995 / rms));
    st.gainTag = (st.crestDb < 8.5f) ? "High-Gain" : (st.crestDb < 11.2f ? "Crunch" : "Clean");

    const auto spec = computeStftComplex(mid, kEarNFft, kEarHop, false);
    const int nBins = spec.nBins;
    const int nFrames = std::max(1, spec.nFrames);
    const double df = static_cast<double>(kEarSr) / static_cast<double>(kEarNFft);

    // Centroid
    double numC = 0.0, denC = 1e-12;
    std::vector<double> binDbMean(static_cast<size_t>(nBins), 0.0);
    for (int t = 0; t < nFrames; ++t) {
        const auto* row = &spec.data[static_cast<size_t>(t) * static_cast<size_t>(nBins)];
        for (int f = 0; f < nBins; ++f) {
            const float mag = std::abs(row[f]);
            const double hz = f * df;
            numC += hz * mag;
            denC += mag;
            binDbMean[static_cast<size_t>(f)] += 20.0 * std::log10(static_cast<double>(mag) + 1e-6);
        }
    }
    st.centroidHz = static_cast<float>(numC / denC);
    for (int f = 0; f < nBins; ++f) binDbMean[static_cast<size_t>(f)] /= static_cast<double>(nFrames);

    // 32 log-spaced LTAS bands (80 Hz - 7500 Hz)
    const double logLo = std::log(80.0), logHi = std::log(7500.0);
    double mu = 0.0;
    for (int b = 0; b < 32; ++b) {
        const double fLo = std::exp(logLo + (logHi - logLo) * b / 32.0);
        const double fHi = std::exp(logLo + (logHi - logLo) * (b + 1) / 32.0);
        double acc = 0.0;
        int cnt = 0;
        for (int f = 0; f < nBins; ++f) {
            const double hz = f * df;
            if (hz >= fLo && hz < fHi) {
                acc += binDbMean[static_cast<size_t>(f)];
                ++cnt;
            }
        }
        if (cnt == 0) {
            const int nearBin = std::clamp(static_cast<int>(std::llround(0.5 * (fLo + fHi) / df)), 0, nBins - 1);
            acc = binDbMean[static_cast<size_t>(nearBin)];
            cnt = 1;
        }
        st.ltas32[static_cast<size_t>(b)] = static_cast<float>(acc / cnt);
        mu += st.ltas32[static_cast<size_t>(b)];
    }
    mu /= 32.0;
    for (auto& v : st.ltas32) v -= static_cast<float>(mu);
    return st;
}

struct SimilarityScore {
    float sim = 0.0f;
    float fxCos = 0.0f;
    float ltasMaeDb = 0.0f;
    float crestErrDb = 0.0f;
};

inline SimilarityScore computeCompositeSimilarity(const std::vector<float>& embA,
                                                  const std::vector<float>& embB,
                                                  const AcousticStats& statA,
                                                  const AcousticStats& statB) {
    SimilarityScore s;
    const size_t dim = std::min(embA.size(), embB.size());
    double dot = 0.0, na = 1e-12, nb = 1e-12;
    for (size_t i = 0; i < dim; ++i) {
        dot += static_cast<double>(embA[i]) * static_cast<double>(embB[i]);
        na += static_cast<double>(embA[i]) * static_cast<double>(embA[i]);
        nb += static_cast<double>(embB[i]) * static_cast<double>(embB[i]);
    }
    s.fxCos = static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
    double ltasErr = 0.0;
    for (int i = 0; i < 32; ++i)
        ltasErr += std::abs(static_cast<double>(statA.ltas32[static_cast<size_t>(i)] - statB.ltas32[static_cast<size_t>(i)]));
    s.ltasMaeDb = static_cast<float>(ltasErr / 32.0);
    s.crestErrDb = std::abs(statA.crestDb - statB.crestDb);

    const float fxUnit = std::clamp(s.fxCos, 0.0f, 1.0f);
    const float crestSim = std::exp(-0.22f * s.crestErrDb);
    const float ltasSim = std::exp(-0.08f * s.ltasMaeDb);
    s.sim = std::clamp(0.80f * fxUnit + 0.12f * crestSim + 0.08f * ltasSim, 0.0f, 1.0f);
    return s;
}

// ---------------------------------------------------------------------------
// Highest-SNR 3.84s Tone-Matching Window Picker (matches multi_guitar_frontend.py)
// ---------------------------------------------------------------------------
struct BestWindowResult {
    StereoAudio clip;
    double startSec = 0.0;
    double score = 0.0;
};

inline BestWindowResult pickBestToneWindow(const StereoAudio& track48k, const StereoAudio& refFull48k) {
    BestWindowResult res;
    const int n = track48k.numSamples();
    if (n <= kEarTotSamples) {
        res.clip = ensureStereoLength(track48k, kEarTotSamples);
        res.startSec = 0.0;
        return res;
    }
    const int step = kEarSr / 2; // 0.5s hop
    double bestScore = -1e18;
    int bestStart = 0;

    for (int s = 0; s + kEarTotSamples <= n; s += step) {
        double trSq = 0.0, refSq = 0.0;
        int activeFrames = 0;
        const int subStep = kEarSr / 10; // 0.1s sub-blocks
        for (int off = 0; off < kEarActSamples; off += subStep) {
            double blkSq = 0.0;
            const int end = std::min(kEarActSamples, off + subStep);
            for (int i = off; i < end; ++i) {
                const float m = 0.5f * (track48k.L[static_cast<size_t>(s + i)] + track48k.R[static_cast<size_t>(s + i)]);
                blkSq += m * m;
                const float rm = (s + i < refFull48k.numSamples())
                                     ? 0.5f * (refFull48k.L[static_cast<size_t>(s + i)] + refFull48k.R[static_cast<size_t>(s + i)])
                                     : m;
                refSq += rm * rm;
            }
            trSq += blkSq;
            if (std::sqrt(blkSq / std::max(1, end - off)) > 0.015) ++activeFrames;
        }
        const double rms = std::sqrt(trSq / kEarActSamples + 1e-12);
        const double refRms = std::sqrt(refSq / kEarActSamples + 1e-12);
        const double share = rms / (refRms + 1e-6);
        const double activity = static_cast<double>(activeFrames) / 30.0;
        const double sc = std::log(rms + 1e-6) + 0.65 * share + 0.55 * activity;
        if (sc > bestScore) {
            bestScore = sc;
            bestStart = s;
        }
    }

    res.startSec = static_cast<double>(bestStart) / static_cast<double>(kEarSr);
    res.score = bestScore;
    res.clip.sampleRate = kEarSr;
    res.clip.L.assign(track48k.L.begin() + bestStart, track48k.L.begin() + bestStart + kEarTotSamples);
    res.clip.R.assign(track48k.R.begin() + bestStart, track48k.R.begin() + bestStart + kEarTotSamples);
    return res;
}

// ---------------------------------------------------------------------------
// STFT Inter-Channel Panning / Coherence Decomposition (Multi-Guitar Frontend)
// ---------------------------------------------------------------------------
struct SpatialGuitarTrack {
    std::string role; // full_stereo | center_lead | left_rhythm | right_rhythm
    std::string title;
    bool active = false;
    double energyShare = 0.0;
    double windowStartSec = 0.0;
    StereoAudio bestClip;
    AcousticStats stats;
};

struct MultiGuitarDecomp {
    bool multiGuitarDetected = false;
    std::vector<SpatialGuitarTrack> tracks;
};

inline MultiGuitarDecomp decomposeStereoGuitarPanning(const StereoAudio& stem48k,
                                                      float sharpness = 1.35f,
                                                      float maskFloor = 0.04f) {
    MultiGuitarDecomp out;
    const int n = stem48k.numSamples();
    if (n == 0) return out;

    const auto sL = computeStftComplex(stem48k.L, kEarNFft, kEarHop, false);
    const auto sR = computeStftComplex(stem48k.R, kEarNFft, kEarHop, false);
    const int nBins = sL.nBins;
    const int nFrames = sL.nFrames;

    ComplexStft cStft{ nBins, nFrames, std::vector<std::complex<float>>(sL.data.size()) };
    ComplexStft lStft{ nBins, nFrames, std::vector<std::complex<float>>(sL.data.size()) };
    ComplexStft rStft{ nBins, nFrames, std::vector<std::complex<float>>(sL.data.size()) };

    for (size_t i = 0; i < sL.data.size(); ++i) {
        const auto zl = sL.data[i];
        const auto zr = sR.data[i];
        const float magL = std::abs(zl) + 1e-8f;
        const float magR = std::abs(zr) + 1e-8f;
        const float pan = (magL - magR) / (magL + magR);
        const float coh = (zl.real() * zr.real() + zl.imag() * zr.imag()) / (magL * magR);

        float wL = std::pow(std::clamp((pan - 0.12f) / 0.88f, 0.0f, 1.0f), sharpness);
        float wR = std::pow(std::clamp((-pan - 0.12f) / 0.88f, 0.0f, 1.0f), sharpness);
        float wC = std::pow(std::clamp(1.0f - std::abs(pan) * 1.4f, 0.0f, 1.0f) * std::clamp(0.5f + 0.5f * coh, 0.0f, 1.0f), sharpness);
        const float wSum = wL + wR + wC + 1e-6f;
        wL = maskFloor + (1.0f - maskFloor) * (wL / wSum);
        wR = maskFloor + (1.0f - maskFloor) * (wR / wSum);
        wC = maskFloor + (1.0f - maskFloor) * (wC / wSum);

        cStft.data[i] = 0.5f * (zl + zr) * wC;
        lStft.data[i] = zl * wL;
        rStft.data[i] = zr * wR;
    }

    auto makeMonoStereo = [&](const std::vector<float>& m) {
        StereoAudio a;
        a.sampleRate = kEarSr;
        a.L = m;
        a.R = m;
        return a;
    };

    const StereoAudio trFull = stem48k;
    const StereoAudio trCenter = makeMonoStereo(computeIstftComplex(cStft, kEarNFft, kEarHop, n, false));
    const StereoAudio trLeft = makeMonoStereo(computeIstftComplex(lStft, kEarNFft, kEarHop, n, false));
    const StereoAudio trRight = makeMonoStereo(computeIstftComplex(rStft, kEarNFft, kEarHop, n, false));

    auto totalEnergy = [](const StereoAudio& a) -> double {
        double e = 1e-12;
        for (int i = 0; i < a.numSamples(); ++i)
            e += 0.5 * (static_cast<double>(a.L[static_cast<size_t>(i)]) * a.L[static_cast<size_t>(i)] +
                        static_cast<double>(a.R[static_cast<size_t>(i)]) * a.R[static_cast<size_t>(i)]);
        return e;
    };
    const double fullE = totalEnergy(trFull);

    struct Cand { const char* role; const char* title; const StereoAudio* audio; };
    const Cand cands[] = {
        { "full_stereo",  "Full Guitar Stem",    &trFull },
        { "center_lead",  "Center / Lead Guitar", &trCenter },
        { "left_rhythm",  "Left-Panned Guitar",   &trLeft },
        { "right_rhythm", "Right-Panned Guitar",  &trRight },
    };

    int spatialActiveCount = 0;
    for (const auto& c : cands) {
        const double share = (std::string(c.role) == "full_stereo") ? 1.0 : std::min(1.0, totalEnergy(*c.audio) / fullE);
        const bool active = (std::string(c.role) == "full_stereo") || (share >= 0.14);
        if (!active) continue;
        if (std::string(c.role) != "full_stereo") ++spatialActiveCount;

        auto win = pickBestToneWindow(*c.audio, trFull);
        SpatialGuitarTrack tr;
        tr.role = c.role;
        tr.title = c.title;
        tr.active = true;
        tr.energyShare = share;
        tr.windowStartSec = win.startSec;
        tr.bestClip = loudnessNormBodyStereo(win.clip, kEarActSec, -18.0);
        tr.stats = computeAcousticStats(tr.bestClip);
        out.tracks.push_back(std::move(tr));
    }
    out.multiGuitarDetected = (spatialActiveCount >= 2);
    return out;
}

} // namespace pedalm::ear
