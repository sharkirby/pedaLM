#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>
#include <atomic>
#include <cmath>

namespace pedalm {

/** C1-continuous soft-knee saturation above threshold T approaching ceiling (T + H).
 *  Guarantees f(T) = T and f'(T) = 1.0 (zero step discontinuity, zero harsh crackle!). */
inline float softKneeCeiling(float x, float threshold, float headroom) noexcept {
    const float ax = std::abs(x);
    if (ax <= threshold)
        return x;
    const float sign = (x >= 0.0f) ? 1.0f : -1.0f;
    return sign * (threshold + headroom * std::tanh((ax - threshold) / headroom));
}

/** Input trim (-18..+24 dB) with smooth zipper-free ramp, gentle headroom guard & peak meter. */
class InputTrimNode final : public juce::AudioProcessor {
public:
    InputTrimNode()
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)) {}

    const juce::String getName() const override { return "PedaLM_InputTrim"; }
    void prepareToPlay(double sampleRate, int) override {
        const double sr = (sampleRate > 1000.0) ? sampleRate : 48000.0;
        gainSmooth.reset(sr, 0.025);
        gainSmooth.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(trimDb.load(std::memory_order_relaxed)));
    }
    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        gainSmooth.setTargetValue(juce::Decibels::decibelsToGain(trimDb.load(std::memory_order_relaxed)));
        const int numCh = buffer.getNumChannels();
        const int numSamp = buffer.getNumSamples();
        float peak = 0.0f;
        for (int i = 0; i < numSamp; ++i) {
            const float g = gainSmooth.getNextValue();
            for (int ch = 0; ch < numCh; ++ch) {
                float s = buffer.getSample(ch, i) * g;
                if (!std::isfinite(s)) s = 0.0f;
                // Preserve full natural dynamics up to 0 dBFS (1.0), gently cushion extreme boosts (>1.0 -> 1.5 max)
                // so downstream LV2 amp/pedal filters never blow up on +24 dB input trim.
                s = softKneeCeiling(s, 1.0f, 0.5f);
                buffer.setSample(ch, i, s);
                peak = std::max(peak, std::abs(s));
            }
        }
        lastPeak.store(peak, std::memory_order_relaxed);
    }

    void setTrimDb(float db) { trimDb.store(juce::jlimit(-18.0f, 24.0f, db), std::memory_order_relaxed); }
    float getTrimDb() const { return trimDb.load(std::memory_order_relaxed); }
    float getLastPeak() const { return lastPeak.load(std::memory_order_relaxed); }

    juce::AudioProcessorEditor* createEditor() override { return nullptr; }
    bool hasEditor() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override {}
    void setStateInformation(const void*, int) override {}

private:
    std::atomic<float> trimDb{ 0.0f };
    std::atomic<float> lastPeak{ 0.0f };
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Multiplicative> gainSmooth;
};

/** Equal-power gain & pan processor used on parallel `split:` branches. */
class BranchGainPanNode final : public juce::AudioProcessor {
public:
    BranchGainPanNode(float weight, float panValue)
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
          w(weight), pan(juce::jlimit(-1.0f, 1.0f, panValue)) {}

    const juce::String getName() const override { return "PedaLM_BranchGainPan"; }
    void prepareToPlay(double, int) override {}
    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        float gL = w;
        float gR = w;
        if (std::abs(pan) > 1e-4f) {
            const float ang = (pan + 1.0f) * (juce::MathConstants<float>::pi * 0.25f);
            gL *= std::cos(ang);
            gR *= std::sin(ang);
        }
        if (buffer.getNumChannels() >= 1) buffer.applyGain(0, 0, buffer.getNumSamples(), gL);
        if (buffer.getNumChannels() >= 2) buffer.applyGain(1, 0, buffer.getNumSamples(), gR);
    }

    juce::AudioProcessorEditor* createEditor() override { return nullptr; }
    bool hasEditor() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override {}
    void setStateInformation(const void*, int) override {}

private:
    float w = 1.0f;
    float pan = 0.0f;
};

/** Output DC-blocker (25 Hz HPF) + stereo-linked transparent peak limiter + C1 soft-knee ceiling + output gain/mute/meter. */
class OutputSafetyNode final : public juce::AudioProcessor {
public:
    OutputSafetyNode()
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)) {}

    const juce::String getName() const override { return "PedaLM_OutputSafety"; }

    void prepareToPlay(double sampleRate, int samplesPerBlock) override {
        const double sr = (sampleRate > 1000.0) ? sampleRate : 48000.0;
        juce::dsp::ProcessSpec spec{ sr, static_cast<juce::uint32>(std::max(1, samplesPerBlock)), 1 };
        auto coeff = juce::dsp::IIR::Coefficients<float>::makeHighPass(sr, 25.0f);
        for (auto& f : dcFilters) {
            f.prepare(spec);
            f.coefficients = coeff;
            f.reset();
        }
        outSmooth.reset(sr, 0.025);
        outSmooth.setCurrentAndTargetValue(targetLinearGain());
        // Stereo-linked transparent brickwall peak limiter coefficients (0.3 ms attack, 85 ms release)
        limAttackCoeff  = std::exp(-1.0f / static_cast<float>(0.0003 * sr));
        limReleaseCoeff = std::exp(-1.0f / static_cast<float>(0.085  * sr));
        limEnv = 0.0f;
    }

    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        outSmooth.setTargetValue(targetLinearGain());
        const int numCh = std::min(2, buffer.getNumChannels());
        const int numSamp = buffer.getNumSamples();
        if (numCh <= 0 || numSamp <= 0)
            return;

        constexpr float kLimThreshold = 0.85f; // -1.4 dBFS onset of transparent gain reduction
        constexpr float kSoftKneeT    = 0.90f; // -0.9 dBFS C1-continuous soft-knee safety ceiling
        constexpr float kSoftKneeH    = 0.08f; // asymptote = 0.98f (-0.18 dBFS, never hits DAC 0 dBFS)

        float peak = 0.0f;
        for (int i = 0; i < numSamp; ++i) {
            const float g = outSmooth.getNextValue();
            float s0 = buffer.getSample(0, i);
            float s1 = (numCh >= 2) ? buffer.getSample(1, i) : s0;
            if (!std::isfinite(s0)) s0 = 0.0f;
            if (!std::isfinite(s1)) s1 = 0.0f;
            // Guard against astronomical finite plugin spikes (e.g. >1e4) latching DC filter / limiter envelope
            s0 = juce::jlimit(-1000.0f, 1000.0f, s0);
            s1 = juce::jlimit(-1000.0f, 1000.0f, s1);

            s0 = dcFilters[0].processSample(s0) * g;
            s1 = (numCh >= 2) ? (dcFilters[1].processSample(s1) * g) : s0;
            if (!std::isfinite(s0)) { s0 = 0.0f; dcFilters[0].reset(); }
            if (!std::isfinite(s1)) { s1 = 0.0f; dcFilters[1].reset(); }

            // Stereo-linked transparent peak limiter (smooth gain reduction, zero waveform tearing!)
            const float absMax = std::max(std::abs(s0), std::abs(s1));
            const float coeff = (absMax > limEnv) ? limAttackCoeff : limReleaseCoeff;
            limEnv = coeff * limEnv + (1.0f - coeff) * absMax;
            if (!std::isfinite(limEnv)) limEnv = 0.0f;
            const float limGain = (limEnv > kLimThreshold) ? (kLimThreshold / limEnv) : 1.0f;

            s0 = softKneeCeiling(s0 * limGain, kSoftKneeT, kSoftKneeH);
            buffer.setSample(0, i, s0);
            peak = std::max(peak, std::abs(s0));

            if (numCh >= 2) {
                s1 = softKneeCeiling(s1 * limGain, kSoftKneeT, kSoftKneeH);
                buffer.setSample(1, i, s1);
                peak = std::max(peak, std::abs(s1));
            }
        }
        lastPeak.store(peak, std::memory_order_relaxed);
    }

    void setOutputDb(float db) { outputDb.store(juce::jlimit(-24.0f, 18.0f, db), std::memory_order_relaxed); }
    float getOutputDb() const { return outputDb.load(std::memory_order_relaxed); }
    void setMuted(bool m) { muted.store(m, std::memory_order_relaxed); }
    bool isMuted() const { return muted.load(std::memory_order_relaxed); }
    float getLastPeak() const { return lastPeak.load(std::memory_order_relaxed); }

    juce::AudioProcessorEditor* createEditor() override { return nullptr; }
    bool hasEditor() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override {}
    void setStateInformation(const void*, int) override {}

private:
    float targetLinearGain() const noexcept {
        if (muted.load(std::memory_order_relaxed))
            return 0.0f;
        return juce::Decibels::decibelsToGain(outputDb.load(std::memory_order_relaxed));
    }

    juce::dsp::IIR::Filter<float> dcFilters[2];
    std::atomic<float> outputDb{ 0.0f };
    std::atomic<bool> muted{ false };
    std::atomic<float> lastPeak{ 0.0f };
    juce::SmoothedValue<float> outSmooth;
    float limAttackCoeff = 0.93f;
    float limReleaseCoeff = 0.9997f;
    float limEnv = 0.0f;
};

/** Non-owning AudioProcessorGraph wrapper around a pooled VST3/LV2 AudioPluginInstance.
 *  Prevents expensive (and sometimes crash-prone) Neural DSP DLL unload/reload when switching rigs! */
class BorrowedPluginNode final : public juce::AudioProcessor {
public:
    BorrowedPluginNode(juce::AudioPluginInstance* targetInst, bool& preparedFlag)
        : AudioProcessor(BusesProperties()
                             .withInput("Input",
                                        targetInst->getTotalNumInputChannels() <= 1
                                            ? juce::AudioChannelSet::mono()
                                            : juce::AudioChannelSet::stereo(),
                                        true)
                             .withOutput("Output",
                                         targetInst->getTotalNumOutputChannels() <= 1
                                             ? juce::AudioChannelSet::mono()
                                             : juce::AudioChannelSet::stereo(),
                                         true)),
          target(targetInst),
          alreadyPrepared(preparedFlag) {
        if (target != nullptr)
            setLatencySamples(target->getLatencySamples());
    }

    juce::AudioPluginInstance* getTarget() const noexcept { return target; }

    const juce::String getName() const override { return target != nullptr ? target->getName() : "Empty"; }

    void prepareToPlay(double sampleRate, int samplesPerBlock) override {
        if (target == nullptr) return;
        const bool sameCfg = alreadyPrepared
                             && std::abs(target->getSampleRate() - sampleRate) < 1.0
                             && target->getBlockSize() == samplesPerBlock;
        if (!sameCfg) {
            target->prepareToPlay(sampleRate, samplesPerBlock);
            alreadyPrepared = true;
        }
        setLatencySamples(target->getLatencySamples());
    }

    void releaseResources() override {
        // Keep pooled instance alive across graph swaps; released cleanly in ~PedaLMProcessor()
    }

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi) override {
        if (target == nullptr) return;
        target->processBlock(buffer, midi);
    }

    juce::AudioProcessorEditor* createEditor() override { return nullptr; }
    bool hasEditor() const override { return false; }
    double getTailLengthSeconds() const override { return target != nullptr ? target->getTailLengthSeconds() : 0.0; }
    bool acceptsMidi() const override { return target != nullptr && target->acceptsMidi(); }
    bool producesMidi() const override { return target != nullptr && target->producesMidi(); }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}
    void getStateInformation(juce::MemoryBlock&) override {}
    void setStateInformation(const void*, int) override {}

private:
    juce::AudioPluginInstance* target = nullptr;
    bool& alreadyPrepared;
};

} // namespace pedalm
