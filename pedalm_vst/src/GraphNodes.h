#pragma once
#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_dsp/juce_dsp.h>
#include <atomic>
#include <cmath>

namespace pedalm {

/** Input trim (-12..+12 dB) + subtle peak meter for dry input monitoring. */
class InputTrimNode final : public juce::AudioProcessor {
public:
    InputTrimNode()
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)) {}

    const juce::String getName() const override { return "PedaLM_InputTrim"; }
    void prepareToPlay(double sampleRate, int) override {
        gainSmooth.reset(sampleRate, 0.015);
        gainSmooth.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(trimDb.load()));
    }
    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        gainSmooth.setTargetValue(juce::Decibels::decibelsToGain(trimDb.load()));
        const int numCh = buffer.getNumChannels();
        const int numSamp = buffer.getNumSamples();
        float peak = 0.0f;
        for (int i = 0; i < numSamp; ++i) {
            const float g = gainSmooth.getNextValue();
            for (int ch = 0; ch < numCh; ++ch) {
                float s = buffer.getSample(ch, i) * g;
                if (!std::isfinite(s)) s = 0.0f;
                buffer.setSample(ch, i, s);
                peak = std::max(peak, std::abs(s));
            }
        }
        lastPeak.store(peak, std::memory_order_relaxed);
    }

    void setTrimDb(float db) { trimDb.store(juce::jlimit(-18.0f, 18.0f, db), std::memory_order_relaxed); }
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
    juce::SmoothedValue<float> gainSmooth;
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

/** Output DC-blocker (25 Hz HPF) + soft safety clipper + output gain/meter. */
class OutputSafetyNode final : public juce::AudioProcessor {
public:
    OutputSafetyNode()
        : AudioProcessor(BusesProperties()
                             .withInput("Input", juce::AudioChannelSet::stereo(), true)
                             .withOutput("Output", juce::AudioChannelSet::stereo(), true)) {}

    const juce::String getName() const override { return "PedaLM_OutputSafety"; }

    void prepareToPlay(double sampleRate, int samplesPerBlock) override {
        juce::dsp::ProcessSpec spec{ sampleRate, static_cast<juce::uint32>(std::max(1, samplesPerBlock)), 2 };
        auto coeff = juce::dsp::IIR::Coefficients<float>::makeHighPass(sampleRate, 25.0f);
        for (auto& f : dcFilters) {
            f.prepare(spec);
            f.coefficients = coeff;
            f.reset();
        }
        outSmooth.reset(sampleRate, 0.015);
        outSmooth.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(outputDb.load()));
    }

    void releaseResources() override {}

    void processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&) override {
        juce::ScopedNoDenormals noDenormals;
        outSmooth.setTargetValue(juce::Decibels::decibelsToGain(outputDb.load()));
        const int numCh = std::min(2, buffer.getNumChannels());
        const int numSamp = buffer.getNumSamples();
        float peak = 0.0f;
        for (int i = 0; i < numSamp; ++i) {
            const float g = outSmooth.getNextValue();
            for (int ch = 0; ch < numCh; ++ch) {
                float s = buffer.getSample(ch, i);
                if (!std::isfinite(s)) s = 0.0f;
                s = dcFilters[ch].processSample(s) * g;
                // Gentle safety soft-clip above -1 dBFS so runaway chains never hurt ears
                if (std::abs(s) > 0.89f)
                    s = std::tanh(s);
                buffer.setSample(ch, i, s);
                peak = std::max(peak, std::abs(s));
            }
        }
        lastPeak.store(peak, std::memory_order_relaxed);
    }

    void setOutputDb(float db) { outputDb.store(juce::jlimit(-24.0f, 18.0f, db), std::memory_order_relaxed); }
    float getOutputDb() const { return outputDb.load(std::memory_order_relaxed); }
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
    juce::dsp::IIR::Filter<float> dcFilters[2];
    std::atomic<float> outputDb{ 0.0f };
    std::atomic<float> lastPeak{ 0.0f };
    juce::SmoothedValue<float> outSmooth;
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
          alreadyPrepared(preparedFlag) {}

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
