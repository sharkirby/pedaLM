#include "PluginProcessor.h"
#include "HardwareArt.h"

#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>
#include <algorithm>
#include <cmath>
#include <vector>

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

#if JUCE_WINDOWS
/** Elevates RigBot Standalone process for glitch-free real-time ASIO playback on Windows 10/11:
 *  - HIGH_PRIORITY_CLASS so audio & LV2 convolver worker threads preempt background/LLM tasks
 *  - Disables Windows 11 EcoQoS / Process Power Throttling so threads stay on P-cores
 *  - Requests 1 ms multimedia timer resolution via winmm.dll (restored cleanly on exit). */
struct WindowsRtAudioTuner {
    using TimePeriodFn = UINT (WINAPI*)(UINT);

    static WindowsRtAudioTuner& instance() {
        static WindowsRtAudioTuner inst;
        return inst;
    }

    void enable() {
        if (enabled) return;
        enabled = true;
        ::SetPriorityClass(::GetCurrentProcess(), HIGH_PRIORITY_CLASS);

       #ifdef PROCESS_POWER_THROTTLING_CURRENT_VERSION
        PROCESS_POWER_THROTTLING_STATE pts{};
        pts.Version = PROCESS_POWER_THROTTLING_CURRENT_VERSION;
        pts.ControlMask = PROCESS_POWER_THROTTLING_EXECUTION_SPEED;
        pts.StateMask = 0; // 0 = disable power throttling / keep on P-cores
        ::SetProcessInformation(::GetCurrentProcess(), ProcessPowerThrottling, &pts, sizeof(pts));
       #endif

        if (HMODULE winmm = ::LoadLibraryW(L"winmm.dll")) {
            auto beginFn = reinterpret_cast<TimePeriodFn>(::GetProcAddress(winmm, "timeBeginPeriod"));
            endFn = reinterpret_cast<TimePeriodFn>(::GetProcAddress(winmm, "timeEndPeriod"));
            if (beginFn != nullptr && beginFn(1) == 0)
                timerPeriodSet = true;
        }
    }

    void disable() {
        if (timerPeriodSet && endFn != nullptr) {
            endFn(1);
            timerPeriodSet = false;
        }
    }

    ~WindowsRtAudioTuner() { disable(); }

private:
    bool enabled = false;
    bool timerPeriodSet = false;
    TimePeriodFn endFn = nullptr;
};
#endif

static float linearPeakToMeter01(float peak) {
    if (peak <= 1e-5f)
        return 0.0f;
    const float db = 20.0f * std::log10(peak);
    return juce::jlimit(0.0f, 1.0f, (db + 54.0f) / 54.0f);
}

static juce::String formatActiveChannelIndices(const juce::BigInteger& bits) {
    juce::StringArray chs;
    const int hi = bits.getHighestBit();
    for (int i = 0; i <= hi && chs.size() < 4; ++i)
        if (bits[i])
            chs.add(juce::String(i + 1));
    if (bits.countNumberOfSetBits() > 4)
        chs.add("...");
    return chs.joinIntoString(",");
}

static juce::String formatActiveInputSummary(juce::AudioIODevice* dev) {
    if (dev == nullptr)
        return {};
    const auto active = dev->getActiveInputChannels();
    const int count = active.countNumberOfSetBits();
    if (count <= 0)
        return "NO IN";
    const auto names = dev->getInputChannelNames();
    const int first = active.findNextSetBit(0);
    if (count == 1 && first >= 0) {
        juce::String chLabel = "Ch " + juce::String(first + 1);
        if (first < names.size() && names[first].isNotEmpty()) {
            juce::String nm = names[first].trim();
            if (nm.length() > 18)
                nm = nm.substring(0, 16) + "..";
            chLabel += " " + nm;
        }
        return chLabel;
    }
    return "Ch " + formatActiveChannelIndices(active);
}

/** True for software ASIO bridges / virtual aggregators / WDM wrappers we should skip when
 *  auto-selecting a direct single-card hardware ASIO driver (users can still choose them manually). */
static bool isBridgeOrVirtualAsioDriver(const juce::String& name) {
    static const char* const kSkipTokens[] = {
        "ASIO4ALL", "FL Studio", "Generic Low Latency", "MOD Desktop", "MiniAsioAgg",
        "FlexASIO", "VoiceMeeter", "VB-Audio", "Virtual", "Realtek", "SoundGrid",
        "Steinberg Built-in", "WASAPI", "JACK", "Link", "ReaRoute", "Synchronous"
    };
    for (const auto* tok : kSkipTokens)
        if (name.containsIgnoreCase(tok))
            return true;
    return false;
}

static bool isWasapiSharedType(const juce::String& typeName) {
    return typeName.equalsIgnoreCase("Windows Audio")
        || typeName.containsIgnoreCase("Low Latency")
        || typeName.containsIgnoreCase("DirectSound");
}

static float computeDeviceRoundTripMs(juce::AudioIODevice* dev, int extraDspSamples = 0) {
    if (dev == nullptr)
        return 0.0f;
    const double sr = dev->getCurrentSampleRate();
    if (sr <= 1000.0)
        return 0.0f;
    const int bs = std::max(0, dev->getCurrentBufferSizeSamples());
    const int inLat = std::max(0, dev->getInputLatencyInSamples());
    const int outLat = std::max(0, dev->getOutputLatencyInSamples());
    int totalSamples = inLat + outLat + std::max(0, extraDspSamples);

    // Windows WASAPI Shared / DirectSound report streamLatency=0 so JUCE's inLat+outLat (2*bs)
    // omits the ~22 ms shared endpoint output ring buffer + capture FIFO. Reflect realistic RTL.
    if (isWasapiSharedType(dev->getTypeName()))
        totalSamples = std::max(totalSamples, bs * 4) + std::max(0, extraDspSamples);
    else if (totalSamples <= 0)
        totalSamples = bs * 2 + std::max(0, extraDspSamples);

    return static_cast<float>(1000.0 * static_cast<double>(totalSamples) / sr);
}

static int pickBestLowLatencyBufferSize(const juce::Array<int>& avail, int fallback) {
    // 128 samples @ 48 kHz (~7.5 ms real RTL on USB ASIO) avoids 1 ms USB frame burst underruns
    // seen at 64 smp while remaining imperceptible for live guitar playing.
    if (avail.contains(128)) return 128;
    if (avail.contains(256)) return 256;
    if (avail.contains(64))  return 64;
    int best = -1;
    for (int s : avail) {
        if (s >= 128 && s <= 256 && (best < 0 || s < best))
            best = s;
    }
    if (best > 0) return best;
    for (int s : avail) {
        if (s >= 64 && s <= 512 && (best < 0 || s < best))
            best = s;
    }
    return best > 0 ? best : (fallback > 0 ? fallback : 128);
}

static double pickBestLowLatencySampleRate(const juce::Array<double>& rates) {
    for (double r : rates)
        if (std::abs(r - 48000.0) < 1.0)
            return 48000.0;
    for (double r : rates)
        if (std::abs(r - 44100.0) < 1.0)
            return 44100.0;
    return rates.isEmpty() ? 48000.0 : rates[0];
}

/** Direct single-card hardware ASIO auto-initializer invoked from StandalonePluginHolder::reloadAudioDeviceState().
 *  - Respects any saved ASIO setup or user-explicit audio driver selection cleanly across restarts.
 *  - On fresh boot or legacy WASAPI Shared settings, probes real single-card hardware ASIO drivers
 *    (skipping WASAPI bridges & virtual aggregators) at 48 kHz / 64-128 smp and opens a single mono
 *    guitar input channel + stereo main out with minimum round-trip latency! */
static bool initLowLatencyStandaloneAudio(juce::AudioDeviceManager& dm, juce::PropertySet* settings) {
   #if JUCE_WINDOWS
    WindowsRtAudioTuner::instance().enable();
   #endif
    std::unique_ptr<juce::XmlElement> savedState;
    bool userExplicit = false;
    if (settings != nullptr) {
        savedState = settings->getXmlValue("audioSetup");
        userExplicit = settings->getBoolValue("userExplicitAudioDriver", false);
    }

    const juce::String savedType = savedState != nullptr ? savedState->getStringAttribute("deviceType") : juce::String();
    const juce::String savedOut  = savedState != nullptr ? savedState->getStringAttribute("audioOutputDeviceName") : juce::String();
    const juce::String savedIn   = savedState != nullptr ? savedState->getStringAttribute("audioInputDeviceName") : juce::String();
    const juce::String savedDev  = savedState != nullptr ? savedState->getStringAttribute("audioDeviceName") : juce::String();

    // 1) If the user already has a saved ASIO setup or explicitly picked another driver in the dialog,
    //    restore it verbatim (preserving exact single-channel input bitmask, SR, and buffer size).
    const bool hasSavedDevName = savedDev.isNotEmpty() || savedOut.isNotEmpty() || savedIn.isNotEmpty();
    if (savedState != nullptr && hasSavedDevName && (savedType.equalsIgnoreCase("ASIO") || userExplicit)) {
        const auto err = dm.initialise(2, 2, savedState.get(), false);
        if (err.isEmpty() && dm.getCurrentAudioDevice() != nullptr)
            return true;
    }

    // 2) Otherwise (fresh launch, legacy WASAPI Shared settings, or saved device unplugged):
    //    auto-discover & open the lowest-latency connected single-card hardware ASIO driver!
    dm.initialise(0, 0, nullptr, false);
    dm.closeAudioDevice();

    const juce::String hintText = (savedDev + " " + savedOut + " " + savedIn).toLowerCase();
    int preferredMonoInIdx = 0;
    if (savedIn.containsIgnoreCase("3/4") || savedIn.containsIgnoreCase("In 3"))
        preferredMonoInIdx = 2;
    else if (savedIn.containsIgnoreCase("In 2"))
        preferredMonoInIdx = 1;

    juce::AudioIODeviceType* asioType = nullptr;
    for (auto* t : dm.getAvailableDeviceTypes()) {
        if (t != nullptr && t->getTypeName().equalsIgnoreCase("ASIO")) {
            asioType = t;
            break;
        }
    }

    if (asioType != nullptr) {
        dm.setCurrentAudioDeviceType("ASIO", false);
        asioType->scanForDevices();
        const auto asioNames = asioType->getDeviceNames(false);

        struct AsioCand {
            juce::String name;
            int score = 0;
        };
        std::vector<AsioCand> cands;
        for (const auto& nm : asioNames) {
            if (isBridgeOrVirtualAsioDriver(nm))
                continue;
            int sc = 100;
            if (hintText.isNotEmpty()) {
                if ((hintText.contains("studio 68") || hintText.contains("studio 24") || hintText.contains("studio 26") || hintText.contains("presonus"))
                    && nm.containsIgnoreCase("Studio USB"))
                    sc += 80;
                else if ((hintText.contains("ur22") || hintText.contains("ur44") || hintText.contains("steinberg") || hintText.contains("yamaha"))
                         && (nm.containsIgnoreCase("Yamaha") || nm.containsIgnoreCase("Steinberg")))
                    sc += 80;
                else if (hintText.contains("focusrite") && nm.containsIgnoreCase("Focusrite"))
                    sc += 80;
                else if (hintText.contains("audient") && nm.containsIgnoreCase("Audient"))
                    sc += 80;
                else if (hintText.contains("motu") && nm.containsIgnoreCase("MOTU"))
                    sc += 80;
                else if (hintText.contains("rme") && nm.containsIgnoreCase("ASIO"))
                    sc += 40;
            }
            cands.push_back({ nm, sc });
        }
        std::stable_sort(cands.begin(), cands.end(), [](const AsioCand& a, const AsioCand& b) {
            return a.score > b.score;
        });

        struct BestAsio {
            juce::String name;
            double sr = 48000.0;
            int bs = 128;
            int inIdx = 0;
            int numOut = 2;
            float rtlMs = 9999.0f;
            bool valid = false;
        };
        BestAsio best;

        for (const auto& c : cands) {
            juce::AudioDeviceManager::AudioDeviceSetup s;
            s.outputDeviceName = c.name;
            s.inputDeviceName = c.name;
            s.sampleRate = 48000.0;
            s.bufferSize = 128;
            s.useDefaultInputChannels = false;
            s.useDefaultOutputChannels = false;
            s.inputChannels.clear();
            s.inputChannels.setBit(0, true);
            s.outputChannels.clear();
            s.outputChannels.setRange(0, 2, true);

            const auto err = dm.setAudioDeviceSetup(s, false);
            auto* dev = dm.getCurrentAudioDevice();
            if (err.isEmpty() && dev != nullptr
                && dev->getInputChannelNames().size() > 0
                && dev->getOutputChannelNames().size() > 0) {
                const double bestSr = pickBestLowLatencySampleRate(dev->getAvailableSampleRates());
                const int bestBs = pickBestLowLatencyBufferSize(dev->getAvailableBufferSizes(), dev->getDefaultBufferSize());
                const int nIns = dev->getInputChannelNames().size();
                const int nOuts = dev->getOutputChannelNames().size();
                const int chosenIn = (preferredMonoInIdx < nIns) ? preferredMonoInIdx : 0;

                // Re-apply with driver's optimal 48 kHz + lowest safe buffer size if different
                if (std::abs(dev->getCurrentSampleRate() - bestSr) > 1.0
                    || dev->getCurrentBufferSizeSamples() != bestBs
                    || chosenIn != 0) {
                    s.sampleRate = bestSr;
                    s.bufferSize = bestBs;
                    s.inputChannels.clear();
                    s.inputChannels.setBit(chosenIn, true);
                    s.outputChannels.clear();
                    s.outputChannels.setRange(0, juce::jmin(2, nOuts), true);
                    dm.setAudioDeviceSetup(s, false);
                    dev = dm.getCurrentAudioDevice();
                }

                if (dev != nullptr) {
                    const float rtl = computeDeviceRoundTripMs(dev, 0);
                    const bool better = !best.valid || (rtl < best.rtlMs - 0.5f);
                    if (better) {
                        best.valid = true;
                        best.name = c.name;
                        best.sr = dev->getCurrentSampleRate();
                        best.bs = dev->getCurrentBufferSizeSamples();
                        best.inIdx = chosenIn;
                        best.numOut = juce::jmin(2, nOuts);
                        best.rtlMs = rtl;
                    }
                    // If we already hit a direct hardware ASIO card with <= 12 ms RTL, commit & use it immediately!
                    if (best.valid && best.rtlMs <= 12.0f) {
                        // Force updateXml() inside setAudioDeviceSetup (closing first ensures it does not early-return)
                        dm.closeAudioDevice();
                        dm.setAudioDeviceSetup(s, true);
                        if (settings != nullptr) {
                            if (auto xml = dm.createStateXml())
                                settings->setValue("audioSetup", xml.get());
                        }
                        return true;
                    }
                }
            }
            dm.closeAudioDevice();
        }

        if (best.valid) {
            juce::AudioDeviceManager::AudioDeviceSetup s;
            s.outputDeviceName = best.name;
            s.inputDeviceName = best.name;
            s.sampleRate = best.sr;
            s.bufferSize = best.bs;
            s.useDefaultInputChannels = false;
            s.useDefaultOutputChannels = false;
            s.inputChannels.clear();
            s.inputChannels.setBit(best.inIdx, true);
            s.outputChannels.clear();
            s.outputChannels.setRange(0, best.numOut, true);
            if (dm.setAudioDeviceSetup(s, true).isEmpty() && dm.getCurrentAudioDevice() != nullptr) {
                if (settings != nullptr) {
                    if (auto xml = dm.createStateXml())
                        settings->setValue("audioSetup", xml.get());
                }
                return true;
            }
        }
    }

    // 3) No physical hardware ASIO interface available -> try WASAPI Exclusive before falling back to Shared
    for (auto* t : dm.getAvailableDeviceTypes()) {
        if (t != nullptr && t->getTypeName().containsIgnoreCase("Exclusive")) {
            dm.setCurrentAudioDeviceType(t->getTypeName(), false);
            t->scanForDevices();
            const auto outs = t->getDeviceNames(false);
            const auto ins  = t->getDeviceNames(true);
            if (!outs.isEmpty() && !ins.isEmpty()) {
                juce::AudioDeviceManager::AudioDeviceSetup s;
                const int defOut = juce::jlimit(0, outs.size() - 1, t->getDefaultDeviceIndex(false));
                const int defIn  = juce::jlimit(0, ins.size() - 1,  t->getDefaultDeviceIndex(true));
                s.outputDeviceName = (savedOut.isNotEmpty() && outs.contains(savedOut)) ? savedOut : outs[defOut];
                s.inputDeviceName  = (savedIn.isNotEmpty()  && ins.contains(savedIn))   ? savedIn  : ins[defIn];
                s.sampleRate = 48000.0;
                s.bufferSize = 128;
                s.useDefaultInputChannels = false;
                s.useDefaultOutputChannels = false;
                s.inputChannels.clear();
                s.inputChannels.setBit(0, true);
                s.outputChannels.clear();
                s.outputChannels.setRange(0, 2, true);
                if (dm.setAudioDeviceSetup(s, true).isEmpty() && dm.getCurrentAudioDevice() != nullptr) {
                    if (settings != nullptr) {
                        if (auto xml = dm.createStateXml())
                            settings->setValue("audioSetup", xml.get());
                    }
                    return true;
                }
            }
            break;
        }
    }

    return false;
}

class StandaloneAudioBridge final : private juce::ChangeListener,
                                    private juce::DeletedAtShutdown {
public:
    static StandaloneAudioBridge& get() {
        static auto* inst = new StandaloneAudioBridge();
        return *inst;
    }

    void ensureAttached() {
       #if JUCE_WINDOWS
        WindowsRtAudioTuner::instance().enable();
       #endif
        if (!installedDefaultLnf) {
            juce::LookAndFeel::setDefaultLookAndFeel(&globalLnf);
            installedDefaultLnf = true;
        }
        auto* holder = juce::StandalonePluginHolder::getInstance();
        if (holder == nullptr || attachedHolder == holder)
            return;
        if (attachedHolder != nullptr)
            attachedHolder->deviceManager.removeChangeListener(this);
        attachedHolder = holder;
        attachedHolder->deviceManager.addChangeListener(this);
        lastDeviceSig = currentDeviceSignature(*attachedHolder);
        syncAudioRoutingAndFlags(false);
        refreshCachedSummary();
    }

    bool isInputMuted() {
        ensureAttached();
        auto* holder = juce::StandalonePluginHolder::getInstance();
        return holder != nullptr && static_cast<bool>(holder->getMuteInputValue().getValue());
    }

    void unmuteInput() {
        ensureAttached();
        auto* holder = juce::StandalonePluginHolder::getInstance();
        if (holder != nullptr) {
            holder->getMuteInputValue().setValue(false);
            holder->saveAudioDeviceState();
            refreshCachedSummary();
        }
    }

    float getRealRoundTripLatencyMs(int extraDspSamples) {
        ensureAttached();
        auto* holder = juce::StandalonePluginHolder::getInstance();
        if (holder == nullptr)
            return 0.0f;
        return computeDeviceRoundTripMs(holder->deviceManager.getCurrentAudioDevice(), extraDspSamples);
    }

    void openAudioDialog() {
        ensureAttached();
        auto* holder = juce::StandalonePluginHolder::getInstance();
        if (holder == nullptr)
            return;

        if (activeDialog != nullptr) {
            activeDialog->toFront(true);
            return;
        }

        class DarkAudioSettingsContent final : public juce::Component,
                                               private juce::ChangeListener,
                                               private juce::Timer {
        public:
            explicit DarkAudioSettingsContent(juce::StandalonePluginHolder& h, std::function<void()> onSavedCb)
                : holder(h),
                  onSaved(std::move(onSavedCb)),
                  selector(h.deviceManager,
                           0, 16,     // min/max audio input channels (mono Hi-Z or multi-in ASIO)
                           0, 16,     // min/max audio output channels
                           false,     // showMidiInputOptions (clean guitar audio focus)
                           false,     // showMidiOutputSelector
                           false,     // showChannelsAsStereoPairs = false -> pick Mono Input 1..N individually!
                           false)     // hideAdvancedOptionsWithButton = false -> show ASIO Control Panel, SR & Buffer directly!
            {
                setLookAndFeel(&lnf);
                selector.setLookAndFeel(&lnf);

                muteToggle.setButtonText("Mute input");
                muteToggle.setTooltip("Mute audio input to avoid laptop microphone feedback");
                muteToggle.setClickingTogglesState(true);
                muteToggle.getToggleStateValue().referTo(holder.getMuteInputValue());
                muteToggle.setColour(juce::ToggleButton::textColourId, juce::Colour(0xffcbd2de));
                muteToggle.setColour(juce::ToggleButton::tickColourId, art::colAmber());
                muteToggle.setColour(juce::ToggleButton::tickDisabledColourId, juce::Colour(0xff5a6375));
                addAndMakeVisible(muteToggle);

                monoSumToggle.setButtonText("Mono guitar (center L+R)");
                monoSumToggle.setTooltip("Routes selected mono guitar input (e.g. Ch 1, Ch 2, Ch 3, or Ch 4) cleanly to centered L+R");
                monoSumToggle.setClickingTogglesState(true);
                monoSumToggle.getToggleStateValue().referTo(holder.getMonoSumInputsValue());
                monoSumToggle.setColour(juce::ToggleButton::textColourId, juce::Colour(0xffcbd2de));
                monoSumToggle.setColour(juce::ToggleButton::tickColourId, art::colAmber());
                monoSumToggle.setColour(juce::ToggleButton::tickDisabledColourId, juce::Colour(0xff5a6375));
                addAndMakeVisible(monoSumToggle);

                rescanBtn.setButtonText("Rescan");
                rescanBtn.setTooltip("Rescan connected sound cards and ASIO drivers");
                rescanBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xff1c212c));
                rescanBtn.setColour(juce::TextButton::textColourOffId, juce::Colour(0xffd6dde8));
                rescanBtn.onClick = [this]() {
                    for (auto* t : holder.deviceManager.getAvailableDeviceTypes())
                        if (t != nullptr)
                            t->scanForDevices();
                    holder.deviceManager.sendChangeMessage();
                };
                addAndMakeVisible(rescanBtn);

                // Dedicated Guitar Input (single mono channel OR stereo pair) & Output Pair pickers
                guitarInLabel.setText("Guitar Input:", juce::dontSendNotification);
                guitarInLabel.setJustificationType(juce::Justification::centredRight);
                guitarInLabel.setColour(juce::Label::textColourId, juce::Colour(0xffd6dde8));
                guitarInLabel.setFont(art::uiFont(12.2f, true));
                addAndMakeVisible(guitarInLabel);

                guitarInBox.setTooltip("Pick any single physical mono input channel (zero bleed from unused channels!) or a stereo pair");
                guitarInBox.onChange = [this]() { applyGuitarInputSelection(); };
                addAndMakeVisible(guitarInBox);

                outPairLabel.setText("Output Pair:", juce::dontSendNotification);
                outPairLabel.setJustificationType(juce::Justification::centredRight);
                outPairLabel.setColour(juce::Label::textColourId, juce::Colour(0xffd6dde8));
                outPairLabel.setFont(art::uiFont(12.2f, true));
                addAndMakeVisible(outPairLabel);

                outPairBox.setTooltip("Select the stereo hardware output pair for live monitoring");
                outPairBox.onChange = [this]() { applyOutputPairSelection(); };
                addAndMakeVisible(outPairBox);

                selectorViewport.setViewedComponent(&selector, false);
                selectorViewport.setScrollBarsShown(true, false);
                selectorViewport.setScrollBarThickness(8);
                selectorViewport.setLookAndFeel(&lnf);
                addAndMakeVisible(selectorViewport);
                holder.deviceManager.addChangeListener(this);

                refreshChannelPickers();
                setSize(580, 580);
                updateSelectorLayout();
                startTimerHz(30);
            }

            ~DarkAudioSettingsContent() override {
                stopTimer();
                holder.deviceManager.removeChangeListener(this);
                holder.saveAudioDeviceState();
                if (onSaved) onSaved();
                selectorViewport.setViewedComponent(nullptr, false);
                selectorViewport.setLookAndFeel(nullptr);
                selector.setLookAndFeel(nullptr);
                setLookAndFeel(nullptr);
            }

            void paint(juce::Graphics& g) override {
                g.fillAll(juce::Colour(0xff12151b));

                // 1) Live Input Signal & Channel Status Strip
                g.setColour(juce::Colour(0xff0d1016));
                g.fillRoundedRectangle(statusStripRect, 6.0f);
                g.setColour(juce::Colour(0x20ffffff));
                g.drawRoundedRectangle(statusStripRect.reduced(0.5f), 6.0f, 1.0f);

                auto sr = statusStripRect.reduced(10.0f, 5.0f);
                g.setColour(art::colTextMuted());
                g.setFont(art::displayFont(10.2f, true, 0.08f));
                g.drawText("INPUT", sr.removeFromLeft(44.0f).toNearestInt(), juce::Justification::centredLeft);

                auto badgeRect = sr.removeFromRight(220.0f);
                sr.removeFromRight(10.0f);

                auto barRect = sr.withSizeKeepingCentre(sr.getWidth(), 7.0f);
                g.setColour(juce::Colour(0xff1c212d));
                g.fillRoundedRectangle(barRect, 3.5f);
                const float fillW = juce::jlimit(0.0f, 1.0f, smoothMeter01) * barRect.getWidth();
                if (fillW > 1.0f) {
                    juce::ColourGradient mg(juce::Colour(0xff34d399), barRect.getX(), barRect.getY(),
                                            juce::Colour(0xffef4444), barRect.getRight(), barRect.getY(), false);
                    mg.addColour(0.76, art::colAmber());
                    g.setGradientFill(mg);
                    g.fillRoundedRectangle(barRect.withWidth(fillW), 3.5f);
                }

                auto* dev = holder.deviceManager.getCurrentAudioDevice();
                const bool muted = static_cast<bool>(holder.getMuteInputValue().getValue());
                const int activeIns = (dev != nullptr) ? dev->getActiveInputChannels().countNumberOfSetBits() : 0;
                const bool monoSum = static_cast<bool>(holder.getMonoSumInputsValue().getValue());

                juce::String badgeTxt;
                juce::Colour badgeCol = juce::Colour(0xff8c96a8);
                if (dev == nullptr) {
                    badgeTxt = "NO DEVICE";
                } else if (activeIns <= 0) {
                    badgeTxt = "NO INPUT CHANNELS";
                    badgeCol = juce::Colour(0xfff59e0b);
                } else if (muted) {
                    badgeTxt = "MUTED (CLICK TO UNMUTE)";
                    badgeCol = art::colAmber();
                } else {
                    const auto chStr = formatActiveInputSummary(dev);
                    badgeTxt = "LIVE  " + chStr + ((activeIns == 1 || monoSum) ? " (MONO)" : " (ST)");
                    badgeCol = juce::Colour(0xff34d399);
                }

                g.setColour(badgeCol);
                g.setFont(art::displayFont(10.0f, true, 0.04f));
                g.drawFittedText(badgeTxt, badgeRect.toNearestInt(), juce::Justification::centredRight, 1);

                // 2) Real Round-Trip Latency, Audio CPU & Dropout Health Strip
                g.setColour(juce::Colour(0xff0d1016));
                g.fillRoundedRectangle(latencyStripRect, 6.0f);
                const bool isAsio = (dev != nullptr && dev->getTypeName().equalsIgnoreCase("ASIO"));
                const bool isShared = (dev != nullptr && isWasapiSharedType(dev->getTypeName()));
                const float rtlMs = computeDeviceRoundTripMs(dev, 0);
                const int xruns = (dev != nullptr) ? std::max(0, dev->getXRunCount()) : 0;
                const int cpuPct = static_cast<int>(std::round(juce::jlimit(0.0, 100.0, holder.deviceManager.getCpuUsage() * 100.0)));
                const bool hasDropouts = (xruns > 0);
                const bool lowLat = (dev != nullptr && isAsio && !hasDropouts && rtlMs > 0.0f && rtlMs <= 14.0f);
                const juce::Colour latCol = (dev == nullptr) ? juce::Colour(0xff8c96a8)
                                          : hasDropouts      ? juce::Colour(0xffef4444)
                                          : lowLat           ? juce::Colour(0xff34d399)
                                          : isShared         ? juce::Colour(0xfff59e0b)
                                          : (rtlMs <= 16.0f) ? juce::Colour(0xff93c5fd)
                                                             : juce::Colour(0xfff59e0b);
                g.setColour(latCol.withAlpha(0.28f));
                g.drawRoundedRectangle(latencyStripRect.reduced(0.5f), 6.0f, 1.0f);

                juce::String latMsg;
                if (dev == nullptr) {
                    latMsg = "No active audio device — select your soundcard's ASIO driver below";
                } else {
                    const double srate = std::max(1.0, dev->getCurrentSampleRate());
                    const int bs = dev->getCurrentBufferSizeSamples();
                    if (isShared) {
                        latMsg = dev->getTypeName() + "  ·  " + juce::String((int)std::round(srate / 1000.0)) + "k / "
                               + juce::String(bs) + " smp  ·  Est. RTL ~" + juce::String(rtlMs, 0)
                               + " ms (high!) — switch to ASIO for live guitar";
                    } else if (hasDropouts) {
                        latMsg = dev->getTypeName() + "  ·  " + juce::String((int)std::round(srate / 1000.0))
                               + "k / " + juce::String(bs) + " smp  ·  RTL " + juce::String(rtlMs, 1)
                               + " ms  ·  CPU " + juce::String(cpuPct) + "%  ·  " + juce::String(xruns)
                               + " dropouts (try " + juce::String(bs < 128 ? 128 : 256) + " smp)";
                    } else {
                        latMsg = dev->getTypeName() + " Direct  ·  " + juce::String((int)std::round(srate / 1000.0))
                               + " kHz / " + juce::String(bs) + " smp  ·  RTL "
                               + juce::String(rtlMs, 1) + " ms  ·  CPU " + juce::String(cpuPct) + "%";
                        if (isAsio && bs <= 64)
                            latMsg += "  (tight — use 128 smp if crackling)";
                    }
                }
                g.setColour(latCol);
                g.setFont(art::uiFont(11.0f, true));
                g.drawFittedText(latMsg, latencyStripRect.reduced(10.0f, 2.0f).toNearestInt(),
                                 juce::Justification::centredLeft, 1);

                g.setColour(juce::Colour(0x18ffffff));
                g.drawHorizontalLine(static_cast<int>(pickerBottomY) + 6, 16.0f,
                                     static_cast<float>(getWidth()) - 16.0f);
            }

            void mouseDown(const juce::MouseEvent& e) override {
                if (statusStripRect.contains(e.position)) {
                    if (static_cast<bool>(holder.getMuteInputValue().getValue())) {
                        holder.getMuteInputValue().setValue(false);
                        holder.saveAudioDeviceState();
                        repaint();
                    }
                }
            }

            void resized() override {
                const juce::ScopedValueSetter<bool> guard(inResize, true);
                auto r = getLocalBounds().reduced(16, 10);
                auto topRow = r.removeFromTop(26);
                rescanBtn.setBounds(topRow.removeFromRight(72).reduced(0, 1));
                topRow.removeFromRight(8);
                muteToggle.setBounds(topRow.removeFromLeft(112));
                topRow.removeFromLeft(6);
                monoSumToggle.setBounds(topRow);

                r.removeFromTop(6);
                statusStripRect = r.removeFromTop(26).toFloat();
                r.removeFromTop(5);
                latencyStripRect = r.removeFromTop(24).toFloat();
                r.removeFromTop(8);

                // Dedicated Guitar Input & Output Pair quick selectors
                constexpr int kLabelW = 132;
                auto inRow = r.removeFromTop(26);
                guitarInLabel.setBounds(inRow.removeFromLeft(kLabelW));
                inRow.removeFromLeft(8);
                guitarInBox.setBounds(inRow);

                r.removeFromTop(6);
                auto outRow = r.removeFromTop(26);
                outPairLabel.setBounds(outRow.removeFromLeft(kLabelW));
                outRow.removeFromLeft(8);
                outPairBox.setBounds(outRow);

                pickerBottomY = static_cast<float>(outRow.getBottom());
                r.removeFromTop(14);
                selectorViewport.setBounds(r);
                updateSelectorLayout();
            }

            void childBoundsChanged(juce::Component* child) override {
                if (!inResize && child == &selector)
                    updateSelectorLayout();
            }

        private:
            enum {
                kMonoIdBase   = 1000,
                kStereoIdBase = 2000,
                kCustomId     = 9000
            };

            void changeListenerCallback(juce::ChangeBroadcaster*) override {
                refreshChannelPickers();
                updateSelectorLayout();
                repaint();
            }

            void markUserExplicitAndSave() {
                if (holder.settings != nullptr)
                    holder.settings->setValue("userExplicitAudioDriver", true);
                holder.saveAudioDeviceState();
            }

            void refreshChannelPickers() {
                const juce::ScopedValueSetter<bool> guard(updatingPickers, true);
                guitarInBox.clear(juce::dontSendNotification);
                outPairBox.clear(juce::dontSendNotification);

                auto* dev = holder.deviceManager.getCurrentAudioDevice();
                if (dev == nullptr) {
                    guitarInBox.setTextWhenNothingSelected("No audio device");
                    outPairBox.setTextWhenNothingSelected("No audio device");
                    return;
                }

                // 1) Populate Guitar Input (EVERY single physical mono channel + stereo pairs)
                const auto inNames = dev->getInputChannelNames();
                const auto actIn = dev->getActiveInputChannels();
                if (inNames.isEmpty()) {
                    guitarInBox.addItem("(No input channels on this device)", kCustomId);
                    guitarInBox.setSelectedId(kCustomId, juce::dontSendNotification);
                } else {
                    guitarInBox.addSectionHeading("Single Mono Channel (Recommended for Guitar / Bass)");
                    for (int i = 0; i < inNames.size(); ++i) {
                        const auto label = "Ch " + juce::String(i + 1) + "  —  " + inNames[i].trim() + "  (Mono)";
                        guitarInBox.addItem(label, kMonoIdBase + i);
                    }
                    if (inNames.size() >= 2) {
                        guitarInBox.addSeparator();
                        guitarInBox.addSectionHeading("Stereo Pair");
                        for (int i = 0; i + 1 < inNames.size(); i += 2) {
                            const auto label = "Ch " + juce::String(i + 1) + "+" + juce::String(i + 2)
                                             + "  —  " + inNames[i].trim() + " + " + inNames[i + 1].trim() + "  (Stereo)";
                            guitarInBox.addItem(label, kStereoIdBase + i);
                        }
                    }

                    const int nAct = actIn.countNumberOfSetBits();
                    const int first = actIn.findNextSetBit(0);
                    if (nAct == 1 && first >= 0 && first < inNames.size()) {
                        guitarInBox.setSelectedId(kMonoIdBase + first, juce::dontSendNotification);
                    } else if (nAct == 2 && first >= 0 && (first % 2) == 0 && actIn[first + 1] && (first + 1) < inNames.size()) {
                        guitarInBox.setSelectedId(kStereoIdBase + first, juce::dontSendNotification);
                    } else if (nAct > 0) {
                        guitarInBox.addSeparator();
                        guitarInBox.addItem("Custom  (Ch " + formatActiveChannelIndices(actIn) + ")", kCustomId);
                        guitarInBox.setSelectedId(kCustomId, juce::dontSendNotification);
                    } else {
                        guitarInBox.setTextWhenNothingSelected("None active — pick a channel");
                    }
                }

                // 2) Populate Output Pair (stereo pairs + mono fallback)
                const auto outNames = dev->getOutputChannelNames();
                const auto actOut = dev->getActiveOutputChannels();
                if (outNames.isEmpty()) {
                    outPairBox.addItem("(No output channels on this device)", kCustomId);
                    outPairBox.setSelectedId(kCustomId, juce::dontSendNotification);
                } else {
                    if (outNames.size() >= 2) {
                        for (int i = 0; i + 1 < outNames.size(); i += 2) {
                            const auto label = "Ch " + juce::String(i + 1) + "+" + juce::String(i + 2)
                                             + "  —  " + outNames[i].trim() + " + " + outNames[i + 1].trim();
                            outPairBox.addItem(label, kStereoIdBase + i);
                        }
                    } else {
                        outPairBox.addItem("Ch 1  —  " + outNames[0].trim(), kMonoIdBase);
                    }

                    const int nAct = actOut.countNumberOfSetBits();
                    const int first = actOut.findNextSetBit(0);
                    if (nAct == 2 && first >= 0 && (first % 2) == 0 && actOut[first + 1] && (first + 1) < outNames.size()) {
                        outPairBox.setSelectedId(kStereoIdBase + first, juce::dontSendNotification);
                    } else if (nAct == 1 && first == 0 && outNames.size() == 1) {
                        outPairBox.setSelectedId(kMonoIdBase, juce::dontSendNotification);
                    } else if (nAct > 0) {
                        outPairBox.addSeparator();
                        outPairBox.addItem("Custom  (Ch " + formatActiveChannelIndices(actOut) + ")", kCustomId);
                        outPairBox.setSelectedId(kCustomId, juce::dontSendNotification);
                    }
                }
            }

            void applyGuitarInputSelection() {
                if (updatingPickers) return;
                const int id = guitarInBox.getSelectedId();
                if (id <= 0 || id == kCustomId) return;

                auto config = holder.deviceManager.getAudioDeviceSetup();
                config.useDefaultInputChannels = false;
                config.inputChannels.clear();
                if (id >= kStereoIdBase && id < kCustomId) {
                    const int ch = id - kStereoIdBase;
                    config.inputChannels.setBit(ch, true);
                    config.inputChannels.setBit(ch + 1, true);
                    holder.getMonoSumInputsValue().setValue(false);
                } else if (id >= kMonoIdBase && id < kStereoIdBase) {
                    const int ch = id - kMonoIdBase;
                    config.inputChannels.setBit(ch, true);
                    holder.getMonoSumInputsValue().setValue(true);
                }
                holder.deviceManager.setAudioDeviceSetup(config, true);
                markUserExplicitAndSave();
            }

            void applyOutputPairSelection() {
                if (updatingPickers) return;
                const int id = outPairBox.getSelectedId();
                if (id <= 0 || id == kCustomId) return;

                auto config = holder.deviceManager.getAudioDeviceSetup();
                config.useDefaultOutputChannels = false;
                config.outputChannels.clear();
                if (id >= kStereoIdBase && id < kCustomId) {
                    const int ch = id - kStereoIdBase;
                    config.outputChannels.setBit(ch, true);
                    config.outputChannels.setBit(ch + 1, true);
                } else if (id >= kMonoIdBase && id < kStereoIdBase) {
                    config.outputChannels.setBit(id - kMonoIdBase, true);
                }
                holder.deviceManager.setAudioDeviceSetup(config, true);
                markUserExplicitAndSave();
            }

            void timerCallback() override {
                const float rawPeak = holder.getRawInputPeak();
                const float target01 = linearPeakToMeter01(rawPeak);
                if (target01 > smoothMeter01)
                    smoothMeter01 = 0.35f * smoothMeter01 + 0.65f * target01;
                else
                    smoothMeter01 = 0.84f * smoothMeter01 + 0.16f * target01;
                repaint(statusStripRect.toNearestInt().expanded(2));
                if ((++healthTick % 8) == 0)
                    repaint(latencyStripRect.toNearestInt().expanded(2));
            }

            void updateSelectorLayout() {
                const int vpW = std::max(320, selectorViewport.getWidth() - selectorViewport.getScrollBarThickness() - 4);
                const int curH = std::max(320, selector.getHeight());
                selector.setSize(vpW, curH);
            }

            juce::StandalonePluginHolder& holder;
            std::function<void()> onSaved;
            ThinAmberScrollLookAndFeel lnf;
            juce::ToggleButton muteToggle;
            juce::ToggleButton monoSumToggle;
            juce::TextButton rescanBtn;
            juce::Label guitarInLabel;
            juce::ComboBox guitarInBox;
            juce::Label outPairLabel;
            juce::ComboBox outPairBox;
            juce::Viewport selectorViewport;
            juce::AudioDeviceSelectorComponent selector;
            juce::Rectangle<float> statusStripRect;
            juce::Rectangle<float> latencyStripRect;
            float pickerBottomY = 0.0f;
            float smoothMeter01 = 0.0f;
            int healthTick = 0;
            bool inResize = false;
            bool updatingPickers = false;
        };

        class DarkAudioDialogWindow final : public juce::DialogWindow {
        public:
            DarkAudioDialogWindow(std::unique_ptr<juce::Component> content, std::function<void()> onCloseCb)
                : juce::DialogWindow("Audio & ASIO Settings", juce::Colour(0xff12151b), true, true),
                  onClose(std::move(onCloseCb)) {
                setUsingNativeTitleBar(true);
                setResizable(false, false);
                setContentOwned(content.release(), true);
                centreWithSize(getWidth(), getHeight());
                setVisible(true);
                toFront(true);
            }

            void closeButtonPressed() override {
                setVisible(false);
                if (onClose) onClose();
            }

        private:
            std::function<void()> onClose;
        };

        auto content = std::make_unique<DarkAudioSettingsContent>(*holder, [this]() {
            syncAudioRoutingAndFlags(false);
            refreshCachedSummary();
        });
        activeDialog = std::make_unique<DarkAudioDialogWindow>(std::move(content), [this]() {
            juce::MessageManager::callAsync([this]() {
                activeDialog.reset();
            });
        });
    }

    juce::String getSummary() {
        ensureAttached();
        if (cachedSummary.isEmpty())
            refreshCachedSummary();
        return cachedSummary;
    }

    void refreshCachedSummary() {
        auto* holder = juce::StandalonePluginHolder::getInstance();
        if (holder == nullptr) {
            cachedSummary.clear();
            return;
        }
        auto* dev = holder->deviceManager.getCurrentAudioDevice();
        if (dev == nullptr) {
            cachedSummary = "No Audio Device";
            return;
        }

        juce::String typeName = dev->getTypeName();
        if (typeName.containsIgnoreCase("Windows Audio (Exclusive"))
            typeName = "WASAPI Excl";
        else if (typeName.containsIgnoreCase("Windows Audio (Low"))
            typeName = "WASAPI LL";
        else if (typeName.containsIgnoreCase("Windows Audio"))
            typeName = "WASAPI";
        else if (typeName.containsIgnoreCase("DirectSound"))
            typeName = "DirectSound";

        juce::String devName = dev->getName().trim();
        if (devName.length() > 24)
            devName = devName.substring(0, 22) + "...";

        const int srKhz = static_cast<int>(std::round(dev->getCurrentSampleRate() / 1000.0));
        const int activeIns = dev->getActiveInputChannels().countNumberOfSetBits();
        const bool muted = static_cast<bool>(holder->getMuteInputValue().getValue());
        juce::String inTag = (activeIns <= 0) ? " | NO IN"
                           : muted            ? " | IN MUTED"
                                              : (" | " + formatActiveInputSummary(dev));
        cachedSummary = typeName + " - " + devName + " (" + juce::String(srKhz) + "k / "
                      + juce::String(dev->getCurrentBufferSizeSamples()) + inTag + ")";
    }

    void changeListenerCallback(juce::ChangeBroadcaster*) override {
        if (attachedHolder == nullptr)
            return;
        const auto sig = currentDeviceSignature(*attachedHolder);
        const auto prevType = lastDeviceSig.upToFirstOccurrenceOf("|", false, false);
        const auto curType  = sig.upToFirstOccurrenceOf("|", false, false);
        const bool deviceChanged = (sig != lastDeviceSig && sig.isNotEmpty());
        const bool switchedIntoAsio = deviceChanged && curType.equalsIgnoreCase("ASIO") && !prevType.equalsIgnoreCase("ASIO");
        lastDeviceSig = sig;
        syncAudioRoutingAndFlags(deviceChanged, switchedIntoAsio);
        if (deviceChanged && attachedHolder->settings != nullptr)
            attachedHolder->settings->setValue("userExplicitAudioDriver", true);
        attachedHolder->saveAudioDeviceState();
        refreshCachedSummary();
    }

    ~StandaloneAudioBridge() override {
       #if JUCE_WINDOWS
        WindowsRtAudioTuner::instance().disable();
       #endif
        activeDialog.reset();
        if (attachedHolder != nullptr) {
            attachedHolder->deviceManager.removeChangeListener(this);
            attachedHolder = nullptr;
        }
        if (installedDefaultLnf) {
            if (&juce::LookAndFeel::getDefaultLookAndFeel() == &globalLnf)
                juce::LookAndFeel::setDefaultLookAndFeel(nullptr);
            installedDefaultLnf = false;
        }
    }

private:
    static juce::String currentDeviceSignature(juce::StandalonePluginHolder& holder) {
        auto* dev = holder.deviceManager.getCurrentAudioDevice();
        if (dev == nullptr)
            return {};
        const auto setup = holder.deviceManager.getAudioDeviceSetup();
        return dev->getTypeName() + "|" + setup.inputDeviceName + "|" + setup.outputDeviceName;
    }

    void syncAudioRoutingAndFlags(bool deviceJustChanged, bool switchedIntoAsio = false) {
        if (attachedHolder == nullptr || attachedHolder->processor == nullptr)
            return;
        auto* dev = attachedHolder->deviceManager.getCurrentAudioDevice();

        if (deviceJustChanged && dev != nullptr) {
            // 1) Auto-unmute real ASIO / external interfaces (never mute guitar interfaces!)
            if (!juce::StandalonePluginHolder::isLikelyBuiltInFeedbackPair(attachedHolder->deviceManager)) {
                attachedHolder->getMuteInputValue().setValue(false);
            }

            // 2) When manually switching from WASAPI/DirectSound into ASIO, upgrade stale 44.1k/441
            //    to 48 kHz + 64/128 smp so the ASIO card immediately runs at minimum hardware latency!
            if (switchedIntoAsio && !recoveringZeroInputs) {
                const double bestSr = pickBestLowLatencySampleRate(dev->getAvailableSampleRates());
                const int bestBs = pickBestLowLatencyBufferSize(dev->getAvailableBufferSizes(), dev->getDefaultBufferSize());
                if (std::abs(dev->getCurrentSampleRate() - bestSr) > 1.0
                    || dev->getCurrentBufferSizeSamples() > 256) {
                    recoveringZeroInputs = true;
                    auto setup = attachedHolder->deviceManager.getAudioDeviceSetup();
                    setup.sampleRate = bestSr;
                    setup.bufferSize = bestBs;
                    attachedHolder->deviceManager.setAudioDeviceSetup(setup, true);
                    recoveringZeroInputs = false;
                    dev = attachedHolder->deviceManager.getCurrentAudioDevice();
                }
            }

            // 3) Guard against ASIO / USB interfaces accidentally opening with 0 input channels,
            //    and default to single mono Ch 1 instead of summing Ch 1+2 with an unused mic channel!
            if (!recoveringZeroInputs
                && dev != nullptr
                && dev->getActiveInputChannels().countNumberOfSetBits() == 0
                && dev->getInputChannelNames().size() > 0) {
                auto setup = attachedHolder->deviceManager.getAudioDeviceSetup();
                if (setup.inputDeviceName.isNotEmpty() || dev->getTypeName().containsIgnoreCase("ASIO")) {
                    recoveringZeroInputs = true;
                    if (setup.inputDeviceName.isEmpty())
                        setup.inputDeviceName = setup.outputDeviceName;
                    setup.useDefaultInputChannels = false;
                    setup.inputChannels.clear();
                    setup.inputChannels.setBit(0, true);
                    attachedHolder->deviceManager.setAudioDeviceSetup(setup, true);
                    recoveringZeroInputs = false;
                    dev = attachedHolder->deviceManager.getCurrentAudioDevice();
                }
            }
        }

        auto* proc = dynamic_cast<PedaLMProcessor*>(attachedHolder->processor.get());
        if (proc == nullptr)
            return;
        bool monoIn = false;
        if (dev != nullptr) {
            const int activeIns = dev->getActiveInputChannels().countNumberOfSetBits();
            monoIn = (activeIns == 1) || static_cast<bool>(attachedHolder->getMonoSumInputsValue().getValue());
        }
        proc->setStandaloneMonoInput(monoIn);
    }

    ThinAmberScrollLookAndFeel globalLnf;
    bool installedDefaultLnf = false;
    bool recoveringZeroInputs = false;
    juce::String lastDeviceSig;
    juce::String cachedSummary;
    juce::StandalonePluginHolder* attachedHolder = nullptr;
    std::unique_ptr<juce::DialogWindow> activeDialog;
};

struct StandaloneHookRegistrar {
    StandaloneHookRegistrar() {
        auto openFn = []() { StandaloneAudioBridge::get().openAudioDialog(); };
        juce::StandalonePluginHolder::customAudioSettingsDialogHook = openFn;
        juce::StandalonePluginHolder::customAudioInitHook = [](juce::AudioDeviceManager& dm, juce::PropertySet* settings) {
            return initLowLatencyStandaloneAudio(dm, settings);
        };
        PedaLMProcessor::registerStandaloneAudioSettingsHook(
            openFn,
            []() { return StandaloneAudioBridge::get().getSummary(); },
            []() { return StandaloneAudioBridge::get().isInputMuted(); },
            []() { StandaloneAudioBridge::get().unmuteInput(); },
            [](int extraDspSamples) { return StandaloneAudioBridge::get().getRealRoundTripLatencyMs(extraDspSamples); });
    }
};

static StandaloneHookRegistrar gStandaloneHookRegistrar;

} // namespace
} // namespace pedalm
