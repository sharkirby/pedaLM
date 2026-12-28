#include "PluginProcessor.h"
#include "HardwareArt.h"

#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>
#include <cmath>

namespace pedalm {
namespace {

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

class StandaloneAudioBridge final : private juce::ChangeListener,
                                    private juce::DeletedAtShutdown {
public:
    static StandaloneAudioBridge& get() {
        static auto* inst = new StandaloneAudioBridge();
        return *inst;
    }

    void ensureAttached() {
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
        }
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
                           false,     // showChannelsAsStereoPairs = false -> pick Mono Input 1 / Input 2 individually!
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

                monoSumToggle.setButtonText("Mono guitar (sum active inputs)");
                monoSumToggle.setTooltip("Routes any active input jack (e.g. Hi-Z Input 1, Input 2, or ASIO Ch 3/4) to centered L+R");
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
                addAndMakeVisible(selector);

                setSize(560, 480);
                updatePreferredHeight();
                startTimerHz(30);
            }

            ~DarkAudioSettingsContent() override {
                stopTimer();
                holder.saveAudioDeviceState();
                if (onSaved) onSaved();
                selector.setLookAndFeel(nullptr);
                setLookAndFeel(nullptr);
            }

            void paint(juce::Graphics& g) override {
                g.fillAll(juce::Colour(0xff12151b));

                // Live Input Signal & Status Strip (works identically on ASIO, WASAPI & DirectSound!)
                g.setColour(juce::Colour(0xff0d1016));
                g.fillRoundedRectangle(statusStripRect, 6.0f);
                g.setColour(juce::Colour(0x20ffffff));
                g.drawRoundedRectangle(statusStripRect.reduced(0.5f), 6.0f, 1.0f);

                auto sr = statusStripRect.reduced(10.0f, 5.0f);
                g.setColour(art::colTextMuted());
                g.setFont(art::displayFont(10.2f, true, 0.08f));
                g.drawText("INPUT", sr.removeFromLeft(44.0f).toNearestInt(), juce::Justification::centredLeft);

                auto badgeRect = sr.removeFromRight(188.0f);
                sr.removeFromRight(10.0f);

                // Perceptual dB live input bar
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

                // Clear diagnostic status badge (clickable to unmute if muted)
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
                    const auto chStr = formatActiveChannelIndices(dev->getActiveInputChannels());
                    badgeTxt = "LIVE  IN " + chStr + (monoSum ? " (MONO)" : " (ST)");
                    badgeCol = juce::Colour(0xff34d399);
                }

                g.setColour(badgeCol);
                g.setFont(art::displayFont(10.2f, true, 0.05f));
                g.drawFittedText(badgeTxt, badgeRect.toNearestInt(), juce::Justification::centredRight, 1);

                g.setColour(juce::Colour(0x18ffffff));
                g.drawHorizontalLine(static_cast<int>(statusStripRect.getBottom()) + 7, 16.0f,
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
                muteToggle.setBounds(topRow.removeFromLeft(116));
                topRow.removeFromLeft(6);
                monoSumToggle.setBounds(topRow);

                r.removeFromTop(8);
                statusStripRect = r.removeFromTop(28).toFloat();
                r.removeFromTop(14);
                selector.setBounds(r);
            }

            void childBoundsChanged(juce::Component* child) override {
                if (!inResize && child == &selector)
                    updatePreferredHeight();
            }

        private:
            void timerCallback() override {
                const float rawPeak = holder.getRawInputPeak();
                const float target01 = linearPeakToMeter01(rawPeak);
                if (target01 > smoothMeter01)
                    smoothMeter01 = 0.35f * smoothMeter01 + 0.65f * target01;
                else
                    smoothMeter01 = 0.84f * smoothMeter01 + 0.16f * target01;
                repaint(statusStripRect.toNearestInt().expanded(2));
            }

            void updatePreferredHeight() {
                const int targetH = juce::jlimit(256, 720, selector.getHeight() + 100);
                if (getHeight() != targetH)
                    setSize(getWidth(), targetH);
            }

            juce::StandalonePluginHolder& holder;
            std::function<void()> onSaved;
            ThinAmberScrollLookAndFeel lnf;
            juce::ToggleButton muteToggle;
            juce::ToggleButton monoSumToggle;
            juce::TextButton rescanBtn;
            juce::AudioDeviceSelectorComponent selector;
            juce::Rectangle<float> statusStripRect;
            float smoothMeter01 = 0.0f;
            bool inResize = false;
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
        });
        activeDialog = std::make_unique<DarkAudioDialogWindow>(std::move(content), [this]() {
            juce::MessageManager::callAsync([this]() {
                activeDialog.reset();
            });
        });
    }

    juce::String getSummary() {
        ensureAttached();
        auto* holder = juce::StandalonePluginHolder::getInstance();
        if (holder == nullptr)
            return {};
        auto* dev = holder->deviceManager.getCurrentAudioDevice();
        if (dev == nullptr)
            return "No Audio Device";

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
                                              : (" | " + juce::String(activeIns) + "in");
        return typeName + " - " + devName + " (" + juce::String(srKhz) + "k / "
               + juce::String(dev->getCurrentBufferSizeSamples()) + inTag + ")";
    }

    void changeListenerCallback(juce::ChangeBroadcaster*) override {
        if (attachedHolder == nullptr)
            return;
        const auto sig = currentDeviceSignature(*attachedHolder);
        const bool deviceChanged = (sig != lastDeviceSig && sig.isNotEmpty());
        lastDeviceSig = sig;
        syncAudioRoutingAndFlags(deviceChanged);
        attachedHolder->saveAudioDeviceState();
    }

    ~StandaloneAudioBridge() override {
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

    void syncAudioRoutingAndFlags(bool deviceJustChanged) {
        if (attachedHolder == nullptr || attachedHolder->processor == nullptr)
            return;
        auto* dev = attachedHolder->deviceManager.getCurrentAudioDevice();

        // 1) If the user just selected a real ASIO driver or a non-laptop-mic audio interface,
        //    automatically unmute input so plugging in a guitar immediately works!
        if (deviceJustChanged && dev != nullptr) {
            if (!juce::StandalonePluginHolder::isLikelyBuiltInFeedbackPair(attachedHolder->deviceManager)) {
                attachedHolder->getMuteInputValue().setValue(false);
            }

            // 2) Guard against ASIO / USB interfaces accidentally opening with 0 input channels
            //    even though hardware inputs exist!
            if (!recoveringZeroInputs
                && dev->getActiveInputChannels().countNumberOfSetBits() == 0
                && dev->getInputChannelNames().size() > 0) {
                auto setup = attachedHolder->deviceManager.getAudioDeviceSetup();
                if (setup.inputDeviceName.isNotEmpty() || dev->getTypeName().containsIgnoreCase("ASIO")) {
                    recoveringZeroInputs = true;
                    if (setup.inputDeviceName.isEmpty())
                        setup.inputDeviceName = setup.outputDeviceName;
                    setup.useDefaultInputChannels = false;
                    setup.inputChannels.clear();
                    setup.inputChannels.setRange(0, juce::jmin(2, dev->getInputChannelNames().size()), true);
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
    juce::StandalonePluginHolder* attachedHolder = nullptr;
    std::unique_ptr<juce::DialogWindow> activeDialog;
};

struct StandaloneHookRegistrar {
    StandaloneHookRegistrar() {
        auto openFn = []() { StandaloneAudioBridge::get().openAudioDialog(); };
        juce::StandalonePluginHolder::customAudioSettingsDialogHook = openFn;
        PedaLMProcessor::registerStandaloneAudioSettingsHook(
            openFn,
            []() { return StandaloneAudioBridge::get().getSummary(); },
            []() { return StandaloneAudioBridge::get().isInputMuted(); },
            []() { StandaloneAudioBridge::get().unmuteInput(); });
    }
};

static StandaloneHookRegistrar gStandaloneHookRegistrar;

} // namespace
} // namespace pedalm
