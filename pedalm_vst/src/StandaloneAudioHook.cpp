#include "PluginProcessor.h"
#include "HardwareArt.h"

#include <juce_audio_devices/juce_audio_devices.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_audio_plugin_client/Standalone/juce_StandaloneFilterWindow.h>

namespace pedalm {
namespace {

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
        syncMonoInputFlag();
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

        class DarkAudioSettingsContent final : public juce::Component {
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

                muteToggle.setButtonText("Mute input (prevent feedback)");
                muteToggle.setClickingTogglesState(true);
                muteToggle.getToggleStateValue().referTo(holder.getMuteInputValue());
                muteToggle.setColour(juce::ToggleButton::textColourId, juce::Colour(0xffcbd2de));
                muteToggle.setColour(juce::ToggleButton::tickColourId, art::colAmber());
                muteToggle.setColour(juce::ToggleButton::tickDisabledColourId, juce::Colour(0xff5a6375));
                addAndMakeVisible(muteToggle);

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

                setSize(540, 440);
                updatePreferredHeight();
            }

            ~DarkAudioSettingsContent() override {
                holder.saveAudioDeviceState();
                if (onSaved) onSaved();
                selector.setLookAndFeel(nullptr);
                setLookAndFeel(nullptr);
            }

            void paint(juce::Graphics& g) override {
                g.fillAll(juce::Colour(0xff12151b));
                g.setColour(juce::Colour(0x18ffffff));
                g.drawHorizontalLine(42, 16.0f, static_cast<float>(getWidth()) - 16.0f);
            }

            void resized() override {
                const juce::ScopedValueSetter<bool> guard(inResize, true);
                auto r = getLocalBounds().reduced(16, 10);
                auto topRow = r.removeFromTop(26);
                rescanBtn.setBounds(topRow.removeFromRight(72).reduced(0, 1));
                topRow.removeFromRight(8);
                muteToggle.setBounds(topRow);
                r.removeFromTop(12);
                selector.setBounds(r);
            }

            void childBoundsChanged(juce::Component* child) override {
                if (!inResize && child == &selector)
                    updatePreferredHeight();
            }

        private:
            void updatePreferredHeight() {
                const int targetH = juce::jlimit(220, 680, selector.getHeight() + 64);
                if (getHeight() != targetH)
                    setSize(getWidth(), targetH);
            }

            juce::StandalonePluginHolder& holder;
            std::function<void()> onSaved;
            ThinAmberScrollLookAndFeel lnf;
            juce::ToggleButton muteToggle;
            juce::TextButton rescanBtn;
            juce::AudioDeviceSelectorComponent selector;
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
            syncMonoInputFlag();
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
        else if (typeName.containsIgnoreCase("Windows Audio"))
            typeName = "WASAPI";
        else if (typeName.containsIgnoreCase("DirectSound"))
            typeName = "DirectSound";

        juce::String devName = dev->getName().trim();
        if (devName.length() > 26)
            devName = devName.substring(0, 24) + "...";

        const int srKhz = static_cast<int>(std::round(dev->getCurrentSampleRate() / 1000.0));
        return typeName + " - " + devName + " (" + juce::String(srKhz) + "k / "
               + juce::String(dev->getCurrentBufferSizeSamples()) + ")";
    }

    void changeListenerCallback(juce::ChangeBroadcaster*) override {
        syncMonoInputFlag();
        if (attachedHolder != nullptr)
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
    void syncMonoInputFlag() {
        if (attachedHolder == nullptr || attachedHolder->processor == nullptr)
            return;
        auto* proc = dynamic_cast<PedaLMProcessor*>(attachedHolder->processor.get());
        if (proc == nullptr)
            return;
        bool monoIn = false;
        if (auto* dev = attachedHolder->deviceManager.getCurrentAudioDevice()) {
            const int activeIns = dev->getActiveInputChannels().countNumberOfSetBits();
            monoIn = (activeIns == 1);
        }
        proc->setStandaloneMonoInput(monoIn);
    }

    ThinAmberScrollLookAndFeel globalLnf;
    bool installedDefaultLnf = false;
    juce::StandalonePluginHolder* attachedHolder = nullptr;
    std::unique_ptr<juce::DialogWindow> activeDialog;
};

struct StandaloneHookRegistrar {
    StandaloneHookRegistrar() {
        auto openFn = []() { StandaloneAudioBridge::get().openAudioDialog(); };
        juce::StandalonePluginHolder::customAudioSettingsDialogHook = openFn;
        PedaLMProcessor::registerStandaloneAudioSettingsHook(
            openFn,
            []() { return StandaloneAudioBridge::get().getSummary(); });
    }
};

static StandaloneHookRegistrar gStandaloneHookRegistrar;

} // namespace
} // namespace pedalm
