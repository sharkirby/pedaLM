#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "HardwareArt.h"
#include "PluginProcessor.h"
#include <atomic>
#include <functional>
#include <memory>
#include <vector>

namespace pedalm {

struct EarDetectedSegment {
    juce::String id;
    juce::String label;
    juce::String role;
    juce::String gainTag;
    float windowStartS = 0.0f;
    float energyShare = 1.0f;
    float crestDb = 10.0f;
    float centroidHz = 1500.0f;
    juce::String previewWavB64;
};

struct EarInitResult {
    bool ok = false;
    juce::String sessionId;
    juce::String modelTag;
    juce::String think;
    juce::String dsl;
    juce::String rawText;
    juce::String sourceLabel;
    float initSimEst = 0.0f;
    juce::String error;
};

class EarMatchModal final : public juce::Component,
                            private juce::Timer {
public:
    enum class Stage {
        ChooseSource,
        Separating,
        SelectSegment,
        Listening,
        LiveRefine
    };

    explicit EarMatchModal(PedaLMProcessor& proc);
    ~EarMatchModal() override;

    void openFresh();
    void enterLiveRefineStage(const juce::String& sessionId,
                              const juce::String& sourceLabel,
                              float initSimEst);
    void cancelAllWork();
    void releaseEarVramAsync();
    bool isNativeOffline() const;
    Stage getStage() const { return stage; }
    juce::String getEarServerUrl() const;

    void paint(juce::Graphics& g) override;
    void resized() override;

    // Callbacks into PedaLMEditor (all invoked on Message Thread!)
    std::function<void()> onRequestClose;
    std::function<void(const juce::String& promptLabel)> onBeginListening;
    std::function<void(const EarInitResult& res)> onEarInitCompleted;
    std::function<void(const juce::String& err)> onEarInitFailed;
    std::function<void(const juce::String& newDsl, const juce::var& changedParams)> onLiveRefineParamsUpdated;

private:
    struct StudioCardButton final : public juce::Button {
        StudioCardButton(const juce::String& t, const juce::String& sub, IconKind k)
            : juce::Button(t), title(t), subtitle(sub), icon(k) {
            setMouseCursor(juce::MouseCursor::PointingHandCursor);
        }
        void paintButton(juce::Graphics& g, bool highlighted, bool down) override;
        juce::String title;
        juce::String subtitle;
        IconKind icon;
    };

    struct ActionPillButton final : public juce::Button {
        explicit ActionPillButton(const juce::String& t, bool primary = false)
            : juce::Button(t), label(t), isPrimary(primary) {
            setMouseCursor(juce::MouseCursor::PointingHandCursor);
        }
        void setLabel(const juce::String& s) { label = s; repaint(); }
        void setSelected(bool s) { selected = s; repaint(); }
        void paintButton(juce::Graphics& g, bool highlighted, bool down) override;
        juce::String label;
        bool isPrimary = false;
        bool selected = false;
    };

    void timerCallback() override;
    void setStage(Stage s);
    void checkServerHealthAsync();
    void pickAudioFile(bool fullSongMode);
    void runFullSongSeparateAsync(const juce::File& file);
    void runEarMatchInitAsync(const juce::String& sessionId,
                              const juce::String& segmentId,
                              const juce::File& directFile,
                              const juce::String& sourceLabel);
    void triggerLiveOptStepAsync(bool useBuiltinProbe);
    void rebuildSegmentRows();
    void layoutCurrentStage();

    PedaLMProcessor& processor;
    Stage stage = Stage::ChooseSource;

    // Server connection ("native" = 100% built-in offline zero-Python engine!)
    juce::String earServerUrl{ "native" };
    bool showRemoteUrlBox = false;
    bool serverReachable = false;
    juce::String serverModelTag;
    juce::String activeInstrument{ "electric guitar" };

    // Active matching session state
    juce::String activeSessionId;
    juce::String activeSourceLabel;
    std::vector<EarDetectedSegment> segments;
    int selectedSegmentIdx = 0;
    int playingPreviewIdx = -1;

    // Live Refine state
    float currentSim = 0.0f;
    float bestSim = 0.0f;
    float targetThreshold = 0.90f;
    int refineRound = 0;
    bool refinePaused = false;
    bool refineInFlight = false;
    bool refineReachedGoal = false;
    juce::String refineStatusMsg;
    juce::StringArray refineLogLines;
    float animPhase = 0.0f;

    std::shared_ptr<std::atomic<bool>> aliveFlag = std::make_shared<std::atomic<bool>>(true);
    std::shared_ptr<std::atomic<bool>> activeTaskCancel;
    std::unique_ptr<juce::FileChooser> fileChooser;

    // Shared header controls
    StudioIconButton closeBtn{ "EarClose", IconKind::Close, "Close" };
    juce::TextEditor urlEditor;

    // Stage 1: ChooseSource
    ActionPillButton instGuitarBtn{ "Electric Guitar", false };
    ActionPillButton instBassBtn{ "Electric Bass", false };
    StudioCardButton dryGuitarCard{ "Isolated / Dry Guitar", "Single guitar clip or dry DI. Skips separation and matches tone directly.", IconKind::Ear };
    StudioCardButton fullSongCard{ "Full Song", "Runs BS-RoFormer guitar separation, then lets you choose which guitar segment to match.", IconKind::BrandWave };

    // Stage 2: Separating
    ActionPillButton cancelSepBtn{ "Cancel", false };
    juce::String separatingFileName;

    // Stage 3: SelectSegment
    struct SegmentRow {
        std::unique_ptr<ActionPillButton> selectBtn;
        std::unique_ptr<ActionPillButton> previewBtn;
    };
    std::vector<SegmentRow> segmentRows;
    ActionPillButton backToSourceBtn{ "Back", false };
    ActionPillButton matchSegmentBtn{ "Match Selected Guitar", true };

    // Stage 4: LiveRefine
    juce::Slider thresholdSlider;
    ActionPillButton pauseResumeBtn{ "Pause", false };
    ActionPillButton builtinRefineBtn{ "Refine w/ Built-in Sample", false };
    ActionPillButton doneManualBtn{ "Done / Tune Manually", true };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(EarMatchModal)
};

} // namespace pedalm
