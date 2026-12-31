#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "PluginProcessor.h"
#include "HardwareArt.h"
#include "StudioStageComponent.h"
#include "LowerDeckComponent.h"
#include "GearPoolWindow.h"
#include "EarMatchModal.h"
#include <atomic>
#include <deque>
#include <functional>
#include <memory>
#include <vector>

namespace pedalm {

struct RigPresetItem {
    juce::String category;
    juce::String name;
    juce::String dsl;
};

class PedaLMEditor final : public juce::AudioProcessorEditor,
                           private juce::KeyListener,
                           private juce::Timer {
public:
    explicit PedaLMEditor(PedaLMProcessor& p);
    ~PedaLMEditor() override;

    void paint(juce::Graphics& g) override;
    void paintOverChildren(juce::Graphics& g) override;
    void resized() override;
    void parentHierarchyChanged() override;
    bool keyPressed(const juce::KeyPress& key) override;
    bool keyPressed(const juce::KeyPress& key, juce::Component* originatingComponent) override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseMove(const juce::MouseEvent& e) override;

private:
    enum class OmnibarMode { Preset, PromptInput, RenameSave };
    enum class GuardAction { None, ResetToInit, StepPresetPrev, StepPresetNext, LoadPresetIndex, NewAiPreset, GenerateNewPrompt };

    struct ChoreoStep {
        enum class Kind { ResetStageForDsl, FocusAndSpawn, HighlightRemove, RemoveBlock, InsertBlock, TuneParam, FinalizeGraph };
        Kind kind = Kind::FocusAndSpawn;
        int blockIndex = 0;
        juce::String pluginName;
        juce::String slot;
        juce::String paramSymbol;
        float rawValue = 0.5f;
        ActiveBlockInfo blockInfo;
        juce::var rawNodeVar;
        juce::var finalGraph;
        juce::String finalDsl;
        juce::String finalThink;
        juce::String finalRawText;
        juce::StringArray finalBlockNames;
        float finalTtftMs = 0.0f;
        float finalTokS = 0.0f;
    };

    void timerCallback() override;
    void layoutTopOmnibar();
    void refreshFromProcessor();
    void syncStageFromBlocks(bool preserveAnim);
    void fetchGearPoolAndPresetsAsync();
    void pollHealthAsync();

    // Expanding Preset Omnibar (PromptInput / RenameSave) & Inline Save
    void setOmnibarMode(OmnibarMode mode);
    void submitOmnibarPrompt();
    void confirmRenameSavePreset();
    juce::String currentPromptBaseline() const;
    bool hasEditedNewPrompt() const;
    void updateMakeToneButtonState();

    // One-Click Reset/Init & Unsaved Preset Guard Modal
    void requestStartAiGenerate();
    void requestGenerateWithNewPrompt(const juce::String& newPrompt);
    void startFreshAiPrompt(const juce::String& newPrompt);
    void requestInitReset();
    void executeInitReset(bool showResetToast = true);
    void openGuardModal(GuardAction action, int targetPresetIndex = -1);
    void closeGuardModal();
    void executePendingGuardAction();

    // Preset selector actions
    void requestStepPreset(int delta);
    void requestLoadPresetAt(int index);
    void loadPresetAt(int index);
    void stepPreset(int delta);
    void showPresetMenu();
    void savePresetWithName(const juce::String& customName, std::function<void()> afterSaved = {});

    // AI streaming orchestration & Codex Git multi-turn / revert
    void runStreamOrchestrateAsync(const juce::String& prompt,
                                   bool isFollowUp,
                                   const juce::Array<juce::var>& history = {},
                                   const juce::String& currentDslOverride = {},
                                   bool isRegenerate = false);
    void submitBotFollowUp(const juce::String& followUpPrompt);
    void stopActiveGeneration();
    void revertToCommit(int commitIndex);
    void queueMultiTurnDiffChoreo(const std::vector<ActiveBlockInfo>& prevBlocks,
                                  const ChoreoStep& doneStep);
    void processChoreoQueue();

    // Manual rig actions
    void spawnGearManually(const juce::String& pluginName);
    void spawnGearFromDrop(const GearPoolItem& item, const StudioStageComponent::ExternalDropTarget& drop);
    void removeBlockAt(int blockIndex);
    void applyDslAsync(const juce::String& dsl,
                       const juce::String& titleOverride = {},
                       bool pushUndo = true,
                       bool applyCustomEdges = false,
                       std::vector<std::pair<int, int>> customEdges = {});
    void pushUndoState(const juce::String& dsl);
    void performUndo();
    void performRedo();
    void recallOrStoreSnap(int slotIdx, bool storeMode);

    // Popups & utility (Embedded Gear Settings Modal, Ear Match Modal, Settings Popover, About, Guard, Warm-up, Toast)
    void toggleAddGearModal(bool show, int initialTab = 0);
    void toggleEarMatchModal(bool show, bool resetFresh = false);
    void handleEarInitCompleted(const EarInitResult& res);
    void applyLiveEarRefineParams(const juce::String& newDsl, const juce::var& changedParams);
    void toggleSettingsPopover(bool show);
    void toggleAboutModal(bool show);
    void toggleDslPopover(bool show);
    void switchComputeDeviceAsync(const juce::String& device);
    void updateTemperatureAsync(float temp);
    void refreshKvCacheAsync(const juce::String& reasonMsg, bool showFirstLaunchModal = false);
    void showToast(const juce::String& msg, int durationTicks = 240);

    PedaLMProcessor& processor;
    ThinAmberScrollLookAndFeel studioLnf;

    // --- Top Navigation Bar ---
    struct MakeToneButton final : public juce::Button {
        MakeToneButton() : juce::Button("Generate") {
            setMouseCursor(juce::MouseCursor::PointingHandCursor);
        }
        void setThinking(bool t) { thinking = t; repaint(); }
        void setRegenerateMode(bool r) { if (regenerateMode != r) { regenerateMode = r; repaint(); } }
        void setPromptCue(bool cue, float pulsePhase) { promptCue = cue; phase = pulsePhase; repaint(); }
        void paintButton(juce::Graphics& g, bool highlighted, bool down) override {
            auto full = getLocalBounds().toFloat();
            const float beat = promptCue ? (0.5f + 0.5f * std::sin(phase)) : 0.0f;
            const float bounceY = promptCue ? (-std::abs(std::sin(phase)) * 2.2f) : 0.0f;
            auto b = full.reduced(2.5f, 3.0f).translated(0.0f, bounceY);
            const juce::String lbl = thinking ? "Stop" : (regenerateMode ? "Regenerate" : "Generate");

            if (promptCue && !thinking) {
                g.setColour(art::colAmber().withAlpha(0.14f + 0.16f * beat));
                g.fillRoundedRectangle(b.expanded(2.0f), 7.5f);
                juce::ColourGradient cueGrad(art::colAmber().brighter(0.10f * beat), b.getX(), b.getY(),
                                             juce::Colour(0xffc9851d), b.getX(), b.getBottom(), false);
                g.setGradientFill(cueGrad);
                g.fillRoundedRectangle(b, 6.0f);
                g.setColour(juce::Colour(0xffffecb3).withAlpha(0.50f + 0.30f * beat));
                g.drawRoundedRectangle(b, 6.0f, 1.2f);
                g.setColour(juce::Colour(0xff111318));
                g.setFont(art::displayFont(12.2f, true, 0.05f));
                g.drawText(lbl, b.reduced(6.0f, 0.0f).toNearestInt(),
                           juce::Justification::centred, true);
                return;
            }

            if (thinking) {
                const auto stopCol = juce::Colour(0xffe05252);
                const auto bg = down ? stopCol.withAlpha(0.30f)
                              : highlighted ? stopCol.withAlpha(0.22f)
                                            : juce::Colour(0xff20171b);
                g.setColour(bg);
                g.fillRoundedRectangle(b, 6.0f);
                g.setColour(highlighted ? stopCol : stopCol.withAlpha(0.75f));
                g.drawRoundedRectangle(b, 6.0f, 1.05f);
                const float sq = 8.0f;
                const float cx = b.getCentreX() - 20.0f;
                g.setColour(stopCol);
                g.fillRoundedRectangle(cx - sq * 0.5f, b.getCentreY() - sq * 0.5f, sq, sq, 1.8f);
                g.setColour(juce::Colour(0xfff4f6fa));
                g.setFont(art::displayFont(12.2f, true, 0.05f));
                g.drawText(lbl, b.withTrimmedLeft(14.0f).toNearestInt(),
                           juce::Justification::centred, true);
                return;
            }

            const auto bg = down        ? juce::Colour(0x30e5a93b)
                          : highlighted ? juce::Colour(0xff252a35)
                                        : juce::Colour(0xff1a1f28);
            g.setColour(bg);
            g.fillRoundedRectangle(b, 6.0f);
            g.setColour(highlighted ? art::colAmber() : art::colAmber().withAlpha(0.50f));
            g.drawRoundedRectangle(b, 6.0f, 1.0f);
            g.setColour(juce::Colour(0xfff1f4f9));
            g.setFont(art::displayFont(12.2f, true, 0.05f));
            g.drawText(lbl, b.reduced(6.0f, 0.0f).toNearestInt(),
                       juce::Justification::centred, true);
        }
        bool thinking = false;
        bool regenerateMode = false;
        bool promptCue = false;
        float phase = 0.0f;
    };

    // Transparent minimalist container for the 3 dark chain-edit buttons on top-right of the white studio stage
    struct StageToolsPill final : public juce::Component {
        void paint(juce::Graphics&) override {}
    };

    // Unified, quiet monochrome studio overlay container for ALL modals & popovers
    struct FrostedOverlayBox final : public juce::Component {
        std::function<void(juce::Graphics&, juce::Rectangle<float>)> onPaintContent;
        void paint(juce::Graphics& g) override {
            auto r = getLocalBounds().toFloat().reduced(2.0f);
            g.setColour(juce::Colour(0x52000000));
            g.fillRoundedRectangle(r.translated(0.0f, 6.0f), 8.0f);
            g.setColour(juce::Colour(0xf712151b));
            g.fillRoundedRectangle(r, 8.0f);
            g.setColour(juce::Colour(0x22ffffff));
            g.drawRoundedRectangle(r.reduced(0.5f), 8.0f, 1.0f);
            if (onPaintContent)
                onPaintContent(g, r);
        }
    };

    // Unified flat studio modal button (restrained monochrome, zero flashy neon/glow)
    struct PillToggleButton final : public juce::Button {
        explicit PillToggleButton(const juce::String& text) : juce::Button(text), title(text) {
            setMouseCursor(juce::MouseCursor::PointingHandCursor);
        }
        void setSelected(bool s) { if (selected != s) { selected = s; repaint(); } }
        void setDanger(bool d) { danger = d; repaint(); }
        void paintButton(juce::Graphics& g, bool highlighted, bool down) override {
            auto b = getLocalBounds().toFloat().reduced(0.5f);
            if (selected) {
                const auto fill = down ? juce::Colour(0xffd4dae4)
                                       : (highlighted ? juce::Colour(0xfff5f7fa) : juce::Colour(0xffe6eaf0));
                g.setColour(fill);
                g.fillRoundedRectangle(b, 5.0f);
                g.setColour(juce::Colour(0xff12151b));
                g.setFont(art::uiFont(11.4f, true, 0.02f));
                g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
                return;
            }
            if (danger) {
                g.setColour(down ? juce::Colour(0x28d97777) : (highlighted ? juce::Colour(0x1ad97777) : juce::Colour(0xff181c24)));
                g.fillRoundedRectangle(b, 5.0f);
                g.setColour(highlighted ? juce::Colour(0x66d97777) : juce::Colour(0x36d97777));
                g.drawRoundedRectangle(b, 5.0f, 0.9f);
                g.setColour(highlighted ? juce::Colour(0xfff09898) : juce::Colour(0xffd98282));
                g.setFont(art::uiFont(11.3f, false, 0.02f));
                g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
                return;
            }
            g.setColour(down ? juce::Colour(0xff252b36) : (highlighted ? juce::Colour(0xff1f242e) : juce::Colour(0xff181c24)));
            g.fillRoundedRectangle(b, 5.0f);
            g.setColour(highlighted ? juce::Colour(0x34ffffff) : juce::Colour(0x1cffffff));
            g.drawRoundedRectangle(b, 5.0f, 0.9f);
            g.setColour(highlighted ? juce::Colour(0xfff1f4f9) : juce::Colour(0xffbcc4d2));
            g.setFont(art::uiFont(11.3f, false, 0.02f));
            g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
        }
        juce::String title;
        bool selected = false;
        bool danger = false;
    };

    // Click-outside dim scrim behind embedded modal overlays
    struct ModalScrim final : public juce::Component {
        std::function<void()> onClicked;
        void paint(juce::Graphics& g) override {
            g.fillAll(juce::Colour(0x58000000));
        }
        void mouseDown(const juce::MouseEvent&) override {
            if (onClicked) onClicked();
        }
    };

    StudioIconButton presetSaveBtn{ "SavePreset", IconKind::Save, "Save" };
    StudioIconButton presetPrevBtn{ "PrevPreset", IconKind::Prev, "Previous" };
    StudioIconButton presetNextBtn{ "NextPreset", IconKind::Next, "Next" };
    StudioIconButton presetMenuBtn{ "PresetMenu", IconKind::Dropdown, "Presets" };

    juce::TextEditor omnibarInput;
    StudioIconButton omnibarCloseBtn{ "CloseOmnibar", IconKind::Close };
    juce::TextEditor renameInput;
    StudioIconButton renameConfirmBtn{ "ConfirmRename", IconKind::Check, "Save" };
    StudioIconButton renameCancelBtn{ "CancelRename", IconKind::Close, "Cancel" };

    MakeToneButton makeToneBtn;
    StudioIconButton earMatchBtn{ "EarMatch", IconKind::Ear, "Ear Tone Match (Audio -> Rig)" };
    StudioIconButton audioDeviceBtn{ "AudioSettings", IconKind::AudioDevice, "Audio / ASIO Settings" };
    StudioIconButton aboutBtn{ "About", IconKind::Info, "About" };
    StudioIconButton scannerBtn{ "GearSettings", IconKind::Scanner, "Gear Settings" };
    StudioIconButton settingsBtn{ "Settings", IconKind::Settings, "Settings" };

    juce::Rectangle<float> topBarRect;
    juce::Rectangle<float> presetBoxRect;
    OmnibarMode omnibarMode = OmnibarMode::Preset;
    float omnibarExpand = 0.0f;
    float makeTonePulsePhase = 0.0f;

    // Post-query Omnibar lock & Unsaved Preset Guard state
    bool aiSessionStarted = false;
    juce::String firstTurnQuery;
    bool hasUnsavedTone = false;

    juce::String currentPresetCategory;
    juce::String currentPresetName{ "Init" };
    std::vector<RigPresetItem> presets;
    int activePresetIdx = -1;
    juce::String activeComputeDevice{ "gpu" };
    juce::String activeDeviceLabel{ "GPU" };
    float activeTemperature = 0.0f;

    // Live Performance Telemetry (displayed in About/README & subtle bottom micro-strip)
    float lastVramMb = 0.0f;
    float lastTtftMs = 0.0f;
    float lastTokS = 0.0f;
    juce::String kvCacheStatus{ "uninitialized" };
    int kvCacheTokens = 0;
    float kvCacheRestoreMs = 0.0f;
    bool kvCacheNeedsRefresh = false;
    bool kvCacheNeedsFirstBuild = false;
    bool prebaked121Available = false;
    bool firstLaunchKvTriggered = false;

    // --- Upper Hero: UE5 Blueprint DAG Stage + Minimalist Top-Right Chain Edit Controls ---
    StudioStageComponent studioStage;
    StageToolsPill stageToolsPill;
    StudioIconButton clearChainBtn{ "ClearChain", IconKind::Trash, "Clear" };
    StudioIconButton undoBtn{ "Undo", IconKind::Undo, "Undo" };
    StudioIconButton redoBtn{ "Redo", IconKind::Redo, "Redo" };

    // --- Mid Control Hairline Strip (`GEARS` + `+` on Left) ---
    juce::Rectangle<float> midStripRect;
    StudioIconButton addBlockBtn{ "AddBlock", IconKind::Plus, "Add new gear" };

    // --- Lower Frosted-Glass Sliding Deck ---
    LowerDeckComponent lowerDeck;

    // --- Bottom I/O, Quick Snap & Micro-Telemetry Bar ---
    juce::Rectangle<float> bottomBarRect;
    juce::Slider inTrimSlider;
    juce::Slider outGainSlider;
    StudioIconButton muteBtn{ "Mute", IconKind::Speaker, "Mute" };
    struct SnapSlotButton final : public juce::Button {
        explicit SnapSlotButton(int idx) : juce::Button(juce::String(idx + 1)), label(juce::String(idx + 1)) {
            setMouseCursor(juce::MouseCursor::PointingHandCursor);
        }
        void setState(bool isActive, bool hasStored) { active = isActive; stored = hasStored; repaint(); }
        void paintButton(juce::Graphics& g, bool highlighted, bool down) override {
            auto b = getLocalBounds().toFloat().reduced(0.5f);
            const auto bg = active      ? art::colAmber().withAlpha(0.18f)
                          : down        ? juce::Colour(0x22ffffff)
                          : highlighted ? juce::Colour(0x14ffffff)
                                        : juce::Colour(0xff171b22);
            g.setColour(bg);
            g.fillRoundedRectangle(b, 5.0f);
            g.setColour(active ? art::colAmber() : (stored ? juce::Colour(0x36ffffff) : juce::Colour(0x16ffffff)));
            g.drawRoundedRectangle(b, 5.0f, active ? 1.2f : 0.9f);
            g.setColour(active ? art::colAmber() : (stored ? juce::Colour(0xffe5e9f2) : juce::Colour(0xff7d8596)));
            g.setFont(art::displayFont(11.6f, active, 0.04f));
            g.drawText(label, b.toNearestInt(), juce::Justification::centred, false);
            if (stored && !active) {
                g.setColour(art::colAmber().withAlpha(0.8f));
                g.fillEllipse(b.getCentreX() - 1.5f, b.getBottom() - 4.5f, 3.0f, 3.0f);
            }
        }
        juce::String label;
        bool active = false;
        bool stored = false;
    };
    std::vector<std::unique_ptr<SnapSlotButton>> snapButtons;
    juce::String snapDsls[8];
    int activeSnapIdx = -1;

    // --- Unified Studio Settings Popover (Zero NDSP/Pool prior!) ---
    bool settingsPopoverOpen = false;
    FrostedOverlayBox settingsPopoverBox;
    juce::Slider tempSlider;
    PillToggleButton devGpuBtn{ "GPU" };
    PillToggleButton devCpuBtn{ "CPU" };
    PillToggleButton refreshKvBtn{ "Rebuild Cache" };
    PillToggleButton openAudioSettingsBtn{ "Audio / ASIO" };
    PillToggleButton openScannerSettingsBtn{ "Gear Settings" };
    PillToggleButton openAboutSettingsBtn{ "About" };

    // --- Unified About Modal ---
    bool aboutModalOpen = false;
    FrostedOverlayBox aboutModalBox;
    StudioIconButton aboutCloseBtn{ "CloseAbout", IconKind::Close };

    // --- Unified Confirmation Modal ---
    bool guardModalOpen = false;
    GuardAction pendingGuardAction = GuardAction::None;
    int pendingGuardPresetIdx = -1;
    juce::String pendingNewPrompt;
    GuardAction afterRenameGuardAction = GuardAction::None;
    int afterRenamePresetIdx = -1;
    juce::String afterRenameNewPrompt;
    FrostedOverlayBox guardModalBox;
    PillToggleButton guardSaveBtn{ "Save" };
    PillToggleButton guardDiscardBtn{ "Reset" };
    PillToggleButton guardCancelBtn{ "Cancel" };

    // --- Unified First-Launch Setup Modal ---
    bool kvWarmupModalOpen = false;
    bool kvWarmupInProgress = false;
    bool kvPeerBuilding = false;
    int kvWarmupProgressPct = 0;
    float kvWarmupPhase = 0.0f;
    int kvWarmupAutoCloseTicks = 0;
    juce::String kvWarmupDetail;
    FrostedOverlayBox kvWarmupModalBox;
    PillToggleButton kvWarmupDismissBtn{ "Hide" };

    // --- Embedded "Add new gear" Modal (inside main RigBot window) ---
    bool addGearModalOpen = false;
    ModalScrim addGearScrim;
    std::unique_ptr<AddGearModalComponent> addGearModal;

    // --- Embedded "Ear Tone Match" Modal (Audio -> Rig + Live User Play Refinement) ---
    bool earMatchModalOpen = false;
    ModalScrim earMatchScrim;
    std::unique_ptr<EarMatchModal> earMatchModal;
    juce::String pendingEarRefineSessionId;
    juce::String pendingEarRefineLabel;
    float pendingEarRefineInitSim = 0.0f;

    // --- Optional Floating Code Popover ---
    bool dslPopoverOpen = false;
    FrostedOverlayBox dslPopoverBox;
    juce::TextEditor dslEditor;
    juce::TextButton dslApplyBtn{ "Apply" };
    StudioIconButton dslCloseBtn{ "CloseDsl", IconKind::Close };

    // --- Transient Studio Toast Banner ---
    juce::String toastText;
    int toastTicksLeft = 0;

    // --- Drag-Out Ghost Preview State (from Lower Deck -> Upper Blueprint Stage) ---
    bool deckDragActive = false;
    HardwareVisualSpec deckDragVisual;
    juce::Point<float> deckDragEditorPos;
    StudioStageComponent::ExternalDropTarget deckDropTarget;
    juce::Component::SafePointer<juce::Component> listenedTopLevel;

    // --- Gear Pool & AI Streaming Choreography State ---
    std::vector<GearPoolItem> gearCatalog;
    std::vector<ActiveBlockInfo> streamingShadowBlocks;
    std::vector<ActiveBlockInfo> prevBlocksBeforeTurn;
    bool currentStreamIsDiffEdit = false;
    std::deque<ChoreoStep> choreoQueue;
    int choreoCooldown = 0;

    std::vector<juce::String> undoStack;
    std::vector<juce::String> redoStack;

    float inMeter = 0.0f;
    float outMeter = 0.0f;
    int pollTick = 0;
    bool backendReady = false;
    std::shared_ptr<std::atomic<bool>> editorAlive = std::make_shared<std::atomic<bool>>(true);
    std::shared_ptr<std::atomic<bool>> activeGenCancelFlag;
    std::atomic<bool> busy{ false };
    bool autoStarted = false;
    bool inventorySynced = false;
    bool healthPolling = false;
    bool catalogLoaded = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(PedaLMEditor)
};

} // namespace pedalm
