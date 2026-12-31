#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "HardwareArt.h"
#include <functional>
#include <memory>
#include <vector>

namespace pedalm {

struct StageBlockVisual {
    int blockIndex = 0;
    int colIndex = 0;
    int branchRow = 0;      // 0 = main/top, 1 = bottom parallel branch
    int totalBranches = 1;  // 1 = serial, 2+ = parallel split
    HardwareVisualSpec visual;
    float spawnAnim = 1.0f; // 0 -> 1 spring pop-in
    float pulseAnim = 0.0f; // brief glow pulse on spawn / AI param tweak

    // World-space UE5 Blueprint node geometry (with smooth elastic target for insert stretch)
    juce::Point<float> worldCenter;
    juce::Point<float> targetWorldCenter;
    juce::Point<float> worldSize{ 110.0f, 110.0f };
    juce::Point<float> dodgeOffset{ 0.0f, 0.0f };       // Magnetic parting offset while hovering INSERT
    juce::Point<float> targetDodgeOffset{ 0.0f, 0.0f };
    bool hasCustomWorldPos = false;
    bool hasWorldPosInit = false;

    // Cached screen-space geometry (computed from worldCenter/worldSize + pan/zoom)
    juce::Rectangle<float> paintedRect;
};

struct ToneVersionCommit {
    juce::String userPrompt;
    juce::String thinkText;
    juce::String dsl;
    juce::String assistantRaw;
    juce::var compiledGraph;
    juce::StringArray blockNames;
    bool isStreaming = false;
};

class StudioStageComponent final : public juce::Component,
                                   private juce::Timer {
public:
    StudioStageComponent();
    ~StudioStageComponent() override;

    struct ExternalDropTarget {
        bool overStage = false;
        bool snapToWire = false;
        int wireEdgeIndex = -1; // >=0 index in graphEdges; -2 = empty-stage dry IN->OUT wire
        int wireSrcNode = -1;   // -1 = IN, >=0 = blockIdx
        int wireDstNode = -2;   // -2 = OUT, >=0 = blockIdx
        juce::Point<float> stageLocalPos;
        juce::Point<float> worldPos;
        juce::Point<float> snapPointScreen;
    };

    void setBlocks(const std::vector<StageBlockVisual>& blocks, bool preserveAnimForMatching = true);
    void appendAnimatedBlock(StageBlockVisual block);
    void insertAnimatedBlock(int insertIndex, StageBlockVisual block);
    void removeAnimatedBlock(int removeIndex);
    void spawnBlockAtWorldPos(StageBlockVisual block,
                              juce::Point<float> worldPos,
                              const std::vector<std::pair<int, int>>& updatedEdges);
    std::vector<std::pair<int, int>> removeBlockPreservingDag(int removeIndex);
    void pulseBlock(int blockIndex);
    void updateBlockKnobRaw(int blockIndex, int paramIndex, float newRaw, bool triggerPulse = true);
    void updateBlockBypass(int blockIndex, bool bypassed);
    void setSelectedBlock(int blockIndex);
    int getSelectedBlock() const { return selectedIndex; }
    int getBlockCount() const { return static_cast<int>(stageBlocks.size()); }
    bool isDualRouting() const { return hasParallelBranches; }
    bool hasCustomEdges() const { return customEdgesEdited; }
    bool hasAnyCustomBlockPos() const;

    // External drag-from-Gear-Pool preview & wire-snap API
    ExternalDropTarget updateExternalDrag(const HardwareVisualSpec& spec, juce::Point<float> stageLocalPt);
    void clearExternalDrag();
    bool hasActiveMagneticDodge() const;

    // Blueprint Canvas Camera & DAG helpers
    void resetCamera();
    bool wouldCreateCycle(int srcNode, int dstNode) const;
    bool tryAddDagEdge(int srcNode, int dstNode);
    const std::vector<std::pair<int, int>>& getGraphEdges() const { return graphEdges; }

    // 3D Floating Bot Multi-Turn Chat & Tiny Codex Version Dots API
    void beginAiTurn(const juce::String& userPrompt, bool resetHistory = false, const juce::String& statusLabel = {});
    void appendThinkDelta(const juce::String& delta);
    void finalizeAiTurn(const juce::String& fullThink,
                        const juce::String& dsl,
                        const juce::String& assistantRaw,
                        const juce::var& compiledGraph,
                        const juce::StringArray& blockNames,
                        bool keepExpanded = false);
    void stopAiTurn();
    void abortAiTurn();
    void clearConversation();
    void appendSystemNotice(const juce::String& notice);
    void setThoughtExpanded(bool expanded);
    bool isThoughtExpanded() const { return thoughtExpanded; }

    const std::vector<ToneVersionCommit>& getCommits() const { return commits; }
    int getHeadCommitIndex() const { return headCommitIdx; }
    void setHeadCommitIndex(int idx);
    void setHoveredCommitForPreview(int idx);

    void paint(juce::Graphics& g) override;
    void paintOverChildren(juce::Graphics& g) override;
    void resized() override;
    void mouseDown(const juce::MouseEvent& e) override;
    void mouseDrag(const juce::MouseEvent& e) override;
    void mouseUp(const juce::MouseEvent& e) override;
    void mouseDoubleClick(const juce::MouseEvent& e) override;
    void mouseMove(const juce::MouseEvent& e) override;
    void mouseExit(const juce::MouseEvent& e) override;
    void mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) override;

    std::function<void(int)> onBlockSelected;
    std::function<void(int)> onBlockDoubleClicked;
    std::function<void()> onBackgroundClicked;
    std::function<void(const juce::String&)> onChatFollowUp;
    std::function<void()> onStopGeneration;
    std::function<void(int)> onRevertToCommit;
    std::function<void(const std::vector<std::pair<int, int>>&)> onGraphEdgesChanged;

private:
    class ChatFeedCanvas;

    enum class DragMode { None, PanCanvas, MoveBlock, DragWire, ResizeDrawer };

    void timerCallback() override;
    void layoutChainGeometry(bool resetWorldPositions, bool animateElastic = false);
    void updateIoTargetsFromBlocks(bool snapImmediate);
    void updateScreenRects();
    void updateThoughtCardBounds();
    void updateCommitDotGeometry();
    void rebuildChatFeed(bool scrollToBottom);
    void submitChatInput();
    void syncSendStopButton();
    void refreshBranchFlag();
    void updateMagneticDodgeTargets();
    void resetMagneticDodgeTargets();
    void bakeActiveDodgeIntoWorldPos();

    // World <-> Screen transforms for Blueprint Pan + Zoom
    juce::Point<float> worldToScreen(juce::Point<float> wp) const;
    juce::Point<float> screenToWorld(juce::Point<float> sp) const;
    juce::Rectangle<float> worldToScreenRect(juce::Point<float> center, juce::Point<float> size) const;
    float getStageOriginX() const;

    // Blueprint Port Pin Screen Positions (live dodged vs stable undodged base geometry)
    juce::Point<float> getInputPinScreen(int nodeIdx) const;                 // -2 = OUT, >=0 = block
    juce::Point<float> getOutputPinScreen(int nodeIdx, int slotIdx = 0) const; // -1 = IN, >=0 = block (slot 0 primary, slot 1 fork)
    juce::Point<float> getBaseInputPinScreen(int nodeIdx) const;
    juce::Point<float> getBaseOutputPinScreen(int nodeIdx, int slotIdx = 0) const;
    int hitTestOutputPin(juce::Point<float> pt, int& outSlotIdx) const;
    int hitTestInputPin(juce::Point<float> pt) const;
    int hitTestInputPinExact(juce::Point<float> pt) const;
    int hitTestOutputPinOrBody(juce::Point<float> pt) const;
    int hitTestWireEdge(juce::Point<float> pt) const;
    int findNearestWireForInsert(juce::Point<float> pt,
                                 float maxDistPx,
                                 juce::Point<float>& outSnapScreen,
                                 int& outSrc,
                                 int& outDst) const;
    juce::Point<float> computeNaturalBlockWorldSize(const HardwareVisualSpec& vis, bool isParallel = false) const;

    void drawDelicateWire(juce::Graphics& g,
                          juce::Point<float> p1,
                          juce::Point<float> p2,
                          juce::Colour lineCol,
                          float alpha = 1.0f,
                          float strokeW = 1.65f,
                          bool dashed = false);
    void drawCompactIoPill(juce::Graphics& g, juce::Rectangle<float> r, bool isOutput);
    void drawFloatingBotDrawer(juce::Graphics& g);
    void drawGitHoverBubble(juce::Graphics& g);

    // Blueprint Graph State
    std::vector<StageBlockVisual> stageBlocks;
    int selectedIndex = -1;
    int hoveredIndex = -1;
    int hoveredWireIdx = -1;
    bool hasParallelBranches = false;
    bool customEdgesEdited = false;

    // Compact IN / OUT world positions tucked snug beside the chain ends (short & centered on Init, elastically stretching on insert!)
    juce::Point<float> inWorldCenter{ 456.0f, 130.0f };
    juce::Point<float> outWorldCenter{ 624.0f, 130.0f };
    juce::Point<float> targetInWorldCenter{ 456.0f, 130.0f };
    juce::Point<float> targetOutWorldCenter{ 624.0f, 130.0f };
    juce::Point<float> inDodgeOffset{ 0.0f, 0.0f };
    juce::Point<float> targetInDodgeOffset{ 0.0f, 0.0f };
    juce::Point<float> outDodgeOffset{ 0.0f, 0.0f };
    juce::Point<float> targetOutDodgeOffset{ 0.0f, 0.0f };
    bool ioPosInitialized = false;
    juce::Point<float> ioWorldSize{ 54.0f, 23.0f };
    juce::Rectangle<float> inJackRect;
    juce::Rectangle<float> outJackRect;

    std::vector<std::pair<int, int>> graphEdges; // (-1 = IN, -2 = OUT, >=0 = blockIdx)

    // Blueprint Camera (Pan + Zoom)
    float canvasZoom = 1.0f;
    juce::Point<float> canvasPan{ 0.0f, 0.0f };

    // Active Interaction Drag State
    DragMode dragMode = DragMode::None;
    juce::Point<float> dragStartScreen;
    juce::Point<float> dragOriginPan;
    juce::Point<float> dragOriginWorldPos;
    int dragBlockIdx = -1;
    int dragWireSrcNode = -99;
    int dragWireSrcSlot = 0;
    bool dragWireFromInput = false;
    int dragWireFixedDstNode = -99;
    int dragWireHoverSrcNode = -99;
    juce::Point<float> dragWireCurScreen;
    int dragWireHoverDstNode = -99;
    bool dragWireCycleInvalid = false;
    bool didExceedDragThreshold = false;

    // External drag-out preview state (from Lower Deck Gear Pool)
    bool extDragActive = false;
    HardwareVisualSpec extDragVisual;
    ExternalDropTarget extDropTarget;
    juce::Point<float> extPartedGhostWorldCenter{ 0.0f, 0.0f };
    bool extHasPartedGhostCenter = false;

    // Resizable 3D Floating Bot Coding-Agent Drawer
    bool aiThinking = false;
    juce::String aiStatusLabel;
    bool thoughtExpanded = false;
    float thoughtSlide = 0.0f;
    float botPulsePhase = 0.0f;
    float drawerWidth = 340.0f;
    float dragStartDrawerWidth = 340.0f;
    bool hoveringResizeEdge = false;

    std::vector<ToneVersionCommit> commits;
    int headCommitIdx = -1;
    int hoveredCommitIdx = -1;
    std::vector<juce::Point<float>> commitDotCenters;

    juce::Rectangle<float> thoughtCardRect;
    juce::Rectangle<float> gitRailRect;
    juce::Rectangle<float> botPillRect;
    juce::Rectangle<float> chatInputFrameRect;

    ThinAmberScrollLookAndFeel scrollLnf;
    juce::Viewport chatViewport;
    std::unique_ptr<ChatFeedCanvas> chatCanvas;
    juce::TextEditor chatInput;
    StudioIconButton chatSendBtn{ "ChatSend", IconKind::Send, "Send" };
    StudioIconButton collapseThoughtBtn{ "CollapseThought", IconKind::Close };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(StudioStageComponent)
};

} // namespace pedalm
