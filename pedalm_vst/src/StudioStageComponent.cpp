#include "StudioStageComponent.h"
#include <algorithm>
#include <cmath>
#include <queue>

namespace pedalm {

// ---------------------------------------------------------------------------
// ChatFeedCanvas: Minimalist Coding-Agent Layout
//   - Only User Prompt wrapped in a 2/3-width right-aligned rounded bubble
//   - Bot reasoning text exposed directly on clean dark background (zero outer boxes!)
// ---------------------------------------------------------------------------
class StudioStageComponent::ChatFeedCanvas final : public juce::Component {
public:
    ChatFeedCanvas() {
        setInterceptsMouseClicks(true, false);
    }

    void setData(const std::vector<ToneVersionCommit>& items, int headIdx) {
        commits = items;
        headCommit = headIdx;
        recomputeLayout(getWidth());
        repaint();
    }

    void recomputeLayout(int availW) {
        const int w = std::max(150, availW);
        turnRects.clear();
        turnRects.reserve(commits.size());

        const float padL = 4.0f;
        const float padR = 8.0f;
        const float innerW = std::max(100.0f, static_cast<float>(w) - padL - padR);
        const float maxUserBubW = innerW * 0.6667f; // 2/3 width right-aligned!
        float y = 4.0f;

        if (commits.empty()) {
            setSize(w, 110);
            return;
        }

        const juce::Font userFont = art::uiFont(11.6f, false, 0.01f);
        const juce::Font thinkFont = art::uiFont(11.4f, false, 0.01f);

        for (size_t i = 0; i < commits.size(); ++i) {
            const auto& c = commits[i];
            float h = 2.0f;

            // 1) User Prompt Bubble (2/3 max width, right-aligned)
            const auto promptTxt = c.userPrompt.isNotEmpty() ? c.userPrompt : juce::String("Tone");
            juce::AttributedString uStr;
            uStr.append(promptTxt, userFont, juce::Colours::white);
            uStr.setWordWrap(juce::AttributedString::byWord);
            juce::TextLayout uLay;
            uLay.createLayout(uStr, std::max(60.0f, maxUserBubW - 18.0f));
            const float uH = std::max(16.0f, uLay.getHeight()) + 12.0f;
            h += uH + 8.0f;

            // 2) Unboxed Bot Reasoning directly on background
            const auto thinkBody = c.thinkText.isNotEmpty()
                                       ? c.thinkText
                                       : (c.isStreaming ? juce::String("...") : juce::String());
            if (thinkBody.isNotEmpty()) {
                juce::AttributedString tStr;
                tStr.append(thinkBody, thinkFont, juce::Colour(0xffcbd5e1));
                tStr.setWordWrap(juce::AttributedString::byWord);
                juce::TextLayout tLay;
                tLay.createLayout(tStr, std::max(80.0f, innerW - 4.0f));
                h += tLay.getHeight() + 6.0f;
            }

            // 3) Minimal inline device chips
            if (!c.blockNames.isEmpty())
                h += 24.0f;

            h += 10.0f;
            turnRects.emplace_back(padL, y, innerW, h);
            y += h;
        }
        setSize(w, std::max(110, static_cast<int>(std::ceil(y + 6.0f))));
    }

    int getTurnBottomY(int idx) const {
        if (idx >= 0 && idx < static_cast<int>(turnRects.size()))
            return static_cast<int>(turnRects[(size_t)idx].getBottom());
        return getHeight();
    }

    void paint(juce::Graphics& g) override {
        if (commits.empty()) {
            auto r = getLocalBounds().toFloat().reduced(12.0f, 28.0f);
            g.setColour(art::colTextMuted());
            g.setFont(art::uiFont(11.3f));
            g.drawFittedText("Describe a tone",
                             r.toNearestInt(),
                             juce::Justification::centredTop, 2);
            return;
        }

        const juce::Font userFont = art::uiFont(11.6f, false, 0.01f);
        const juce::Font thinkFont = art::uiFont(11.4f, false, 0.01f);

        for (size_t i = 0; i < commits.size() && i < turnRects.size(); ++i) {
            const auto& c = commits[i];
            const auto& turn = turnRects[i];
            const bool isHead = (static_cast<int>(i) == headCommit);
            const bool isFuture = (headCommit >= 0 && static_cast<int>(i) > headCommit);
            const float alphaMul = isFuture ? 0.36f : 1.0f;

            float cy = turn.getY() + 2.0f;
            const float x0 = turn.getX();
            const float availW = turn.getWidth();
            const float maxUserBubW = availW * 0.6667f; // 2/3 width, flush right!

            // 1) User Prompt Bubble ONLY (2/3 width cap, flush right-aligned)
            const auto promptTxt = c.userPrompt.isNotEmpty() ? c.userPrompt : juce::String("Tone");
            juce::AttributedString uStr;
            uStr.append(promptTxt, userFont, juce::Colour(0xfff5f7fa).withMultipliedAlpha(alphaMul));
            uStr.setWordWrap(juce::AttributedString::byWord);
            juce::TextLayout uLay;
            uLay.createLayout(uStr, std::max(60.0f, maxUserBubW - 18.0f));
            const float bubW = std::min(maxUserBubW, std::max(54.0f, uLay.getWidth() + 20.0f));
            const float uH = std::max(16.0f, uLay.getHeight()) + 12.0f;
            auto uBox = juce::Rectangle<float>(turn.getRight() - bubW, cy, bubW, uH);

            g.setColour((isHead ? juce::Colour(0x2ce5a93b) : juce::Colour(0x1effffff)).withMultipliedAlpha(alphaMul));
            g.fillRoundedRectangle(uBox, 10.0f);
            g.setColour((isHead ? art::colAmber().withAlpha(0.45f) : juce::Colour(0x22ffffff)).withMultipliedAlpha(alphaMul));
            g.drawRoundedRectangle(uBox.reduced(0.5f), 10.0f, 0.85f);
            uLay.draw(g, uBox.reduced(9.0f, 6.0f));
            cy += uH + 8.0f;

            // 2) Bot Reasoning Text — exposed directly on background (pure coding-agent style!)
            const auto thinkBody = c.thinkText.isNotEmpty()
                                       ? c.thinkText
                                       : (c.isStreaming ? juce::String("...") : juce::String());
            if (thinkBody.isNotEmpty()) {
                juce::AttributedString tStr;
                tStr.append(thinkBody, thinkFont, juce::Colour(0xffd0d7e3).withMultipliedAlpha(alphaMul));
                tStr.setWordWrap(juce::AttributedString::byWord);
                juce::TextLayout tLay;
                tLay.createLayout(tStr, std::max(80.0f, availW - 4.0f));
                tLay.draw(g, juce::Rectangle<float>(x0 + 2.0f, cy, availW - 4.0f, tLay.getHeight() + 2.0f));
                cy += tLay.getHeight() + 6.0f;
            }

            // 3) Subtle hardware pill tags (unboxed)
            if (!c.blockNames.isEmpty()) {
                float px = x0 + 2.0f;
                const juce::Font chipFont = art::displayFont(9.6f, true, 0.04f);
                g.setFont(chipFont);
                for (const auto& bn : c.blockNames) {
                    const float cw = std::min(118.0f, static_cast<float>(bn.length()) * 6.5f + 14.0f);
                    if (px + cw > turn.getRight() - 2.0f)
                        break;
                    auto chip = juce::Rectangle<float>(px, cy, cw, 18.0f);
                    g.setColour(juce::Colour(0x16ffffff).withMultipliedAlpha(alphaMul));
                    g.fillRoundedRectangle(chip, 5.0f);
                    g.setColour(juce::Colour(0xffcbd5e1).withMultipliedAlpha(alphaMul));
                    g.drawFittedText(bn, chip.reduced(5.0f, 0.0f).toNearestInt(), juce::Justification::centred, 1);
                    px += cw + 5.0f;
                }
            }
        }
    }

    void mouseDown(const juce::MouseEvent& e) override {
        for (size_t i = 0; i < turnRects.size(); ++i) {
            if (turnRects[i].contains(e.position)) {
                if (onTurnClicked)
                    onTurnClicked(static_cast<int>(i));
                return;
            }
        }
    }

    std::function<void(int)> onTurnClicked;

private:
    std::vector<ToneVersionCommit> commits;
    std::vector<juce::Rectangle<float>> turnRects;
    int headCommit = -1;
};

// ---------------------------------------------------------------------------
// StudioStageComponent (UE5 Blueprint DAG Canvas + Coding-Agent Bot Drawer)
// ---------------------------------------------------------------------------
StudioStageComponent::StudioStageComponent() {
    setWantsKeyboardFocus(true);
    chatCanvas = std::make_unique<ChatFeedCanvas>();
    chatCanvas->onTurnClicked = [this](int idx) {
        if (!aiThinking && idx >= 0 && idx < static_cast<int>(commits.size()) && idx != headCommitIdx) {
            if (onRevertToCommit)
                onRevertToCommit(idx);
        }
    };
    chatViewport.setViewedComponent(chatCanvas.get(), false);
    chatViewport.setScrollBarsShown(true, false);
    chatViewport.setScrollBarThickness(6);
    chatViewport.getVerticalScrollBar().setLookAndFeel(&scrollLnf);
    addChildComponent(chatViewport);

    chatInput.setMultiLine(false);
    chatInput.setReturnKeyStartsNewLine(false);
    chatInput.setJustification(juce::Justification::centredLeft);
    chatInput.setBorder(juce::BorderSize<int>(0));
    chatInput.setIndents(2, 0);
    chatInput.setTextToShowWhenEmpty("Refine tone...", juce::Colour(0xff6b7280));
    chatInput.setFont(art::uiFont(12.0f));
    chatInput.setColour(juce::TextEditor::backgroundColourId, juce::Colours::transparentBlack);
    chatInput.setColour(juce::TextEditor::textColourId, juce::Colour(0xfff1f5f9));
    chatInput.setColour(juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    chatInput.setColour(juce::TextEditor::focusedOutlineColourId, juce::Colours::transparentBlack);
    chatInput.onTextChange = [this]() { repaint(); };
    chatInput.onReturnKey = [this]() { submitChatInput(); };
    chatInput.onEscapeKey = [this]() { unfocusAllComponents(); };
    addChildComponent(chatInput);

    chatSendBtn.setActive(true);
    chatSendBtn.setCornerRadius(10.0f); // Match generous rounded input corners!
    chatSendBtn.onClick = [this]() {
        if (aiThinking) {
            if (onStopGeneration)
                onStopGeneration();
        } else {
            submitChatInput();
        }
    };
    addChildComponent(chatSendBtn);

    collapseThoughtBtn.onClick = [this]() { setThoughtExpanded(false); };
    addChildComponent(collapseThoughtBtn);

    startTimerHz(60);
}

StudioStageComponent::~StudioStageComponent() {
    stopTimer();
    chatViewport.getVerticalScrollBar().setLookAndFeel(nullptr);
}

void StudioStageComponent::syncSendStopButton() {
    if (aiThinking) {
        chatSendBtn.setIcon(IconKind::Stop);
        chatSendBtn.setTooltip("Stop generating");
        chatSendBtn.setAccentColour(juce::Colour(0xffe05252));
    } else {
        chatSendBtn.setIcon(IconKind::Send);
        chatSendBtn.setTooltip("Send");
        chatSendBtn.setAccentColour(art::colAmber());
    }
    chatSendBtn.repaint();
}

void StudioStageComponent::submitChatInput() {
    if (aiThinking)
        return;
    const auto txt = chatInput.getText().trim();
    if (txt.isEmpty())
        return;
    chatInput.clear();
    if (onChatFollowUp)
        onChatFollowUp(txt);
}

void StudioStageComponent::resetCamera() {
    canvasZoom = 1.0f;
    canvasPan = { 0.0f, 0.0f };
    updateScreenRects();
    repaint();
}

float StudioStageComponent::getStageOriginX() const {
    const float w = static_cast<float>(getWidth());
    const float effDrawerW = juce::jlimit(268.0f, std::max(290.0f, w * 0.62f), drawerWidth);
    return thoughtSlide * (effDrawerW + 16.0f);
}

juce::Point<float> StudioStageComponent::worldToScreen(juce::Point<float> wp) const {
    const float w = std::max(100.0f, static_cast<float>(getWidth()));
    const float ox = getStageOriginX();
    const float vw = std::max(120.0f, w - ox);
    const float vh = std::max(80.0f, static_cast<float>(getHeight()));
    const float effZoom = canvasZoom * std::min(1.0f, vw / w);
    const juce::Point<float> screenCenter(ox + vw * 0.5f, vh * 0.5f);
    const juce::Point<float> worldOrigin(w * 0.5f, vh * 0.5f);
    return screenCenter + (wp - worldOrigin) * effZoom + canvasPan;
}

juce::Point<float> StudioStageComponent::screenToWorld(juce::Point<float> sp) const {
    const float w = std::max(100.0f, static_cast<float>(getWidth()));
    const float ox = getStageOriginX();
    const float vw = std::max(120.0f, w - ox);
    const float vh = std::max(80.0f, static_cast<float>(getHeight()));
    const float effZoom = std::max(0.1f, canvasZoom * std::min(1.0f, vw / w));
    const juce::Point<float> screenCenter(ox + vw * 0.5f, vh * 0.5f);
    const juce::Point<float> worldOrigin(w * 0.5f, vh * 0.5f);
    return worldOrigin + (sp - screenCenter - canvasPan) / effZoom;
}

juce::Rectangle<float> StudioStageComponent::worldToScreenRect(juce::Point<float> center, juce::Point<float> size) const {
    const float w = std::max(100.0f, static_cast<float>(getWidth()));
    const float vw = std::max(120.0f, w - getStageOriginX());
    const float effZoom = canvasZoom * std::min(1.0f, vw / w);
    const auto sc = worldToScreen(center);
    const float sw = size.x * effZoom;
    const float sh = size.y * effZoom;
    return juce::Rectangle<float>(sc.x - sw * 0.5f, sc.y - sh * 0.5f, sw, sh);
}

// ---------------------------------------------------------------------------
// Strict DAG Cycle Verification & Edge Management
// ---------------------------------------------------------------------------
bool StudioStageComponent::wouldCreateCycle(int srcNode, int dstNode) const {
    if (srcNode == dstNode) return true;
    if (dstNode == -1 || srcNode == -2) return true;
    if (srcNode == -1 || dstNode == -2) return false; // IN has no incoming, OUT has no outgoing

    // BFS from dstNode following existing outgoing edges: if srcNode is reachable, adding src->dst creates a cycle!
    const int n = static_cast<int>(stageBlocks.size());
    if (srcNode < 0 || srcNode >= n || dstNode < 0 || dstNode >= n)
        return true;

    std::vector<bool> vis((size_t)n, false);
    std::queue<int> q;
    q.push(dstNode);
    vis[(size_t)dstNode] = true;
    while (!q.empty()) {
        const int cur = q.front();
        q.pop();
        if (cur == srcNode)
            return true;
        for (const auto& e : graphEdges) {
            if (e.first == cur && e.second >= 0 && e.second < n && !vis[(size_t)e.second]) {
                vis[(size_t)e.second] = true;
                q.push(e.second);
            }
        }
    }
    return false;
}

bool StudioStageComponent::tryAddDagEdge(int srcNode, int dstNode) {
    if (wouldCreateCycle(srcNode, dstNode))
        return false;

    for (const auto& e : graphEdges) {
        if (e.first == srcNode && e.second == dstNode)
            return false; // already connected
    }

    graphEdges.emplace_back(srcNode, dstNode);
    customEdgesEdited = true;
    refreshBranchFlag();
    repaint();
    if (onGraphEdgesChanged)
        onGraphEdgesChanged(graphEdges);
    return true;
}

void StudioStageComponent::refreshBranchFlag() {
    bool par = false;
    for (const auto& b : stageBlocks)
        if (b.totalBranches > 1) par = true;

    if (!par) {
        std::vector<int> outDeg(stageBlocks.size() + 2, 0);
        std::vector<int> inDeg(stageBlocks.size() + 2, 0);
        auto mapId = [&](int id) -> size_t {
            if (id == -1) return stageBlocks.size();
            if (id == -2) return stageBlocks.size() + 1;
            return (size_t)id;
        };
        for (const auto& e : graphEdges) {
            const auto u = mapId(e.first);
            const auto v = mapId(e.second);
            if (u < outDeg.size()) outDeg[u]++;
            if (v < inDeg.size()) inDeg[v]++;
        }
        for (size_t i = 0; i < outDeg.size(); ++i)
            if (outDeg[i] > 1 || inDeg[i] > 1)
                par = true;
    }
    hasParallelBranches = par;
}

void StudioStageComponent::setBlocks(const std::vector<StageBlockVisual>& blocks, bool preserveAnimForMatching) {
    std::vector<StageBlockVisual> prev = stageBlocks;
    const bool hasCustomLayout = customEdgesEdited || hasAnyCustomBlockPos();
    const bool sameTopo = preserveAnimForMatching && prev.size() == blocks.size();
    bool namesMatch = sameTopo;
    if (namesMatch) {
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (prev[i].visual.name != blocks[i].visual.name
                || (!hasCustomLayout && prev[i].colIndex != blocks[i].colIndex)) {
                namesMatch = false;
                break;
            }
        }
    }

    stageBlocks = blocks;
    for (size_t i = 0; i < stageBlocks.size(); ++i) {
        stageBlocks[i].blockIndex = static_cast<int>(i);
        if (namesMatch) {
            stageBlocks[i].spawnAnim = prev[i].spawnAnim;
            stageBlocks[i].pulseAnim = prev[i].pulseAnim;
            stageBlocks[i].worldCenter = prev[i].worldCenter;
            stageBlocks[i].targetWorldCenter = prev[i].targetWorldCenter;
            stageBlocks[i].worldSize = prev[i].worldSize;
            stageBlocks[i].hasCustomWorldPos = prev[i].hasCustomWorldPos;
            stageBlocks[i].hasWorldPosInit = prev[i].hasWorldPosInit;
        }
    }
    if (selectedIndex >= static_cast<int>(stageBlocks.size()))
        selectedIndex = -1;

    if (!namesMatch) {
        customEdgesEdited = false;
        canvasPan = { 0.0f, 0.0f };
        canvasZoom = 1.0f;
        layoutChainGeometry(true, ioPosInitialized);
    } else {
        updateScreenRects();
    }
    refreshBranchFlag();
    repaint();
}

void StudioStageComponent::appendAnimatedBlock(StageBlockVisual block) {
    block.blockIndex = static_cast<int>(stageBlocks.size());
    block.colIndex = block.blockIndex;
    block.spawnAnim = 0.01f;
    block.pulseAnim = 1.0f;
    block.hasWorldPosInit = false;
    stageBlocks.push_back(std::move(block));
    customEdgesEdited = false;
    layoutChainGeometry(true, true);
    refreshBranchFlag();
    repaint();
}

void StudioStageComponent::bakeActiveDodgeIntoWorldPos() {
    for (auto& b : stageBlocks) {
        b.worldCenter += b.dodgeOffset;
        b.dodgeOffset = {};
        b.targetDodgeOffset = {};
    }
    inWorldCenter += inDodgeOffset;
    outWorldCenter += outDodgeOffset;
    inDodgeOffset = targetInDodgeOffset = {};
    outDodgeOffset = targetOutDodgeOffset = {};
    extHasPartedGhostCenter = false;
}

void StudioStageComponent::insertAnimatedBlock(int insertIndex, StageBlockVisual block) {
    bakeActiveDodgeIntoWorldPos();
    const int pos = juce::jlimit(0, static_cast<int>(stageBlocks.size()), insertIndex);
    block.spawnAnim = 0.45f; // Smoothly solidify right where the translucent ghost hovered
    block.pulseAnim = 1.0f;
    block.hasWorldPosInit = false;
    block.hasCustomWorldPos = false;
    stageBlocks.insert(stageBlocks.begin() + pos, std::move(block));
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i) {
        stageBlocks[(size_t)i].blockIndex = i;
        stageBlocks[(size_t)i].colIndex = i;
        stageBlocks[(size_t)i].branchRow = 0;
        stageBlocks[(size_t)i].totalBranches = 1;
    }
    selectedIndex = pos;
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i)
        stageBlocks[(size_t)i].visual.selected = (i == selectedIndex);
    customEdgesEdited = false;
    layoutChainGeometry(true, true);
    refreshBranchFlag();
    repaint();
}

void StudioStageComponent::removeAnimatedBlock(int removeIndex) {
    if (removeIndex < 0 || removeIndex >= static_cast<int>(stageBlocks.size()))
        return;
    stageBlocks.erase(stageBlocks.begin() + removeIndex);
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i) {
        stageBlocks[(size_t)i].blockIndex = i;
        stageBlocks[(size_t)i].colIndex = i;
        stageBlocks[(size_t)i].branchRow = 0;
        stageBlocks[(size_t)i].totalBranches = 1;
    }
    if (selectedIndex == removeIndex) selectedIndex = -1;
    else if (selectedIndex > removeIndex) --selectedIndex;
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i)
        stageBlocks[(size_t)i].visual.selected = (i == selectedIndex);
    customEdgesEdited = false;
    layoutChainGeometry(true, true);
    refreshBranchFlag();
    repaint();
}

bool StudioStageComponent::hasAnyCustomBlockPos() const {
    for (const auto& b : stageBlocks)
        if (b.hasCustomWorldPos)
            return true;
    return false;
}

juce::Point<float> StudioStageComponent::computeNaturalBlockWorldSize(const HardwareVisualSpec& vis, bool isParallel) const {
    const float h = std::max(180.0f, static_cast<float>(getHeight()));
    const float maxSerialH = juce::jlimit(92.0f, 158.0f, h * 0.48f);
    const float maxBranchH = juce::jlimit(62.0f, 100.0f, h * 0.30f);
    const float maxColWCap = 210.0f;
    const float targetH = isParallel ? maxBranchH : maxSerialH;
    const float ar = art::getHardwareAspectRatio(vis);
    float uw = targetH * ar;
    float uh = targetH;
    if (vis.slot != "amp" && vis.slot != "cab" && vis.slot != "eq_filter") {
        uh = std::min(uh, targetH * 0.90f);
        uw = uh * ar;
    }
    if (uw > maxColWCap) {
        const float sc = maxColWCap / uw;
        uw *= sc;
        uh *= sc;
    }
    return { uw, uh };
}

void StudioStageComponent::spawnBlockAtWorldPos(StageBlockVisual block,
                                                juce::Point<float> worldPos,
                                                const std::vector<std::pair<int, int>>& updatedEdges) {
    bakeActiveDodgeIntoWorldPos();
    // Lock all existing blocks at their current world positions so nothing jumps when adding a Blueprint node!
    for (auto& b : stageBlocks) {
        b.targetWorldCenter = b.worldCenter;
        b.hasCustomWorldPos = true;
        b.hasWorldPosInit = true;
    }

    const int newIdx = static_cast<int>(stageBlocks.size());
    block.blockIndex = newIdx;
    block.colIndex = newIdx;
    block.branchRow = 0;
    block.totalBranches = 1;
    block.worldSize = computeNaturalBlockWorldSize(block.visual, false);

    // Keep newly dropped hardware cleanly inside the visible stage bounds at default camera (never clipped at top/bottom!)
    if (getWidth() > 160 && getHeight() > 140 && std::abs(canvasZoom - 1.0f) < 0.01f && canvasPan.isOrigin()) {
        const float minX = block.worldSize.x * 0.5f + 18.0f;
        const float maxX = std::max(minX, static_cast<float>(getWidth()) - block.worldSize.x * 0.5f - 18.0f);
        const float minY = block.worldSize.y * 0.5f + 16.0f;
        const float maxY = std::max(minY, static_cast<float>(getHeight()) - block.worldSize.y * 0.5f - 28.0f);
        worldPos.x = juce::jlimit(minX, maxX, worldPos.x);
        worldPos.y = juce::jlimit(minY, maxY, worldPos.y);
    }

    block.worldCenter = worldPos;
    block.targetWorldCenter = worldPos;
    block.hasCustomWorldPos = true;
    block.hasWorldPosInit = true;
    block.spawnAnim = 0.01f;
    block.pulseAnim = 1.0f;

    stageBlocks.push_back(std::move(block));
    graphEdges = updatedEdges;
    customEdgesEdited = true;

    selectedIndex = newIdx;
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i)
        stageBlocks[(size_t)i].visual.selected = (i == selectedIndex);

    updateIoTargetsFromBlocks(false);
    updateScreenRects();
    refreshBranchFlag();
    grabKeyboardFocus();
    repaint();
}

std::vector<std::pair<int, int>> StudioStageComponent::removeBlockPreservingDag(int removeIndex) {
    if (removeIndex < 0 || removeIndex >= static_cast<int>(stageBlocks.size()))
        return graphEdges;

    std::vector<int> preds;
    std::vector<int> succs;
    std::vector<std::pair<int, int>> kept;
    kept.reserve(graphEdges.size());
    for (const auto& e : graphEdges) {
        if (e.second == removeIndex)
            preds.push_back(e.first);
        else if (e.first == removeIndex)
            succs.push_back(e.second);
        else
            kept.push_back(e);
    }

    // Auto-bridge a clean inline splice (1 predecessor -> removed -> 1 successor) so removing a pedal keeps audio flowing!
    if (preds.size() == 1 && succs.size() == 1) {
        const int u = preds[0];
        const int v = succs[0];
        const bool skipDryLoop = (u == -1 && v == -2 && stageBlocks.size() > 1);
        if (u != v && !skipDryLoop) {
            bool dup = false;
            for (const auto& e : kept)
                if (e.first == u && e.second == v) { dup = true; break; }
            if (!dup)
                kept.emplace_back(u, v);
        }
    }

    // Shift node indices > removeIndex down by 1
    for (auto& e : kept) {
        if (e.first > removeIndex)  --e.first;
        if (e.second > removeIndex) --e.second;
    }

    stageBlocks.erase(stageBlocks.begin() + removeIndex);
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i) {
        stageBlocks[(size_t)i].blockIndex = i;
        stageBlocks[(size_t)i].colIndex = i;
    }

    if (selectedIndex == removeIndex) selectedIndex = -1;
    else if (selectedIndex > removeIndex) --selectedIndex;
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i)
        stageBlocks[(size_t)i].visual.selected = (i == selectedIndex);

    graphEdges = kept;
    customEdgesEdited = !stageBlocks.empty();
    updateIoTargetsFromBlocks(false);
    updateScreenRects();
    refreshBranchFlag();
    repaint();
    return graphEdges;
}

StudioStageComponent::ExternalDropTarget StudioStageComponent::updateExternalDrag(
    const HardwareVisualSpec& spec, juce::Point<float> stageLocalPt) {
    extDragVisual = spec;
    ExternalDropTarget dt;
    const bool insideStage = getLocalBounds().toFloat().contains(stageLocalPt)
                          && !(thoughtSlide > 0.15f && thoughtCardRect.contains(stageLocalPt));
    dt.overStage = insideStage;
    dt.stageLocalPos = stageLocalPt;
    dt.worldPos = screenToWorld(stageLocalPt);

    if (insideStage) {
        juce::Point<float> snapPt;
        int wSrc = -1, wDst = -2;
        // Generous wire capture radius with smooth hysteresis against stable undodged base positions
        const float captureDist = (extDragActive && extDropTarget.snapToWire) ? 58.0f : 42.0f;
        const int edgeIdx = findNearestWireForInsert(stageLocalPt, captureDist, snapPt, wSrc, wDst);
        if (edgeIdx != -1) {
            dt.snapToWire = true;
            dt.wireEdgeIndex = edgeIdx;
            dt.wireSrcNode = wSrc;
            dt.wireDstNode = wDst;
            dt.snapPointScreen = snapPt;
            dt.worldPos = screenToWorld(snapPt);
        }
    }

    extDragActive = insideStage;
    extDropTarget = dt;
    if (extDragActive && extDropTarget.snapToWire) {
        updateMagneticDodgeTargets();
        if (extHasPartedGhostCenter) {
            extDropTarget.worldPos = extPartedGhostWorldCenter;
            extDropTarget.snapPointScreen = worldToScreen(extPartedGhostWorldCenter);
            dt = extDropTarget;
        }
    } else {
        resetMagneticDodgeTargets();
    }
    repaint();
    return dt;
}

void StudioStageComponent::clearExternalDrag() {
    if (extDragActive || hasActiveMagneticDodge()) {
        extDragActive = false;
        extDropTarget = {};
        resetMagneticDodgeTargets();
        repaint();
    }
}

bool StudioStageComponent::hasActiveMagneticDodge() const {
    if (targetInDodgeOffset.getDistanceFromOrigin() > 0.5f || targetOutDodgeOffset.getDistanceFromOrigin() > 0.5f)
        return true;
    for (const auto& b : stageBlocks) {
        if (b.targetDodgeOffset.getDistanceFromOrigin() > 0.5f || b.dodgeOffset.getDistanceFromOrigin() > 0.5f)
            return true;
    }
    return false;
}

void StudioStageComponent::resetMagneticDodgeTargets() {
    targetInDodgeOffset = {};
    targetOutDodgeOffset = {};
    extHasPartedGhostCenter = false;
    for (auto& b : stageBlocks)
        b.targetDodgeOffset = {};
}

void StudioStageComponent::updateMagneticDodgeTargets() {
    resetMagneticDodgeTargets();
    if (!extDragActive || !extDropTarget.snapToWire)
        return;

    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    if (w < 60.0f || h < 60.0f)
        return;

    const auto ghostNat = computeNaturalBlockWorldSize(extDragVisual, false);
    const float chainMidY = h * 0.52f;

    // Empty stage dry wire (IN -> OUT): part IN left and OUT right to frame the translucent hardware!
    if (stageBlocks.empty()) {
        const float halfSpan = ghostNat.x * 0.5f + 96.0f;
        const float ioY = juce::jlimit(28.0f, h * 0.44f, (chainMidY - ghostNat.y * 0.5f) - 8.0f);
        const juce::Point<float> hypIn  { std::max(46.0f, w * 0.5f - halfSpan), ioY };
        const juce::Point<float> hypOut { std::min(w - 46.0f, w * 0.5f + halfSpan), ioY };
        targetInDodgeOffset = hypIn - inWorldCenter;
        targetOutDodgeOffset = hypOut - outWorldCenter;
        extPartedGhostWorldCenter = { w * 0.5f, chainMidY };
        extHasPartedGhostCenter = true;
        return;
    }

    const bool isSimpleSerial = !customEdgesEdited && !hasAnyCustomBlockPos() && !hasParallelBranches;
    if (isSimpleSerial) {
        const int n = static_cast<int>(stageBlocks.size());
        int insertIdx = 0;
        if (extDropTarget.wireSrcNode == -1)
            insertIdx = 0;
        else if (extDropTarget.wireSrcNode >= 0)
            insertIdx = juce::jlimit(0, n, extDropTarget.wireSrcNode + 1);
        else
            insertIdx = n;

        // Compute exact hypothetical (N + 1)-column layout so existing units part smoothly into their
        // EXACT post-drop positions (including comfortably sliding left when inserting before OUT!)
        std::vector<float> colW((size_t)(n + 1), 78.0f);
        std::vector<float> colH((size_t)(n + 1), 100.0f);
        for (int i = 0; i < n; ++i) {
            const int dstCol = (i < insertIdx) ? i : (i + 1);
            const auto sz = computeNaturalBlockWorldSize(stageBlocks[(size_t)i].visual, false);
            colW[(size_t)dstCol] = sz.x;
            colH[(size_t)dstCol] = sz.y;
        }
        colW[(size_t)insertIdx] = ghostNat.x;
        colH[(size_t)insertIdx] = ghostNat.y;

        float gap = 56.0f;
        float sumW = 0.0f;
        for (float cw : colW) sumW += cw;
        const float maxUsableW = std::max(220.0f, w - 310.0f);
        float totalW = sumW + gap * static_cast<float>(n);
        if (totalW > maxUsableW) {
            const float shrink = maxUsableW / totalW;
            gap = std::max(22.0f, gap * shrink);
            for (float& cw : colW) cw *= shrink;
            for (float& ch : colH) ch *= shrink;
            sumW *= shrink;
            totalW = sumW + gap * static_cast<float>(n);
        }

        std::vector<float> colCX((size_t)(n + 1), w * 0.5f);
        float cx = w * 0.5f - totalW * 0.5f;
        for (int c = 0; c <= n; ++c) {
            colCX[(size_t)c] = cx + colW[(size_t)c] * 0.5f;
            cx += colW[(size_t)c] + gap;
        }

        for (int i = 0; i < n; ++i) {
            const int dstCol = (i < insertIdx) ? i : (i + 1);
            stageBlocks[(size_t)i].targetDodgeOffset = { colCX[(size_t)dstCol] - stageBlocks[(size_t)i].worldCenter.x, 0.0f };
        }

        const float hypMinX = colCX[0] - colW[0] * 0.5f;
        const float hypMaxX = colCX[(size_t)n] + colW[(size_t)n] * 0.5f;
        const float leftTopY  = chainMidY - colH[0] * 0.5f;
        const float rightTopY = chainMidY - colH[(size_t)n] * 0.5f;
        const float ioOffsetX = 96.0f;
        const juce::Point<float> hypIn  { std::max(46.0f, hypMinX - ioOffsetX),  juce::jlimit(28.0f, h * 0.44f, leftTopY - 8.0f) };
        const juce::Point<float> hypOut { std::min(w - 46.0f, hypMaxX + ioOffsetX), juce::jlimit(28.0f, h * 0.44f, rightTopY - 8.0f) };
        targetInDodgeOffset  = hypIn  - inWorldCenter;
        targetOutDodgeOffset = hypOut - outWorldCenter;
        extPartedGhostWorldCenter = { colCX[(size_t)insertIdx], chainMidY };
        extHasPartedGhostCenter = true;
        return;
    }

    // Custom Blueprint DAG / parallel layout: part upstream & downstream neighbors symmetrically around splice point
    const float halfPush = ghostNat.x * 0.5f + 34.0f;
    const int srcId = extDropTarget.wireSrcNode;
    const int dstId = extDropTarget.wireDstNode;

    if (dstId == -2 && srcId >= 0 && srcId < static_cast<int>(stageBlocks.size())) {
        const auto& srcB = stageBlocks[(size_t)srcId];
        const float srcRight = srcB.worldCenter.x + srcB.worldSize.x * 0.5f;
        const float desiredGhostX = srcRight + 32.0f + ghostNat.x * 0.5f;
        const float overflowR = std::max(0.0f, (desiredGhostX + ghostNat.x * 0.5f + 96.0f) - (w - 46.0f));
        if (overflowR > 1.0f) {
            for (auto& b : stageBlocks)
                b.targetDodgeOffset.x = -overflowR;
            targetInDodgeOffset.x = -overflowR;
        }
        const float ghostX = desiredGhostX - overflowR;
        const float hypOutX = std::min(w - 46.0f, ghostX + ghostNat.x * 0.5f + 96.0f);
        targetOutDodgeOffset = { hypOutX - outWorldCenter.x, 0.0f };
        extPartedGhostWorldCenter = { ghostX, srcB.worldCenter.y };
        extHasPartedGhostCenter = true;
    } else if (srcId == -1 && dstId >= 0 && dstId < static_cast<int>(stageBlocks.size())) {
        const auto& dstB = stageBlocks[(size_t)dstId];
        const float dstLeft = dstB.worldCenter.x - dstB.worldSize.x * 0.5f;
        const float desiredGhostX = dstLeft - 32.0f - ghostNat.x * 0.5f;
        const float overflowL = std::max(0.0f, 46.0f - (desiredGhostX - ghostNat.x * 0.5f - 96.0f));
        if (overflowL > 1.0f) {
            for (auto& b : stageBlocks)
                b.targetDodgeOffset.x = overflowL;
            targetOutDodgeOffset.x = overflowL;
        }
        const float ghostX = desiredGhostX + overflowL;
        const float hypInX = std::max(46.0f, ghostX - ghostNat.x * 0.5f - 96.0f);
        targetInDodgeOffset = { hypInX - inWorldCenter.x, 0.0f };
        extPartedGhostWorldCenter = { ghostX, dstB.worldCenter.y };
        extHasPartedGhostCenter = true;
    } else {
        const float splitX = extDropTarget.worldPos.x;
        for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i) {
            const bool isLeft = (i == srcId) || (i != dstId && stageBlocks[(size_t)i].worldCenter.x <= splitX);
            stageBlocks[(size_t)i].targetDodgeOffset.x = isLeft ? (-halfPush * 0.72f) : (halfPush * 0.72f);
        }
        targetInDodgeOffset.x = -halfPush * 0.72f;
        targetOutDodgeOffset.x = halfPush * 0.72f;
        extPartedGhostWorldCenter = extDropTarget.worldPos;
        extHasPartedGhostCenter = true;
    }
}

void StudioStageComponent::pulseBlock(int blockIndex) {
    if (blockIndex < 0 || blockIndex >= static_cast<int>(stageBlocks.size()))
        return;
    stageBlocks[(size_t)blockIndex].pulseAnim = 1.0f;
    repaint();
}

void StudioStageComponent::updateBlockKnobRaw(int blockIndex, int paramIndex, float newRaw, bool triggerPulse) {
    if (blockIndex < 0 || blockIndex >= static_cast<int>(stageBlocks.size()))
        return;
    auto& kv = stageBlocks[(size_t)blockIndex].visual.knobRaws;
    if (paramIndex >= 0) {
        if (paramIndex >= static_cast<int>(kv.size()))
            kv.resize((size_t)paramIndex + 1, 0.5f);
        kv[(size_t)paramIndex] = juce::jlimit(0.0f, 1.0f, newRaw);
    }
    if (triggerPulse)
        stageBlocks[(size_t)blockIndex].pulseAnim = 1.0f;
    repaint();
}

void StudioStageComponent::updateBlockBypass(int blockIndex, bool bypassed) {
    if (blockIndex < 0 || blockIndex >= static_cast<int>(stageBlocks.size()))
        return;
    stageBlocks[(size_t)blockIndex].visual.bypassed = bypassed;
    repaint();
}

void StudioStageComponent::setSelectedBlock(int blockIndex) {
    selectedIndex = (blockIndex >= 0 && blockIndex < static_cast<int>(stageBlocks.size())) ? blockIndex : -1;
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i)
        stageBlocks[(size_t)i].visual.selected = (i == selectedIndex);
    repaint();
}

// ---------------------------------------------------------------------------
// Bot Multi-Turn Chat & Tiny Centered Codex Version Dots
// ---------------------------------------------------------------------------
void StudioStageComponent::beginAiTurn(const juce::String& userPrompt, bool resetHistory, const juce::String& statusLabel) {
    aiThinking = true;
    aiStatusLabel = statusLabel;
    thoughtExpanded = true;
    if (resetHistory) {
        commits.clear();
        headCommitIdx = -1;
    } else if (headCommitIdx >= 0 && headCommitIdx + 1 < static_cast<int>(commits.size())) {
        commits.resize((size_t)headCommitIdx + 1);
    }

    ToneVersionCommit c;
    c.userPrompt = userPrompt;
    c.isStreaming = true;
    commits.push_back(std::move(c));
    headCommitIdx = static_cast<int>(commits.size()) - 1;
    hoveredCommitIdx = -1;

    syncSendStopButton();
    updateThoughtCardBounds();
    rebuildChatFeed(true);
    repaint();
}

void StudioStageComponent::appendThinkDelta(const juce::String& delta) {
    if (headCommitIdx < 0 || headCommitIdx >= static_cast<int>(commits.size()))
        return;
    commits[(size_t)headCommitIdx].thinkText += delta;
    rebuildChatFeed(true);
    repaint();
}

void StudioStageComponent::finalizeAiTurn(const juce::String& fullThink,
                                          const juce::String& dsl,
                                          const juce::String& assistantRaw,
                                          const juce::var& compiledGraph,
                                          const juce::StringArray& blockNames,
                                          bool keepExpanded) {
    aiThinking = false;
    if (headCommitIdx >= 0 && headCommitIdx < static_cast<int>(commits.size())) {
        auto& c = commits[(size_t)headCommitIdx];
        if (fullThink.isNotEmpty())
            c.thinkText = fullThink;
        c.dsl = dsl;
        c.assistantRaw = assistantRaw;
        c.compiledGraph = compiledGraph;
        c.blockNames = blockNames;
        c.isStreaming = false;
    }
    thoughtExpanded = keepExpanded;
    syncSendStopButton();
    updateThoughtCardBounds();
    rebuildChatFeed(true);
    repaint();
}

void StudioStageComponent::stopAiTurn() {
    aiThinking = false;
    if (headCommitIdx >= 0 && headCommitIdx < static_cast<int>(commits.size())) {
        auto& c = commits[(size_t)headCommitIdx];
        c.isStreaming = false;
        if (c.thinkText.trim().isEmpty())
            c.thinkText = "Stopped.";
        else
            c.thinkText += "\n[Stopped]";
    }
    syncSendStopButton();
    updateThoughtCardBounds();
    rebuildChatFeed(true);
    repaint();
}

void StudioStageComponent::abortAiTurn() {
    aiThinking = false;
    if (!commits.empty() && commits.back().isStreaming && commits.back().dsl.isEmpty()) {
        commits.pop_back();
        headCommitIdx = static_cast<int>(commits.size()) - 1;
    }
    thoughtExpanded = false;
    syncSendStopButton();
    updateThoughtCardBounds();
    rebuildChatFeed(true);
    repaint();
}

void StudioStageComponent::clearConversation() {
    aiThinking = false;
    commits.clear();
    headCommitIdx = -1;
    hoveredCommitIdx = -1;
    thoughtExpanded = false;
    syncSendStopButton();
    updateThoughtCardBounds();
    rebuildChatFeed(false);
    repaint();
}

void StudioStageComponent::appendSystemNotice(const juce::String& notice) {
    if (notice.isEmpty())
        return;
    if (headCommitIdx >= 0 && headCommitIdx < static_cast<int>(commits.size())) {
        auto& t = commits[(size_t)headCommitIdx].thinkText;
        if (t.isNotEmpty() && !t.endsWithChar('\n'))
            t += "\n";
        t += notice + "\n";
        rebuildChatFeed(true);
        repaint();
    }
}

void StudioStageComponent::setThoughtExpanded(bool expanded) {
    thoughtExpanded = expanded;
    if (!expanded)
        hoveredCommitIdx = -1;
    updateThoughtCardBounds();
    updateScreenRects();
    repaint();
}

void StudioStageComponent::setHeadCommitIndex(int idx) {
    if (idx < 0 || idx >= static_cast<int>(commits.size()))
        return;
    headCommitIdx = idx;
    rebuildChatFeed(false);
    const int bottomY = chatCanvas->getTurnBottomY(idx);
    const int targetY = std::max(0, bottomY - chatViewport.getHeight() + 14);
    chatViewport.setViewPosition(0, targetY);
    repaint();
}

void StudioStageComponent::setHoveredCommitForPreview(int idx) {
    hoveredCommitIdx = (idx >= 0 && idx < static_cast<int>(commits.size())) ? idx : -1;
    repaint();
}

void StudioStageComponent::rebuildChatFeed(bool scrollToBottom) {
    if (chatCanvas == nullptr)
        return;
    chatCanvas->setData(commits, headCommitIdx);
    const int vw = std::max(150, chatViewport.getWidth() - 6);
    chatCanvas->recomputeLayout(vw);
    updateCommitDotGeometry();
    if (scrollToBottom) {
        const int maxY = std::max(0, chatCanvas->getHeight() - chatViewport.getHeight());
        chatViewport.setViewPosition(0, maxY);
    }
}

void StudioStageComponent::resized() {
    updateThoughtCardBounds();
    layoutChainGeometry(false, false);
}

void StudioStageComponent::updateCommitDotGeometry() {
    commitDotCenters.clear();
    if (commits.empty() || gitRailRect.isEmpty())
        return;

    // Tiny vertically-centered Codex version locator dots (matching user's minimalist reference!)
    const int n = static_cast<int>(commits.size());
    const float cx = gitRailRect.getCentreX();
    const float maxStackH = std::max(16.0f, gitRailRect.getHeight() - 16.0f);
    const float step = (n <= 1) ? 0.0f : std::min(11.5f, maxStackH / static_cast<float>(n - 1));
    const float totalH = step * static_cast<float>(n - 1);
    const float startY = gitRailRect.getCentreY() - totalH * 0.5f;

    for (int i = 0; i < n; ++i)
        commitDotCenters.emplace_back(cx, startY + i * step);
}

void StudioStageComponent::updateThoughtCardBounds() {
    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    const float cardW = juce::jlimit(268.0f, std::max(290.0f, w * 0.62f), drawerWidth);
    const float cardH = std::max(160.0f, h - 24.0f);
    const float xOff = juce::jmap(thoughtSlide, -cardW - 24.0f, 12.0f);
    thoughtCardRect = juce::Rectangle<float>(xOff, 12.0f, cardW, cardH);
    botPillRect = juce::Rectangle<float>(14.0f, 13.0f, 36.0f, 36.0f);

    // Narrow left margin for tiny vertically-centered Codex dots (NO divider line!)
    const float topHeaderBottom = thoughtCardRect.getY() + 38.0f;
    const float inputAreaTop = thoughtCardRect.getBottom() - 48.0f;
    gitRailRect = juce::Rectangle<float>(thoughtCardRect.getX() + 4.0f,
                                         topHeaderBottom,
                                         15.0f,
                                         std::max(30.0f, inputAreaTop - topHeaderBottom));
    updateCommitDotGeometry();

    const bool showChild = thoughtSlide > 0.15f;
    chatViewport.setVisible(showChild);
    chatInput.setVisible(showChild);
    chatSendBtn.setVisible(showChild);
    collapseThoughtBtn.setVisible(showChild);

    if (showChild) {
        auto inner = thoughtCardRect.reduced(11.0f, 9.0f);
        auto topBar = inner.removeFromTop(26.0f);
        collapseThoughtBtn.setBounds(topBar.removeFromRight(24.0f).toNearestInt());

        inner.removeFromTop(4.0f);

        // Bottom input row spans FULL WIDTH (顶格 — aligns directly to left card padding!)
        auto inputRow = inner.removeFromBottom(36.0f);
        chatSendBtn.setBounds(inputRow.removeFromRight(36.0f).toNearestInt());
        inputRow.removeFromRight(6.0f);
        chatInputFrameRect = inputRow;
        chatInput.setBounds(inputRow.reduced(9.0f, 1.0f).toNearestInt());

        inner.removeFromBottom(6.0f);
        // Leave narrow 15px left strip for the tiny vertically-centered dots (only when commits exist)
        if (!commits.empty())
            inner.removeFromLeft(15.0f);
        chatViewport.setBounds(inner.toNearestInt());
        if (chatCanvas != nullptr)
            chatCanvas->recomputeLayout(std::max(160, chatViewport.getWidth() - 6));
    }
}

// ---------------------------------------------------------------------------
// Blueprint World Layout: Compact Centered Init & Snug Elastic IN/OUT
// ---------------------------------------------------------------------------
void StudioStageComponent::updateIoTargetsFromBlocks(bool snapImmediate) {
    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    if (w < 60.0f || h < 60.0f)
        return;

    const float midY = h * 0.52f;
    if (stageBlocks.empty()) {
        // Short, calm, centered IN <-> OUT dry span on Init Rig (never awkwardly wide!)
        const float halfSpan = std::min(92.0f, w * 0.14f);
        targetInWorldCenter  = { w * 0.5f - halfSpan, midY };
        targetOutWorldCenter = { w * 0.5f + halfSpan, midY };
    } else {
        float minBlockX = w;
        float maxBlockX = 0.0f;
        float leftTopY = midY;
        float rightTopY = midY;

        for (const auto& b : stageBlocks) {
            const float bxL = b.targetWorldCenter.x - b.worldSize.x * 0.5f;
            const float bxR = b.targetWorldCenter.x + b.worldSize.x * 0.5f;
            const float bTop = b.targetWorldCenter.y - b.worldSize.y * 0.5f;
            if (bxL <= minBlockX) {
                minBlockX = bxL;
                leftTopY = bTop;
            }
            if (bxR >= maxBlockX) {
                maxBlockX = bxR;
                rightTopY = bTop;
            }
        }

        // Comfortable IN & OUT lead wires beside & slightly above the outer blocks
        // (~69px clear wire span on both ends so inserting before first or after last block is effortless!)
        const float snugOffsetX = 96.0f;
        const float inY  = juce::jlimit(28.0f, h * 0.44f, leftTopY - 8.0f);
        const float outY = juce::jlimit(28.0f, h * 0.44f, rightTopY - 8.0f);
        targetInWorldCenter  = { std::max(46.0f, minBlockX - snugOffsetX), inY };
        targetOutWorldCenter = { std::min(w - 46.0f, maxBlockX + snugOffsetX), outY };
    }

    if (snapImmediate || !ioPosInitialized) {
        inWorldCenter = targetInWorldCenter;
        outWorldCenter = targetOutWorldCenter;
        ioPosInitialized = true;
    }
}

void StudioStageComponent::layoutChainGeometry(bool resetWorldPositions, bool animateElastic) {
    const float w = static_cast<float>(getWidth());
    const float h = static_cast<float>(getHeight());
    if (w < 60.0f || h < 60.0f)
        return;

    if (stageBlocks.empty()) {
        graphEdges.clear();
        updateIoTargetsFromBlocks(!animateElastic);
        updateScreenRects();
        return;
    }

    int maxCol = 0;
    for (const auto& b : stageBlocks)
        maxCol = std::max(maxCol, b.colIndex);
    const int nCols = maxCol + 1;

    const float chainMidY = h * 0.52f;
    const float maxSerialH = juce::jlimit(92.0f, 158.0f, h * 0.48f);
    const float maxBranchH = juce::jlimit(62.0f, 100.0f, h * 0.30f);
    const float maxColWCap = 210.0f;

    // Step 1: Natural hardware sizes per block + column widths
    std::vector<float> colW((size_t)nCols, 78.0f);
    for (auto& b : stageBlocks) {
        const bool isPar = (b.totalBranches > 1);
        const float targetH = isPar ? maxBranchH : maxSerialH;
        const float ar = art::getHardwareAspectRatio(b.visual);
        float uw = targetH * ar;
        float uh = targetH;
        if (b.visual.slot != "amp" && b.visual.slot != "cab" && b.visual.slot != "eq_filter") {
            uh = std::min(uh, targetH * 0.90f);
            uw = uh * ar;
        }
        if (uw > maxColWCap) {
            const float sc = maxColWCap / uw;
            uw *= sc;
            uh *= sc;
        }
        b.worldSize = { uw, uh };
        colW[(size_t)b.colIndex] = std::max(colW[(size_t)b.colIndex], uw);
    }

    // Step 2: Compact centered natural span (elastically grows outward as blocks are inserted!)
    float gap = 56.0f;
    float sumColW = 0.0f;
    for (float cw : colW)
        sumColW += cw;
    const float maxUsableChainW = std::max(220.0f, w - 310.0f);
    float totalW = sumColW + gap * static_cast<float>(std::max(0, nCols - 1));
    if (totalW > maxUsableChainW) {
        const float shrink = maxUsableChainW / totalW;
        gap = std::max(22.0f, gap * shrink);
        for (float& cw : colW)
            cw *= shrink;
        for (auto& b : stageBlocks)
            b.worldSize *= shrink;
        sumColW *= shrink;
        totalW = sumColW + gap * static_cast<float>(std::max(0, nCols - 1));
    }

    std::vector<float> colCenterX((size_t)nCols, w * 0.5f);
    float cursorX = w * 0.5f - totalW * 0.5f;
    for (int c = 0; c < nCols; ++c) {
        colCenterX[(size_t)c] = cursorX + colW[(size_t)c] * 0.5f;
        cursorX += colW[(size_t)c] + gap;
    }

    for (auto& b : stageBlocks) {
        const bool isPar = (b.totalBranches > 1);
        if (resetWorldPositions || !b.hasCustomWorldPos) {
            const float cx = colCenterX[(size_t)b.colIndex];
            float cy = chainMidY;
            if (isPar) {
                const float offset = std::min(h * 0.21f, maxBranchH * 0.64f);
                cy = (b.branchRow == 0) ? (chainMidY - offset) : (chainMidY + offset);
            }
            b.targetWorldCenter = { cx, cy };
            if (!animateElastic || !b.hasWorldPosInit) {
                b.worldCenter = b.targetWorldCenter;
                b.hasWorldPosInit = true;
            }
            b.hasCustomWorldPos = false;
        } else {
            b.targetWorldCenter = b.worldCenter;
        }
    }

    updateIoTargetsFromBlocks(!animateElastic);

    if (!customEdgesEdited) {
        graphEdges.clear();
        std::vector<std::vector<int>> cols((size_t)nCols);
        for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i)
            cols[(size_t)stageBlocks[(size_t)i].colIndex].push_back(i);

        for (int idx : cols[0])
            graphEdges.emplace_back(-1, idx);

        for (int c = 0; c < nCols - 1; ++c) {
            const auto& src = cols[(size_t)c];
            const auto& dst = cols[(size_t)(c + 1)];
            if (src.size() == dst.size()) {
                for (size_t k = 0; k < src.size(); ++k)
                    graphEdges.emplace_back(src[k], dst[k]);
            } else {
                for (int s : src)
                    for (int d : dst)
                        graphEdges.emplace_back(s, d);
            }
        }

        for (int idx : cols[(size_t)(nCols - 1)])
            graphEdges.emplace_back(idx, -2);
    }

    updateScreenRects();
}

void StudioStageComponent::updateScreenRects() {
    inJackRect  = worldToScreenRect(inWorldCenter + inDodgeOffset, ioWorldSize);
    outJackRect = worldToScreenRect(outWorldCenter + outDodgeOffset, ioWorldSize);
    for (auto& b : stageBlocks)
        b.paintedRect = worldToScreenRect(b.worldCenter + b.dodgeOffset, b.worldSize);
}

// ---------------------------------------------------------------------------
// Blueprint Port Pin Positions & Hit Testing
// ---------------------------------------------------------------------------
juce::Point<float> StudioStageComponent::getBaseInputPinScreen(int nodeIdx) const {
    if (nodeIdx == -2) {
        const auto r = worldToScreenRect(outWorldCenter, ioWorldSize);
        return { r.getX(), r.getCentreY() };
    }
    if (nodeIdx >= 0 && nodeIdx < static_cast<int>(stageBlocks.size())) {
        const auto r = worldToScreenRect(stageBlocks[(size_t)nodeIdx].worldCenter, stageBlocks[(size_t)nodeIdx].worldSize);
        return { r.getX(), r.getCentreY() };
    }
    return {};
}

juce::Point<float> StudioStageComponent::getBaseOutputPinScreen(int nodeIdx, int slotIdx) const {
    if (nodeIdx == -1) {
        const auto r = worldToScreenRect(inWorldCenter, ioWorldSize);
        return { r.getRight(), r.getCentreY() };
    }
    if (nodeIdx >= 0 && nodeIdx < static_cast<int>(stageBlocks.size())) {
        const auto r = worldToScreenRect(stageBlocks[(size_t)nodeIdx].worldCenter, stageBlocks[(size_t)nodeIdx].worldSize);
        if (slotIdx == 0)
            return { r.getRight(), r.getCentreY() };
        const float dy = std::min(r.getHeight() * 0.28f, 15.0f * canvasZoom);
        return { r.getRight(), r.getCentreY() + dy };
    }
    return {};
}

juce::Point<float> StudioStageComponent::getInputPinScreen(int nodeIdx) const {
    if (nodeIdx == -2)
        return { outJackRect.getX(), outJackRect.getCentreY() };
    if (nodeIdx >= 0 && nodeIdx < static_cast<int>(stageBlocks.size())) {
        const auto& r = stageBlocks[(size_t)nodeIdx].paintedRect;
        return { r.getX(), r.getCentreY() };
    }
    return {};
}

juce::Point<float> StudioStageComponent::getOutputPinScreen(int nodeIdx, int slotIdx) const {
    if (nodeIdx == -1)
        return { inJackRect.getRight(), inJackRect.getCentreY() };
    if (nodeIdx >= 0 && nodeIdx < static_cast<int>(stageBlocks.size())) {
        const auto& r = stageBlocks[(size_t)nodeIdx].paintedRect;
        if (slotIdx == 0)
            return { r.getRight(), r.getCentreY() - (slotIdx == 0 ? 0.0f : 0.0f) };
        // Second output pin (Fork pin) sits cleanly 14px below primary output pin on right edge!
        const float dy = std::min(r.getHeight() * 0.28f, 15.0f * canvasZoom);
        return { r.getRight(), r.getCentreY() + dy };
    }
    return {};
}

int StudioStageComponent::hitTestOutputPin(juce::Point<float> pt, int& outSlotIdx) const {
    const float hitR = 12.0f;
    // Check IN pill output pin
    if (pt.getDistanceFrom(getOutputPinScreen(-1, 0)) <= hitR) {
        outSlotIdx = 0;
        return -1;
    }
    for (int i = static_cast<int>(stageBlocks.size()) - 1; i >= 0; --i) {
        // Check secondary Fork pin first (slot 1), then primary output pin (slot 0)
        if (pt.getDistanceFrom(getOutputPinScreen(i, 1)) <= hitR) {
            outSlotIdx = 1;
            return i;
        }
        if (pt.getDistanceFrom(getOutputPinScreen(i, 0)) <= hitR) {
            outSlotIdx = 0;
            return i;
        }
    }
    return -99;
}

int StudioStageComponent::hitTestInputPin(juce::Point<float> pt) const {
    const float hitR = 15.0f;
    if (pt.getDistanceFrom(getInputPinScreen(-2)) <= hitR || outJackRect.expanded(8.0f).contains(pt))
        return -2;
    for (int i = static_cast<int>(stageBlocks.size()) - 1; i >= 0; --i) {
        if (pt.getDistanceFrom(getInputPinScreen(i)) <= hitR
            || stageBlocks[(size_t)i].paintedRect.expanded(5.0f).contains(pt))
            return i;
    }
    return -99;
}

int StudioStageComponent::hitTestInputPinExact(juce::Point<float> pt) const {
    const float hitR = 11.0f;
    if (pt.getDistanceFrom(getInputPinScreen(-2)) <= hitR)
        return -2;
    for (int i = static_cast<int>(stageBlocks.size()) - 1; i >= 0; --i) {
        if (pt.getDistanceFrom(getInputPinScreen(i)) <= hitR)
            return i;
    }
    return -99;
}

int StudioStageComponent::hitTestOutputPinOrBody(juce::Point<float> pt) const {
    const float hitR = 15.0f;
    if (pt.getDistanceFrom(getOutputPinScreen(-1, 0)) <= hitR || inJackRect.expanded(8.0f).contains(pt))
        return -1;
    for (int i = static_cast<int>(stageBlocks.size()) - 1; i >= 0; --i) {
        if (pt.getDistanceFrom(getOutputPinScreen(i, 0)) <= hitR
            || pt.getDistanceFrom(getOutputPinScreen(i, 1)) <= hitR
            || stageBlocks[(size_t)i].paintedRect.expanded(5.0f).contains(pt))
            return i;
    }
    return -99;
}

int StudioStageComponent::findNearestWireForInsert(juce::Point<float> pt,
                                                   float maxDistPx,
                                                   juce::Point<float>& outSnapScreen,
                                                   int& outSrc,
                                                   int& outDst) const {
    float bestDist = maxDistPx;
    int bestIdx = -1;

    auto sampleCurve = [&](juce::Point<float> p1, juce::Point<float> p2, int edgeId, int srcId, int dstId) {
        const float spanX = p2.x - p1.x;
        const float absY = std::abs(p2.y - p1.y);
        const float dx = (spanX >= 18.0f)
                             ? juce::jlimit(24.0f, 110.0f, std::max(spanX * 0.48f, absY * 0.28f))
                             : juce::jlimit(32.0f, 95.0f, absY * 0.42f + 26.0f);
        const auto c1 = juce::Point<float>(p1.x + dx, p1.y);
        const auto c2 = juce::Point<float>(p2.x - dx, p2.y);
        for (int s = 1; s < 24; ++s) {
            const float t = static_cast<float>(s) / 24.0f;
            const float u = 1.0f - t;
            const auto bp = p1 * (u * u * u) + c1 * (3.0f * u * u * t)
                          + c2 * (3.0f * u * t * t) + p2 * (t * t * t);
            const float d = pt.getDistanceFrom(bp);
            if (d < bestDist) {
                bestDist = d;
                bestIdx = edgeId;
                outSnapScreen = bp;
                outSrc = srcId;
                outDst = dstId;
            }
        }
    };

    if (graphEdges.empty()) {
        sampleCurve(getBaseOutputPinScreen(-1, 0), getBaseInputPinScreen(-2), -2, -1, -2);
        return bestIdx;
    }

    std::vector<int> srcSeen(stageBlocks.size() + 2, 0);
    auto mapIdx = [&](int id) -> size_t {
        if (id == -1) return stageBlocks.size();
        if (id == -2) return stageBlocks.size() + 1;
        return (size_t)id;
    };
    for (int ei = 0; ei < static_cast<int>(graphEdges.size()); ++ei) {
        const auto& edge = graphEdges[(size_t)ei];
        const size_t si = mapIdx(edge.first);
        const int outSlot = (si < srcSeen.size() && srcSeen[si] > 0) ? 1 : 0;
        if (si < srcSeen.size()) srcSeen[si]++;
        const auto p1 = getBaseOutputPinScreen(edge.first, outSlot);
        const auto p2 = getBaseInputPinScreen(edge.second);
        sampleCurve(p1, p2, ei, edge.first, edge.second);

        // Generous magnetic landing corridors at BOTH chain ends (IN -> first block & last block -> OUT)
        // so inserting at the very start or very end of the chain feels effortless!
        if (edge.second == -2 && edge.first >= 0) {
            const float zoneX0 = p1.x - 6.0f;
            const float zoneX1 = std::max(p2.x + 56.0f, p1.x + 120.0f);
            const float dy = std::abs(pt.y - p1.y);
            if (pt.x >= zoneX0 && pt.x <= zoneX1 && dy <= 66.0f) {
                const float effD = dy * 0.45f;
                if (effD < bestDist) {
                    bestDist = effD;
                    bestIdx = ei;
                    outSnapScreen = { (p1.x + p2.x) * 0.5f, p1.y };
                    outSrc = edge.first;
                    outDst = edge.second;
                }
            }
        } else if (edge.first == -1 && edge.second >= 0) {
            const float zoneX0 = std::min(p1.x - 56.0f, p2.x - 120.0f);
            const float zoneX1 = p2.x + 6.0f;
            const float dy = std::abs(pt.y - p2.y);
            if (pt.x >= zoneX0 && pt.x <= zoneX1 && dy <= 66.0f) {
                const float effD = dy * 0.45f;
                if (effD < bestDist) {
                    bestDist = effD;
                    bestIdx = ei;
                    outSnapScreen = { (p1.x + p2.x) * 0.5f, p2.y };
                    outSrc = edge.first;
                    outDst = edge.second;
                }
            }
        }
    }
    return bestIdx;
}

int StudioStageComponent::hitTestWireEdge(juce::Point<float> pt) const {
    for (int ei = static_cast<int>(graphEdges.size()) - 1; ei >= 0; --ei) {
        const auto& edge = graphEdges[(size_t)ei];
        int outOccur = 0;
        for (int k = 0; k < ei; ++k)
            if (graphEdges[(size_t)k].first == edge.first) ++outOccur;
        const auto p1 = getOutputPinScreen(edge.first, outOccur > 0 ? 1 : 0);
        const auto p2 = getInputPinScreen(edge.second);
        const float dx = std::max(26.0f, std::abs(p2.x - p1.x) * 0.46f);
        // Sample cubic Bezier at 16 steps for accurate wire hit-test
        for (int s = 1; s < 16; ++s) {
            const float t = static_cast<float>(s) / 16.0f;
            const float u = 1.0f - t;
            const auto c1 = juce::Point<float>(p1.x + dx, p1.y);
            const auto c2 = juce::Point<float>(p2.x - dx, p2.y);
            const auto bp = p1 * (u * u * u) + c1 * (3.0f * u * u * t) + c2 * (3.0f * u * t * t) + p2 * (t * t * t);
            if (pt.getDistanceFrom(bp) <= 6.5f)
                return ei;
        }
    }
    return -1;
}

void StudioStageComponent::timerCallback() {
    bool dirty = false;

    const float targetSlide = thoughtExpanded ? 1.0f : 0.0f;
    if (std::abs(thoughtSlide - targetSlide) > 0.004f) {
        thoughtSlide += (targetSlide - thoughtSlide) * 0.22f;
        if (std::abs(thoughtSlide - targetSlide) <= 0.004f)
            thoughtSlide = targetSlide;
        updateThoughtCardBounds();
        updateScreenRects();
        dirty = true;
    }

    if (aiThinking) {
        botPulsePhase += 0.12f;
        dirty = true;
    }

    // Smooth elastic IN/OUT & block expansion animation (natural stretch when inserting pedals!)
    bool posMoved = false;
    auto lerpPt = [&](juce::Point<float>& cur, juce::Point<float> dst) {
        if (cur.getDistanceFrom(dst) > 0.35f) {
            cur += (dst - cur) * 0.22f;
            if (cur.getDistanceFrom(dst) <= 0.35f)
                cur = dst;
            posMoved = true;
        }
    };
    lerpPt(inWorldCenter, targetInWorldCenter);
    lerpPt(outWorldCenter, targetOutWorldCenter);
    lerpPt(inDodgeOffset, targetInDodgeOffset);
    lerpPt(outDodgeOffset, targetOutDodgeOffset);

    for (auto& b : stageBlocks) {
        if (!b.hasCustomWorldPos)
            lerpPt(b.worldCenter, b.targetWorldCenter);
        lerpPt(b.dodgeOffset, b.targetDodgeOffset);
        if (b.spawnAnim < 1.0f) {
            b.spawnAnim = std::min(1.0f, b.spawnAnim + 0.085f);
            dirty = true;
        }
        if (b.pulseAnim > 0.005f) {
            b.pulseAnim *= 0.90f;
            if (b.pulseAnim <= 0.005f) b.pulseAnim = 0.0f;
            dirty = true;
        }
    }
    if (posMoved) {
        updateScreenRects();
        dirty = true;
    }

    if (dirty)
        repaint();
}

// ---------------------------------------------------------------------------
// Refined Shadowless Connection Lines & Compact Top I/O Pills
// ---------------------------------------------------------------------------
void StudioStageComponent::drawDelicateWire(juce::Graphics& g,
                                            juce::Point<float> p1,
                                            juce::Point<float> p2,
                                            juce::Colour lineCol,
                                            float alpha,
                                            float strokeW,
                                            bool dashed) {
    const float spanX = p2.x - p1.x;
    const float absY = std::abs(p2.y - p1.y);
    juce::Path path;
    path.startNewSubPath(p1);
    if (spanX >= 18.0f) {
        const float dx = juce::jlimit(24.0f, 110.0f, std::max(spanX * 0.48f, absY * 0.28f));
        path.cubicTo(p1.x + dx, p1.y, p2.x - dx, p2.y, p2.x, p2.y);
    } else {
        // Clean Blueprint vertical-drop / wrap-back curve when nodes are dragged above/behind each other
        const float bend = juce::jlimit(32.0f, 95.0f, absY * 0.42f + 26.0f);
        path.cubicTo(p1.x + bend, p1.y, p2.x - bend, p2.y, p2.x, p2.y);
    }

    g.setColour(lineCol.withMultipliedAlpha(alpha));
    const juce::PathStrokeType st(strokeW, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);
    if (dashed) {
        const float dashLens[2] = { 5.0f, 4.0f };
        juce::Path dashedPath;
        st.createDashedStroke(dashedPath, path, dashLens, 2);
        g.fillPath(dashedPath);
    } else {
        g.strokePath(path, st);
    }
}

void StudioStageComponent::drawCompactIoPill(juce::Graphics& g, juce::Rectangle<float> r, bool isOutput) {
    const float cr = r.getHeight() * 0.48f;
    // Ultra-clean compact micro-hardware pill tucked ABOVE chain (subtle refined look, no heavy chunkiness)
    g.setColour(juce::Colour(0xe81e232d));
    g.fillRoundedRectangle(r, cr);
    g.setColour(juce::Colour(0x38ffffff));
    g.drawRoundedRectangle(r.reduced(0.4f), cr, 0.85f);

    const float dotR = std::max(2.0f, r.getHeight() * 0.14f);
    const auto ledCol = isOutput ? art::colAmber() : art::colOkGreen();
    const float ledX = isOutput ? (r.getRight() - r.getHeight() * 0.46f) : (r.getX() + r.getHeight() * 0.46f);
    g.setColour(ledCol);
    g.fillEllipse(ledX - dotR, r.getCentreY() - dotR, dotR * 2.0f, dotR * 2.0f);

    g.setColour(juce::Colour(0xffdce3ee));
    g.setFont(art::displayFont(std::max(8.2f, r.getHeight() * 0.48f), true, 0.08f));
    auto txtR = isOutput ? r.withTrimmedRight(r.getHeight() * 0.65f).withTrimmedLeft(5.0f)
                         : r.withTrimmedLeft(r.getHeight() * 0.65f).withTrimmedRight(5.0f);
    g.drawFittedText(isOutput ? "OUT" : "IN", txtR.toNearestInt(), juce::Justification::centred, 1);

    // Subtle connection port socket on right of IN / left of OUT
    const float pinR = std::max(2.6f, 3.1f * canvasZoom);
    const float px = isOutput ? r.getX() : r.getRight();
    const float py = r.getCentreY();
    g.setColour(juce::Colour(0xfff4f6fa));
    g.fillEllipse(px - pinR, py - pinR, pinR * 2.0f, pinR * 2.0f);
    g.setColour(isOutput ? art::colAmber() : juce::Colour(0xff7a869a));
    g.drawEllipse(px - pinR, py - pinR, pinR * 2.0f, pinR * 2.0f, 1.25f);
}

// ---------------------------------------------------------------------------
// Minimalist Coding-Agent Bot Drawer & Tiny Centered Codex Dots
// ---------------------------------------------------------------------------
void StudioStageComponent::drawFloatingBotDrawer(juce::Graphics& g) {
    if (thoughtSlide <= 0.04f) {
        g.setColour(juce::Colour(0x320f172a));
        g.fillEllipse(botPillRect.translated(0.0f, 3.5f));
        g.setColour(juce::Colour(0xe8171c25));
        g.fillEllipse(botPillRect);
        const bool hasHist = !commits.empty();
        g.setColour(aiThinking ? art::colAmber()
                               : (hasHist ? art::colAmber().withAlpha(0.65f) : juce::Colour(0x38ffffff)));
        g.drawEllipse(botPillRect.reduced(0.5f), 1.2f);
        art::drawIcon(g, IconKind::Bot, botPillRect.reduced(7.0f),
                      (aiThinking || hasHist) ? art::colAmber() : juce::Colour(0xffe5e9f2), 1.55f);
        if (hasHist) {
            auto bdg = juce::Rectangle<float>(botPillRect.getRight() - 9.5f, botPillRect.getY() - 2.0f, 12.5f, 12.5f);
            g.setColour(art::colAmber());
            g.fillEllipse(bdg);
            g.setColour(juce::Colour(0xff111318));
            g.setFont(art::displayFont(8.8f, true, 0.02f));
            g.drawText(juce::String(commits.size()), bdg.toNearestInt(), juce::Justification::centred, false);
        }
        return;
    }

    auto r = thoughtCardRect;
    const float cr = 13.0f;

    // Soft elevated 3D shadow on white studio backdrop
    g.setColour(juce::Colour(0x160f172a));
    g.fillRoundedRectangle(r.translated(3.0f, 12.0f).expanded(2.5f), cr + 2.5f);
    g.setColour(juce::Colour(0x280f172a));
    g.fillRoundedRectangle(r.translated(1.5f, 6.0f).expanded(0.8f), cr + 0.8f);

    // Clean dark frosted coding-agent canvas (NO internal vertical divider line!)
    juce::ColourGradient cardGrad(juce::Colour(0xef151921), r.getX(), r.getY(),
                                  juce::Colour(0xf6101319), r.getX(), r.getBottom(), false);
    g.setGradientFill(cardGrad);
    g.fillRoundedRectangle(r, cr);

    // Crisp hairline specular border
    g.setColour(juce::Colour(0x28ffffff));
    g.drawRoundedRectangle(r.reduced(0.5f), cr, 1.0f);

    // Minimal Header: ONLY Bot icon top-left (+ close button top-right; ZERO "v1" clutter!)
    auto header = r.reduced(10.0f, 8.0f).removeFromTop(24.0f);
    auto botBadge = header.removeFromLeft(24.0f);
    const float pulse = aiThinking ? (0.5f + 0.5f * std::sin(botPulsePhase)) : 0.0f;
    if (aiThinking) {
        g.setColour(art::colAmber().withAlpha(0.18f + 0.16f * pulse));
        g.fillEllipse(botBadge.expanded(3.0f));
    }
    g.setColour(aiThinking ? art::colAmber().withAlpha(0.22f) : juce::Colour(0x14ffffff));
    g.fillEllipse(botBadge);
    const bool isEarListening = aiThinking && aiStatusLabel.containsIgnoreCase("listening");
    art::drawIcon(g, isEarListening ? IconKind::Ear : IconKind::Bot, botBadge.reduced(4.0f),
                  aiThinking ? art::colAmber() : art::colAmber().withAlpha(0.90f), 1.5f);
    if (aiThinking && aiStatusLabel.isNotEmpty()) {
        auto lblArea = header.withTrimmedLeft(8.0f).withTrimmedRight(28.0f);
        g.setColour(art::colAmber().withAlpha(0.72f + 0.28f * pulse));
        g.setFont(art::displayFont(11.2f, true, 0.05f));
        g.drawText(aiStatusLabel, lblArea.toNearestInt(), juce::Justification::centredLeft, true);
    }

    // Full-width flush bottom input pill container (generous r=10.0f matching Send button!)
    if (!chatInputFrameRect.isEmpty()) {
        const bool focused = chatInput.hasKeyboardFocus(true);
        g.setColour(juce::Colour(0xcc0a0d13));
        g.fillRoundedRectangle(chatInputFrameRect, 10.0f);
        g.setColour(focused ? art::colAmber().withAlpha(0.75f) : juce::Colour(0x24ffffff));
        g.drawRoundedRectangle(chatInputFrameRect.reduced(0.5f), 10.0f, 1.0f);
    }

    // Tiny vertically-centered Codex version locator dots (NO connecting line, matching reference!)
    for (size_t i = 0; i < commitDotCenters.size(); ++i) {
        const auto pt = commitDotCenters[i];
        const bool isHead = (static_cast<int>(i) == headCommitIdx);
        const bool isHov = (static_cast<int>(i) == hoveredCommitIdx);
        const bool isFuture = (headCommitIdx >= 0 && static_cast<int>(i) > headCommitIdx);

        if (isHov) {
            g.setColour(art::colAmber().withAlpha(0.24f));
            g.fillEllipse(pt.x - 5.5f, pt.y - 5.5f, 11.0f, 11.0f);
        }

        const float dotR = (isHead || isHov) ? 2.9f : 2.3f;
        const auto dotCol = isHead   ? art::colAmber()
                          : isHov    ? juce::Colour(0xffe5e9f2)
                          : isFuture ? juce::Colour(0x2c64748b)
                                     : juce::Colour(0x5a8c96a8);
        g.setColour(dotCol);
        g.fillEllipse(pt.x - dotR, pt.y - dotR, dotR * 2.0f, dotR * 2.0f);
    }

    // Subtle right-edge resize grip pill (illuminates smoothly on hover or drag!)
    if (hoveringResizeEdge || dragMode == DragMode::ResizeDrawer) {
        const float gx = r.getRight() - 2.5f;
        const float gy = r.getCentreY() - 16.0f;
        g.setColour(art::colAmber().withAlpha(dragMode == DragMode::ResizeDrawer ? 0.90f : 0.55f));
        g.fillRoundedRectangle(gx, gy, 2.5f, 32.0f, 1.25f);
    }
}

void StudioStageComponent::drawGitHoverBubble(juce::Graphics& g) {
    if (thoughtSlide <= 0.5f || hoveredCommitIdx < 0
        || hoveredCommitIdx >= static_cast<int>(commits.size())
        || hoveredCommitIdx >= static_cast<int>(commitDotCenters.size()))
        return;

    const auto& c = commits[(size_t)hoveredCommitIdx];
    const auto dotPt = commitDotCenters[(size_t)hoveredCommitIdx];

    const juce::String promptText = c.userPrompt.isNotEmpty() ? c.userPrompt : juce::String("Snapshot");
    const juce::Font bodyFont = art::uiFont(11.3f);

    const float maxBubbleW = 220.0f;
    juce::AttributedString as;
    as.append(promptText, bodyFont, juce::Colour(0xfff1f5f9));
    as.setWordWrap(juce::AttributedString::byWord);
    juce::TextLayout tl;
    tl.createLayout(as, maxBubbleW - 30.0f);

    const float textW = std::min(maxBubbleW - 30.0f, std::max(64.0f, tl.getWidth() + 4.0f));
    const float textH = std::min(64.0f, std::max(16.0f, tl.getHeight() + 2.0f));
    const float bubW = textW + (hoveredCommitIdx != headCommitIdx ? 34.0f : 20.0f);
    const float bubH = textH + 16.0f;

    const float bx = dotPt.x + 12.0f;
    const float by = juce::jlimit(thoughtCardRect.getY() + 10.0f,
                                  thoughtCardRect.getBottom() - bubH - 10.0f,
                                  dotPt.y - bubH * 0.5f);
    juce::Rectangle<float> bub(bx, by, bubW, bubH);

    g.setColour(juce::Colour(0x52000000));
    g.fillRoundedRectangle(bub.translated(2.0f, 4.0f), 8.0f);

    g.setColour(juce::Colour(0xf810141c));
    g.fillRoundedRectangle(bub, 8.0f);
    g.setColour(art::colAmber().withAlpha(0.65f));
    g.drawRoundedRectangle(bub.reduced(0.5f), 8.0f, 0.95f);

    // Subtle pointer arrow aimed at hovered dot
    const float arrowY = juce::jlimit(bub.getY() + 8.0f, bub.getBottom() - 8.0f, dotPt.y);
    juce::Path tri;
    tri.startNewSubPath(bx - 5.0f, arrowY);
    tri.lineTo(bx + 1.0f, arrowY - 4.0f);
    tri.lineTo(bx + 1.0f, arrowY + 4.0f);
    tri.closeSubPath();
    g.setColour(juce::Colour(0xf810141c));
    g.fillPath(tri);

    tl.draw(g, juce::Rectangle<float>(bub.getX() + 10.0f, bub.getY() + 8.0f, textW, textH));
    if (hoveredCommitIdx != headCommitIdx) {
        art::drawIcon(g, IconKind::Undo,
                      juce::Rectangle<float>(bub.getRight() - 20.0f, bub.getCentreY() - 6.0f, 12.0f, 12.0f),
                      art::colAmber().withAlpha(0.88f), 1.35f);
    }
}

// ---------------------------------------------------------------------------
// Main Paint
// ---------------------------------------------------------------------------
void StudioStageComponent::paint(juce::Graphics& g) {
    // 1) Bright white cyclorama photo-studio backdrop
    art::drawWhiteStudioBackdrop(g, getLocalBounds().toFloat());

    // 2) Refined, delicate, SHADOWLESS Bezier connection wires (behind units)
    if (graphEdges.empty()) {
        const bool isSnapDry = (extDragActive && extDropTarget.snapToWire && extDropTarget.wireEdgeIndex == -2);
        drawDelicateWire(g, getOutputPinScreen(-1, 0), getInputPinScreen(-2),
                         isSnapDry ? art::colAmber() : juce::Colour(0xff8e99ab),
                         isSnapDry ? 1.0f : (stageBlocks.empty() ? 0.65f : 0.45f),
                         isSnapDry ? 2.6f : 1.5f,
                         !stageBlocks.empty() && !isSnapDry);
    } else {
        std::vector<int> srcSeen(stageBlocks.size() + 2, 0);
        auto mapIdx = [&](int id) -> size_t {
            if (id == -1) return stageBlocks.size();
            if (id == -2) return stageBlocks.size() + 1;
            return (size_t)id;
        };

        for (int ei = 0; ei < static_cast<int>(graphEdges.size()); ++ei) {
            const auto& edge = graphEdges[(size_t)ei];
            const size_t si = mapIdx(edge.first);
            const int outSlot = (si < srcSeen.size() && srcSeen[si] > 0) ? 1 : 0;
            if (si < srcSeen.size()) srcSeen[si]++;

            const auto p1 = getOutputPinScreen(edge.first, outSlot);
            const auto p2 = getInputPinScreen(edge.second);

            float alpha = 0.88f;
            juce::Colour lineCol(0xff7f8a9c); // Refined muted slate
            if (edge.second >= 0 && edge.second < static_cast<int>(stageBlocks.size())) {
                const auto& dst = stageBlocks[(size_t)edge.second];
                alpha = juce::jlimit(0.0f, 0.92f, dst.spawnAnim * 1.3f);
                if (dst.totalBranches > 1)
                    lineCol = (dst.branchRow == 0) ? juce::Colour(0xffd89638) : juce::Colour(0xff5294a8);
            } else if (edge.first >= 0 && edge.first < static_cast<int>(stageBlocks.size())) {
                const auto& src = stageBlocks[(size_t)edge.first];
                if (src.totalBranches > 1)
                    lineCol = (src.branchRow == 0) ? juce::Colour(0xffd89638) : juce::Colour(0xff5294a8);
            }
            if (outSlot > 0)
                lineCol = juce::Colour(0xff5294a8); // Subtle slate-teal tint for forked 2nd output!

            const bool isHovWire = (ei == hoveredWireIdx);
            const bool isSnapWire = (extDragActive && extDropTarget.snapToWire && extDropTarget.wireEdgeIndex == ei);
            if (isSnapWire)
                continue; // Replaced cleanly by live amber splice preview wires (src -> ghost -> dst)!
            drawDelicateWire(g, p1, p2,
                             isHovWire ? art::colAmber() : lineCol,
                             isHovWire ? 1.0f : alpha,
                             isHovWire ? 2.2f : 1.55f);
        }
    }

    // 3) Compact IN & OUT pills tucked cleanly ABOVE the left & right ends of the chain
    drawCompactIoPill(g, inJackRect, false);
    drawCompactIoPill(g, outJackRect, true);

    // 4) Render every draggable 3D hardware unit + delicate Blueprint input/output/fork pins
    for (int i = 0; i < static_cast<int>(stageBlocks.size()); ++i) {
        const auto& b = stageBlocks[(size_t)i];
        const float t = b.spawnAnim;
        const float scale = (t >= 1.0f) ? 1.0f
                                        : (0.62f + 0.38f * (1.0f - std::pow(1.0f - t, 3.0f))
                                           + 0.045f * std::sin(t * juce::MathConstants<float>::pi));
        const float liftY = (1.0f - t) * 14.0f;
        auto drawRect = b.paintedRect.withSizeKeepingCentre(b.paintedRect.getWidth() * scale,
                                                            b.paintedRect.getHeight() * scale)
                                     .translated(0.0f, -liftY);

        HardwareVisualSpec vis = b.visual;
        vis.selected = (i == selectedIndex);
        vis.aiFocused = (b.pulseAnim > 0.12f);

        if (i == hoveredIndex && i != selectedIndex && dragMode == DragMode::None) {
            g.setColour(juce::Colour(0x140f172a));
            g.fillRoundedRectangle(drawRect.expanded(4.0f), 8.0f);
        }

        art::drawHardwareUnit(g, drawRect, vis, true, false);

        // Minimalist Blueprint Port Pins (Left Input + Right Primary Output + Right Fork 2nd Output)
        const bool showForkAffordance = (i == hoveredIndex || i == selectedIndex || dragMode == DragMode::DragWire);
        int inCount = 0;
        int outCount = 0;
        for (const auto& e : graphEdges) {
            if (e.second == i) ++inCount;
            if (e.first == i) ++outCount;
        }
        const bool isUnwired = (inCount == 0 && outCount == 0);

        const float pinR = std::max(2.9f, (isUnwired ? 3.8f : 3.3f) * canvasZoom);
        const auto inPt = getInputPinScreen(i);
        const auto outPt0 = getOutputPinScreen(i, 0);
        const auto outPt1 = getOutputPinScreen(i, 1);

        const bool isCycleTarget = (dragMode == DragMode::DragWire && dragWireCycleInvalid
                                    && ((!dragWireFromInput && dragWireHoverDstNode == i)
                                        || (dragWireFromInput && dragWireHoverSrcNode == i)));
        const bool isValidTarget = (dragMode == DragMode::DragWire && !dragWireCycleInvalid
                                    && ((!dragWireFromInput && dragWireHoverDstNode == i)
                                        || (dragWireFromInput && dragWireHoverSrcNode == i)));

        // Input socket (left)
        g.setColour(isCycleTarget ? juce::Colour(0xffe05252)
                                  : ((isValidTarget && !dragWireFromInput) ? art::colAmber() : juce::Colour(0xfff5f7fa)));
        g.fillEllipse(inPt.x - pinR, inPt.y - pinR, pinR * 2.0f, pinR * 2.0f);
        g.setColour(isCycleTarget ? juce::Colour(0xffb91c1c)
                                  : ((isValidTarget && !dragWireFromInput) || isUnwired ? art::colAmber() : juce::Colour(0xff8490a3)));
        g.drawEllipse(inPt.x - pinR, inPt.y - pinR, pinR * 2.0f, pinR * 2.0f, isUnwired ? 1.5f : 1.25f);

        // Primary Output socket (right)
        g.setColour((isValidTarget && dragWireFromInput) ? art::colAmber() : juce::Colour(0xfff5f7fa));
        g.fillEllipse(outPt0.x - pinR, outPt0.y - pinR, pinR * 2.0f, pinR * 2.0f);
        g.setColour(((isValidTarget && dragWireFromInput) || isUnwired) ? art::colAmber() : juce::Colour(0xff8490a3));
        g.drawEllipse(outPt0.x - pinR, outPt0.y - pinR, pinR * 2.0f, pinR * 2.0f, isUnwired ? 1.5f : 1.25f);

        // Secondary Fork Output socket (right-lower: always visible if forked or hovered/dragging!)
        if (outCount >= 2 || showForkAffordance) {
            const float fr = pinR * 0.95f;
            g.setColour(outCount >= 2 ? juce::Colour(0xff5294a8) : juce::Colour(0xeef5f7fa));
            g.fillEllipse(outPt1.x - fr, outPt1.y - fr, fr * 2.0f, fr * 2.0f);
            g.setColour(outCount >= 2 ? juce::Colour(0xff3c788a) : art::colAmber().withAlpha(0.85f));
            g.drawEllipse(outPt1.x - fr, outPt1.y - fr, fr * 2.0f, fr * 2.0f, 1.2f);
        }

        // Clean hardware prototype name beneath block (positioned cleanly below soft studio shadow)
        const bool isSel = (i == selectedIndex);
        const float lblW = std::max(150.0f, b.paintedRect.getWidth() * 1.32f);
        auto lblRect = juce::Rectangle<float>(b.paintedRect.getCentreX() - lblW * 0.5f,
                                              b.paintedRect.getBottom() + 7.5f * canvasZoom,
                                              lblW, 19.0f * std::max(0.85f, canvasZoom));
        g.setColour(isSel ? juce::Colour(0xffb57614) : juce::Colour(0xff343b49));
        g.setFont(art::uiFont(std::max(9.6f, 11.6f * canvasZoom), isSel, 0.02f));
        g.drawText(b.visual.labelText(), lblRect.toNearestInt(), juce::Justification::centred, true);
    }

    // 5) Live External Drag-Out Ghost Preview (Magnetic Parting Insertion OR Free-Canvas Standalone Drop!)
    if (extDragActive) {
        const auto natSize = computeNaturalBlockWorldSize(extDragVisual, false);
        const auto partedScreen = extHasPartedGhostCenter ? worldToScreen(extPartedGhostWorldCenter) : extDropTarget.snapPointScreen;
        // When snapping to a wire, sit right inside the magnetically parted gap with a subtle 14% cursor tug
        const auto ghostCenter = extDropTarget.snapToWire
            ? (partedScreen * 0.86f + extDropTarget.stageLocalPos * 0.14f)
            : extDropTarget.stageLocalPos;
        const float w = std::max(100.0f, static_cast<float>(getWidth()));
        const float vw = std::max(120.0f, w - getStageOriginX());
        const float effZoom = canvasZoom * std::min(1.0f, vw / w);
        const float gw = natSize.x * effZoom;
        const float gh = natSize.y * effZoom;
        auto ghostRect = juce::Rectangle<float>(ghostCenter.x - gw * 0.5f, ghostCenter.y - gh * 0.5f, gw, gh);

        if (extDropTarget.snapToWire) {
            // Luminous amber splice preview wires (src -> ghost -> dst)
            const auto srcPt = getOutputPinScreen(extDropTarget.wireSrcNode, 0);
            const auto dstPt = getInputPinScreen(extDropTarget.wireDstNode);
            drawDelicateWire(g, srcPt, { ghostRect.getX(), ghostRect.getCentreY() }, art::colAmber(), 0.92f, 2.0f, true);
            drawDelicateWire(g, { ghostRect.getRight(), ghostRect.getCentreY() }, dstPt, art::colAmber(), 0.92f, 2.0f, true);

            // Subtle amber ghost slot halo
            g.setColour(art::colAmber().withAlpha(0.11f));
            g.fillRoundedRectangle(ghostRect.expanded(6.0f), 10.0f);
            juce::Path haloPath;
            haloPath.addRoundedRectangle(ghostRect.expanded(3.5f), 8.5f);
            const float dashLens[2] = { 6.0f, 4.0f };
            juce::Path dashedHalo;
            juce::PathStrokeType(1.6f).createDashedStroke(dashedHalo, haloPath, dashLens, 2);
            g.setColour(art::colAmber().withAlpha(0.85f));
            g.fillPath(dashedHalo);
        } else {
            // Subtle dashed Blueprint outline indicating standalone free-drop node
            juce::Path borderPath;
            borderPath.addRoundedRectangle(ghostRect.expanded(4.0f), 8.5f);
            const float dashLens[2] = { 5.0f, 4.0f };
            juce::Path dashed;
            juce::PathStrokeType(1.4f).createDashedStroke(dashed, borderPath, dashLens, 2);
            g.setColour(juce::Colour(0x8864748b));
            g.fillPath(dashed);
        }

        {
            juce::Graphics::ScopedSaveState ssGhost(g);
            // Keep dragged hardware unmistakably translucent/ghosted until mouse release commits the insert!
            g.setOpacity(extDropTarget.snapToWire ? 0.62f : 0.78f);
            HardwareVisualSpec gVis = extDragVisual;
            gVis.selected = false;
            gVis.aiFocused = false;
            art::drawHardwareUnit(g, ghostRect, gVis, true, false);
        }

        // Crisp status pill above dragged hardware ghost ("Insert" when snapping onto a wire!)
        if (extDropTarget.snapToWire) {
            auto pill = juce::Rectangle<float>(ghostRect.getCentreX() - 32.0f, ghostRect.getY() - 24.0f, 64.0f, 18.0f);
            g.setColour(juce::Colour(0xe812151b));
            g.fillRoundedRectangle(pill, 9.0f);
            g.setColour(art::colAmber().withAlpha(0.85f));
            g.drawRoundedRectangle(pill.reduced(0.5f), 9.0f, 1.0f);
            g.setColour(art::colAmber());
            g.setFont(art::displayFont(9.5f, true, 0.06f));
            g.drawText("INSERT", pill.toNearestInt(), juce::Justification::centred, false);
        }
    }

    // 6) Live Blueprint Fork/Connect Wire Preview while dragging from an output or input pin (with real-time DAG cycle check!)
    if (dragMode == DragMode::DragWire) {
        juce::Point<float> startPt, endPt;
        if (!dragWireFromInput) {
            startPt = getOutputPinScreen(dragWireSrcNode, dragWireSrcSlot);
            endPt = (dragWireHoverDstNode != -99) ? getInputPinScreen(dragWireHoverDstNode) : dragWireCurScreen;
        } else {
            startPt = (dragWireHoverSrcNode != -99) ? getOutputPinScreen(dragWireHoverSrcNode, 0) : dragWireCurScreen;
            endPt = getInputPinScreen(dragWireFixedDstNode);
        }
        const auto wireCol = dragWireCycleInvalid ? juce::Colour(0xffe05252) : art::colAmber();
        drawDelicateWire(g, startPt, endPt, wireCol, 0.95f, 1.9f, dragWireCycleInvalid);

        if (dragWireCycleInvalid) {
            const auto badPt = dragWireFromInput ? startPt : endPt;
            g.setColour(juce::Colour(0x30e05252));
            g.fillEllipse(badPt.x - 10.0f, badPt.y - 10.0f, 20.0f, 20.0f);
            g.setColour(juce::Colour(0xffe05252));
            g.drawLine(badPt.x - 4.0f, badPt.y - 4.0f, badPt.x + 4.0f, badPt.y + 4.0f, 1.6f);
            g.drawLine(badPt.x + 4.0f, badPt.y - 4.0f, badPt.x - 4.0f, badPt.y + 4.0f, 1.6f);
        }
    }

    // 7) Resizable 3D Floating Bot Multi-Turn Coding-Agent Drawer (left edge)
    drawFloatingBotDrawer(g);
}

void StudioStageComponent::paintOverChildren(juce::Graphics& g) {
    drawGitHoverBubble(g);
}

// ---------------------------------------------------------------------------
// Mouse & Wheel Interactions (UE5 Blueprint Drag / Zoom / Pan / Fork + Drawer Resize)
// ---------------------------------------------------------------------------
void StudioStageComponent::mouseDown(const juce::MouseEvent& e) {
    const auto pt = e.position;
    dragMode = DragMode::None;
    didExceedDragThreshold = false;
    dragStartScreen = pt;

    // 1) Toggle collapsed 3D Bot Pill
    if (thoughtSlide <= 0.05f && botPillRect.contains(pt)) {
        setThoughtExpanded(true);
        return;
    }

    // 2) Right-edge resize handle on expanded Bot Drawer!
    if (thoughtSlide > 0.5f && std::abs(pt.x - thoughtCardRect.getRight()) <= 6.5f
        && pt.y >= thoughtCardRect.getY() && pt.y <= thoughtCardRect.getBottom()) {
        dragMode = DragMode::ResizeDrawer;
        dragStartDrawerWidth = drawerWidth;
        return;
    }

    // 3) Click inside expanded Bot Drawer (check tiny Codex dots for instant Git Revert)
    if (thoughtSlide > 0.5f && thoughtCardRect.contains(pt)) {
        for (size_t i = 0; i < commitDotCenters.size(); ++i) {
            if (pt.getDistanceFrom(commitDotCenters[i]) <= 8.5f) {
                if (!aiThinking && onRevertToCommit)
                    onRevertToCommit(static_cast<int>(i));
                return;
            }
        }
        return;
    }

    // 4) Right-click on a wire -> disconnect it cleanly!
    if (e.mods.isRightButtonDown()) {
        const int wi = hitTestWireEdge(pt);
        if (wi >= 0 && wi < static_cast<int>(graphEdges.size())) {
            graphEdges.erase(graphEdges.begin() + wi);
            customEdgesEdited = true;
            hoveredWireIdx = -1;
            refreshBranchFlag();
            repaint();
            if (onGraphEdgesChanged)
                onGraphEdgesChanged(graphEdges);
        }
        return;
    }

    // 5) Check Output Pin / Fork Pin hit -> drag out a new (or 2nd forked!) Blueprint wire!
    int outSlot = 0;
    const int outSrc = hitTestOutputPin(pt, outSlot);
    if (outSrc != -99) {
        dragMode = DragMode::DragWire;
        dragWireFromInput = false;
        dragWireSrcNode = outSrc;
        dragWireSrcSlot = outSlot;
        dragWireFixedDstNode = -99;
        dragWireHoverSrcNode = -99;
        dragWireCurScreen = pt;
        dragWireHoverDstNode = -99;
        dragWireCycleInvalid = false;
        return;
    }

    // 5b) Check exact Input Pin socket hit -> reverse Blueprint wire drag (Input -> Output)!
    const int inDst = hitTestInputPinExact(pt);
    if (inDst != -99) {
        dragMode = DragMode::DragWire;
        dragWireFromInput = true;
        dragWireFixedDstNode = inDst;
        dragWireSrcNode = -99;
        dragWireSrcSlot = 0;
        dragWireHoverSrcNode = -99;
        dragWireHoverDstNode = -99;
        dragWireCurScreen = pt;
        dragWireCycleInvalid = false;
        return;
    }

    // 6) Hit-test hardware blocks -> prepare to select OR freely drag block (UE5 Blueprint style!)
    for (int i = static_cast<int>(stageBlocks.size()) - 1; i >= 0; --i) {
        if (stageBlocks[(size_t)i].paintedRect.expanded(4.0f).contains(pt)) {
            dragMode = DragMode::MoveBlock;
            dragBlockIdx = i;
            dragOriginWorldPos = stageBlocks[(size_t)i].worldCenter;
            return;
        }
    }

    // 7) Blank white-studio canvas -> prepare to pan on drag, or deselect on clean click!
    dragMode = DragMode::PanCanvas;
    dragOriginPan = canvasPan;
}

void StudioStageComponent::mouseDrag(const juce::MouseEvent& e) {
    const auto pt = e.position;
    if (pt.getDistanceFrom(dragStartScreen) >= 4.0f)
        didExceedDragThreshold = true;

    if (dragMode == DragMode::ResizeDrawer) {
        const float dx = pt.x - dragStartScreen.x;
        const float maxW = std::max(300.0f, static_cast<float>(getWidth()) * 0.62f);
        drawerWidth = juce::jlimit(268.0f, maxW, dragStartDrawerWidth + dx);
        updateThoughtCardBounds();
        updateScreenRects();
        repaint();
        return;
    }

    if (dragMode == DragMode::MoveBlock && didExceedDragThreshold) {
        if (dragBlockIdx >= 0 && dragBlockIdx < static_cast<int>(stageBlocks.size())) {
            const float w = std::max(100.0f, static_cast<float>(getWidth()));
            const float vw = std::max(120.0f, w - getStageOriginX());
            const float effZoom = std::max(0.1f, canvasZoom * std::min(1.0f, vw / w));
            const auto deltaWorld = (pt - dragStartScreen) / effZoom;
            stageBlocks[(size_t)dragBlockIdx].worldCenter = dragOriginWorldPos + deltaWorld;
            stageBlocks[(size_t)dragBlockIdx].targetWorldCenter = stageBlocks[(size_t)dragBlockIdx].worldCenter;
            stageBlocks[(size_t)dragBlockIdx].hasCustomWorldPos = true;
            updateIoTargetsFromBlocks(false);
            updateScreenRects();
            repaint();
        }
        return;
    }

    if (dragMode == DragMode::PanCanvas && didExceedDragThreshold) {
        setMouseCursor(juce::MouseCursor::DraggingHandCursor);
        canvasPan = dragOriginPan + (pt - dragStartScreen);
        updateScreenRects();
        repaint();
        return;
    }

    if (dragMode == DragMode::DragWire) {
        dragWireCurScreen = pt;
        if (!dragWireFromInput) {
            const int cand = hitTestInputPin(pt);
            if (cand != -99 && cand != dragWireSrcNode) {
                dragWireHoverDstNode = cand;
                dragWireCycleInvalid = wouldCreateCycle(dragWireSrcNode, cand);
            } else {
                dragWireHoverDstNode = -99;
                dragWireCycleInvalid = false;
            }
        } else {
            const int candSrc = hitTestOutputPinOrBody(pt);
            if (candSrc != -99 && candSrc != dragWireFixedDstNode) {
                dragWireHoverSrcNode = candSrc;
                dragWireCycleInvalid = wouldCreateCycle(candSrc, dragWireFixedDstNode);
            } else {
                dragWireHoverSrcNode = -99;
                dragWireCycleInvalid = false;
            }
        }
        repaint();
    }
}

void StudioStageComponent::mouseUp(const juce::MouseEvent&) {
    if (dragMode == DragMode::DragWire) {
        if (!dragWireFromInput && dragWireHoverDstNode != -99 && !dragWireCycleInvalid) {
            tryAddDagEdge(dragWireSrcNode, dragWireHoverDstNode);
        } else if (dragWireFromInput && dragWireHoverSrcNode != -99 && !dragWireCycleInvalid) {
            tryAddDagEdge(dragWireHoverSrcNode, dragWireFixedDstNode);
        }
        dragMode = DragMode::None;
        dragWireFromInput = false;
        dragWireSrcNode = -99;
        dragWireFixedDstNode = -99;
        dragWireHoverSrcNode = -99;
        dragWireHoverDstNode = -99;
        dragWireCycleInvalid = false;
        repaint();
        return;
    }

    if (dragMode == DragMode::MoveBlock && !didExceedDragThreshold && dragBlockIdx >= 0) {
        // Pure click (not drag) -> select block, focus stage for ESC-delete, & slide lower deck to Hardware Detail!
        setSelectedBlock(dragBlockIdx);
        grabKeyboardFocus();
        if (onBlockSelected)
            onBlockSelected(dragBlockIdx);
    } else if (dragMode == DragMode::PanCanvas && !didExceedDragThreshold) {
        // Pure click on blank studio backdrop -> return focus to chain level!
        setSelectedBlock(-1);
        if (onBackgroundClicked)
            onBackgroundClicked();
    }

    dragMode = DragMode::None;
    dragBlockIdx = -1;
    didExceedDragThreshold = false;
    setMouseCursor(juce::MouseCursor::NormalCursor);
}

void StudioStageComponent::mouseDoubleClick(const juce::MouseEvent& e) {
    if (thoughtSlide > 0.15f && thoughtCardRect.contains(e.position))
        return;
    for (int i = static_cast<int>(stageBlocks.size()) - 1; i >= 0; --i) {
        if (stageBlocks[(size_t)i].paintedRect.expanded(4.0f).contains(e.position)) {
            if (onBlockDoubleClicked)
                onBlockDoubleClicked(i);
            return;
        }
    }
    // Double-click blank canvas -> smoothly reset zoom & pan!
    resetCamera();
}

void StudioStageComponent::mouseWheelMove(const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel) {
    // Let chat viewport handle wheel scrolling when mouse is over the Bot Drawer
    if (thoughtSlide > 0.15f && thoughtCardRect.contains(e.position))
        return;

    if (std::abs(wheel.deltaY) < 0.0001f)
        return;

    // Smooth UE5 Blueprint zoom anchored precisely under mouse cursor!
    const auto worldBefore = screenToWorld(e.position);
    const float factor = std::pow(1.14f, wheel.deltaY * 4.5f);
    canvasZoom = juce::jlimit(0.45f, 2.20f, canvasZoom * factor);
    const auto screenAfter = worldToScreen(worldBefore);
    canvasPan += (e.position - screenAfter);
    updateScreenRects();
    repaint();
}

void StudioStageComponent::mouseMove(const juce::MouseEvent& e) {
    const auto pt = e.position;

    // 1) Check right-edge resize handle on Bot Drawer
    const bool onResize = (thoughtSlide > 0.5f && std::abs(pt.x - thoughtCardRect.getRight()) <= 6.5f
                           && pt.y >= thoughtCardRect.getY() && pt.y <= thoughtCardRect.getBottom());
    if (onResize != hoveringResizeEdge) {
        hoveringResizeEdge = onResize;
        repaint();
    }
    if (onResize) {
        setMouseCursor(juce::MouseCursor::LeftRightResizeCursor);
        return;
    }

    // 2) Hover tiny Codex dots -> floating prompt preview bubble
    int nextDot = -1;
    if (thoughtSlide > 0.5f && gitRailRect.expanded(6.0f, 6.0f).contains(pt)) {
        for (size_t i = 0; i < commitDotCenters.size(); ++i) {
            if (pt.getDistanceFrom(commitDotCenters[i]) <= 8.5f) {
                nextDot = static_cast<int>(i);
                break;
            }
        }
    }
    if (nextDot != hoveredCommitIdx) {
        hoveredCommitIdx = nextDot;
        repaint();
    }

    // 3) Hover Blueprint output/input pins / blocks / wires
    int dummySlot = 0;
    const bool overPin = !(thoughtSlide > 0.15f && thoughtCardRect.contains(pt))
                         && (hitTestOutputPin(pt, dummySlot) != -99 || hitTestInputPinExact(pt) != -99);

    int nextHov = -1;
    int nextWire = -1;
    if (!(thoughtSlide > 0.15f && thoughtCardRect.contains(pt))) {
        for (int i = static_cast<int>(stageBlocks.size()) - 1; i >= 0; --i) {
            if (stageBlocks[(size_t)i].paintedRect.expanded(4.0f).contains(pt)) {
                nextHov = i;
                break;
            }
        }
        if (nextHov < 0 && !overPin)
            nextWire = hitTestWireEdge(pt);
    }

    if (nextHov != hoveredIndex || nextWire != hoveredWireIdx) {
        hoveredIndex = nextHov;
        hoveredWireIdx = nextWire;
        repaint();
    }

    const bool overPill = (thoughtSlide <= 0.05f && botPillRect.contains(pt));
    if (overPin)
        setMouseCursor(juce::MouseCursor::CrosshairCursor);
    else if (nextHov >= 0 || nextDot >= 0 || overPill)
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
    else
        setMouseCursor(juce::MouseCursor::NormalCursor);
}

void StudioStageComponent::mouseExit(const juce::MouseEvent&) {
    bool changed = false;
    if (hoveredIndex >= 0) { hoveredIndex = -1; changed = true; }
    if (hoveredWireIdx >= 0) { hoveredWireIdx = -1; changed = true; }
    if (hoveredCommitIdx >= 0) { hoveredCommitIdx = -1; changed = true; }
    if (hoveringResizeEdge) { hoveringResizeEdge = false; changed = true; }
    if (changed)
        repaint();
}

} // namespace pedalm
