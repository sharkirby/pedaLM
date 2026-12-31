#include "PluginEditor.h"
#include "HttpClient.h"
#include <algorithm>
#include <cmath>
#include <thread>

namespace pedalm {

namespace {

static ActiveBlockInfo parseNodeVarToBlockInfo(const juce::var& nodeVar) {
    ActiveBlockInfo info;
    if (auto* obj = nodeVar.getDynamicObject()) {
        info.id = obj->getProperty("id").toString();
        info.pluginName = obj->getProperty("plugin").toString();
        info.displayName = obj->getProperty("display_name").toString();
        info.officialName = obj->getProperty("official_name").toString();
        if (info.displayName.isEmpty())
            info.displayName = info.officialName.isNotEmpty() ? info.officialName : info.pluginName;
        info.hardwareModel = obj->getProperty("hardware_model").toString();
        info.slot = obj->getProperty("slot").toString();
        info.format = obj->getProperty("format").toString();
        info.bundleOrUri = (info.format == "lv2") ? obj->getProperty("lv2_uri").toString()
                                                  : obj->getProperty("bundle").toString();
        info.imagePath = obj->getProperty("image_path").toString();
        info.loadOk = true;
        if (auto* pArr = obj->getProperty("params").getArray()) {
            for (const auto& pv : *pArr) {
                if (auto* po = pv.getDynamicObject()) {
                    ActiveKnobState ks;
                    ks.symbol = po->getProperty("symbol").toString();
                    ks.vstKey = po->getProperty("vst_key").toString();
                    ks.juceName = po->getProperty("juce_name").toString();
                    ks.displayLabel = po->getProperty("display_label").toString();
                    ks.value = static_cast<float>(po->getProperty("value"));
                    ks.defaultVal = po->hasProperty("default") ? static_cast<float>(po->getProperty("default")) : ks.value;
                    ks.minVal = static_cast<float>(po->getProperty("min"));
                    ks.maxVal = static_cast<float>(po->getProperty("max"));
                    ks.rawValue = static_cast<float>(po->getProperty("raw_value"));
                    ks.isToggled = static_cast<bool>(po->getProperty("is_toggled"));
                    ks.tuned = static_cast<bool>(po->getProperty("tuned"));
                    info.params.push_back(std::move(ks));
                }
            }
        }
    }
    return info;
}

static void flattenGraphFxNodes(const juce::var& seqItems,
                                std::vector<std::pair<ActiveBlockInfo, juce::var>>& out,
                                int& colCursor,
                                int branchRow = 0,
                                int totalBranches = 1) {
    auto* arr = seqItems.getArray();
    if (!arr) return;
    for (const auto& item : *arr) {
        auto* obj = item.getDynamicObject();
        if (!obj) continue;
        const auto kind = obj->getProperty("type").toString();
        if (kind == "fx") {
            auto info = parseNodeVarToBlockInfo(item);
            info.colIndex = colCursor++;
            info.branchRow = branchRow;
            info.totalBranches = totalBranches;
            out.emplace_back(std::move(info), item);
        } else if (kind == "split") {
            if (auto* brs = obj->getProperty("branches").getArray()) {
                const int startCol = colCursor;
                int maxCol = startCol;
                const int nBr = brs->size();
                for (int bi = 0; bi < nBr; ++bi) {
                    if (auto* bo = (*brs)[bi].getDynamicObject()) {
                        int brCol = startCol;
                        flattenGraphFxNodes(bo->getProperty("items"), out, brCol, bi, nBr);
                        maxCol = std::max(maxCol, brCol);
                    }
                }
                colCursor = maxCol;
            }
        }
    }
}

static StageBlockVisual toStageVisual(const ActiveBlockInfo& b, int idx) {
    StageBlockVisual sv;
    sv.blockIndex = idx;
    sv.colIndex = b.colIndex;
    sv.branchRow = b.branchRow;
    sv.totalBranches = b.totalBranches;
    sv.visual.name = b.pluginName;
    sv.visual.displayName = b.getDisplayTitle();
    sv.visual.slot = b.slot;
    sv.visual.format = b.format;
    sv.visual.imagePath = b.imagePath;
    sv.visual.bypassed = b.bypassed;
    for (const auto& p : b.params)
        sv.visual.knobRaws.push_back(p.rawValue);
    return sv;
}

static juce::String removeBlockLineFromDsl(const juce::String& dsl, int targetBlockIdx) {
    juce::StringArray lines;
    lines.addLines(dsl);
    juce::StringArray kept;
    int seen = 0;
    for (const auto& line : lines) {
        const auto t = line.trim();
        if (t.isEmpty() || t.startsWithIgnoreCase("split")) {
            kept.add(line);
            continue;
        }
        if (t.contains("(") && t.contains(")")) {
            if (seen++ == targetBlockIdx)
                continue;
        }
        kept.add(line);
    }
    return kept.joinIntoString("\n").trim();
}

static juce::String insertBlockLineInDsl(const juce::String& dsl, int insertBlockIdx, const juce::String& newLine) {
    const auto trimmed = dsl.trim();
    if (trimmed.isEmpty())
        return newLine;
    juce::StringArray lines;
    lines.addLines(trimmed);
    juce::StringArray out;
    int seen = 0;
    bool inserted = false;
    for (const auto& line : lines) {
        const auto t = line.trim();
        if (!inserted && !t.isEmpty() && !t.startsWithIgnoreCase("split") && t.contains("(") && t.contains(")")) {
            if (seen == insertBlockIdx) {
                out.add(newLine);
                inserted = true;
            }
            ++seen;
        }
        out.add(line);
    }
    if (!inserted)
        out.add(newLine);
    return out.joinIntoString("\n").trim();
}

static juce::StringArray extractBlockNamesFromDsl(const juce::String& dsl) {
    juce::StringArray out;
    juce::StringArray lines;
    lines.addLines(dsl);
    for (const auto& line : lines) {
        const auto t = line.trim();
        if (t.isEmpty() || t.startsWithIgnoreCase("split"))
            continue;
        juce::String work = t;
        const int colonIdx = work.indexOf(":");
        if (colonIdx >= 0 && colonIdx < 24)
            work = work.substring(colonIdx + 1).trim();
        juce::StringArray parts = juce::StringArray::fromTokens(work, "->", "");
        for (auto part : parts) {
            part = part.trim();
            const int lp = part.indexOfChar('(');
            if (lp > 0) {
                const auto nm = part.substring(0, lp).trim();
                if (nm.isNotEmpty() && !nm.equalsIgnoreCase("split"))
                    out.add(nm);
            }
        }
    }
    return out;
}

static juce::StringArray extractDisplayNamesFromGraph(const juce::var& graphVar, const juce::String& fallbackDsl) {
    juce::StringArray out;
    if (auto* go = graphVar.getDynamicObject()) {
        std::vector<std::pair<ActiveBlockInfo, juce::var>> flat;
        int col = 0;
        flattenGraphFxNodes(go->getProperty("items"), flat, col);
        for (const auto& kv : flat)
            out.add(kv.first.getDisplayTitle());
    }
    if (out.isEmpty() && fallbackDsl.isNotEmpty())
        return extractBlockNamesFromDsl(fallbackDsl);
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// PedaLMEditor
// ---------------------------------------------------------------------------
PedaLMEditor::PedaLMEditor(PedaLMProcessor& p)
    : AudioProcessorEditor(&p), processor(p) {
    setLookAndFeel(&studioLnf);
    setResizable(true, true);
    setResizeLimits(960, 622, 1920, 1245);
    setWantsKeyboardFocus(true);

    // --- Top Navigation Bar Controls ---
    presetSaveBtn.setLightBackdrop(true);
    presetSaveBtn.onClick = [this]() {
        if (processor.getCurrentDsl().isNotEmpty())
            setOmnibarMode(OmnibarMode::RenameSave);
    };
    presetPrevBtn.onClick = [this]() { requestStepPreset(-1); };
    presetNextBtn.onClick = [this]() { requestStepPreset(1); };
    presetMenuBtn.onClick = [this]() { showPresetMenu(); };
    addAndMakeVisible(presetPrevBtn);
    addAndMakeVisible(presetNextBtn);
    addAndMakeVisible(presetMenuBtn);

    // Inline Natural-Language Prompt Input (ONLY active before Turn 1!)
    omnibarInput.setMultiLine(false);
    omnibarInput.setReturnKeyStartsNewLine(false);
    omnibarInput.setJustification(juce::Justification::centredLeft);
    omnibarInput.setBorder(juce::BorderSize<int>(0));
    omnibarInput.setIndents(4, 0);
    omnibarInput.setFont(art::uiFont(12.6f, false, 0.01f));
    omnibarInput.setColour(juce::TextEditor::backgroundColourId, juce::Colours::transparentBlack);
    omnibarInput.setColour(juce::TextEditor::textColourId, juce::Colours::white);
    omnibarInput.setColour(juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    omnibarInput.setColour(juce::TextEditor::focusedOutlineColourId, juce::Colours::transparentBlack);
    omnibarInput.onTextChange = [this]() {
        updateMakeToneButtonState();
        repaint(topBarRect.toNearestInt());
    };
    omnibarInput.onFocusLost = [this]() { repaint(topBarRect.toNearestInt()); };
    omnibarInput.onReturnKey = [this]() { submitOmnibarPrompt(); };
    omnibarInput.onEscapeKey = [this]() { setOmnibarMode(OmnibarMode::Preset); };
    addChildComponent(omnibarInput);

    omnibarCloseBtn.onClick = [this]() { setOmnibarMode(OmnibarMode::Preset); };
    addChildComponent(omnibarCloseBtn);

    // Inline Custom Preset Rename & Save Input
    renameInput.setMultiLine(false);
    renameInput.setReturnKeyStartsNewLine(false);
    renameInput.setJustification(juce::Justification::centredLeft);
    renameInput.setBorder(juce::BorderSize<int>(0));
    renameInput.setIndents(4, 0);
    renameInput.setFont(art::displayFont(13.0f, true, 0.04f));
    renameInput.setColour(juce::TextEditor::backgroundColourId, juce::Colours::transparentBlack);
    renameInput.setColour(juce::TextEditor::textColourId, art::colAmber());
    renameInput.setColour(juce::TextEditor::outlineColourId, juce::Colours::transparentBlack);
    renameInput.setColour(juce::TextEditor::focusedOutlineColourId, juce::Colours::transparentBlack);
    renameInput.onTextChange = [this]() { repaint(topBarRect.toNearestInt()); };
    renameInput.onFocusLost = [this]() { repaint(topBarRect.toNearestInt()); };
    renameInput.onReturnKey = [this]() { confirmRenameSavePreset(); };
    renameInput.onEscapeKey = [this]() { setOmnibarMode(OmnibarMode::Preset); };
    addChildComponent(renameInput);

    renameConfirmBtn.setActive(true);
    renameConfirmBtn.onClick = [this]() { confirmRenameSavePreset(); };
    renameCancelBtn.onClick = [this]() { setOmnibarMode(OmnibarMode::Preset); };
    addChildComponent(renameConfirmBtn);
    addChildComponent(renameCancelBtn);

    makeToneBtn.onClick = [this]() {
        if (guardModalOpen)
            return;
        if (busy.load()) {
            if (activeGenCancelFlag != nullptr)
                stopActiveGeneration();
            return;
        }
        if (omnibarMode == OmnibarMode::PromptInput) {
            const auto txt = omnibarInput.getText().trim();
            if (aiSessionStarted) {
                if (hasEditedNewPrompt()) {
                    // User entered a new prompt while a generated tone exists -> ask to save current tone, then generate!
                    requestGenerateWithNewPrompt(txt);
                } else {
                    // Unchanged prompt (still in Regenerate state) -> regenerate fresh variation
                    setOmnibarMode(OmnibarMode::Preset);
                    const auto basePrompt = currentPromptBaseline();
                    if (basePrompt.isNotEmpty())
                        runStreamOrchestrateAsync(basePrompt, false, {}, {}, true);
                }
                return;
            }
            if (txt.isNotEmpty())
                submitOmnibarPrompt();
            else
                omnibarInput.grabKeyboardFocus();
            return;
        }
        if (aiSessionStarted) {
            // Regenerate: clear conversation context and generate a fresh variation from the prompt!
            const auto basePrompt = currentPromptBaseline();
            if (basePrompt.isNotEmpty())
                runStreamOrchestrateAsync(basePrompt, false, {}, {}, true);
            return;
        }
        requestStartAiGenerate();
    };
    addAndMakeVisible(makeToneBtn);

    earMatchBtn.setBordered(true);
    earMatchBtn.setCornerRadius(6.0f);
    earMatchBtn.setAccentColour(art::colAmber());
    earMatchBtn.onClick = [this]() {
        if (busy.load()) {
            showToast("Wait for current generation or click Stop", 130);
            return;
        }
        toggleEarMatchModal(!earMatchModalOpen, !earMatchModalOpen && (earMatchModal == nullptr || earMatchModal->getStage() != EarMatchModal::Stage::LiveRefine));
    };
    addAndMakeVisible(earMatchBtn);

    audioDeviceBtn.onClick = [this]() {
        toggleSettingsPopover(false);
        PedaLMProcessor::openStandaloneAudioSettings();
    };
    if (PedaLMProcessor::isStandaloneAudioSettingsAvailable())
        addAndMakeVisible(audioDeviceBtn);

    aboutBtn.onClick = [this]() { toggleAboutModal(!aboutModalOpen); };
    addAndMakeVisible(aboutBtn);

    scannerBtn.onClick = [this]() { toggleAddGearModal(!addGearModalOpen, 1); };
    addAndMakeVisible(scannerBtn);

    settingsBtn.setShowStatusDot(true, art::colAmber());
    settingsBtn.onClick = [this]() { toggleSettingsPopover(!settingsPopoverOpen); };
    addAndMakeVisible(settingsBtn);

    // --- Upper Hero: UE5 Blueprint DAG Canvas + Coding-Agent Bot Drawer ---
    studioStage.onBlockSelected = [this](int idx) {
        if (omnibarMode != OmnibarMode::Preset)
            setOmnibarMode(OmnibarMode::Preset);
        toggleSettingsPopover(false);
        auto blocks = processor.getActiveBlocksSnapshot();
        if (idx >= 0 && idx < static_cast<int>(blocks.size())) {
            auto blk = blocks[(size_t)idx];
            for (const auto& g : gearCatalog) {
                if (g.name.equalsIgnoreCase(blk.pluginName)) {
                    if ((blk.displayName.isEmpty() || blk.displayName.equalsIgnoreCase(blk.pluginName)) && g.displayName.isNotEmpty())
                        blk.displayName = g.displayName;
                    if ((blk.imagePath.isEmpty() || !juce::File(blk.imagePath).existsAsFile()) && g.imagePath.isNotEmpty())
                        blk.imagePath = g.imagePath;
                    break;
                }
            }
            lowerDeck.showBlockDetail(idx, blk);
        }
    };
    studioStage.onBlockDoubleClicked = [this](int idx) {
        processor.openNativePluginWindow(idx);
    };
    studioStage.onBackgroundClicked = [this]() {
        lowerDeck.showGearPool();
        if (omnibarMode != OmnibarMode::Preset)
            setOmnibarMode(OmnibarMode::Preset);
        toggleSettingsPopover(false);
        toggleDslPopover(false);
    };
    studioStage.onChatFollowUp = [this](const juce::String& text) {
        submitBotFollowUp(text);
    };
    studioStage.onStopGeneration = [this]() {
        stopActiveGeneration();
    };
    studioStage.onRevertToCommit = [this](int commitIdx) {
        revertToCommit(commitIdx);
    };
    studioStage.onGraphEdgesChanged = [this](const std::vector<std::pair<int, int>>& edges) {
        processor.applyCustomDagEdges(edges);
        hasUnsavedTone = true;
        presetSaveBtn.setActive(true);
        repaint(midStripRect.toNearestInt());
    };
    addAndMakeVisible(studioStage);

    // --- Upper White-Stage Top-Right Chain Edit Controls (Save / Clear / Undo / Redo — backgroundless dark icons) ---
    clearChainBtn.setLightBackdrop(true);
    undoBtn.setLightBackdrop(true);
    redoBtn.setLightBackdrop(true);
    clearChainBtn.onClick = [this]() { requestInitReset(); };
    undoBtn.onClick = [this]() { performUndo(); };
    redoBtn.onClick = [this]() { performRedo(); };
    addAndMakeVisible(stageToolsPill);
    stageToolsPill.addAndMakeVisible(presetSaveBtn);
    stageToolsPill.addAndMakeVisible(clearChainBtn);
    stageToolsPill.addAndMakeVisible(undoBtn);
    stageToolsPill.addAndMakeVisible(redoBtn);

    // --- Mid Strip Right `+` (opens Gear Settings -> Add new gear) ---
    addBlockBtn.onClick = [this]() {
        toggleAddGearModal(!addGearModalOpen, 0);
    };
    addAndMakeVisible(addBlockBtn);

    // --- Lower Frosted-Glass Sliding Deck ---
    lowerDeck.onGearClickedToSpawn = [this](const juce::String& pluginName) {
        spawnGearManually(pluginName);
    };
    lowerDeck.onGearDragStart = [this](const GearPoolItem& item, juce::Component* src, juce::Point<float> localPt) {
        if (busy.load() || src == nullptr) return;
        deckDragActive = true;
        deckDragVisual = {};
        deckDragVisual.name = item.name;
        deckDragVisual.displayName = item.label();
        deckDragVisual.slot = item.slot.isNotEmpty() ? item.slot : "drive";
        deckDragVisual.format = item.kind;
        deckDragVisual.imagePath = item.imagePath;
        deckDragEditorPos = getLocalPoint(src, localPt);
        const auto stagePt = studioStage.getLocalPoint(src, localPt);
        deckDropTarget = studioStage.updateExternalDrag(deckDragVisual, stagePt);
        repaint();
    };
    lowerDeck.onGearDragMove = [this](const GearPoolItem&, juce::Component* src, juce::Point<float> localPt) {
        if (!deckDragActive || src == nullptr) return;
        deckDragEditorPos = getLocalPoint(src, localPt);
        const auto stagePt = studioStage.getLocalPoint(src, localPt);
        deckDropTarget = studioStage.updateExternalDrag(deckDragVisual, stagePt);
        repaint();
    };
    lowerDeck.onGearDragEnd = [this](const GearPoolItem& item, juce::Component* src, juce::Point<float> localPt) {
        if (!deckDragActive) return;
        const auto stagePt = (src != nullptr) ? studioStage.getLocalPoint(src, localPt) : juce::Point<float>(-999.0f, -999.0f);
        const auto finalTarget = studioStage.updateExternalDrag(deckDragVisual, stagePt);
        studioStage.clearExternalDrag();
        deckDragActive = false;
        deckDropTarget = {};
        repaint();
        if (finalTarget.overStage)
            spawnGearFromDrop(item, finalTarget);
    };
    lowerDeck.onBackToGearPool = [this]() {
        studioStage.setSelectedBlock(-1);
    };
    lowerDeck.onDetailKnobChanged = [this](int bi, int pi, float raw) {
        processor.setBlockParamRaw(bi, pi, raw);
        studioStage.updateBlockKnobRaw(bi, pi, raw, false);
        if (dslPopoverOpen)
            dslEditor.setText(processor.getCurrentDsl(), false);
        hasUnsavedTone = true;
        presetSaveBtn.setActive(true);
    };
    lowerDeck.onDetailBypassToggled = [this](int bi, bool byp) {
        processor.setBlockBypassed(bi, byp);
        studioStage.updateBlockBypass(bi, byp);
        hasUnsavedTone = true;
        presetSaveBtn.setActive(true);
    };
    lowerDeck.onDetailOpenNativeGui = [this](int bi) {
        processor.openNativePluginWindow(bi);
    };
    lowerDeck.onDetailRemoveBlock = [this](int bi) {
        removeBlockAt(bi);
    };
    addAndMakeVisible(lowerDeck);

    // --- Bottom I/O & Quick Snap Bar ---
    inTrimSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    inTrimSlider.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    inTrimSlider.setRange(-18.0, 24.0, 0.1);
    inTrimSlider.setDoubleClickReturnValue(true, 0.0);
    inTrimSlider.setValue(processor.getInputTrimDb(), juce::dontSendNotification);
    inTrimSlider.setTooltip("Input Gain (-18 to +24 dB, double-click to reset to 0 dB)");
    inTrimSlider.setColour(juce::Slider::thumbColourId, juce::Colour(0xffdce3ee));
    inTrimSlider.setColour(juce::Slider::trackColourId, art::colAmber());
    inTrimSlider.setColour(juce::Slider::backgroundColourId, juce::Colour(0xff232833));
    inTrimSlider.onValueChange = [this]() {
        processor.setInputTrimDb(static_cast<float>(inTrimSlider.getValue()));
        repaint(bottomBarRect.toNearestInt());
    };
    addAndMakeVisible(inTrimSlider);

    outGainSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    outGainSlider.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    outGainSlider.setRange(-24.0, 18.0, 0.1);
    outGainSlider.setDoubleClickReturnValue(true, 0.0);
    outGainSlider.setValue(processor.getOutputGainDb(), juce::dontSendNotification);
    outGainSlider.setTooltip("Output Level (-24 to +18 dB with brickwall safety limiter, double-click to reset)");
    outGainSlider.setColour(juce::Slider::thumbColourId, juce::Colour(0xffdce3ee));
    outGainSlider.setColour(juce::Slider::trackColourId, art::colAmber());
    outGainSlider.setColour(juce::Slider::backgroundColourId, juce::Colour(0xff232833));
    outGainSlider.onValueChange = [this]() {
        processor.setOutputGainDb(static_cast<float>(outGainSlider.getValue()));
        repaint(bottomBarRect.toNearestInt());
    };
    addAndMakeVisible(outGainSlider);

    muteBtn.onClick = [this]() {
        const bool next = !processor.isOutputMuted();
        processor.setOutputMuted(next);
        muteBtn.setIcon(next ? IconKind::SpeakerMuted : IconKind::Speaker);
        muteBtn.setActive(next);
    };
    addAndMakeVisible(muteBtn);

    for (int i = 0; i < 8; ++i) {
        auto sb = std::make_unique<SnapSlotButton>(i);
        sb->setTooltip("Snap " + juce::String(i + 1));
        sb->onClick = [this, i]() {
            const bool store = juce::ModifierKeys::currentModifiers.isShiftDown() || snapDsls[i].isEmpty();
            recallOrStoreSnap(i, store);
        };
        addAndMakeVisible(*sb);
        snapButtons.push_back(std::move(sb));
    }

    // --- Unified Clean Studio Settings Popover (Temperature + Compute + Pool + KV-Cache) ---
    settingsPopoverBox.onPaintContent = [this](juce::Graphics& g, juce::Rectangle<float> r) {
        auto in = r.reduced(18.0f, 16.0f);

        auto tHdr = in.removeFromTop(20.0f);
        g.setColour(juce::Colour(0xff8e96a6));
        g.setFont(art::displayFont(10.6f, true, 0.07f));
        g.drawText("TEMPERATURE", tHdr.removeFromLeft(150.0f).toNearestInt(), juce::Justification::centredLeft);
        g.setColour(juce::Colour(0xffe6eaf0));
        g.setFont(art::monoFont(11.5f));
        g.drawText(juce::String(activeTemperature, 2), tHdr.toNearestInt(), juce::Justification::centredRight);

        in.removeFromTop(26.0f);
        auto poles = in.removeFromTop(17.0f);
        g.setColour(juce::Colour(0xff727b8c));
        g.setFont(art::uiFont(10.4f, false, 0.02f));
        g.drawText("Precise", poles.removeFromLeft(96.0f).toNearestInt(), juce::Justification::centredLeft);
        g.drawText("Creative", poles.removeFromRight(96.0f).toNearestInt(), juce::Justification::centredRight);

        in.removeFromTop(11.0f);
        g.setColour(juce::Colour(0x16ffffff));
        g.drawHorizontalLine(static_cast<int>(in.getY()), r.getX() + 18.0f, r.getRight() - 18.0f);
        in.removeFromTop(9.0f);

        auto dHdr = in.removeFromTop(18.0f);
        g.setColour(juce::Colour(0xff8e96a6));
        g.setFont(art::displayFont(10.4f, true, 0.07f));
        g.drawText("DEVICE", dHdr.removeFromLeft(78.0f).toNearestInt(), juce::Justification::centredLeft);
        g.setColour(juce::Colour(0xffcfd6e2));
        g.setFont(art::uiFont(10.2f));
        g.drawText(activeDeviceLabel, dHdr.toNearestInt(), juce::Justification::centredRight, true);

        in.removeFromTop(42.0f);
        g.setColour(juce::Colour(0x16ffffff));
        g.drawHorizontalLine(static_cast<int>(in.getY()), r.getX() + 18.0f, r.getRight() - 18.0f);
        in.removeFromTop(9.0f);
        auto kvHdr = in.removeFromTop(18.0f);
        g.setColour(kvCacheNeedsRefresh ? juce::Colour(0xffe6eaf0) : juce::Colour(0xff8e96a6));
        g.setFont(art::uiFont(10.6f));
        const auto kvInfo = kvCacheNeedsRefresh
                                ? juce::String("Cache: Update needed")
                                : (kvCacheTokens > 0
                                       ? juce::String("Cache: Ready")
                                       : juce::String("Cache: Not built"));
        g.drawText(kvInfo, kvHdr.toNearestInt(), juce::Justification::centredLeft, true);
    };
    addChildComponent(settingsPopoverBox);

    tempSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    tempSlider.setTextBoxStyle(juce::Slider::NoTextBox, true, 0, 0);
    tempSlider.setRange(0.0, 1.0, 0.05);
    tempSlider.setValue(activeTemperature, juce::dontSendNotification);
    tempSlider.setColour(juce::Slider::thumbColourId, juce::Colour(0xfff1f4f9));
    tempSlider.setColour(juce::Slider::trackColourId, juce::Colour(0xff9aa5b8));
    tempSlider.setColour(juce::Slider::backgroundColourId, juce::Colour(0xff232833));
    tempSlider.onValueChange = [this]() {
        activeTemperature = static_cast<float>(tempSlider.getValue());
        settingsPopoverBox.repaint();
    };
    tempSlider.onDragEnd = [this]() {
        updateTemperatureAsync(activeTemperature);
    };
    settingsPopoverBox.addAndMakeVisible(tempSlider);

    devGpuBtn.onClick = [this]() { switchComputeDeviceAsync("gpu"); };
    devCpuBtn.onClick = [this]() { switchComputeDeviceAsync("cpu"); };
    refreshKvBtn.onClick  = [this]() {
        toggleSettingsPopover(false);
        refreshKvCacheAsync("Updating cache...", false);
    };
    openAudioSettingsBtn.onClick = [this]() {
        toggleSettingsPopover(false);
        PedaLMProcessor::openStandaloneAudioSettings();
    };
    openScannerSettingsBtn.onClick = [this]() { toggleSettingsPopover(false); toggleAddGearModal(true, 1); };
    openAboutSettingsBtn.onClick   = [this]() { toggleSettingsPopover(false); toggleAboutModal(true); };

    settingsPopoverBox.addAndMakeVisible(devGpuBtn);
    settingsPopoverBox.addAndMakeVisible(devCpuBtn);
    settingsPopoverBox.addAndMakeVisible(refreshKvBtn);
    if (PedaLMProcessor::isStandaloneAudioSettingsAvailable())
        settingsPopoverBox.addAndMakeVisible(openAudioSettingsBtn);
    settingsPopoverBox.addAndMakeVisible(openScannerSettingsBtn);
    settingsPopoverBox.addAndMakeVisible(openAboutSettingsBtn);

    // --- Unified Clean Studio About Modal (Compact, zero jargon, monochrome hierarchy) ---
    aboutModalBox.onPaintContent = [this](juce::Graphics& g, juce::Rectangle<float> r) {
        auto in = r.reduced(22.0f, 18.0f);
        auto hdr = in.removeFromTop(26.0f);
        g.setColour(juce::Colour(0xfff1f4f9));
        g.setFont(art::displayFont(15.0f, true, 0.05f));
        g.drawText("RigBot  0.2", hdr.toNearestInt(), juce::Justification::centredLeft);

        in.removeFromTop(10.0f);
        g.setColour(juce::Colour(0x16ffffff));
        g.drawHorizontalLine(static_cast<int>(in.getY()), r.getX() + 22.0f, r.getRight() - 22.0f);
        in.removeFromTop(12.0f);

        auto teleBox = in.removeFromTop(134.0f);
        g.setColour(juce::Colour(0xff0d1015));
        g.fillRoundedRectangle(teleBox, 6.0f);
        g.setColour(juce::Colour(0x18ffffff));
        g.drawRoundedRectangle(teleBox.reduced(0.5f), 6.0f, 0.9f);

        auto tIn = teleBox.reduced(14.0f, 11.0f);
        auto drawRow = [&](const juce::String& k, const juce::String& v) {
            auto row = tIn.removeFromTop(22.0f);
            g.setColour(juce::Colour(0xff7f8899));
            g.setFont(art::uiFont(11.2f));
            g.drawText(k, row.removeFromLeft(126.0f).toNearestInt(), juce::Justification::centredLeft);
            g.setColour(juce::Colour(0xffe6eaf0));
            g.setFont(art::uiFont(11.3f, true, 0.015f));
            g.drawFittedText(v, row.toNearestInt(), juce::Justification::centredRight, 1);
        };
        drawRow("Device", activeDeviceLabel);
        drawRow("VRAM", activeComputeDevice == "gpu" ? (juce::String(lastVramMb, 0) + " MB") : juce::String("0 MB"));
        drawRow("Audio", juce::String(processor.getAudioLatencyMs(), 1) + " ms");
        drawRow("Response", lastTtftMs > 0.0f ? (juce::String(lastTtftMs, 0) + " ms") : juce::String("Ready"));
        const juce::String cacheDesc = (kvCacheTokens > 0)
                                           ? (kvCacheRestoreMs > 0.0f
                                                  ? ("Ready (" + juce::String(kvCacheRestoreMs, 0) + " ms)")
                                                  : juce::String("Ready"))
                                           : juce::String("Not built");
        drawRow("Cache", cacheDesc);
    };
    addChildComponent(aboutModalBox);
    aboutCloseBtn.onClick = [this]() { toggleAboutModal(false); };
    aboutModalBox.addAndMakeVisible(aboutCloseBtn);

    // --- Unified Clean Studio Confirmation Modal (Zero icons, minimal text) ---
    guardModalBox.onPaintContent = [this](juce::Graphics& g, juce::Rectangle<float> r) {
        auto in = r.reduced(20.0f, 16.0f);
        g.setColour(juce::Colour(0xfff1f4f9));
        g.setFont(art::displayFont(14.0f, true, 0.04f));
        const bool isReset = (pendingGuardAction == GuardAction::ResetToInit);
        const bool isNewAi = (pendingGuardAction == GuardAction::NewAiPreset
                              || pendingGuardAction == GuardAction::GenerateNewPrompt);
        const juce::String title = isNewAi ? "New AI Preset"
                                           : (isReset ? "Reset Rig" : "Unsaved Changes");
        g.drawText(title,
                   in.removeFromTop(22.0f).toNearestInt(), juce::Justification::centredLeft);

        in.removeFromTop(8.0f);
        g.setColour(juce::Colour(0x16ffffff));
        g.drawHorizontalLine(static_cast<int>(in.getY()), r.getX() + 20.0f, r.getRight() - 20.0f);
        in.removeFromTop(10.0f);

        g.setColour(juce::Colour(0xff9ba4b4));
        g.setFont(art::uiFont(11.8f));
        const juce::String body = isNewAi
                                      ? "AI tone generation creates a new preset.\nSave current rig first?"
                                      : (isReset ? "Save current rig before resetting?"
                                                 : "Save current rig before switching?");
        g.drawFittedText(
            body,
            in.removeFromTop(40.0f).toNearestInt(), juce::Justification::centredLeft, 2);
    };
    addChildComponent(guardModalBox);

    guardSaveBtn.setSelected(true);
    guardDiscardBtn.setDanger(true);
    guardSaveBtn.onClick = [this]() {
        const auto action = pendingGuardAction;
        const int targetIdx = pendingGuardPresetIdx;
        const auto nextPrompt = pendingNewPrompt;
        closeGuardModal();
        if (action == GuardAction::NewAiPreset
            || currentPresetName.trim().isEmpty()
            || currentPresetName.equalsIgnoreCase("Init")) {
            afterRenameGuardAction = action;
            afterRenamePresetIdx = targetIdx;
            afterRenameNewPrompt = nextPrompt;
            setOmnibarMode(OmnibarMode::RenameSave);
            return;
        }
        const auto defName = currentPresetName.isNotEmpty()
                                 ? currentPresetName
                                 : (firstTurnQuery.isNotEmpty() ? firstTurnQuery.substring(0, 28) : juce::String("Custom Rig"));
        auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
        savePresetWithName(defName, [safeThis, action, targetIdx, nextPrompt]() {
            if (safeThis == nullptr) return;
            safeThis->pendingGuardAction = action;
            safeThis->pendingGuardPresetIdx = targetIdx;
            safeThis->pendingNewPrompt = nextPrompt;
            safeThis->executePendingGuardAction();
        });
    };
    guardDiscardBtn.onClick = [this]() {
        const auto action = pendingGuardAction;
        const int targetIdx = pendingGuardPresetIdx;
        const auto nextPrompt = pendingNewPrompt;
        closeGuardModal();
        pendingGuardAction = action;
        pendingGuardPresetIdx = targetIdx;
        pendingNewPrompt = nextPrompt;
        executePendingGuardAction();
    };
    guardCancelBtn.onClick = [this]() { closeGuardModal(); };
    guardModalBox.addAndMakeVisible(guardSaveBtn);
    guardModalBox.addAndMakeVisible(guardDiscardBtn);
    guardModalBox.addAndMakeVisible(guardCancelBtn);

    // --- Unified Clean Studio First-Launch Setup Modal (Zero jargon / zero icons) ---
    kvWarmupModalBox.onPaintContent = [this](juce::Graphics& g, juce::Rectangle<float> r) {
        auto in = r.reduced(20.0f, 16.0f);
        g.setColour(juce::Colour(0xfff1f4f9));
        g.setFont(art::displayFont(14.0f, true, 0.04f));
        g.drawText(kvWarmupInProgress ? "Setting Up" : "Ready",
                   in.removeFromTop(22.0f).toNearestInt(), juce::Justification::centredLeft);

        in.removeFromTop(8.0f);
        g.setColour(juce::Colour(0x16ffffff));
        g.drawHorizontalLine(static_cast<int>(in.getY()), r.getX() + 20.0f, r.getRight() - 20.0f);
        in.removeFromTop(10.0f);

        g.setColour(juce::Colour(0xff9ba4b4));
        g.setFont(art::uiFont(11.6f));
        juce::String body = "Engine ready.";
        if (kvWarmupInProgress) {
            const auto devTag = (activeComputeDevice == "cpu") ? juce::String("CPU") : juce::String("GPU");
            if (kvWarmupProgressPct > 0)
                body = "Preparing local engine (" + devTag + ") - " + juce::String(kvWarmupProgressPct) + "%";
            else
                body = "Preparing local engine (" + devTag + ", first launch only).";
        }
        g.drawFittedText(body, in.removeFromTop(24.0f).toNearestInt(), juce::Justification::centredLeft, 1);

        in.removeFromTop(8.0f);
        auto bar = in.removeFromTop(3.0f);
        g.setColour(juce::Colour(0xff232833));
        g.fillRoundedRectangle(bar, 1.5f);
        if (kvWarmupInProgress) {
            if (kvWarmupProgressPct > 0) {
                const float frac = juce::jlimit(0.04f, 1.0f, static_cast<float>(kvWarmupProgressPct) / 100.0f);
                g.setColour(juce::Colour(0xffd8dfe9));
                g.fillRoundedRectangle(bar.getX(), bar.getY(), bar.getWidth() * frac, bar.getHeight(), 1.5f);
            } else {
                const float sweepW = bar.getWidth() * 0.30f;
                const float t = 0.5f + 0.5f * std::sin(kvWarmupPhase);
                const float sx = bar.getX() + t * (bar.getWidth() - sweepW);
                g.setColour(juce::Colour(0xffd8dfe9));
                g.fillRoundedRectangle(sx, bar.getY(), sweepW, bar.getHeight(), 1.5f);
            }
        } else {
            g.setColour(juce::Colour(0xffe6eaf0));
            g.fillRoundedRectangle(bar, 1.5f);
        }
    };
    addChildComponent(kvWarmupModalBox);
    kvWarmupDismissBtn.setSelected(false);
    kvWarmupDismissBtn.onClick = [this]() {
        kvWarmupModalOpen = false;
        kvWarmupAutoCloseTicks = 0;
        kvWarmupModalBox.setVisible(false);
        repaint();
    };
    kvWarmupModalBox.addAndMakeVisible(kvWarmupDismissBtn);

    // --- Embedded "Add new gear" Modal + Click-Outside Scrim ---
    addGearScrim.onClicked = [this]() { toggleAddGearModal(false); };
    addChildComponent(addGearScrim);
    {
        auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
        addGearModal = std::make_unique<AddGearModalComponent>(
            processor,
            [safeThis]() {
                if (safeThis != nullptr) {
                    safeThis->fetchGearPoolAndPresetsAsync();
                    safeThis->pollHealthAsync();
                    safeThis->refreshKvCacheAsync("Updating cache...", false);
                }
            },
            [safeThis]() {
                if (safeThis != nullptr)
                    safeThis->toggleAddGearModal(false);
            });
        addChildComponent(*addGearModal);
    }

    // --- Embedded "Ear Tone Match" Modal (Audio -> Rig + Live User Playing Refinement) ---
    earMatchScrim.onClicked = [this]() {
        if (earMatchModal != nullptr && earMatchModal->getStage() != EarMatchModal::Stage::Separating) {
            earMatchModal->cancelAllWork();
            earMatchModal->releaseEarVramAsync();
            toggleEarMatchModal(false);
        }
    };
    addChildComponent(earMatchScrim);
    {
        auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
        earMatchModal = std::make_unique<EarMatchModal>(processor);
        earMatchModal->onRequestClose = [safeThis]() {
            if (safeThis != nullptr)
                safeThis->toggleEarMatchModal(false);
        };
        earMatchModal->onBeginListening = [safeThis](const juce::String& promptLabel) {
            if (safeThis == nullptr) return;
            safeThis->toggleEarMatchModal(false);
            if (safeThis->processor.getCurrentDsl().isNotEmpty())
                safeThis->pushUndoState(safeThis->processor.getCurrentDsl());
            safeThis->busy.store(true);
            safeThis->activeGenCancelFlag = std::make_shared<std::atomic<bool>>(false);
            safeThis->aiSessionStarted = true;
            safeThis->firstTurnQuery = promptLabel;
            safeThis->currentPresetCategory = "EAR";
            safeThis->currentPresetName = promptLabel;
            safeThis->hasUnsavedTone = false;
            safeThis->presetSaveBtn.setActive(false);
            safeThis->makeToneBtn.setRegenerateMode(false);
            safeThis->makeToneBtn.setEnabled(true);
            safeThis->makeToneBtn.setPromptCue(false, 0.0f);
            safeThis->makeToneBtn.setThinking(true);
            safeThis->earMatchBtn.setActive(true);
            safeThis->choreoQueue.clear();
            safeThis->choreoCooldown = 0;
            safeThis->streamingShadowBlocks.clear();
            safeThis->prevBlocksBeforeTurn.clear();
            safeThis->currentStreamIsDiffEdit = false;
            safeThis->studioStage.setBlocks({}, false);
            safeThis->studioStage.setSelectedBlock(-1);
            safeThis->lowerDeck.showGearPool();
            safeThis->studioStage.beginAiTurn(promptLabel, true, "Listening...");
            safeThis->repaint();
        };
        earMatchModal->onEarInitCompleted = [safeThis](const EarInitResult& res) {
            if (safeThis != nullptr)
                safeThis->handleEarInitCompleted(res);
        };
        earMatchModal->onEarInitFailed = [safeThis](const juce::String& err) {
            if (safeThis == nullptr) return;
            safeThis->busy.store(false);
            safeThis->activeGenCancelFlag.reset();
            safeThis->studioStage.abortAiTurn();
            safeThis->makeToneBtn.setThinking(false);
            safeThis->earMatchBtn.setActive(false);
            safeThis->showToast(err.isNotEmpty() ? err : juce::String("Ear Match failed"), 220);
            safeThis->repaint();
        };
        earMatchModal->onLiveRefineParamsUpdated = [safeThis](const juce::String& newDsl, const juce::var& changedParams) {
            if (safeThis != nullptr)
                safeThis->applyLiveEarRefineParams(newDsl, changedParams);
        };
        addChildComponent(*earMatchModal);
    }

    // --- Optional Floating SP-DSL Code Popover ---
    addChildComponent(dslPopoverBox);
    dslEditor.setMultiLine(true);
    dslEditor.setReturnKeyStartsNewLine(true);
    dslEditor.setFont(juce::FontOptions(juce::Font::getDefaultMonospacedFontName(), 12.2f, juce::Font::plain));
    dslEditor.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff0d1015));
    dslEditor.setColour(juce::TextEditor::textColourId, juce::Colour(0xffe6eaf0));
    dslEditor.setColour(juce::TextEditor::outlineColourId, juce::Colour(0x1cffffff));
    dslPopoverBox.addAndMakeVisible(dslEditor);

    dslApplyBtn.setColour(juce::TextButton::buttonColourId, juce::Colour(0xffe6eaf0));
    dslApplyBtn.setColour(juce::TextButton::textColourOffId, juce::Colour(0xff12151b));
    dslApplyBtn.onClick = [this]() {
        const auto code = dslEditor.getText().trim();
        if (code.isNotEmpty()) {
            toggleDslPopover(false);
            applyDslAsync(code, "Custom DSL", true);
        }
    };
    dslPopoverBox.addAndMakeVisible(dslApplyBtn);
    dslCloseBtn.onClick = [this]() { toggleDslPopover(false); };
    dslPopoverBox.addAndMakeVisible(dslCloseBtn);

    processor.onStateChanged = [safeThis = juce::Component::SafePointer<PedaLMEditor>(this)]() {
        if (safeThis != nullptr)
            safeThis->refreshFromProcessor();
    };

    refreshFromProcessor();
    setSize(1280, 830);
    startTimerHz(60);
    pollHealthAsync();
}

PedaLMEditor::~PedaLMEditor() {
    if (listenedTopLevel != nullptr) {
        listenedTopLevel->removeKeyListener(this);
        listenedTopLevel = nullptr;
    }
    editorAlive->store(false, std::memory_order_release);
    stopTimer();
    earMatchModal.reset();
    addGearModal.reset();
    processor.onStateChanged = nullptr;
    setLookAndFeel(nullptr);
}

void PedaLMEditor::parentHierarchyChanged() {
    auto* top = getTopLevelComponent();
    if (top == listenedTopLevel.getComponent())
        return;
    if (listenedTopLevel != nullptr)
        listenedTopLevel->removeKeyListener(this);
    listenedTopLevel = (top != nullptr && top != this) ? top : nullptr;
    if (listenedTopLevel != nullptr)
        listenedTopLevel->addKeyListener(this);
}

bool PedaLMEditor::keyPressed(const juce::KeyPress& key, juce::Component*) {
    return keyPressed(key);
}

bool PedaLMEditor::keyPressed(const juce::KeyPress& key) {
    if (key == juce::KeyPress::escapeKey) {
        if (deckDragActive) {
            studioStage.clearExternalDrag();
            deckDragActive = false;
            deckDropTarget = {};
            repaint();
            return true;
        }
        if (addGearModalOpen) { toggleAddGearModal(false); return true; }
        if (guardModalOpen) { closeGuardModal(); return true; }
        if (aboutModalOpen) { toggleAboutModal(false); return true; }
        if (settingsPopoverOpen) { toggleSettingsPopover(false); return true; }
        if (omnibarMode != OmnibarMode::Preset) { setOmnibarMode(OmnibarMode::Preset); return true; }
        if (dslPopoverOpen) { toggleDslPopover(false); return true; }

        // If a text input currently holds focus (e.g. Search or Chat), blur it first instead of deleting a block!
        if (auto* focused = juce::Component::getCurrentlyFocusedComponent()) {
            if (dynamic_cast<juce::TextEditor*>(focused) != nullptr) {
                unfocusAllComponents();
                return true;
            }
        }

        // ESC shortcut: delete the currently selected hardware block on stage!
        const int selIdx = studioStage.getSelectedBlock();
        if (selIdx >= 0 && !busy.load()) {
            removeBlockAt(selIdx);
            return true;
        }
        if (lowerDeck.isShowingDetail()) {
            lowerDeck.showGearPool();
            return true;
        }
        // Always consume ESC inside RigBot so Standalone DocumentWindow never quits on ESC!
        return true;
    }
    if ((key == juce::KeyPress::deleteKey || key == juce::KeyPress::backspaceKey)
        && !addGearModalOpen && !guardModalOpen && !aboutModalOpen
        && !settingsPopoverOpen && !dslPopoverOpen && omnibarMode == OmnibarMode::Preset) {
        auto* focused = juce::Component::getCurrentlyFocusedComponent();
        if (focused == nullptr || dynamic_cast<juce::TextEditor*>(focused) == nullptr) {
            const int selIdx = studioStage.getSelectedBlock();
            if (selIdx >= 0 && !busy.load()) {
                removeBlockAt(selIdx);
                return true;
            }
        }
    }
    return false;
}

void PedaLMEditor::mouseDown(const juce::MouseEvent& e) {
    if (settingsPopoverOpen && !settingsPopoverBox.getBounds().toFloat().contains(e.position))
        toggleSettingsPopover(false);
    if (aboutModalOpen && !aboutModalBox.getBounds().toFloat().contains(e.position))
        toggleAboutModal(false);

    if (PedaLMProcessor::isStandaloneInputMuted()) {
        auto inMuteZone = juce::Rectangle<float>(8.0f, bottomBarRect.getY(), 54.0f, bottomBarRect.getHeight() - 16.0f);
        if (inMuteZone.contains(e.position)) {
            PedaLMProcessor::unmuteStandaloneInput();
            showToast("Audio input unmuted");
            repaint(bottomBarRect.toNearestInt());
            return;
        }
    }

    // Clicking inside Preset / Prompt Omnibar text region:
    //   - Before Turn 1 (`!aiSessionStarted`): starts AI prompt flow (guarded if stage has unsaved edits)
    //   - After Turn 1 (`aiSessionStarted == true`): opens editable prompt input pre-filled with the current prompt;
    //     editing it to a different prompt switches Regenerate -> initial Generate state!
    if (omnibarMode == OmnibarMode::Preset && !busy.load()) {
        auto clickZone = presetBoxRect.withTrimmedRight(106.0f);
        if (clickZone.contains(e.position)) {
            if (aiSessionStarted)
                setOmnibarMode(OmnibarMode::PromptInput);
            else
                requestStartAiGenerate();
            return;
        }
    } else if (!guardModalOpen && omnibarMode != OmnibarMode::Preset && !presetBoxRect.contains(e.position)) {
        setOmnibarMode(OmnibarMode::Preset);
    }
}

void PedaLMEditor::mouseMove(const juce::MouseEvent& e) {
    const bool overPresetClick = (omnibarMode == OmnibarMode::Preset && presetBoxRect.withTrimmedRight(106.0f).contains(e.position));
    setMouseCursor(overPresetClick ? juce::MouseCursor::IBeamCursor : juce::MouseCursor::NormalCursor);
}

// ---------------------------------------------------------------------------
// Expanding Preset Omnibar (Prompt Input / Inline Save)
// ---------------------------------------------------------------------------
juce::String PedaLMEditor::currentPromptBaseline() const {
    return firstTurnQuery.isNotEmpty() ? firstTurnQuery.trim() : currentPresetName.trim();
}

bool PedaLMEditor::hasEditedNewPrompt() const {
    if (omnibarMode != OmnibarMode::PromptInput)
        return false;
    const auto typed = omnibarInput.getText().trim();
    if (typed.isEmpty())
        return false;
    if (!aiSessionStarted)
        return true;
    return typed != currentPromptBaseline();
}

void PedaLMEditor::updateMakeToneButtonState() {
    if (busy.load())
        return;
    if (omnibarMode == OmnibarMode::PromptInput) {
        if (aiSessionStarted) {
            const bool editedNew = hasEditedNewPrompt();
            const bool canRegen = (currentPresetCategory != "EAR");
            makeToneBtn.setRegenerateMode(!editedNew && canRegen);
            if (editedNew) {
                makeToneBtn.setPromptCue(true, makeTonePulsePhase);
            } else {
                makeToneBtn.setPromptCue(false, 0.0f);
            }
        } else {
            makeToneBtn.setRegenerateMode(false);
            makeToneBtn.setPromptCue(true, makeTonePulsePhase);
        }
    } else {
        const bool canRegen = aiSessionStarted && (currentPresetCategory != "EAR");
        makeToneBtn.setRegenerateMode(canRegen);
        makeToneBtn.setPromptCue(false, 0.0f);
    }
}

void PedaLMEditor::setOmnibarMode(OmnibarMode mode) {
    if (omnibarMode == mode) {
        if (mode == OmnibarMode::PromptInput) omnibarInput.grabKeyboardFocus();
        else if (mode == OmnibarMode::RenameSave) renameInput.grabKeyboardFocus();
        return;
    }

    omnibarMode = mode;
    if (mode != OmnibarMode::RenameSave) {
        afterRenameGuardAction = GuardAction::None;
        afterRenamePresetIdx = -1;
        afterRenameNewPrompt.clear();
    }
    const bool isPrompt = (mode == OmnibarMode::PromptInput);
    const bool isRename = (mode == OmnibarMode::RenameSave);
    const bool isPreset = (mode == OmnibarMode::Preset);

    presetPrevBtn.setVisible(isPreset);
    presetNextBtn.setVisible(isPreset);
    presetMenuBtn.setVisible(isPreset);
    presetSaveBtn.setEnabled(processor.getCurrentDsl().isNotEmpty());

    omnibarInput.setVisible(isPrompt);
    omnibarCloseBtn.setVisible(isPrompt);

    renameInput.setVisible(isRename);
    renameConfirmBtn.setVisible(isRename);
    renameCancelBtn.setVisible(isRename);

    if (isPrompt) {
        toggleDslPopover(false);
        toggleSettingsPopover(false);
        makeTonePulsePhase = 0.0f;
        if (aiSessionStarted) {
            omnibarInput.setText(currentPromptBaseline(), false);
            omnibarInput.selectAll();
        }
        omnibarInput.grabKeyboardFocus();
    } else if (isRename) {
        toggleDslPopover(false);
        toggleSettingsPopover(false);
        // Default initial preset name to the user's Turn 1 query (or current preset name), avoiding reserved "Init"!
        auto initName = (firstTurnQuery.isNotEmpty() && currentPresetCategory == "AI")
                            ? firstTurnQuery
                            : currentPresetName;
        if (initName.trim().isEmpty() || initName.equalsIgnoreCase("Init"))
            initName = "Custom Rig";
        renameInput.setText(initName, false);
        renameInput.selectAll();
        renameInput.grabKeyboardFocus();
    }

    updateMakeToneButtonState();
    layoutTopOmnibar();
    repaint(topBarRect.toNearestInt());
}

void PedaLMEditor::submitOmnibarPrompt() {
    const auto txt = omnibarInput.getText().trim();
    if (txt.isEmpty() || busy.load() || guardModalOpen)
        return;
    if (aiSessionStarted) {
        if (hasEditedNewPrompt()) {
            requestGenerateWithNewPrompt(txt);
        } else {
            omnibarInput.clear();
            setOmnibarMode(OmnibarMode::Preset);
            runStreamOrchestrateAsync(txt, false, {}, {}, true);
        }
        return;
    }
    omnibarInput.clear();
    setOmnibarMode(OmnibarMode::Preset);
    runStreamOrchestrateAsync(txt, false);
}

void PedaLMEditor::confirmRenameSavePreset() {
    const auto nextAction = afterRenameGuardAction;
    const int nextIdx = afterRenamePresetIdx;
    const auto nextPrompt = afterRenameNewPrompt;
    afterRenameGuardAction = GuardAction::None;
    afterRenamePresetIdx = -1;
    afterRenameNewPrompt.clear();

    auto nm = renameInput.getText().trim();
    if (nm.isEmpty() || nm.equalsIgnoreCase("Init")) {
        nm = (firstTurnQuery.isNotEmpty() && !firstTurnQuery.equalsIgnoreCase("Init"))
                 ? firstTurnQuery
                 : ((currentPresetName.isNotEmpty() && !currentPresetName.equalsIgnoreCase("Init"))
                        ? currentPresetName
                        : juce::String("Custom Rig"));
    }
    setOmnibarMode(OmnibarMode::Preset);
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    savePresetWithName(nm, [safeThis, nextAction, nextIdx, nextPrompt]() {
        if (safeThis == nullptr || nextAction == GuardAction::None)
            return;
        safeThis->pendingGuardAction = nextAction;
        safeThis->pendingGuardPresetIdx = nextIdx;
        safeThis->pendingNewPrompt = nextPrompt;
        safeThis->executePendingGuardAction();
    });
}

// ---------------------------------------------------------------------------
// One-Click Reset/Init & Unsaved Preset Guard Modal
// ---------------------------------------------------------------------------
void PedaLMEditor::requestStartAiGenerate() {
    if (busy.load() || aiSessionStarted)
        return;

    const bool hasRigOnStage = processor.getCurrentDsl().trim().isNotEmpty()
                            || !processor.getActiveBlocksSnapshot().empty();
    if (!hasRigOnStage) {
        setOmnibarMode(OmnibarMode::PromptInput);
        return;
    }

    // Loaded preset with no manual edits -> clear straight to Init and open AI prompt input
    if (!hasUnsavedTone) {
        executeInitReset(false);
        setOmnibarMode(OmnibarMode::PromptInput);
        return;
    }

    // Non-empty manually edited rig with no AI conversation context -> prompt to save before starting a new AI preset
    openGuardModal(GuardAction::NewAiPreset);
}

void PedaLMEditor::requestGenerateWithNewPrompt(const juce::String& newPrompt) {
    const auto cleanPrompt = newPrompt.trim();
    if (cleanPrompt.isEmpty() || busy.load())
        return;

    const bool hasCurrentTone = processor.getCurrentDsl().trim().isNotEmpty()
                             || !processor.getActiveBlocksSnapshot().empty();
    if (hasCurrentTone && hasUnsavedTone) {
        pendingNewPrompt = cleanPrompt;
        openGuardModal(GuardAction::GenerateNewPrompt);
        return;
    }

    startFreshAiPrompt(cleanPrompt);
}

void PedaLMEditor::startFreshAiPrompt(const juce::String& newPrompt) {
    const auto cleanPrompt = newPrompt.trim();
    if (cleanPrompt.isEmpty() || busy.load())
        return;

    aiSessionStarted = false;
    firstTurnQuery.clear();
    hasUnsavedTone = false;
    activePresetIdx = -1;
    currentPresetCategory.clear();
    currentPresetName = "Init";
    presetSaveBtn.setActive(false);
    makeToneBtn.setRegenerateMode(false);
    omnibarInput.clear();
    setOmnibarMode(OmnibarMode::Preset);

    studioStage.clearConversation();
    studioStage.setSelectedBlock(-1);
    studioStage.resetCamera();
    lowerDeck.showGearPool();

    runStreamOrchestrateAsync(cleanPrompt, false, {}, {}, false);
}

void PedaLMEditor::requestInitReset() {
    if (busy.load())
        return;
    if (hasUnsavedTone || aiSessionStarted || processor.getCurrentDsl().isNotEmpty()) {
        openGuardModal(GuardAction::ResetToInit);
    } else {
        executeInitReset();
    }
}

void PedaLMEditor::executeInitReset(bool showResetToast) {
    const auto curDsl = processor.getCurrentDsl().trim();
    if (curDsl.isNotEmpty())
        pushUndoState(curDsl);

    aiSessionStarted = false;
    firstTurnQuery.clear();
    hasUnsavedTone = false;
    activePresetIdx = -1;
    currentPresetCategory.clear();
    currentPresetName = "Init";
    presetSaveBtn.setActive(false);
    makeToneBtn.setRegenerateMode(false);
    setOmnibarMode(OmnibarMode::Preset);

    studioStage.clearConversation();
    studioStage.setSelectedBlock(-1);
    studioStage.resetCamera();
    lowerDeck.showGearPool();
    processor.clearChain();
    if (showResetToast)
        showToast("Reset to Init", 140);
    repaint();
}

void PedaLMEditor::openGuardModal(GuardAction action, int targetPresetIndex) {
    pendingGuardAction = action;
    pendingGuardPresetIdx = targetPresetIndex;
    guardModalOpen = true;
    toggleSettingsPopover(false);
    toggleAboutModal(false);
    toggleAddGearModal(false);
    if (kvWarmupModalOpen) {
        kvWarmupModalOpen = false;
        kvWarmupModalBox.setVisible(false);
    }
    const bool isReset = (action == GuardAction::ResetToInit);
    guardSaveBtn.title    = "Save";
    guardDiscardBtn.title = isReset ? "Reset" : "Discard";
    guardCancelBtn.title  = "Cancel";
    guardModalBox.setVisible(true);
    guardModalBox.toFront(true);
    guardModalBox.repaint();
}

void PedaLMEditor::closeGuardModal() {
    guardModalOpen = false;
    pendingGuardAction = GuardAction::None;
    pendingGuardPresetIdx = -1;
    pendingNewPrompt.clear();
    guardModalBox.setVisible(false);
    repaint();
}

void PedaLMEditor::executePendingGuardAction() {
    const auto act = pendingGuardAction;
    const int idx = pendingGuardPresetIdx;
    const auto nextPrompt = pendingNewPrompt;
    pendingGuardAction = GuardAction::None;
    pendingGuardPresetIdx = -1;
    pendingNewPrompt.clear();

    if (act == GuardAction::ResetToInit)
        executeInitReset();
    else if (act == GuardAction::NewAiPreset) {
        executeInitReset(false);
        setOmnibarMode(OmnibarMode::PromptInput);
    } else if (act == GuardAction::GenerateNewPrompt) {
        startFreshAiPrompt(nextPrompt);
    } else if (act == GuardAction::StepPresetPrev)
        stepPreset(-1);
    else if (act == GuardAction::StepPresetNext)
        stepPreset(1);
    else if (act == GuardAction::LoadPresetIndex)
        loadPresetAt(idx);
}

void PedaLMEditor::requestStepPreset(int delta) {
    if (busy.load())
        return;
    if (hasUnsavedTone) {
        openGuardModal(delta < 0 ? GuardAction::StepPresetPrev : GuardAction::StepPresetNext);
        return;
    }
    stepPreset(delta);
}

void PedaLMEditor::requestLoadPresetAt(int index) {
    if (busy.load())
        return;
    if (hasUnsavedTone) {
        openGuardModal(GuardAction::LoadPresetIndex, index);
        return;
    }
    loadPresetAt(index);
}

// ---------------------------------------------------------------------------
// Paint & Layout
// ---------------------------------------------------------------------------
void PedaLMEditor::paint(juce::Graphics& g) {
    g.fillAll(art::colChromeBg());

    // 1) Top Navigation Bar
    g.setColour(art::colTopBarBg());
    g.fillRect(topBarRect);
    g.setColour(art::colHairline());
    g.drawHorizontalLine(static_cast<int>(topBarRect.getBottom()) - 1, 0.0f, static_cast<float>(getWidth()));

    // Expanding Preset / Prompt / Rename Omnibar Capsule
    const bool isActiveCapsule = (omnibarMode != OmnibarMode::Preset || omnibarExpand > 0.05f);
    g.setColour(isActiveCapsule ? juce::Colour(0xff0b0e14) : juce::Colour(0xff0c0e13));
    g.fillRoundedRectangle(presetBoxRect, 6.0f);
    if (isActiveCapsule) {
        g.setColour(art::colAmber().withAlpha(0.22f));
        g.drawRoundedRectangle(presetBoxRect.expanded(1.2f), 7.2f, 2.2f);
        g.setColour(art::colAmber().withAlpha(0.85f));
        g.drawRoundedRectangle(presetBoxRect.reduced(0.5f), 6.0f, 1.15f);
    } else {
        g.setColour(art::colGlassBorder());
        g.drawRoundedRectangle(presetBoxRect.reduced(0.5f), 6.0f, 1.0f);
    }

    if (omnibarMode == OmnibarMode::Preset && omnibarExpand < 0.25f) {
        const float rightBtnsW = 92.0f;
        auto txtArea = presetBoxRect.withTrimmedLeft(13.0f).withTrimmedRight(rightBtnsW);
        if (currentPresetCategory.isNotEmpty()) {
            g.setColour(art::colTextMuted());
            g.setFont(art::displayFont(11.0f, false, 0.06f));
            const int catW = std::min(74, static_cast<int>(txtArea.getWidth() * 0.26f));
            g.drawText(currentPresetCategory.toUpperCase(), txtArea.removeFromLeft(static_cast<float>(catW)).toNearestInt(),
                       juce::Justification::centredLeft, true);
        }
        // Use drawText(..., useEllipsesIfTooBig=true) so long CJK/Latin titles NEVER get horizontally squished!
        g.setColour(art::colAmber());
        g.setFont(art::uiFont(12.8f, true, 0.015f));
        g.drawText(currentPresetName, txtArea.toNearestInt(), juce::Justification::centredLeft, true);
    } else if (omnibarMode == OmnibarMode::PromptInput) {
        if (omnibarInput.isEmpty() && omnibarExpand > 0.35f) {
            g.setColour(juce::Colour(0xff6b7485));
            g.setFont(art::uiFont(12.2f, false, 0.01f));
            const float caretLeft = static_cast<float>(omnibarInput.getX() + omnibarInput.getBorder().getLeft() + omnibarInput.getLeftIndent());
            const float hintLeft = caretLeft + (omnibarInput.hasKeyboardFocus(true) ? 7.0f : 0.0f);
            auto hintRect = juce::Rectangle<float>(hintLeft, presetBoxRect.getY(),
                                                   std::max(10.0f, presetBoxRect.getRight() - 34.0f - hintLeft),
                                                   presetBoxRect.getHeight());
            g.drawText("Describe a tone...",
                       hintRect.toNearestInt(), juce::Justification::centredLeft, true);
        }
    } else if (omnibarMode == OmnibarMode::RenameSave) {
        art::drawIcon(g, IconKind::Save,
                      juce::Rectangle<float>(presetBoxRect.getX() + 9.0f, presetBoxRect.getCentreY() - 6.5f, 13.0f, 13.0f),
                      art::colAmber(), 1.5f);
        if (renameInput.isEmpty()) {
            g.setColour(juce::Colour(0xff6b7485));
            g.setFont(art::uiFont(12.2f, false, 0.01f));
            const float caretLeft = static_cast<float>(renameInput.getX() + renameInput.getBorder().getLeft() + renameInput.getLeftIndent());
            const float hintLeft = caretLeft + (renameInput.hasKeyboardFocus(true) ? 7.0f : 0.0f);
            auto hintRect = juce::Rectangle<float>(hintLeft, presetBoxRect.getY(),
                                                   std::max(10.0f, presetBoxRect.getRight() - 62.0f - hintLeft),
                                                   presetBoxRect.getHeight());
            g.drawText("Preset name...",
                       hintRect.toNearestInt(), juce::Justification::centredLeft, true);
        }
    }

    // 2) Thin Mid Control Strip ("GEARS" + left `+` button)
    g.setColour(juce::Colour(0xff13161d));
    g.fillRect(midStripRect);
    g.setColour(art::colHairline());
    g.drawHorizontalLine(static_cast<int>(midStripRect.getY()), 0.0f, static_cast<float>(getWidth()));
    g.drawHorizontalLine(static_cast<int>(midStripRect.getBottom()) - 1, 0.0f, static_cast<float>(getWidth()));

    // Optically center all-caps "GEARS" ink bounds with the `+` button center (`midStripRect.getCentreY()`)
    g.setColour(juce::Colour(0xffcbd2de));
    const auto gearsFont = art::displayFont(11.4f, true, 0.09f);
    juce::GlyphArrangement gearsGlyphs;
    gearsGlyphs.addLineOfText(gearsFont, "GEARS", 0.0f, 0.0f);
    const auto gb = gearsGlyphs.getBoundingBox(0, -1, false);
    const float baselineY = midStripRect.getCentreY() - gb.getCentreY();
    gearsGlyphs.moveRangeOfGlyphs(0, -1, 14.0f - gb.getX(), baselineY);
    gearsGlyphs.draw(g);

    // 3) Bottom I/O, Quick Snap & Micro-Telemetry Bar
    g.setColour(juce::Colour(0xff11141a));
    g.fillRect(bottomBarRect);
    g.setColour(art::colHairline());
    g.drawHorizontalLine(static_cast<int>(bottomBarRect.getY()), 0.0f, static_cast<float>(getWidth()));

    auto drawMeter = [&](juce::Rectangle<float> slBounds, float lvl, const juce::String& lbl,
                         juce::Slider& sl, bool showDb) {
        auto mRect = juce::Rectangle<float>(slBounds.getX(), bottomBarRect.getY() + 10.0f, slBounds.getWidth(), 5.0f);
        if (lbl.isNotEmpty()) {
            g.setColour(art::colTextMuted());
            g.setFont(art::displayFont(9.8f, true, 0.08f));
            g.drawText(lbl, static_cast<int>(mRect.getX()) - 48, static_cast<int>(bottomBarRect.getY()), 44,
                       static_cast<int>(bottomBarRect.getHeight()) - 16, juce::Justification::centredRight);
        }

        g.setColour(juce::Colour(0xff0b0d12));
        g.fillRoundedRectangle(mRect, 2.5f);
        const float fillW = juce::jlimit(0.0f, 1.0f, lvl) * mRect.getWidth();
        if (fillW > 1.0f) {
            juce::ColourGradient mg(juce::Colour(0xff34d399), mRect.getX(), mRect.getY(),
                                    juce::Colour(0xffef4444), mRect.getRight(), mRect.getY(), false);
            mg.addColour(0.75, art::colAmber());
            g.setGradientFill(mg);
            g.fillRoundedRectangle(mRect.withWidth(fillW), 2.5f);
        }

        // Subtle 0 dB unity reference notch on slider track + numeric dB readout when adjusted or hovered
        const double zeroProp = sl.valueToProportionOfLength(0.0);
        const float zeroX = slBounds.getX() + 8.0f + static_cast<float>(zeroProp) * std::max(1.0f, slBounds.getWidth() - 16.0f);
        g.setColour(juce::Colour(0x40ffffff));
        g.fillRect(zeroX - 0.5f, slBounds.getBottom() - 2.0f, 1.0f, 4.0f);

        const float dbVal = static_cast<float>(sl.getValue());
        if (showDb && (sl.isMouseOverOrDragging() || std::abs(dbVal) >= 0.05f)) {
            const juce::String dbStr = (dbVal >= 0.0f ? "+" : "") + juce::String(dbVal, 1) + " dB";
            g.setColour(sl.isMouseOverOrDragging() ? art::colAmber() : juce::Colour(0xff7e8799));
            g.setFont(art::uiFont(9.0f, false, 0.02f));
            g.drawText(dbStr, static_cast<int>(slBounds.getRight()) - 58, static_cast<int>(bottomBarRect.getY()) + 1,
                       58, 12, juce::Justification::centredRight);
        }
    };
    const bool standInMuted = PedaLMProcessor::isStandaloneInputMuted();
    drawMeter(inTrimSlider.getBounds().toFloat(), standInMuted ? 0.0f : inMeter, standInMuted ? "" : "IN", inTrimSlider, !standInMuted);
    if (standInMuted) {
        auto slB = inTrimSlider.getBounds().toFloat();
        g.setColour(art::colAmber());
        g.setFont(art::displayFont(9.4f, true, 0.06f));
        g.drawText("MUTE", static_cast<int>(slB.getX()) - 48, static_cast<int>(bottomBarRect.getY()), 44,
                   static_cast<int>(bottomBarRect.getHeight()) - 16, juce::Justification::centredRight);
    }
    drawMeter(outGainSlider.getBounds().toFloat(), processor.isOutputMuted() ? 0.0f : outMeter, "OUT", outGainSlider, true);

    // Subtle bottom micro-telemetry strip (VRAM + Audio Latency + Engine status)
    const juce::String vramPart = (activeComputeDevice == "gpu")
                                      ? ("VRAM " + juce::String(lastVramMb, 0) + " MB")
                                      : juce::String("CPU");
    const juce::String latPart = juce::String(processor.getAudioLatencyMs(), 1) + " ms";
    const juce::String aiPart = (lastTtftMs > 0.0f)
                                    ? (juce::String(lastTtftMs, 0) + " ms")
                                    : juce::String("Ready");
    const juce::String audioPart = PedaLMProcessor::getStandaloneAudioSummary();
    const juce::String teleStr = audioPart.isNotEmpty()
                                     ? (audioPart + "   |   " + vramPart + "   |   " + latPart + "   |   " + aiPart)
                                     : (vramPart + "   |   " + latPart + "   |   " + aiPart);
    g.setColour(juce::Colour(0xff5e6778));
    g.setFont(art::uiFont(9.8f, false, 0.03f));
    g.drawFittedText(teleStr,
                     juce::Rectangle<int>(16, static_cast<int>(bottomBarRect.getBottom()) - 17, getWidth() - 32, 16),
                     juce::Justification::centred, 1);
}

void PedaLMEditor::paintOverChildren(juce::Graphics& g) {
    // Floating translucent hardware ghost while dragging a gear out of Lower Deck before entering Stage
    if (deckDragActive && !deckDropTarget.overStage) {
        const float ar = art::getHardwareAspectRatio(deckDragVisual);
        const float gh = 68.0f;
        const float gw = juce::jlimit(52.0f, 128.0f, gh * ar);
        auto gr = juce::Rectangle<float>(deckDragEditorPos.x - gw * 0.5f, deckDragEditorPos.y - gh * 0.5f, gw, gh);
        juce::Graphics::ScopedSaveState ss(g);
        g.setOpacity(0.82f);
        art::drawHardwareUnit(g, gr, deckDragVisual, false, false);
        g.setColour(art::colAmber().withAlpha(0.75f));
        g.drawRoundedRectangle(gr.expanded(3.0f), 8.0f, 1.4f);
    }

    // Unified quiet monochrome toast banner (zero icons, crisp subtle hairline)
    if (toastTicksLeft > 0 && toastText.isNotEmpty()) {
        const float alpha = std::min(1.0f, static_cast<float>(toastTicksLeft) / 20.0f);
        const float tw = std::min(static_cast<float>(getWidth()) - 80.0f, std::max(240.0f, static_cast<float>(toastText.length()) * 7.8f + 42.0f));
        juce::Rectangle<float> tr((static_cast<float>(getWidth()) - tw) * 0.5f, 60.0f, tw, 32.0f);
        g.setColour(juce::Colour(0x42000000).withMultipliedAlpha(alpha));
        g.fillRoundedRectangle(tr.translated(0.0f, 3.0f), 6.0f);
        g.setColour(juce::Colour(0xf512151b).withMultipliedAlpha(alpha));
        g.fillRoundedRectangle(tr, 6.0f);
        g.setColour(juce::Colour(0x26ffffff).withMultipliedAlpha(alpha));
        g.drawRoundedRectangle(tr.reduced(0.5f), 6.0f, 1.0f);
        g.setColour(juce::Colour(0xffe6eaf0).withMultipliedAlpha(alpha));
        g.setFont(art::uiFont(11.3f, false, 0.015f));
        g.drawFittedText(toastText, tr.reduced(14.0f, 2.0f).toNearestInt(), juce::Justification::centred, 1);
    }
}

void PedaLMEditor::layoutTopOmnibar() {
    const int w = getWidth();
    if (w <= 0)
        return;

    const int presetX = 16;
    const int baseW = juce::jlimit(320, 440, w * 33 / 100);
    // Reserve space for Generate/Regenerate (126) + Ear Match icon (44) + Top-right utility icons (160)
    const int maxExpW = std::max(baseW + 90, std::min(620, w - 376));
    const int curW = static_cast<int>(std::round(juce::jmap(omnibarExpand,
                                                            static_cast<float>(baseW),
                                                            static_cast<float>(maxExpW))));
    presetBoxRect = juce::Rectangle<float>(static_cast<float>(presetX), 9.0f, static_cast<float>(curW), 34.0f);

    const int inY = 11;
    const int inH = 30;
    presetMenuBtn.setBounds(presetX + curW - 32, inY, 28, inH);
    presetNextBtn.setBounds(presetX + curW - 60, inY, 26, inH);
    presetPrevBtn.setBounds(presetX + curW - 86, inY, 26, inH);

    omnibarCloseBtn.setBounds(presetX + curW - 30, inY, 26, inH);
    omnibarInput.setBounds(presetX + 10, 9, std::max(70, curW - 42), 34);

    renameCancelBtn.setBounds(presetX + curW - 30, inY, 26, inH);
    renameConfirmBtn.setBounds(presetX + curW - 58, inY, 26, inH);
    renameInput.setBounds(presetX + 26, 9, std::max(70, curW - 88), 34);

    makeToneBtn.setBounds(presetX + curW + 12, 7, 126, 38);
    earMatchBtn.setBounds(presetX + curW + 144, 8, 36, 36);
}

void PedaLMEditor::resized() {
    auto area = getLocalBounds();

    // 1) Top Navigation Bar (52px)
    auto top = area.removeFromTop(52);
    topBarRect = top.toFloat();
    layoutTopOmnibar();

    settingsBtn.setBounds(getWidth() - 46, 10, 32, 32);
    scannerBtn.setBounds(getWidth() - 84, 10, 32, 32);
    aboutBtn.setBounds(getWidth() - 122, 10, 32, 32);
    if (PedaLMProcessor::isStandaloneAudioSettingsAvailable())
        audioDeviceBtn.setBounds(getWidth() - 160, 10, 32, 32);

    // 4) Bottom I/O, Quick Snap & Subtle Micro-Telemetry Bar (62px)
    auto bot = area.removeFromBottom(62);
    bottomBarRect = bot.toFloat();

    const int snapBlockW = 304;
    const int snapX = (getWidth() - snapBlockW) / 2;
    for (size_t i = 0; i < snapButtons.size(); ++i)
        if (snapButtons[i] != nullptr)
            snapButtons[i]->setBounds(snapX + static_cast<int>(i) * 38, bot.getY() + 9, 34, 26);

    const int ioW = std::min(220, std::max(120, snapX - 80));
    inTrimSlider.setBounds(62, bot.getY() + 20, ioW, 20);
    muteBtn.setBounds(getWidth() - 44, bot.getY() + 9, 30, 30);
    outGainSlider.setBounds(getWidth() - 54 - ioW, bot.getY() + 20, ioW, 20);

    // 2) Upper White-Studio Hero Blueprint Stage (~47% of remaining height)
    const int stageH = std::max(250, area.getHeight() * 47 / 100);
    auto stageRect = area.removeFromTop(stageH);
    studioStage.setBounds(stageRect);

    // Minimalist Top-Right Chain Edit Icons on the White Stage (Save / Clear / Undo / Redo — no dark pill)
    const int pillW = 136;
    const int pillH = 30;
    stageToolsPill.setBounds(stageRect.getRight() - pillW - 16, stageRect.getY() + 12, pillW, pillH);
    {
        auto pr = stageToolsPill.getLocalBounds().reduced(0, 1);
        presetSaveBtn.setBounds(pr.removeFromLeft(28)); pr.removeFromLeft(8);
        clearChainBtn.setBounds(pr.removeFromLeft(28)); pr.removeFromLeft(8);
        undoBtn.setBounds(pr.removeFromLeft(28));       pr.removeFromLeft(8);
        redoBtn.setBounds(pr.removeFromLeft(28));
    }

    // 3) Thin Mid Control Strip (36px: "GEARS" on left, `+` button cleanly on right)
    auto mid = area.removeFromTop(36);
    midStripRect = mid.toFloat();
    addBlockBtn.setBounds(mid.getRight() - 44, mid.getY() + 4, 28, 28);

    // 4) Lower Frosted-Glass Sliding Deck
    lowerDeck.setBounds(area);

    // Compact Unified Studio Settings Popover docked cleanly under top-right Settings icon
    const bool hasStandaloneAudio = PedaLMProcessor::isStandaloneAudioSettingsAvailable();
    const int setW = 316;
    const int setH = hasStandaloneAudio ? 298 : 262;
    settingsPopoverBox.setBounds(getWidth() - setW - 14, 56, setW, setH);
    {
        auto sr = settingsPopoverBox.getLocalBounds().reduced(18, 16);
        sr.removeFromTop(20); // Temperature label
        tempSlider.setBounds(sr.removeFromTop(26));
        sr.removeFromTop(54); // poles + hairline + Device header
        auto devRow = sr.removeFromTop(29);
        const int halfW = (devRow.getWidth() - 8) / 2;
        devGpuBtn.setBounds(devRow.removeFromLeft(halfW));
        devRow.removeFromLeft(8);
        devCpuBtn.setBounds(devRow);

        sr.removeFromTop(38); // hairline + Cache status text
        refreshKvBtn.setBounds(sr.removeFromTop(29));
        sr.removeFromTop(7);
        if (hasStandaloneAudio) {
            openAudioSettingsBtn.setBounds(sr.removeFromTop(29));
            sr.removeFromTop(7);
        }
        auto actRow = sr.removeFromTop(29);
        const int ahw = (actRow.getWidth() - 8) / 2;
        openScannerSettingsBtn.setBounds(actRow.removeFromLeft(ahw));
        actRow.removeFromLeft(8);
        openAboutSettingsBtn.setBounds(actRow);
    }

    // Centered Compact About Modal
    const int abW = std::min(480, getWidth() - 60);
    const int abH = 236;
    aboutModalBox.setBounds((getWidth() - abW) / 2, (getHeight() - abH) / 2, abW, abH);
    aboutCloseBtn.setBounds(abW - 44, 17, 28, 28);

    // Centered Confirmation Modal
    const int gdW = 416;
    const int gdH = 160;
    guardModalBox.setBounds((getWidth() - gdW) / 2, (getHeight() - gdH) / 2 - 20, gdW, gdH);
    {
        auto gr = guardModalBox.getLocalBounds().reduced(20, 16);
        auto btns = gr.removeFromBottom(32);
        const int bw = (btns.getWidth() - 14) / 3;
        guardSaveBtn.setBounds(btns.removeFromLeft(bw)); btns.removeFromLeft(7);
        guardDiscardBtn.setBounds(btns.removeFromLeft(bw)); btns.removeFromLeft(7);
        guardCancelBtn.setBounds(btns);
    }

    // Centered First-Launch Setup Modal
    const int kvW = 430;
    const int kvH = 160;
    kvWarmupModalBox.setBounds((getWidth() - kvW) / 2, (getHeight() - kvH) / 2 - 16, kvW, kvH);
    {
        auto kr = kvWarmupModalBox.getLocalBounds().reduced(20, 16);
        auto kbtn = kr.removeFromBottom(32);
        kvWarmupDismissBtn.setBounds(kbtn.removeFromRight(98));
    }

    // Embedded "Gear Settings" Modal + Click-Outside Scrim
    addGearScrim.setBounds(getLocalBounds());
    if (addGearModal != nullptr) {
        const int agW = std::min(1020, getWidth() - 64);
        const int agH = std::min(610, getHeight() - 72);
        addGearModal->setBounds((getWidth() - agW) / 2, (getHeight() - agH) / 2, agW, agH);
    }

    // Embedded "Ear Tone Match" Modal + Click-Outside Scrim
    earMatchScrim.setBounds(getLocalBounds());
    if (earMatchModal != nullptr) {
        const int emW = std::min(560, getWidth() - 64);
        const int emH = 324;
        earMatchModal->setBounds((getWidth() - emW) / 2, (getHeight() - emH) / 2 - 12, emW, emH);
    }

    // Floating Code Popover anchored cleanly below the top-right Stage Tools Pill
    const int dW = std::min(480, getWidth() - 40);
    dslPopoverBox.setBounds(getWidth() - dW - 14, stageToolsPill.getBottom() + 6, dW, 216);
    {
        auto dr = dslPopoverBox.getLocalBounds().reduced(14, 14);
        auto dt = dr.removeFromBottom(30);
        dslCloseBtn.setBounds(dt.removeFromRight(30));
        dt.removeFromRight(8);
        dslApplyBtn.setBounds(dt.removeFromRight(76));
        dr.removeFromBottom(8);
        dslEditor.setBounds(dr);
    }
}

// ---------------------------------------------------------------------------
// 60Hz Timer: Omnibar Stretch (Both Prompt & Post-Query Rename!), Pulse, Telemetry & AI Queue
// ---------------------------------------------------------------------------
void PedaLMEditor::timerCallback() {
    // Expand smoothly horizontally for BOTH PromptInput (pre-Turn-1) AND RenameSave (post-Turn-1)!
    const float targetExp = (omnibarMode != OmnibarMode::Preset) ? 1.0f : 0.0f;
    if (std::abs(omnibarExpand - targetExp) > 0.003f) {
        omnibarExpand += (targetExp - omnibarExpand) * 0.24f;
        if (std::abs(omnibarExpand - targetExp) <= 0.003f)
            omnibarExpand = targetExp;
        layoutTopOmnibar();
        repaint(topBarRect.toNearestInt());
    }

    if (omnibarMode == OmnibarMode::PromptInput && !busy.load()) {
        const bool showCue = !aiSessionStarted || hasEditedNewPrompt();
        if (showCue) {
            makeTonePulsePhase += 0.11f;
            makeToneBtn.setPromptCue(true, makeTonePulsePhase);
        } else {
            makeToneBtn.setPromptCue(false, 0.0f);
        }
    }

    if (toastTicksLeft > 0) {
        --toastTicksLeft;
        if (toastTicksLeft == 0 || toastTicksLeft < 24)
            repaint();
    }

    if (kvWarmupModalOpen) {
        if (kvWarmupInProgress) {
            kvWarmupPhase += 0.085f;
            kvWarmupModalBox.repaint();
        } else if (kvWarmupAutoCloseTicks > 0) {
            if (--kvWarmupAutoCloseTicks == 0) {
                kvWarmupModalOpen = false;
                kvWarmupModalBox.setVisible(false);
                repaint();
            }
        }
    }

    auto peakToMeter01 = [](float peak) -> float {
        if (peak <= 1e-5f) return 0.0f;
        const float db = 20.0f * std::log10(peak);
        return juce::jlimit(0.0f, 1.0f, (db + 54.0f) / 54.0f);
    };
    const float prevIn = inMeter;
    const float prevOut = outMeter;
    const float inTarget = peakToMeter01(processor.getInputPeak());
    const float outTarget = peakToMeter01(processor.getOutputPeak());
    inMeter  = (inTarget  > inMeter)  ? (0.35f * inMeter  + 0.65f * inTarget)  : (0.84f * inMeter  + 0.16f * inTarget);
    outMeter = (outTarget > outMeter) ? (0.35f * outMeter + 0.65f * outTarget) : (0.84f * outMeter + 0.16f * outTarget);
    if (inMeter  < 0.001f) inMeter  = 0.0f;
    if (outMeter < 0.001f) outMeter = 0.0f;
    const bool meterActive = (std::abs(inMeter - prevIn) > 0.002f) || (std::abs(outMeter - prevOut) > 0.002f);
    if ((meterActive && (pollTick & 1) == 0) || (pollTick % 30) == 0)
        repaint(bottomBarRect.toNearestInt());

    if ((pollTick & 1) == 0)
        processChoreoQueue();

    const int pollPeriod = (kvWarmupInProgress || kvPeerBuilding) ? 45 : 180;
    if (++pollTick >= pollPeriod) {
        pollTick = 0;
        pollHealthAsync();
    }
}

void PedaLMEditor::queueMultiTurnDiffChoreo(const std::vector<ActiveBlockInfo>& prevBlocks,
                                            const ChoreoStep& doneStep) {
    if (!doneStep.finalGraph.isObject()) {
        choreoQueue.push_back(doneStep);
        return;
    }

    std::vector<std::pair<ActiveBlockInfo, juce::var>> targetNodes;
    int colCursor = 0;
    if (auto* go = doneStep.finalGraph.getDynamicObject())
        flattenGraphFxNodes(go->getProperty("items"), targetNodes, colCursor);

    const int n = static_cast<int>(prevBlocks.size());
    const int m = static_cast<int>(targetNodes.size());

    // Exact Longest Common Subsequence (LCS) alignment by canonical pluginName
    std::vector<std::vector<int>> dp((size_t)(n + 1), std::vector<int>((size_t)(m + 1), 0));
    for (int i = n - 1; i >= 0; --i) {
        for (int j = m - 1; j >= 0; --j) {
            if (prevBlocks[(size_t)i].pluginName.equalsIgnoreCase(targetNodes[(size_t)j].first.pluginName))
                dp[(size_t)i][(size_t)j] = dp[(size_t)(i + 1)][(size_t)(j + 1)] + 1;
            else
                dp[(size_t)i][(size_t)j] = std::max(dp[(size_t)(i + 1)][(size_t)j], dp[(size_t)i][(size_t)(j + 1)]);
        }
    }

    std::vector<bool> prevKept((size_t)n, false);
    std::vector<int> targetMatchedPrev((size_t)m, -1);
    int i = 0, j = 0;
    while (i < n && j < m) {
        if (prevBlocks[(size_t)i].pluginName.equalsIgnoreCase(targetNodes[(size_t)j].first.pluginName)) {
            prevKept[(size_t)i] = true;
            targetMatchedPrev[(size_t)j] = i;
            ++i; ++j;
        } else if (dp[(size_t)(i + 1)][(size_t)j] >= dp[(size_t)i][(size_t)(j + 1)]) {
            ++i;
        } else {
            ++j;
        }
    }

    // 1) Removals first (right-to-left so indices stay exact during incremental removal!)
    for (int ri = n - 1; ri >= 0; --ri) {
        if (!prevKept[(size_t)ri]) {
            ChoreoStep hl;
            hl.kind = ChoreoStep::Kind::HighlightRemove;
            hl.blockIndex = ri;
            hl.pluginName = prevBlocks[(size_t)ri].pluginName;
            choreoQueue.push_back(std::move(hl));

            ChoreoStep rm;
            rm.kind = ChoreoStep::Kind::RemoveBlock;
            rm.blockIndex = ri;
            rm.pluginName = prevBlocks[(size_t)ri].pluginName;
            choreoQueue.push_back(std::move(rm));
        }
    }

    // 2) Insertions (left-to-right at their exact final indices — untouched kept blocks stay in place!)
    for (int ti = 0; ti < m; ++ti) {
        if (targetMatchedPrev[(size_t)ti] < 0) {
            const auto& blk = targetNodes[(size_t)ti].first;
            ChoreoStep ins;
            ins.kind = ChoreoStep::Kind::InsertBlock;
            ins.blockIndex = ti;
            ins.pluginName = blk.pluginName;
            ins.slot = blk.slot;
            ins.blockInfo = blk;
            ins.rawNodeVar = targetNodes[(size_t)ti].second;
            choreoQueue.push_back(std::move(ins));

            for (const auto& p : blk.params) {
                if (p.tuned) {
                    ChoreoStep tp;
                    tp.kind = ChoreoStep::Kind::TuneParam;
                    tp.blockIndex = ti;
                    tp.pluginName = blk.pluginName;
                    tp.paramSymbol = p.symbol;
                    tp.rawValue = p.rawValue;
                    choreoQueue.push_back(std::move(tp));
                }
            }
        }
    }

    // 3) In-place knob tweaks ONLY for parameters that genuinely changed on kept blocks!
    for (int ti = 0; ti < m; ++ti) {
        const int oldIdx = targetMatchedPrev[(size_t)ti];
        if (oldIdx < 0) continue;
        const auto& oldBlk = prevBlocks[(size_t)oldIdx];
        const auto& newBlk = targetNodes[(size_t)ti].first;

        for (const auto& np : newBlk.params) {
            float oldRaw = np.rawValue;
            bool foundOld = false;
            for (const auto& op : oldBlk.params) {
                if (op.symbol.equalsIgnoreCase(np.symbol)) {
                    oldRaw = op.rawValue;
                    foundOld = true;
                    break;
                }
            }
            if (foundOld && std::abs(np.rawValue - oldRaw) > 0.008f) {
                ChoreoStep tp;
                tp.kind = ChoreoStep::Kind::TuneParam;
                tp.blockIndex = ti;
                tp.pluginName = newBlk.pluginName;
                tp.paramSymbol = np.symbol;
                tp.rawValue = np.rawValue;
                choreoQueue.push_back(std::move(tp));
            }
        }
    }

    // 4) Finalize & commit DSP graph + unfocus + Done toast
    choreoQueue.push_back(doneStep);
}

void PedaLMEditor::processChoreoQueue() {
    if (choreoQueue.empty())
        return;
    if (choreoCooldown > 0) {
        --choreoCooldown;
        return;
    }

    auto step = std::move(choreoQueue.front());
    choreoQueue.pop_front();

    if (step.kind == ChoreoStep::Kind::ResetStageForDsl) {
        streamingShadowBlocks.clear();
        studioStage.setBlocks({}, false);
        studioStage.setSelectedBlock(-1);
        lowerDeck.showGearPool();
        choreoCooldown = 3;
    } else if (step.kind == ChoreoStep::Kind::FocusAndSpawn) {
        lowerDeck.aiFocusGearInPool(step.pluginName, step.slot);

        if (step.blockIndex >= static_cast<int>(streamingShadowBlocks.size()))
            streamingShadowBlocks.resize((size_t)step.blockIndex + 1);
        streamingShadowBlocks[(size_t)step.blockIndex] = step.blockInfo;
        studioStage.appendAnimatedBlock(toStageVisual(step.blockInfo, step.blockIndex));
        studioStage.setSelectedBlock(step.blockIndex);

        // Pre-warm LV2 plugin instance smoothly during the animation so FinalizeGraph has 0ms stutter!
        if (step.rawNodeVar.isObject() && step.blockInfo.format == "lv2")
            processor.prewarmFxNode(step.rawNodeVar);

        choreoCooldown = 10;
    } else if (step.kind == ChoreoStep::Kind::HighlightRemove) {
        studioStage.setSelectedBlock(step.blockIndex);
        studioStage.pulseBlock(step.blockIndex);
        choreoCooldown = 5;
    } else if (step.kind == ChoreoStep::Kind::RemoveBlock) {
        if (step.blockIndex >= 0 && step.blockIndex < static_cast<int>(streamingShadowBlocks.size()))
            streamingShadowBlocks.erase(streamingShadowBlocks.begin() + step.blockIndex);
        if (lowerDeck.isShowingDetail() && lowerDeck.getDetailBlockIndex() == step.blockIndex)
            lowerDeck.showGearPool();
        studioStage.removeAnimatedBlock(step.blockIndex);
        choreoCooldown = 8;
    } else if (step.kind == ChoreoStep::Kind::InsertBlock) {
        lowerDeck.aiFocusGearInPool(step.pluginName, step.slot);
        const int pos = juce::jlimit(0, static_cast<int>(streamingShadowBlocks.size()), step.blockIndex);
        streamingShadowBlocks.insert(streamingShadowBlocks.begin() + pos, step.blockInfo);
        for (int k = 0; k < static_cast<int>(streamingShadowBlocks.size()); ++k)
            streamingShadowBlocks[(size_t)k].colIndex = k;
        studioStage.insertAnimatedBlock(pos, toStageVisual(step.blockInfo, pos));
        if (step.rawNodeVar.isObject() && step.blockInfo.format == "lv2")
            processor.prewarmFxNode(step.rawNodeVar);
        choreoCooldown = 10;
    } else if (step.kind == ChoreoStep::Kind::TuneParam) {
        if (step.blockIndex >= 0 && step.blockIndex < static_cast<int>(streamingShadowBlocks.size())) {
            auto& blk = streamingShadowBlocks[(size_t)step.blockIndex];
            int foundParamIdx = -1;
            for (int pi = 0; pi < static_cast<int>(blk.params.size()); ++pi) {
                if (blk.params[(size_t)pi].symbol.equalsIgnoreCase(step.paramSymbol)) {
                    blk.params[(size_t)pi].rawValue = step.rawValue;
                    blk.params[(size_t)pi].tuned = true;
                    foundParamIdx = pi;
                    break;
                }
            }
            studioStage.setSelectedBlock(step.blockIndex);
            if (lowerDeck.getDetailBlockIndex() != step.blockIndex || !lowerDeck.isShowingDetail())
                lowerDeck.showBlockDetail(step.blockIndex, blk);
            if (foundParamIdx >= 0) {
                lowerDeck.aiAnimateDetailKnob(foundParamIdx, step.rawValue);
                studioStage.updateBlockKnobRaw(step.blockIndex, foundParamIdx, step.rawValue, true);
            }
        }
        choreoCooldown = 4;
    } else if (step.kind == ChoreoStep::Kind::FinalizeGraph) {
        lowerDeck.aiClearPoolFocus();
        bool okApplied = false;
        if (step.finalGraph.isObject()) {
            processor.applyCompiledGraph(step.finalGraph, step.finalDsl, step.finalThink);
            studioStage.finalizeAiTurn(step.finalThink,
                                       step.finalDsl,
                                       step.finalRawText,
                                       step.finalGraph,
                                       step.finalBlockNames,
                                       false);
            if (step.finalTtftMs > 0.0f) lastTtftMs = step.finalTtftMs;
            if (step.finalTokS > 0.0f) lastTokS = step.finalTokS;
            hasUnsavedTone = true;
            presetSaveBtn.setActive(true);
            presetSaveBtn.setEnabled(true);
            okApplied = true;
        } else {
            studioStage.abortAiTurn();
        }
        streamingShadowBlocks.clear();
        prevBlocksBeforeTurn.clear();
        currentStreamIsDiffEdit = false;
        activeGenCancelFlag.reset();
        busy.store(false);
        makeToneBtn.setEnabled(true);
        makeToneBtn.setThinking(false);
        earMatchBtn.setActive(false);

        // Unfocus the last block & return lower deck smoothly to Gear Pool + show clean "Done" toast!
        studioStage.setSelectedBlock(-1);
        lowerDeck.showGearPool();
        unfocusAllComponents();
        if (okApplied && pendingEarRefineSessionId.isNotEmpty() && earMatchModal != nullptr) {
            const auto sid = pendingEarRefineSessionId;
            const auto lbl = pendingEarRefineLabel;
            const float sim = pendingEarRefineInitSim;
            pendingEarRefineSessionId.clear();
            pendingEarRefineLabel.clear();
            pendingEarRefineInitSim = 0.0f;
            earMatchModal->enterLiveRefineStage(sid, lbl, sim);
            toggleEarMatchModal(true, false);
        } else {
            pendingEarRefineSessionId.clear();
            if (okApplied)
                showToast("Done", 130);
        }
        repaint();
    }
}

void PedaLMEditor::refreshFromProcessor() {
    auto blocks = processor.getActiveBlocksSnapshot();
    for (auto& blk : blocks) {
        for (const auto& g : gearCatalog) {
            if (g.name.equalsIgnoreCase(blk.pluginName)) {
                if ((blk.displayName.isEmpty() || blk.displayName.equalsIgnoreCase(blk.pluginName)) && g.displayName.isNotEmpty())
                    blk.displayName = g.displayName;
                if ((blk.imagePath.isEmpty() || !juce::File(blk.imagePath).existsAsFile()) && g.imagePath.isNotEmpty())
                    blk.imagePath = g.imagePath;
                break;
            }
        }
    }
    dslEditor.setText(processor.getCurrentDsl(), false);
    presetSaveBtn.setEnabled(processor.getCurrentDsl().isNotEmpty());

    syncStageFromBlocks(true);

    const int detIdx = lowerDeck.getDetailBlockIndex();
    if (lowerDeck.isShowingDetail()) {
        if (detIdx >= 0 && detIdx < static_cast<int>(blocks.size()))
            lowerDeck.updateActiveBlockInfo(detIdx, blocks[(size_t)detIdx]);
        else
            lowerDeck.showGearPool();
    }

    undoBtn.setEnabled(!undoStack.empty());
    redoBtn.setEnabled(!redoStack.empty());
    repaint();
}

void PedaLMEditor::syncStageFromBlocks(bool preserveAnim) {
    auto blocks = processor.getActiveBlocksSnapshot();
    std::vector<StageBlockVisual> vis;
    vis.reserve(blocks.size());
    for (int i = 0; i < static_cast<int>(blocks.size()); ++i) {
        auto& blk = blocks[(size_t)i];
        for (const auto& g : gearCatalog) {
            if (g.name.equalsIgnoreCase(blk.pluginName)) {
                if ((blk.displayName.isEmpty() || blk.displayName.equalsIgnoreCase(blk.pluginName)) && g.displayName.isNotEmpty())
                    blk.displayName = g.displayName;
                if ((blk.imagePath.isEmpty() || !juce::File(blk.imagePath).existsAsFile()) && g.imagePath.isNotEmpty())
                    blk.imagePath = g.imagePath;
                break;
            }
        }
        vis.push_back(toStageVisual(blk, i));
    }
    studioStage.setBlocks(vis, preserveAnim);
}

// ---------------------------------------------------------------------------
// Backend Health, Telemetry, Gear Pool & Presets
// ---------------------------------------------------------------------------
void PedaLMEditor::pollHealthAsync() {
    if (healthPolling)
        return;
    healthPolling = true;

    const auto url = processor.getBackendUrl();
    const auto dllPath = processor.getEngineDllPath();
    const auto resDir = processor.getResourcesDirPath();
    const bool tryAutoStart = !autoStarted;
    const bool trySyncInv = !inventorySynced && processor.getScannedPluginCount() > 0;
    const auto invPayload = trySyncInv ? processor.buildInventoryPayload() : juce::var();
    const bool needCatalog = !catalogLoaded;
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto alive = editorAlive;
    auto procDown = processor.getShutdownFlag();

    processor.runBackgroundTask([safeThis, alive, procDown, url, dllPath, resDir, tryAutoStart, trySyncInv, invPayload, needCatalog]() {
        if (!alive->load(std::memory_order_acquire) || procDown->load(std::memory_order_acquire))
            return;
        auto st = PedaLMProcessor::queryBackendHealthAt(url);
        bool didAutoStart = false;
        if ((!st.reachable || (!st.modelReady && !st.modelLoading)) && tryAutoStart && !procDown->load(std::memory_order_acquire)) {
            juce::String launchMsg;
            PedaLMProcessor::startNativeEngineAt(dllPath, resDir, launchMsg);
            didAutoStart = true;
            st = PedaLMProcessor::queryBackendHealthAt(url);
        }
        bool didSyncInv = false;
        if (st.reachable && trySyncInv && alive->load(std::memory_order_acquire) && !procDown->load(std::memory_order_acquire)) {
            if (PedaLMProcessor::postInventoryToUrl(url, invPayload)) {
                didSyncInv = true;
                st = PedaLMProcessor::queryBackendHealthAt(url);
            }
        }
        if (!alive->load(std::memory_order_acquire) || procDown->load(std::memory_order_acquire))
            return;
        const bool shouldFetchCatalog = st.reachable && needCatalog;

        juce::MessageManager::callAsync([safeThis, st, didAutoStart, didSyncInv, shouldFetchCatalog]() {
            if (safeThis == nullptr) return;
            safeThis->healthPolling = false;
            if (didAutoStart) safeThis->autoStarted = true;
            if (didSyncInv) safeThis->inventorySynced = true;
            safeThis->backendReady = st.reachable && st.modelReady;
            if (st.computeDevice.isNotEmpty())
                safeThis->activeComputeDevice = st.computeDevice;
            if (st.gpuName.isNotEmpty())
                safeThis->activeDeviceLabel = st.gpuName;
            safeThis->lastVramMb = st.vramMb;
            if (st.lastTtftMs > 0.0f) safeThis->lastTtftMs = st.lastTtftMs;
            if (st.lastTokS > 0.0f) safeThis->lastTokS = st.lastTokS;
            safeThis->kvCacheStatus = st.kvCacheStatus;
            safeThis->kvCacheTokens = st.kvCacheTokens;
            safeThis->kvCacheRestoreMs = st.kvCacheRestoreMs;
            safeThis->kvWarmupProgressPct = st.kvBuildProgress;
            safeThis->kvPeerBuilding = st.kvBuildInProgress && !safeThis->kvWarmupInProgress;
            safeThis->kvCacheNeedsRefresh = st.kvCacheNeedsRefresh;
            safeThis->kvCacheNeedsFirstBuild = st.kvCacheNeedsFirstBuild;
            safeThis->prebaked121Available = st.prebaked121Available;
            if (!safeThis->tempSlider.isMouseButtonDown()) {
                safeThis->activeTemperature = st.temperature;
                safeThis->tempSlider.setValue(st.temperature, juce::dontSendNotification);
            }
            safeThis->settingsBtn.setShowStatusDot(
                true,
                safeThis->backendReady ? art::colOkGreen()
                                       : (st.reachable ? art::colAmber() : juce::Colour(0xffef4444)));
            if (shouldFetchCatalog && !safeThis->catalogLoaded) {
                safeThis->catalogLoaded = true;
                safeThis->fetchGearPoolAndPresetsAsync();
            }
            // First-launch cache auto-build: trigger once with a clean setup modal when no shared cache exists on disk.
            // Skip duplicate trigger if a sibling process (e.g. Standalone / another DAW track) is already building it!
            if (safeThis->backendReady && st.kvCacheNeedsFirstBuild && !st.kvBuildInProgress
                && !safeThis->firstLaunchKvTriggered && !safeThis->busy.load()) {
                safeThis->firstLaunchKvTriggered = true;
                safeThis->refreshKvCacheAsync("Preparing engine...", true);
            }
            if (safeThis->kvWarmupModalOpen)
                safeThis->kvWarmupModalBox.repaint();
            safeThis->repaint(safeThis->bottomBarRect.toNearestInt());
            if (safeThis->aboutModalOpen) safeThis->aboutModalBox.repaint();
            if (safeThis->settingsPopoverOpen) safeThis->settingsPopoverBox.repaint();
        });
    });
}

void PedaLMEditor::fetchGearPoolAndPresetsAsync() {
    const auto base = processor.getBackendUrl();
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto alive = editorAlive;
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, alive, procDown, base]() {
        if (!alive->load(std::memory_order_acquire) || procDown->load(std::memory_order_acquire))
            return;
        const auto poolRes = httpGetJson(base + "/api/gear_pool", 10000);
        if (!alive->load(std::memory_order_acquire) || procDown->load(std::memory_order_acquire))
            return;
        const auto presRes = httpGetJson(base + "/api/presets", 8000);
        if (!alive->load(std::memory_order_acquire) || procDown->load(std::memory_order_acquire))
            return;

        std::vector<GearPoolItem> gearItems;
        juce::StringArray customCats;
        if (poolRes.ok && poolRes.json.isObject()) {
            auto* rootObj = poolRes.json.getDynamicObject();
            if (auto* cats = rootObj->getProperty("custom_categories").getArray()) {
                for (const auto& cv : *cats) {
                    const auto s = cv.toString().trim();
                    if (s.isNotEmpty() && !s.equalsIgnoreCase("User"))
                        customCats.addIfNotAlreadyThere(s);
                }
            }
            if (auto* arr = rootObj->getProperty("items").getArray()) {
                for (const auto& iv : *arr) {
                    if (auto* io = iv.getDynamicObject()) {
                        GearPoolItem g;
                        g.name = io->getProperty("name").toString();
                        g.displayName = io->getProperty("display_name").toString();
                        g.hardwareModel = io->getProperty("hardware_model").toString();
                        if (g.displayName.isEmpty()) g.displayName = g.name;
                        g.slot = io->getProperty("slot").toString();
                        g.kind = io->getProperty("kind").toString();
                        g.source = io->getProperty("source").toString();
                        g.category = io->getProperty("category").toString();
                        g.imagePath = io->getProperty("image_path").toString();
                        g.enabled = static_cast<bool>(io->getProperty("enabled"));
                        gearItems.push_back(std::move(g));
                    }
                }
            }
        }

        std::vector<RigPresetItem> presetItems;
        if (presRes.ok && presRes.json.isObject()) {
            if (auto* arr = presRes.json.getDynamicObject()->getProperty("presets").getArray()) {
                for (const auto& pv : *arr) {
                    if (auto* po = pv.getDynamicObject()) {
                        RigPresetItem rp;
                        rp.category = po->getProperty("category").toString();
                        rp.name = po->getProperty("name").toString();
                        rp.dsl = po->getProperty("dsl").toString();
                        presetItems.push_back(std::move(rp));
                    }
                }
            }
        }

        juce::MessageManager::callAsync([safeThis, gearItems = std::move(gearItems), customCats = std::move(customCats), presetItems = std::move(presetItems)]() {
            if (safeThis == nullptr) return;
            safeThis->gearCatalog = gearItems;
            safeThis->lowerDeck.setGearPool(gearItems, customCats);
            safeThis->presets = presetItems;
            if (!safeThis->busy.load())
                safeThis->refreshFromProcessor();
            // Default startup opens cleanly into the empty Init preset (0 blocks on stage)
            safeThis->processor.markInitRigBootstrapped();
        });
    });
}

// ---------------------------------------------------------------------------
// Preset Selector
// ---------------------------------------------------------------------------
void PedaLMEditor::loadPresetAt(int index) {
    if (index < 0 || index >= static_cast<int>(presets.size()))
        return;
    activePresetIdx = index;
    const auto& p = presets[(size_t)index];
    aiSessionStarted = false;
    firstTurnQuery.clear();
    makeToneBtn.setRegenerateMode(false);
    studioStage.clearConversation();
    currentPresetCategory = p.category;
    currentPresetName = p.name;
    hasUnsavedTone = false;
    presetSaveBtn.setActive(false);
    applyDslAsync(p.dsl, p.name, true);
    repaint();
}

void PedaLMEditor::stepPreset(int delta) {
    if (presets.empty()) {
        fetchGearPoolAndPresetsAsync();
        return;
    }
    const int n = static_cast<int>(presets.size());
    int next = (activePresetIdx < 0) ? 0 : (activePresetIdx + delta + n) % n;
    loadPresetAt(next);
}

void PedaLMEditor::showPresetMenu() {
    juce::PopupMenu menu;
    const bool isInitEmpty = (activePresetIdx < 0 && processor.getCurrentDsl().trim().isEmpty());
    menu.addItem(9002, "Init", true, isInitEmpty);
    if (!presets.empty())
        menu.addSeparator();
    for (int i = 0; i < static_cast<int>(presets.size()); ++i) {
        const auto& p = presets[(size_t)i];
        menu.addItem(i + 1, p.category + "  /  " + p.name, true, i == activePresetIdx);
    }
    menu.addSeparator();
    menu.addItem(9001, "Save Preset", processor.getCurrentDsl().isNotEmpty());

    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    menu.showMenuAsync(juce::PopupMenu::Options().withTargetScreenArea(
                           localAreaToGlobal(presetBoxRect.toNearestInt())),
                       [safeThis](int chosen) {
                           if (safeThis == nullptr || chosen == 0) return;
                           if (chosen == 9001) safeThis->setOmnibarMode(OmnibarMode::RenameSave);
                           else if (chosen == 9002) safeThis->requestInitReset();
                           else if (chosen >= 1) safeThis->requestLoadPresetAt(chosen - 1);
                       });
}

void PedaLMEditor::savePresetWithName(const juce::String& customName, std::function<void()> afterSaved) {
    const auto dsl = processor.getCurrentDsl().trim();
    const auto cleanName = customName.trim();
    if (dsl.isEmpty() || cleanName.isEmpty()) {
        if (afterSaved) afterSaved();
        return;
    }

    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("category", "User");
    req->setProperty("name", cleanName);
    req->setProperty("dsl", dsl);
    juce::var payload(req.release());
    const auto url = processor.getBackendUrl() + "/api/presets";

    currentPresetCategory = "User";
    currentPresetName = cleanName;
    hasUnsavedTone = false;
    presetSaveBtn.setActive(false);
    showToast("Saved", 120);
    repaint();

    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload, cb = std::move(afterSaved)]() mutable {
        if (procDown->load(std::memory_order_acquire))
            return;
        httpPostJson(url, payload, 8000);
        if (procDown->load(std::memory_order_acquire))
            return;
        juce::MessageManager::callAsync([safeThis, cb = std::move(cb)]() {
            if (safeThis == nullptr) return;
            safeThis->fetchGearPoolAndPresetsAsync();
            if (cb) cb();
        });
    });
}

// ---------------------------------------------------------------------------
// AI Streaming Orchestration (Prefix-Trie + Watchdog Auto-Retry + Multi-Turn Git)
// ---------------------------------------------------------------------------
void PedaLMEditor::submitBotFollowUp(const juce::String& followUpPrompt) {
    if (followUpPrompt.isEmpty() || busy.load())
        return;

    const auto& commits = studioStage.getCommits();
    const int headIdx = studioStage.getHeadCommitIndex();
    const juce::String liveDsl = studioStage.hasCustomEdges()
                                     ? processor.exportLiveSpDsl(studioStage.getGraphEdges()).trim()
                                     : processor.getCurrentDsl().trim();

    const bool hasHeadCommit = (headIdx >= 0 && headIdx < static_cast<int>(commits.size()));
    const bool manualDiverged = liveDsl.isNotEmpty()
        && (!hasHeadCommit || commits[(size_t)headIdx].dsl.trim() != liveDsl);

    juce::Array<juce::var> hist;
    // Only forward prior AI turns when the stage still matches the head commit;
    // whenever the user manually built or tweaked the rig (with or without prior chat),
    // inject the live SP-DSL directly as the single source of truth so AI edits the exact current chain.
    if (hasHeadCommit && !manualDiverged) {
        const int startIdx = std::max(0, headIdx - 2);
        for (int i = startIdx; i <= headIdx; ++i) {
            const auto& c = commits[(size_t)i];
            if (c.userPrompt.isNotEmpty() && c.assistantRaw.isNotEmpty()) {
                auto uObj = std::make_unique<juce::DynamicObject>();
                uObj->setProperty("role", "user");
                uObj->setProperty("content", c.userPrompt);
                hist.add(juce::var(uObj.release()));

                auto aObj = std::make_unique<juce::DynamicObject>();
                aObj->setProperty("role", "assistant");
                aObj->setProperty("content", c.assistantRaw);
                hist.add(juce::var(aObj.release()));
            }
        }
    }

    runStreamOrchestrateAsync(followUpPrompt, liveDsl.isNotEmpty(), hist, liveDsl);
}

void PedaLMEditor::revertToCommit(int commitIndex) {
    if (busy.load())
        return;
    const auto& commits = studioStage.getCommits();
    if (commitIndex < 0 || commitIndex >= static_cast<int>(commits.size()))
        return;

    const auto& c = commits[(size_t)commitIndex];
    studioStage.setHeadCommitIndex(commitIndex);

    const auto title = c.userPrompt.isNotEmpty() ? c.userPrompt.substring(0, 26)
                                                 : ("Tone " + juce::String(commitIndex + 1));
    currentPresetCategory = "AI";
    currentPresetName = title;
    hasUnsavedTone = true;
    presetSaveBtn.setActive(true);

    if (c.compiledGraph.isObject())
        processor.applyCompiledGraph(c.compiledGraph, c.dsl, c.thinkText);
    else if (c.dsl.isNotEmpty())
        applyDslAsync(c.dsl, title, false);
    repaint();
}

void PedaLMEditor::stopActiveGeneration() {
    if (!busy.load())
        return;
    if (activeGenCancelFlag != nullptr)
        activeGenCancelFlag->store(true, std::memory_order_release);
    activeGenCancelFlag.reset();
    pendingEarRefineSessionId.clear();
    if (earMatchModal != nullptr) {
        earMatchModal->cancelAllWork();
        if (earMatchModal->getStage() == EarMatchModal::Stage::Listening || earMatchModal->getStage() == EarMatchModal::Stage::LiveRefine)
            earMatchModal->releaseEarVramAsync();
    }
    earMatchBtn.setActive(false);

    // Immediately abort the in-flight llama-server stream (even mid-prefill!)
    const auto url = processor.getBackendUrl();
    processor.runBackgroundTask([url]() {
        PedaLMProcessor::cancelStreamAt(url);
    });

    choreoQueue.clear();
    choreoCooldown = 0;
    lowerDeck.aiClearPoolFocus();
    studioStage.stopAiTurn();
    // Keep the previously loaded audio rig intact on stage
    syncStageFromBlocks(true);

    busy.store(false);
    makeToneBtn.setEnabled(true);
    makeToneBtn.setThinking(false);
    showToast("Stopped", 130);
    repaint();
}

void PedaLMEditor::runStreamOrchestrateAsync(const juce::String& prompt,
                                             bool isFollowUp,
                                             const juce::Array<juce::var>& history,
                                             const juce::String& currentDslOverride,
                                             bool isRegenerate) {
    if (prompt.isEmpty() || busy.exchange(true))
        return;

    auto cancelFlag = std::make_shared<std::atomic<bool>>(false);
    activeGenCancelFlag = cancelFlag;

    if (processor.getCurrentDsl().isNotEmpty())
        pushUndoState(processor.getCurrentDsl());

    // Lock Top Omnibar to Rename-Only mode after Turn 1 & switch Generate -> Regenerate!
    if (!aiSessionStarted) {
        aiSessionStarted = true;
        firstTurnQuery = prompt;
    }

    makeToneBtn.setRegenerateMode(true);
    makeToneBtn.setEnabled(true); // Remains clickable as "Stop" while generating!
    makeToneBtn.setPromptCue(false, 0.0f);
    makeToneBtn.setThinking(true);
    currentPresetCategory = "AI";
    currentPresetName = firstTurnQuery.isNotEmpty() ? firstTurnQuery : prompt;
    hasUnsavedTone = false;
    presetSaveBtn.setActive(false);

    choreoQueue.clear();
    choreoCooldown = 0;
    const auto existingBlocks = processor.getActiveBlocksSnapshot();
    const bool useDiffAnim = isFollowUp && !isRegenerate && !existingBlocks.empty();
    currentStreamIsDiffEdit = useDiffAnim;
    if (useDiffAnim) {
        prevBlocksBeforeTurn = existingBlocks;
        streamingShadowBlocks = existingBlocks;
    } else {
        prevBlocksBeforeTurn.clear();
        streamingShadowBlocks.clear();
        studioStage.setBlocks({}, false);
        studioStage.setSelectedBlock(-1);
        lowerDeck.showGearPool();
    }
    studioStage.beginAiTurn(prompt, isRegenerate);
    repaint();

    const juce::String poolMode{ "default" };
    const float reqTemp = activeTemperature;
    const auto url = processor.getBackendUrl();
    const auto dllPath = processor.getEngineDllPath();
    const auto resDir = processor.getResourcesDirPath();
    const auto dslToSend = isRegenerate
                               ? juce::String()
                               : (currentDslOverride.isNotEmpty()
                                      ? currentDslOverride
                                      : (isFollowUp ? processor.getCurrentDsl() : juce::String()));
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto alive = editorAlive;
    auto procDown = processor.getShutdownFlag();

    processor.runBackgroundTask([safeThis, alive, procDown, cancelFlag, url, dllPath, resDir, prompt, poolMode, dslToSend, history, reqTemp, isRegenerate, useDiffAnim]() {
        auto keepGoing = [&]() {
            return alive->load(std::memory_order_acquire)
                && !procDown->load(std::memory_order_acquire)
                && !cancelFlag->load(std::memory_order_acquire);
        };
        if (!keepGoing())
            return;
        if (!PedaLMProcessor::queryBackendHealthAt(url).modelReady) {
            juce::String launchMsg;
            PedaLMProcessor::startNativeEngineAt(dllPath, resDir, launchMsg);
            for (int i = 0; i < 200; ++i) {
                if (!keepGoing())
                    return;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                if ((i % 3) == 2 && PedaLMProcessor::queryBackendHealthAt(url).modelReady) break;
            }
        }
        if (!keepGoing())
            return;

        bool sawDone = false;
        const bool okStream = PedaLMProcessor::orchestrateStreamAt(
            url, prompt, poolMode, dslToSend,
            [safeThis, alive, procDown, cancelFlag, &sawDone, useDiffAnim](const juce::var& ev) -> bool {
                if (!alive->load(std::memory_order_acquire)
                    || procDown->load(std::memory_order_acquire)
                    || cancelFlag->load(std::memory_order_acquire))
                    return false;
                auto* obj = ev.getDynamicObject();
                if (obj == nullptr) return true;
                const auto typ = obj->getProperty("type").toString();

                if (typ == "retry_notice") {
                    juce::MessageManager::callAsync([safeThis, cancelFlag, useDiffAnim]() {
                        if (safeThis == nullptr || cancelFlag->load(std::memory_order_acquire)) return;
                        safeThis->choreoQueue.clear();
                        if (!useDiffAnim)
                            safeThis->streamingShadowBlocks.clear();
                        safeThis->studioStage.appendSystemNotice("Retrying...");
                        safeThis->showToast("Retrying...", 140);
                    });
                } else if (typ == "think_delta") {
                    const auto txt = obj->getProperty("text").toString();
                    juce::MessageManager::callAsync([safeThis, cancelFlag, txt]() {
                        if (safeThis != nullptr && !cancelFlag->load(std::memory_order_acquire))
                            safeThis->studioStage.appendThinkDelta(txt);
                    });
                } else if (typ == "dsl_start") {
                    if (!useDiffAnim) {
                        ChoreoStep st;
                        st.kind = ChoreoStep::Kind::ResetStageForDsl;
                        juce::MessageManager::callAsync([safeThis, cancelFlag, st = std::move(st)]() mutable {
                            if (safeThis != nullptr && !cancelFlag->load(std::memory_order_acquire))
                                safeThis->choreoQueue.push_back(std::move(st));
                        });
                    }
                } else if (typ == "block_spawn") {
                    if (!useDiffAnim) {
                        ChoreoStep st;
                        st.kind = ChoreoStep::Kind::FocusAndSpawn;
                        st.blockIndex = static_cast<int>(obj->getProperty("block_index"));
                        st.pluginName = obj->getProperty("plugin").toString();
                        st.slot = obj->getProperty("slot").toString();
                        st.rawNodeVar = obj->getProperty("node");
                        st.blockInfo = parseNodeVarToBlockInfo(st.rawNodeVar);
                        st.blockInfo.colIndex = st.blockIndex;
                        juce::MessageManager::callAsync([safeThis, cancelFlag, st = std::move(st)]() mutable {
                            if (safeThis != nullptr && !cancelFlag->load(std::memory_order_acquire))
                                safeThis->choreoQueue.push_back(std::move(st));
                        });
                    }
                } else if (typ == "param_delta") {
                    if (!useDiffAnim) {
                        ChoreoStep st;
                        st.kind = ChoreoStep::Kind::TuneParam;
                        st.blockIndex = static_cast<int>(obj->getProperty("block_index"));
                        st.pluginName = obj->getProperty("plugin").toString();
                        st.paramSymbol = obj->getProperty("symbol").toString();
                        st.rawValue = static_cast<float>(obj->getProperty("raw_value"));
                        juce::MessageManager::callAsync([safeThis, cancelFlag, st = std::move(st)]() mutable {
                            if (safeThis != nullptr && !cancelFlag->load(std::memory_order_acquire))
                                safeThis->choreoQueue.push_back(std::move(st));
                        });
                    }
                } else if (typ == "done") {
                    sawDone = true;
                    ChoreoStep st;
                    st.kind = ChoreoStep::Kind::FinalizeGraph;
                    if (static_cast<bool>(obj->getProperty("ok"))) {
                        st.finalGraph = obj->getProperty("graph");
                        st.finalDsl = obj->getProperty("dsl").toString();
                        st.finalThink = obj->getProperty("think").toString();
                        st.finalRawText = obj->getProperty("raw_text").toString();
                        st.finalBlockNames = extractDisplayNamesFromGraph(st.finalGraph, st.finalDsl);
                        if (auto* m = obj->getProperty("metrics").getDynamicObject()) {
                            st.finalTtftMs = static_cast<float>(m->getProperty("ttft_ms"));
                            st.finalTokS = static_cast<float>(m->getProperty("tok_s"));
                        }
                    } else {
                        juce::MessageManager::callAsync([safeThis, cancelFlag]() {
                            if (safeThis != nullptr && !cancelFlag->load(std::memory_order_acquire))
                                safeThis->showToast("Generation failed", 180);
                        });
                    }
                    juce::MessageManager::callAsync([safeThis, cancelFlag, st = std::move(st), useDiffAnim]() mutable {
                        if (safeThis == nullptr || cancelFlag->load(std::memory_order_acquire)) return;
                        if (useDiffAnim && st.finalGraph.isObject())
                            safeThis->queueMultiTurnDiffChoreo(safeThis->prevBlocksBeforeTurn, st);
                        else
                            safeThis->choreoQueue.push_back(std::move(st));
                    });
                }
                return alive->load(std::memory_order_acquire)
                    && !procDown->load(std::memory_order_acquire)
                    && !cancelFlag->load(std::memory_order_acquire);
            },
            isRegenerate ? juce::Array<juce::var>() : history, reqTemp, isRegenerate);

        if ((!okStream || !sawDone) && keepGoing()) {
            juce::MessageManager::callAsync([safeThis, cancelFlag]() {
                if (safeThis == nullptr || cancelFlag->load(std::memory_order_acquire)) return;
                safeThis->activeGenCancelFlag.reset();
                safeThis->studioStage.abortAiTurn();
                safeThis->lowerDeck.aiClearPoolFocus();
                safeThis->busy.store(false);
                safeThis->makeToneBtn.setEnabled(true);
                safeThis->makeToneBtn.setThinking(false);
                safeThis->repaint();
            });
        }
    });
}

// ---------------------------------------------------------------------------
// Manual Gear Spawning, Block Removal, Undo/Redo & Quick Snaps
// ---------------------------------------------------------------------------
void PedaLMEditor::spawnGearManually(const juce::String& pluginName) {
    if (pluginName.isEmpty() || busy.load())
        return;

    const auto curDsl = processor.getCurrentDsl().trim();
    const auto newDsl = curDsl.isEmpty() ? (pluginName + "()") : (curDsl + "\n" + pluginName + "()");

    GearPoolItem matched;
    for (const auto& g : gearCatalog) {
        if (g.name.equalsIgnoreCase(pluginName)) { matched = g; break; }
    }
    StageBlockVisual sv;
    sv.visual.name = pluginName;
    sv.visual.displayName = matched.label().isNotEmpty() ? matched.label() : pluginName;
    sv.visual.slot = matched.slot.isNotEmpty() ? matched.slot : "drive";
    sv.visual.format = matched.kind;
    sv.visual.imagePath = matched.imagePath;
    studioStage.appendAnimatedBlock(std::move(sv));

    hasUnsavedTone = true;
    presetSaveBtn.setActive(true);
    applyDslAsync(newDsl, {}, true);
}

void PedaLMEditor::spawnGearFromDrop(const GearPoolItem& item, const StudioStageComponent::ExternalDropTarget& drop) {
    if (item.name.isEmpty() || busy.load() || !drop.overStage)
        return;

    const auto curDsl = processor.getCurrentDsl().trim();
    const auto dslCall = item.name + "()";

    StageBlockVisual sv;
    sv.visual.name = item.name;
    sv.visual.displayName = item.label();
    sv.visual.slot = item.slot.isNotEmpty() ? item.slot : "drive";
    sv.visual.format = item.kind;
    sv.visual.imagePath = item.imagePath;

    const int oldCount = studioStage.getBlockCount();
    const bool isSimpleSerial = !studioStage.hasCustomEdges()
                             && !studioStage.hasAnyCustomBlockPos()
                             && !curDsl.containsIgnoreCase("split");

    // Case 1: Dropped onto a wire in a clean serial chain -> splice directly in-order!
    if (drop.snapToWire && isSimpleSerial) {
        int insertIdx = 0;
        if (oldCount == 0 || drop.wireSrcNode == -1)
            insertIdx = 0;
        else if (drop.wireSrcNode >= 0)
            insertIdx = juce::jlimit(0, oldCount, drop.wireSrcNode + 1);
        else
            insertIdx = oldCount;

        const auto newDsl = insertBlockLineInDsl(curDsl, insertIdx, dslCall);
        studioStage.insertAnimatedBlock(insertIdx, std::move(sv));
        studioStage.grabKeyboardFocus();
        hasUnsavedTone = true;
        presetSaveBtn.setActive(true);
        showToast("Inserted " + item.label(), 120);
        applyDslAsync(newDsl, {}, true);
        return;
    }

    // Case 2: Dropped onto a wire inside a custom Blueprint DAG, OR free-dropped anywhere on open canvas!
    const int newIdx = oldCount;
    std::vector<std::pair<int, int>> nextEdges = studioStage.getGraphEdges();
    if (drop.snapToWire) {
        if (drop.wireEdgeIndex >= 0 && drop.wireEdgeIndex < static_cast<int>(nextEdges.size()))
            nextEdges.erase(nextEdges.begin() + drop.wireEdgeIndex);
        nextEdges.emplace_back(drop.wireSrcNode, newIdx);
        nextEdges.emplace_back(newIdx, drop.wireDstNode);
    }
    // Else (!drop.snapToWire): keep nextEdges intact so the new block spawns standalone (unwired) at exact drop coords!

    const auto newDsl = curDsl.isEmpty() ? dslCall : (curDsl + "\n" + dslCall);
    studioStage.spawnBlockAtWorldPos(std::move(sv), drop.worldPos, nextEdges);
    hasUnsavedTone = true;
    presetSaveBtn.setActive(true);
    showToast(drop.snapToWire ? ("Inserted " + item.label()) : ("Placed " + item.label()), 130);
    applyDslAsync(newDsl, {}, true, true, std::move(nextEdges));
}

void PedaLMEditor::removeBlockAt(int blockIndex) {
    const auto curDsl = processor.getCurrentDsl().trim();
    if (curDsl.isEmpty()) return;

    juce::String removedLabel;
    const auto snap = processor.getActiveBlocksSnapshot();
    if (blockIndex >= 0 && blockIndex < static_cast<int>(snap.size()))
        removedLabel = snap[(size_t)blockIndex].getDisplayTitle();

    pushUndoState(curDsl);
    const auto nextDsl = removeBlockLineFromDsl(curDsl, blockIndex);
    const bool preserveDag = studioStage.hasCustomEdges() || studioStage.hasAnyCustomBlockPos();

    studioStage.setSelectedBlock(-1);
    lowerDeck.showGearPool();

    if (nextDsl.isEmpty()) {
        processor.clearChain();
        if (removedLabel.isNotEmpty())
            showToast("Removed " + removedLabel, 110);
        return;
    }

    hasUnsavedTone = true;
    presetSaveBtn.setActive(true);
    if (removedLabel.isNotEmpty())
        showToast("Removed " + removedLabel, 110);

    if (preserveDag) {
        auto remappedEdges = studioStage.removeBlockPreservingDag(blockIndex);
        applyDslAsync(nextDsl, {}, false, true, std::move(remappedEdges));
    } else {
        studioStage.removeAnimatedBlock(blockIndex);
        applyDslAsync(nextDsl, {}, false);
    }
}

void PedaLMEditor::applyDslAsync(const juce::String& dsl,
                                 const juce::String& titleOverride,
                                 bool pushUndo,
                                 bool applyCustomEdges,
                                 std::vector<std::pair<int, int>> customEdges) {
    if (dsl.trim().isEmpty()) return;
    if (pushUndo && processor.getCurrentDsl().isNotEmpty())
        pushUndoState(processor.getCurrentDsl());

    const auto url = processor.getBackendUrl();
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, dsl, titleOverride, applyCustomEdges, customEdges = std::move(customEdges)]() mutable {
        if (procDown->load(std::memory_order_acquire))
            return;
        auto out = PedaLMProcessor::compileDslAt(url, dsl);
        if (procDown->load(std::memory_order_acquire))
            return;
        juce::MessageManager::callAsync([safeThis, out, titleOverride, applyCustomEdges, customEdges = std::move(customEdges)]() {
            if (safeThis == nullptr || !out.ok) return;
            if (titleOverride.isNotEmpty())
                safeThis->currentPresetName = titleOverride;
            safeThis->processor.applyCompiledGraph(out.graphVar, out.dsl, safeThis->processor.getLastThink());
            if (applyCustomEdges)
                safeThis->processor.applyCustomDagEdges(customEdges);
        });
    });
}

void PedaLMEditor::pushUndoState(const juce::String& dsl) {
    if (dsl.trim().isEmpty()) return;
    if (!undoStack.empty() && undoStack.back() == dsl) return;
    undoStack.push_back(dsl);
    if (undoStack.size() > 24)
        undoStack.erase(undoStack.begin());
    redoStack.clear();
    undoBtn.setEnabled(true);
    redoBtn.setEnabled(false);
}

void PedaLMEditor::performUndo() {
    if (undoStack.empty()) return;
    const auto prev = undoStack.back();
    undoStack.pop_back();
    if (processor.getCurrentDsl().isNotEmpty())
        redoStack.push_back(processor.getCurrentDsl());
    applyDslAsync(prev, {}, false);
}

void PedaLMEditor::performRedo() {
    if (redoStack.empty()) return;
    const auto next = redoStack.back();
    redoStack.pop_back();
    if (processor.getCurrentDsl().isNotEmpty())
        undoStack.push_back(processor.getCurrentDsl());
    applyDslAsync(next, {}, false);
}

void PedaLMEditor::recallOrStoreSnap(int slotIdx, bool storeMode) {
    if (slotIdx < 0 || slotIdx >= 8) return;
    if (storeMode) {
        const auto cur = processor.getCurrentDsl().trim();
        if (cur.isEmpty()) return;
        snapDsls[slotIdx] = cur;
        activeSnapIdx = slotIdx;
    } else if (snapDsls[slotIdx].isNotEmpty()) {
        activeSnapIdx = slotIdx;
        applyDslAsync(snapDsls[slotIdx], "Snap " + juce::String(slotIdx + 1), true);
    }
    for (size_t i = 0; i < snapButtons.size(); ++i)
        snapButtons[i]->setState(static_cast<int>(i) == activeSnapIdx, snapDsls[i].isNotEmpty());
}

// ---------------------------------------------------------------------------
// Utility Popups: Embedded "Gear Settings" Modal, Settings Popover, About Modal
// ---------------------------------------------------------------------------
void PedaLMEditor::toggleEarMatchModal(bool show, bool resetFresh) {
    earMatchModalOpen = show;
    if (show) {
        toggleSettingsPopover(false);
        toggleAboutModal(false);
        toggleAddGearModal(false);
        toggleDslPopover(false);
        if (guardModalOpen) closeGuardModal();
        if (kvWarmupModalOpen) {
            kvWarmupModalOpen = false;
            kvWarmupModalBox.setVisible(false);
        }
        if (omnibarMode != OmnibarMode::Preset)
            setOmnibarMode(OmnibarMode::Preset);
        if (resetFresh && earMatchModal != nullptr)
            earMatchModal->openFresh();
    }
    earMatchScrim.setVisible(show);
    if (earMatchModal != nullptr) {
        earMatchModal->setVisible(show);
        if (show) {
            earMatchScrim.toFront(false);
            earMatchModal->toFront(true);
            earMatchModal->repaint();
        }
    }
    earMatchBtn.setActive(show);
    repaint();
}

void PedaLMEditor::handleEarInitCompleted(const EarInitResult& res) {
    auto cancelFlag = activeGenCancelFlag;
    if (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire))
        return;

    if (res.think.isNotEmpty())
        studioStage.appendThinkDelta(res.think);

    const auto url = processor.getBackendUrl();
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto alive = editorAlive;
    auto procDown = processor.getShutdownFlag();

    // Compile the Ear model's SP-DSL via the native C++ PedaLM engine, then drive the EXACT same
    // simulated-user choreography (`ResetStageForDsl -> FocusAndSpawn -> TuneParam -> FinalizeGraph`)!
    processor.runBackgroundTask([safeThis, alive, procDown, cancelFlag, url, res]() {
        if (!alive->load(std::memory_order_acquire)
            || procDown->load(std::memory_order_acquire)
            || (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)))
            return;

        auto compiled = PedaLMProcessor::compileDslAt(url, res.dsl);
        if (!alive->load(std::memory_order_acquire)
            || procDown->load(std::memory_order_acquire)
            || (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)))
            return;

        juce::MessageManager::callAsync([safeThis, cancelFlag, res, compiled]() {
            if (safeThis == nullptr || (cancelFlag != nullptr && cancelFlag->load(std::memory_order_acquire)))
                return;

            if (!compiled.ok || !compiled.graphVar.isObject()) {
                safeThis->busy.store(false);
                safeThis->activeGenCancelFlag.reset();
                safeThis->studioStage.abortAiTurn();
                safeThis->makeToneBtn.setThinking(false);
                safeThis->earMatchBtn.setActive(false);
                safeThis->showToast("Failed to compile matched chain: " + compiled.error, 200);
                safeThis->repaint();
                return;
            }

            // Enqueue exact simulated-user click/spawn/knob choreography matching text Generate!
            {
                ChoreoStep rst;
                rst.kind = ChoreoStep::Kind::ResetStageForDsl;
                safeThis->choreoQueue.push_back(std::move(rst));
            }

            std::vector<std::pair<ActiveBlockInfo, juce::var>> flatNodes;
            int colCursor = 0;
            if (auto* go = compiled.graphVar.getDynamicObject())
                flattenGraphFxNodes(go->getProperty("items"), flatNodes, colCursor);

            for (int bi = 0; bi < static_cast<int>(flatNodes.size()); ++bi) {
                const auto& blk = flatNodes[(size_t)bi].first;
                ChoreoStep sp;
                sp.kind = ChoreoStep::Kind::FocusAndSpawn;
                sp.blockIndex = bi;
                sp.pluginName = blk.pluginName;
                sp.slot = blk.slot;
                sp.blockInfo = blk;
                sp.blockInfo.colIndex = bi;
                sp.rawNodeVar = flatNodes[(size_t)bi].second;
                safeThis->choreoQueue.push_back(std::move(sp));

                for (const auto& p : blk.params) {
                    if (p.tuned) {
                        ChoreoStep tp;
                        tp.kind = ChoreoStep::Kind::TuneParam;
                        tp.blockIndex = bi;
                        tp.pluginName = blk.pluginName;
                        tp.paramSymbol = p.symbol;
                        tp.rawValue = p.rawValue;
                        safeThis->choreoQueue.push_back(std::move(tp));
                    }
                }
            }

            ChoreoStep doneStep;
            doneStep.kind = ChoreoStep::Kind::FinalizeGraph;
            doneStep.finalGraph = compiled.graphVar;
            doneStep.finalDsl = compiled.dsl.isNotEmpty() ? compiled.dsl : res.dsl;
            doneStep.finalThink = res.think;
            doneStep.finalRawText = res.rawText;
            doneStep.finalBlockNames = extractDisplayNamesFromGraph(compiled.graphVar, doneStep.finalDsl);
            safeThis->choreoQueue.push_back(std::move(doneStep));

            // Arm continuation into Live User-Playing Refinement immediately after choreo finishes!
            safeThis->pendingEarRefineSessionId = res.sessionId;
            safeThis->pendingEarRefineLabel = res.sourceLabel;
            safeThis->pendingEarRefineInitSim = res.initSimEst;
        });
    });
}

void PedaLMEditor::applyLiveEarRefineParams(const juce::String& newDsl, const juce::var& changedParams) {
    // Apply refined continuous knob values smoothly & glitch-free onto the live running audio rig!
    auto blocks = processor.getActiveBlocksSnapshot();
    bool appliedAny = false;
    if (auto* arr = changedParams.getArray()) {
        for (const auto& pv : *arr) {
            auto* po = pv.getDynamicObject();
            if (po == nullptr) continue;
            const int bi = static_cast<int>(po->getProperty("block_index"));
            const auto sym = po->getProperty("symbol").toString();
            const float rawVal = juce::jlimit(0.0f, 1.0f, static_cast<float>(po->getProperty("raw_value")));
            if (bi < 0 || bi >= static_cast<int>(blocks.size()))
                continue;
            const auto& blk = blocks[(size_t)bi];
            for (int pi = 0; pi < static_cast<int>(blk.params.size()); ++pi) {
                if (blk.params[(size_t)pi].symbol.equalsIgnoreCase(sym)) {
                    processor.setBlockParamRaw(bi, pi, rawVal);
                    studioStage.updateBlockKnobRaw(bi, pi, rawVal, true);
                    appliedAny = true;
                    break;
                }
            }
        }
    }
    if (!appliedAny && newDsl.isNotEmpty() && newDsl.trim() != processor.getCurrentDsl().trim()) {
        applyDslAsync(newDsl, {}, false);
    } else if (appliedAny) {
        dslEditor.setText(newDsl.isNotEmpty() ? newDsl : processor.getCurrentDsl(), false);
        hasUnsavedTone = true;
        presetSaveBtn.setActive(true);
        repaint();
    }
}

void PedaLMEditor::toggleAddGearModal(bool show, int initialTab) {
    addGearModalOpen = show;
    if (show) {
        toggleEarMatchModal(false, false);
        toggleSettingsPopover(false);
        toggleAboutModal(false);
        toggleDslPopover(false);
        if (guardModalOpen) closeGuardModal();
        if (kvWarmupModalOpen) {
            kvWarmupModalOpen = false;
            kvWarmupModalBox.setVisible(false);
        }
        if (omnibarMode != OmnibarMode::Preset)
            setOmnibarMode(OmnibarMode::Preset);
        processor.startLocalBackend();
    }
    addGearScrim.setVisible(show);
    if (addGearModal != nullptr) {
        addGearModal->setVisible(show);
        if (show) {
            addGearModal->setActiveTab(initialTab);
            addGearScrim.toFront(false);
            addGearModal->toFront(true);
            addGearModal->refreshAll();
            addGearModal->repaint();
        }
    }
    repaint();
}

void PedaLMEditor::toggleSettingsPopover(bool show) {
    settingsPopoverOpen = show;
    if (show) {
        toggleEarMatchModal(false, false);
        toggleAboutModal(false);
        toggleAddGearModal(false);
        toggleDslPopover(false);
        if (guardModalOpen) closeGuardModal();
        if (kvWarmupModalOpen) {
            kvWarmupModalOpen = false;
            kvWarmupModalBox.setVisible(false);
        }
        if (omnibarMode != OmnibarMode::Preset)
            setOmnibarMode(OmnibarMode::Preset);
        devGpuBtn.setSelected(activeComputeDevice == "gpu");
        devCpuBtn.setSelected(activeComputeDevice == "cpu");
        refreshKvBtn.setSelected(kvCacheNeedsRefresh);
        tempSlider.setValue(activeTemperature, juce::dontSendNotification);
    }
    settingsPopoverBox.setVisible(show);
    if (show) {
        settingsPopoverBox.toFront(true);
        settingsPopoverBox.repaint();
    }
}

void PedaLMEditor::toggleAboutModal(bool show) {
    aboutModalOpen = show;
    if (show) {
        toggleEarMatchModal(false, false);
        toggleSettingsPopover(false);
        toggleAddGearModal(false);
        toggleDslPopover(false);
        if (guardModalOpen) closeGuardModal();
        if (kvWarmupModalOpen) {
            kvWarmupModalOpen = false;
            kvWarmupModalBox.setVisible(false);
        }
    }
    aboutModalBox.setVisible(show);
    if (show) {
        aboutModalBox.toFront(true);
        aboutModalBox.repaint();
    }
}

void PedaLMEditor::switchComputeDeviceAsync(const juce::String& device) {
    if (busy.exchange(true))
        return;
    settingsBtn.setShowStatusDot(true, art::colAmber());
    showToast("Switching to " + device.toUpperCase() + "...", 240);
    const auto url = processor.getBackendUrl();
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, device]() {
        if (procDown->load(std::memory_order_acquire)) return;
        juce::String devStatus;
        const bool ok = PedaLMProcessor::setComputeDeviceAt(url, device, devStatus);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, device, ok, devStatus]() {
            if (safeThis == nullptr) return;
            safeThis->busy.store(false);
            if (ok) {
                safeThis->activeComputeDevice = device;
                if (devStatus.isNotEmpty())
                    safeThis->activeDeviceLabel = devStatus;
                safeThis->backendReady = true;
                safeThis->devGpuBtn.setSelected(device == "gpu");
                safeThis->devCpuBtn.setSelected(device == "cpu");
                safeThis->showToast("Using " + device.toUpperCase(), 140);
            } else {
                safeThis->showToast(devStatus.isNotEmpty() ? devStatus : juce::String("Switch failed"), 200);
            }
            safeThis->settingsBtn.setShowStatusDot(true, ok ? art::colOkGreen() : juce::Colour(0xffef4444));
            safeThis->pollHealthAsync();
        });
    });
}

void PedaLMEditor::updateTemperatureAsync(float temp) {
    activeTemperature = juce::jlimit(0.0f, 1.0f, temp);
    const auto url = processor.getBackendUrl();
    const float t = activeTemperature;
    processor.runBackgroundTask([url, t]() {
        PedaLMProcessor::setTemperatureAt(url, t);
    });
}

void PedaLMEditor::refreshKvCacheAsync(const juce::String& reasonMsg, bool showFirstLaunchModal) {
    if (busy.exchange(true))
        return;
    if (showFirstLaunchModal) {
        kvWarmupModalOpen = true;
        kvWarmupInProgress = true;
        kvWarmupProgressPct = 0;
        kvWarmupPhase = 0.0f;
        kvWarmupAutoCloseTicks = 0;
        kvWarmupDetail.clear();
        kvWarmupDismissBtn.title = "Hide";
        kvWarmupModalBox.setVisible(true);
        kvWarmupModalBox.toFront(true);
        kvWarmupModalBox.repaint();
    } else {
        showToast(reasonMsg, 600);
    }
    const juce::String pm{ "default" };
    const auto url = processor.getBackendUrl();
    auto safeThis = juce::Component::SafePointer<PedaLMEditor>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, pm, showFirstLaunchModal]() {
        if (procDown->load(std::memory_order_acquire)) return;
        juce::String summary;
        const bool ok = PedaLMProcessor::refreshKvCacheAt(url, pm, summary);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, ok, summary, showFirstLaunchModal]() {
            if (safeThis == nullptr) return;
            safeThis->busy.store(false);
            if (ok) {
                safeThis->kvCacheNeedsRefresh = false;
                safeThis->kvCacheNeedsFirstBuild = false;
                safeThis->kvWarmupProgressPct = 100;
                if (showFirstLaunchModal && safeThis->kvWarmupModalOpen) {
                    safeThis->kvWarmupInProgress = false;
                    safeThis->kvWarmupDetail = summary;
                    safeThis->kvWarmupDismissBtn.title = "Done";
                    safeThis->kvWarmupAutoCloseTicks = 110;
                    safeThis->kvWarmupModalBox.repaint();
                } else {
                    safeThis->showToast("Cache ready", 160);
                }
            } else {
                if (showFirstLaunchModal && safeThis->kvWarmupModalOpen) {
                    safeThis->kvWarmupModalOpen = false;
                    safeThis->kvWarmupInProgress = false;
                    safeThis->kvWarmupModalBox.setVisible(false);
                }
                safeThis->showToast("Update failed", 180);
            }
            safeThis->pollHealthAsync();
        });
    });
}

void PedaLMEditor::showToast(const juce::String& msg, int durationTicks) {
    toastText = msg;
    toastTicksLeft = durationTicks;
    repaint();
}

void PedaLMEditor::toggleDslPopover(bool show) {
    dslPopoverOpen = show;
    if (show) {
        toggleEarMatchModal(false, false);
        toggleSettingsPopover(false);
        toggleAboutModal(false);
        toggleAddGearModal(false);
        if (omnibarMode != OmnibarMode::Preset)
            setOmnibarMode(OmnibarMode::Preset);
        dslEditor.setText(processor.getCurrentDsl(), false);
    }
    dslPopoverBox.setVisible(show);
    if (show) {
        dslPopoverBox.toFront(true);
        dslEditor.grabKeyboardFocus();
    }
    repaint();
}

} // namespace pedalm
