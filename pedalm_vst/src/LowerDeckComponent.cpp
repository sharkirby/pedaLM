#include "LowerDeckComponent.h"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace pedalm {

namespace {

struct CategoryDef {
    const char* key;
    const char* label;
};

static const CategoryDef kCategories[] = {
    { "all",       "ALL" },
    { "amp",       "AMP" },
    { "cab",       "CAB" },
    { "drive",     "DRIVE" },
    { "comp",      "COMP" },
    { "gate",      "GATE" },
    { "eq_filter", "EQ" },
    { "mod_pitch", "MOD" },
    { "delay",     "DELAY" },
    { "reverb",    "REVERB" },
};

static const CategoryDef kSources[] = {
    { "all",  "ALL" },
    { "lv2",  "LV2" },
    { "aida", "AIDA" },
    { "nam",  "NAM" },
    { "vst",  "VST" },
};

static juce::String inferGearSource(const GearPoolItem& g) {
    if (g.source.isNotEmpty())
        return g.source.toLowerCase();
    if (g.kind == "user_vst3_slice" || g.kind == "ndsp" || g.kind.containsIgnoreCase("vst"))
        return "vst";
    if (g.name.startsWithIgnoreCase("Aida") || g.hardwareModel.containsIgnoreCase("AIDA-X"))
        return "aida";
    if (g.name.startsWithIgnoreCase("Nam") || g.hardwareModel.containsIgnoreCase("NAM"))
        return "nam";
    return "lv2";
}

} // namespace

// ---------------------------------------------------------------------------
// GearGridCanvas: Multi-column realistic hardware thumbnail grid
// ---------------------------------------------------------------------------
class LowerDeckComponent::GearGridCanvas final : public juce::Component {
public:
    GearGridCanvas() {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
    }

    void setItems(const std::vector<GearPoolItem>& items, const juce::String& emptyMsg = {}) {
        entries = items;
        emptyHint = emptyMsg;
        hoveredIdx = -1;
        updateLayout(getWidth());
        repaint();
    }

    void setAiFocusedPlugin(const juce::String& name) {
        aiFocusPlugin = name;
        aiPulse = name.isNotEmpty() ? 1.0f : 0.0f;
        repaint();
    }

    void tickPulse() {
        if (aiPulse > 0.01f) {
            aiPulse = std::max(0.28f, aiPulse * 0.94f);
            repaint();
        }
    }

    int getTileYForPlugin(const juce::String& name) const {
        for (size_t i = 0; i < entries.size(); ++i) {
            if ((entries[i].name.equalsIgnoreCase(name) || entries[i].displayName.equalsIgnoreCase(name))
                && i < tileRects.size())
                return static_cast<int>(tileRects[i].getCentreY());
        }
        return -1;
    }

    void updateLayout(int availWidth) {
        const int w = std::max(360, availWidth);
        const int pad = 14;
        const int gap = 12;
        const int minTileW = 148;
        const int cols = std::max(3, (w - pad * 2 + gap) / (minTileW + gap));
        const float tileW = static_cast<float>(w - pad * 2 - (cols - 1) * gap) / static_cast<float>(cols);
        const float tileH = 130.0f;

        tileRects.clear();
        tileRects.reserve(entries.size());
        for (size_t i = 0; i < entries.size(); ++i) {
            const int c = static_cast<int>(i) % cols;
            const int r = static_cast<int>(i) / cols;
            const float x = pad + c * (tileW + gap);
            const float y = pad + r * (tileH + gap);
            tileRects.emplace_back(x, y, tileW, tileH);
        }
        const int totalRows = entries.empty() ? 1 : (static_cast<int>(entries.size()) + cols - 1) / cols;
        const int totalH = pad * 2 + totalRows * (static_cast<int>(tileH) + gap);
        setSize(w, std::max(210, totalH));
    }

    void paint(juce::Graphics& g) override {
        if (entries.empty()) {
            auto r = getLocalBounds().toFloat().withHeight(std::min(160.0f, static_cast<float>(getHeight())));
            g.setColour(juce::Colour(0xff5f687a));
            g.setFont(art::uiFont(11.8f, false, 0.02f));
            g.drawText(emptyHint.isNotEmpty() ? emptyHint : juce::String("No matching gears"),
                       r.toNearestInt(), juce::Justification::centred, true);
            return;
        }
        const auto clip = g.getClipBounds().toFloat();
        for (size_t i = 0; i < entries.size() && i < tileRects.size(); ++i) {
            const auto& r = tileRects[i];
            if (!r.intersects(clip))
                continue;

            const auto& it = entries[i];
            const bool isHov = (static_cast<int>(i) == hoveredIdx);
            const bool isAi = (aiFocusPlugin.isNotEmpty()
                               && (it.name.equalsIgnoreCase(aiFocusPlugin) || it.displayName.equalsIgnoreCase(aiFocusPlugin)));

            // Translucent NDSP glass tile
            const auto tileBg = isAi  ? juce::Colour(0x30e5a93b)
                              : isHov ? juce::Colour(0x20ffffff)
                                      : juce::Colour(0x10ffffff);
            g.setColour(tileBg);
            g.fillRoundedRectangle(r, 8.0f);

            // Crisp border (amber highlight during AI greedy selection)
            if (isAi) {
                g.setColour(art::colAmber().withAlpha(0.28f * aiPulse + 0.14f));
                g.drawRoundedRectangle(r.expanded(2.0f), 9.5f, 3.0f);
                g.setColour(art::colAmber());
                g.drawRoundedRectangle(r.reduced(0.5f), 8.0f, 1.8f);
            } else {
                g.setColour(isHov ? juce::Colour(0x44ffffff) : juce::Colour(0x16ffffff));
                g.drawRoundedRectangle(r.reduced(0.5f), 8.0f, 1.0f);
            }

            // Realistic mini hardware rendering centered inside tile
            auto innerTile = r.reduced(6.0f, 8.0f);
            auto lblZone = innerTile.removeFromBottom(22.0f);
            auto imgZone = innerTile.reduced(5.0f, 0.0f);
            imgZone.removeFromBottom(4.0f);

            HardwareVisualSpec vis;
            vis.name = it.name;
            vis.displayName = it.label();
            vis.slot = it.slot;
            vis.format = it.kind;
            vis.imagePath = it.imagePath;
            vis.aiFocused = false;
            art::drawHardwareUnit(g, imgZone, vis, false, false);

            // Clean original hardware prototype name ONLY (zero squishing!)
            g.setColour(isAi ? art::colAmber() : (isHov ? juce::Colours::white : juce::Colour(0xffcbd2de)));
            g.setFont(art::uiFont(11.3f, (isAi || isHov), 0.015f));
            g.drawText(it.label(), lblZone.toNearestInt(), juce::Justification::centred, true);
        }
    }

    void mouseMove(const juce::MouseEvent& e) override {
        int nh = -1;
        for (size_t i = 0; i < tileRects.size(); ++i) {
            if (tileRects[i].contains(e.position)) {
                nh = static_cast<int>(i);
                break;
            }
        }
        if (nh != hoveredIdx) {
            hoveredIdx = nh;
            repaint();
        }
    }

    void mouseExit(const juce::MouseEvent&) override {
        if (hoveredIdx != -1) {
            hoveredIdx = -1;
            repaint();
        }
    }

    void mouseDown(const juce::MouseEvent& e) override {
        pressedIdx = -1;
        isDraggingOut = false;
        for (size_t i = 0; i < tileRects.size(); ++i) {
            if (tileRects[i].contains(e.position)) {
                pressedIdx = static_cast<int>(i);
                pressLocalPos = e.position;
                aiFocusPlugin = entries[i].name;
                aiPulse = 1.0f;
                repaint();
                return;
            }
        }
    }

    void mouseDrag(const juce::MouseEvent& e) override {
        if (pressedIdx < 0 || pressedIdx >= static_cast<int>(entries.size()))
            return;
        if (!isDraggingOut && e.position.getDistanceFrom(pressLocalPos) >= 7.0f) {
            isDraggingOut = true;
            setMouseCursor(juce::MouseCursor::DraggingHandCursor);
            if (onTileDragStart)
                onTileDragStart(entries[(size_t)pressedIdx], this, e.position);
        }
        if (isDraggingOut && onTileDragMove)
            onTileDragMove(entries[(size_t)pressedIdx], this, e.position);
    }

    void mouseUp(const juce::MouseEvent& e) override {
        if (pressedIdx >= 0 && pressedIdx < static_cast<int>(entries.size())) {
            const auto item = entries[(size_t)pressedIdx];
            if (isDraggingOut) {
                if (onTileDragEnd)
                    onTileDragEnd(item, this, e.position);
            } else {
                if (onTileClicked)
                    onTileClicked(item.name);
            }
        }
        pressedIdx = -1;
        isDraggingOut = false;
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
    }

    std::function<void(const juce::String&)> onTileClicked;
    std::function<void(const GearPoolItem&, juce::Component*, juce::Point<float>)> onTileDragStart;
    std::function<void(const GearPoolItem&, juce::Component*, juce::Point<float>)> onTileDragMove;
    std::function<void(const GearPoolItem&, juce::Component*, juce::Point<float>)> onTileDragEnd;

private:
    std::vector<GearPoolItem> entries;
    std::vector<juce::Rectangle<float>> tileRects;
    int hoveredIdx = -1;
    int pressedIdx = -1;
    bool isDraggingOut = false;
    juce::Point<float> pressLocalPos;
    juce::String aiFocusPlugin;
    juce::String emptyHint;
    float aiPulse = 0.0f;
};

// ---------------------------------------------------------------------------
// HardwareDetailPane: Right-slid Large 3D Hardware Faceplate & Interactive Knobs
// ---------------------------------------------------------------------------
class LowerDeckComponent::HardwareDetailPane final : public juce::Component {
public:
    HardwareDetailPane() {
        backBtn.setBordered(true);
        backBtn.onClick = [this]() { if (onBack) onBack(); };
        addAndMakeVisible(backBtn);

        powerBtn.setBordered(true);
        powerBtn.onClick = [this]() {
            if (blockIdx >= 0) {
                currentInfo.bypassed = !currentInfo.bypassed;
                powerBtn.setActive(!currentInfo.bypassed);
                repaint();
                if (onBypassToggle) onBypassToggle(blockIdx, currentInfo.bypassed);
            }
        };
        addAndMakeVisible(powerBtn);

        guiBtn.setBordered(true);
        guiBtn.onClick = [this]() { if (blockIdx >= 0 && onOpenNativeGui) onOpenNativeGui(blockIdx); };
        addAndMakeVisible(guiBtn);

        removeBtn.setBordered(true);
        removeBtn.setAccentColour(juce::Colour(0xffef4444));
        removeBtn.onClick = [this]() { if (blockIdx >= 0 && onRemove) onRemove(blockIdx); };
        addAndMakeVisible(removeBtn);
    }

    void setBlock(int idx, const ActiveBlockInfo& info) {
        blockIdx = idx;
        currentInfo = info;
        powerBtn.setActive(!info.bypassed);
        guiBtn.setEnabled(info.loadOk);
        rebuildControls();
        resized();
        repaint();
    }

    void updateValues(const ActiveBlockInfo& info) {
        currentInfo = info;
        powerBtn.setActive(!info.bypassed);
        for (auto& kc : knobControls) {
            if (kc.paramIdx >= 0 && kc.paramIdx < static_cast<int>(info.params.size())) {
                const auto& p = info.params[(size_t)kc.paramIdx];
                if (kc.knob != nullptr && !kc.knob->isMouseButtonDown())
                    kc.knob->setValue(p.rawValue, juce::dontSendNotification);
                if (kc.toggle != nullptr)
                    kc.toggle->setToggleState(p.rawValue >= 0.5f, juce::dontSendNotification);
            }
        }
        repaint();
    }

    void animateKnobTo(int paramIdx, float targetRaw) {
        for (auto& kc : knobControls) {
            if (kc.paramIdx == paramIdx) {
                kc.hasTarget = true;
                kc.targetRaw = juce::jlimit(0.0f, 1.0f, targetRaw);
                kc.highlight = 1.0f;
            }
        }
    }

    bool tickAnimations() {
        bool any = false;
        for (auto& kc : knobControls) {
            if (kc.hasTarget) {
                if (kc.knob != nullptr) {
                    const float cur = static_cast<float>(kc.knob->getValue());
                    const float next = cur + (kc.targetRaw - cur) * 0.22f;
                    if (std::abs(next - kc.targetRaw) < 0.004f) {
                        kc.knob->setValue(kc.targetRaw, juce::dontSendNotification);
                        kc.hasTarget = false;
                    } else {
                        kc.knob->setValue(next, juce::dontSendNotification);
                    }
                    any = true;
                } else if (kc.toggle != nullptr) {
                    kc.toggle->setToggleState(kc.targetRaw >= 0.5f, juce::dontSendNotification);
                    kc.hasTarget = false;
                    any = true;
                }
            }
            if (kc.highlight > 0.01f) {
                kc.highlight *= 0.92f;
                if (kc.knob != nullptr)
                    kc.knob->setAiAnimatedHighlight(kc.highlight);
                any = true;
            }
        }
        return any;
    }

    void paint(juce::Graphics& g) override {
        auto b = getLocalBounds().toFloat();
        // Clean recessed frosted glass stage behind hardware body
        juce::ColourGradient bg(juce::Colour(0xff141820), b.getCentreX(), b.getY(),
                                juce::Colour(0xff0e1117), b.getCentreX(), b.getBottom(), false);
        g.setGradientFill(bg);
        g.fillRect(b);

        // Subtle radial spotlight behind the centered hardware body (like NDSP / BIAS FX Image 2)
        juce::ColourGradient spot(juce::Colour(0x18ffffff), b.getCentreX(), b.getCentreY(),
                                  juce::Colour(0x00ffffff), b.getCentreX(), b.getBottom(), true);
        g.setGradientFill(spot);
        g.fillRect(b);

        if (blockIdx < 0)
            return;

        // Top clean title (ONLY original hardware prototype name, zero clutter)
        auto hdr = b.reduced(18.0f, 10.0f).removeFromTop(32.0f);
        g.setColour(art::colTextPrimary());
        g.setFont(art::displayFont(15.2f, true, 0.05f));
        g.drawFittedText(currentInfo.getDisplayTitle(), hdr.reduced(48.0f, 0.0f).toNearestInt(),
                         juce::Justification::centredLeft, 1);

        // Large realistic 3D Hardware Chassis centered inside the panel
        if (!chassisRect.isEmpty()) {
            // Soft multi-pass ambient elevation shadow under the large hardware body
            g.setColour(juce::Colour(0x16000000));
            g.fillRoundedRectangle(chassisRect.translated(0.0f, 14.0f).expanded(10.0f, 7.0f), 18.0f);
            g.setColour(juce::Colour(0x24000000));
            g.fillRoundedRectangle(chassisRect.translated(0.0f, 9.0f).expanded(5.0f, 4.0f), 15.0f);
            g.setColour(juce::Colour(0x34000000));
            g.fillRoundedRectangle(chassisRect.translated(0.0f, 4.0f).expanded(1.5f, 1.5f), 13.0f);

            // If real MOD PNG exists, display it cleanly on a subtle lit studio showcase pad on the left + textured knob bay on right;
            // otherwise render our wide high-detail MOD-textured amp/pedal chassis spanning the entire knob bay!
            if (currentInfo.imagePath.isNotEmpty() && art::getCachedHardwareImage(currentInfo.imagePath).isValid()) {
                art::drawFrostedGlassPanel(g, chassisRect, 12.0f);
                const float leftW = std::min(250.0f, chassisRect.getWidth() * 0.28f);

                // Subtle cloned MOD brushed metal finish across the interactive knob bay
                const auto brushed = art::getModTexture("metal_brushed_dark.png");
                if (brushed.isValid()) {
                    auto rightBay = chassisRect.withTrimmedLeft(leftW).reduced(2.0f);
                    juce::Graphics::ScopedSaveState ssBay(g);
                    juce::Path bp;
                    bp.addRoundedRectangle(rightBay, 10.0f);
                    g.reduceClipRegion(bp);
                    g.setOpacity(0.16f);
                    g.drawImage(brushed, rightBay, juce::RectanglePlacement::stretchToFit);
                    g.setOpacity(1.0f);
                }

                auto showcaseBox = chassisRect.withWidth(leftW).reduced(11.0f);
                juce::ColourGradient padGrad(juce::Colour(0xfff1f4f8), showcaseBox.getX(), showcaseBox.getY(),
                                             juce::Colour(0xffdce2eb), showcaseBox.getX(), showcaseBox.getBottom(), false);
                g.setGradientFill(padGrad);
                g.fillRoundedRectangle(showcaseBox, 9.0f);
                auto leftPreview = showcaseBox.reduced(12.0f);
                HardwareVisualSpec vis;
                vis.name = currentInfo.pluginName;
                vis.displayName = currentInfo.getDisplayTitle();
                vis.slot = currentInfo.slot;
                vis.format = currentInfo.format;
                vis.imagePath = currentInfo.imagePath;
                vis.bypassed = currentInfo.bypassed;
                art::drawHardwareUnit(g, leftPreview, vis, true, true);
                g.setColour(art::colHairline());
                g.drawVerticalLine(static_cast<int>(chassisRect.getX() + leftW),
                                   chassisRect.getY() + 14.0f, chassisRect.getBottom() - 14.0f);
            } else {
                // Draw wide realistic 3D hardware chassis faceplate cloned from MOD Desktop materials!
                const bool isAmp = (currentInfo.slot == "amp" || currentInfo.slot == "cab" || currentInfo.slot == "eq_filter");
                const auto lowNm = (currentInfo.pluginName + " " + currentInfo.getDisplayTitle()).toLowerCase();
                const bool isTweedBrand = lowNm.contains("tweed") || lowNm.contains("champ") || lowNm.contains("blues deluxe");
                const bool isOrangeBrand = lowNm.contains("orange") || lowNm.contains("rockerverb");
                const bool isVoxBrand = lowNm.contains("vox") || lowNm.contains("ac30") || lowNm.contains("ac15") || lowNm.contains("matchless");
                const bool isMarshallBrand = lowNm.contains("marshall") || lowNm.contains("plexi") || lowNm.contains("jcm")
                                          || lowNm.contains("jvm") || lowNm.contains("jmp") || lowNm.contains("friedman");
                const bool isLightFace = isOrangeBrand || isTweedBrand || lowNm.contains("hiwatt")
                                      || lowNm.contains("fender") || lowNm.contains("twin") || lowNm.contains("princeton");

                // 1) Outer Cabinet Tolex / Stomp Chassis
                juce::Colour frameTop = isOrangeBrand ? juce::Colour(0xffc9561a)
                                      : isTweedBrand  ? juce::Colour(0xff9f7a44)
                                      : isVoxBrand    ? juce::Colour(0xff461c22)
                                      : isAmp         ? juce::Colour(0xff2a2520)
                                                      : juce::Colour(0xff232833);
                juce::Colour frameBot = frameTop.darker(0.55f);
                juce::ColourGradient frameGrad(frameTop, chassisRect.getX(), chassisRect.getY(),
                                               frameBot, chassisRect.getX(), chassisRect.getBottom(), false);
                g.setGradientFill(frameGrad);
                g.fillRoundedRectangle(chassisRect, 12.0f);

                {
                    const auto shellTex = art::getModTexture(isAmp ? "tolex_pebble.png" : "metal_brushed_dark.png");
                    if (shellTex.isValid()) {
                        juce::Graphics::ScopedSaveState ssFrame(g);
                        juce::Path fp;
                        fp.addRoundedRectangle(chassisRect, 12.0f);
                        g.reduceClipRegion(fp);
                        g.setOpacity(isAmp ? 0.36f : 0.28f);
                        g.drawImage(shellTex, chassisRect, juce::RectanglePlacement::stretchToFit);
                        g.setOpacity(1.0f);
                    }
                }

                // 2) Upper Authentic MOD Woven Grille Band (tweed / cab acoustic mesh) or brushed top strip
                auto inner = chassisRect.reduced(14.0f, 11.0f);
                auto headerBand = inner.removeFromTop(std::min(62.0f, inner.getHeight() * 0.27f));
                g.setColour(juce::Colour(0x66000000));
                g.fillRoundedRectangle(headerBand, 6.0f);
                {
                    const auto grilleTex = art::getModTexture(isTweedBrand ? "grille_tweed.png"
                                                                           : (isAmp ? "grille_cab_mesh.png" : "metal_brushed_dark.png"));
                    juce::Graphics::ScopedSaveState ssGrille(g);
                    juce::Path gp;
                    gp.addRoundedRectangle(headerBand, 6.0f);
                    g.reduceClipRegion(gp);
                    if (grilleTex.isValid()) {
                        g.setOpacity(isTweedBrand ? 0.78f : 0.70f);
                        g.drawImage(grilleTex, headerBand, juce::RectanglePlacement::stretchToFit);
                        g.setOpacity(1.0f);
                    }
                    // Subtle studio vignette behind embossed script badge
                    juce::ColourGradient vg(juce::Colour(0x780a0c10), headerBand.getCentreX(), headerBand.getCentreY(),
                                            juce::Colour(0x180a0c10), headerBand.getRight(), headerBand.getBottom(), true);
                    g.setGradientFill(vg);
                    g.fillRect(headerBand);
                }
                g.setColour(juce::Colour(0x30ffffff));
                g.drawRoundedRectangle(headerBand, 6.0f, 0.9f);

                // Embossed hardware model script centered on grille
                g.setColour(juce::Colour(0x99000000));
                g.setFont(art::displayFont(18.5f, true, 0.08f));
                g.drawFittedText(currentInfo.getDisplayTitle(), headerBand.translated(0.0f, 1.2f).reduced(14.0f, 2.0f).toNearestInt(),
                                 juce::Justification::centred, 1);
                g.setColour(currentInfo.bypassed ? juce::Colour(0xff848d9c)
                                                 : (isMarshallBrand ? juce::Colour(0xfff5d790) : juce::Colour(0xfff5f7fa)));
                g.drawFittedText(currentInfo.getDisplayTitle(), headerBand.reduced(14.0f, 2.0f).toNearestInt(),
                                 juce::Justification::centred, 1);

                // 3) Recessed Control Faceplate with cloned MOD brushed metal / brass / cream texture
                inner.removeFromTop(9.0f);
                juce::Colour plateTop = isMarshallBrand ? juce::Colour(0xff524020)
                                      : isVoxBrand      ? juce::Colour(0xff3c171a)
                                      : isLightFace     ? juce::Colour(0xff2c3039)
                                                        : juce::Colour(0xff1d212a);
                juce::Colour plateBot = plateTop.darker(0.42f);
                juce::ColourGradient plateGrad(plateTop, inner.getX(), inner.getY(),
                                               plateBot, inner.getX(), inner.getBottom(), false);
                g.setGradientFill(plateGrad);
                g.fillRoundedRectangle(inner, 8.0f);
                {
                    const auto plateTex = art::getModTexture("metal_brushed_dark.png");
                    if (plateTex.isValid()) {
                        juce::Graphics::ScopedSaveState ssPlate(g);
                        juce::Path pp;
                        pp.addRoundedRectangle(inner, 8.0f);
                        g.reduceClipRegion(pp);
                        g.setOpacity(0.28f);
                        g.drawImage(plateTex, inner, juce::RectanglePlacement::stretchToFit);
                        g.setOpacity(1.0f);
                    }
                }
                g.setColour(isMarshallBrand ? juce::Colour(0x44e5b85c) : juce::Colour(0x24ffffff));
                g.drawRoundedRectangle(inner, 8.0f, 1.0f);

                // Crisp outer chassis specular highlight
                g.setColour(juce::Colour(0x2effffff));
                g.drawRoundedRectangle(chassisRect.reduced(0.5f), 12.0f, 1.1f);
            }
        }
    }

    void resized() override {
        auto b = getLocalBounds().reduced(18, 10);
        auto top = b.removeFromTop(32);
        backBtn.setBounds(top.removeFromLeft(32));

        removeBtn.setBounds(top.removeFromRight(32));
        top.removeFromRight(6);
        guiBtn.setBounds(top.removeFromRight(32));
        top.removeFromRight(6);
        powerBtn.setBounds(top.removeFromRight(32));

        b.removeFromTop(8);
        const int maxW = std::min(1040, b.getWidth() - 16);
        const int maxH = std::min(294, b.getHeight() - 10);
        chassisRect = b.withSizeKeepingCentre(maxW, std::max(160, maxH)).toFloat();

        if (knobControls.empty())
            return;

        juce::Rectangle<float> ctrlArea;
        if (currentInfo.imagePath.isNotEmpty() && art::getCachedHardwareImage(currentInfo.imagePath).isValid()) {
            const float leftW = std::min(250.0f, chassisRect.getWidth() * 0.28f);
            ctrlArea = chassisRect.withTrimmedLeft(leftW).reduced(16.0f, 14.0f);
        } else {
            auto inner = chassisRect.reduced(14.0f, 11.0f);
            inner.removeFromTop(std::min(62.0f, inner.getHeight() * 0.27f) + 9.0f);
            ctrlArea = inner.reduced(16.0f, 10.0f);
        }

        const int n = static_cast<int>(knobControls.size());
        const int rows = (n > 6) ? 2 : 1;
        const int cols = (n + rows - 1) / rows;
        const float cw = ctrlArea.getWidth() / static_cast<float>(std::max(1, cols));
        const float ch = ctrlArea.getHeight() / static_cast<float>(rows);
        const float kw = std::min(cw - 8.0f, (rows == 1) ? 108.0f : 92.0f);
        const float kh = std::min(ch - 4.0f, (rows == 1) ? 128.0f : 100.0f);

        for (int i = 0; i < n; ++i) {
            const int r = i / cols;
            const int c = i % cols;
            const int rowItems = (r == rows - 1) ? (n - r * cols) : cols;
            const float rowStartX = ctrlArea.getX() + (ctrlArea.getWidth() - rowItems * cw) * 0.5f;
            const float cx = rowStartX + (c + 0.5f) * cw;
            const float cy = ctrlArea.getY() + (r + 0.5f) * ch;
            auto box = juce::Rectangle<float>(cx - kw * 0.5f, cy - kh * 0.5f, kw, kh).toNearestInt();
            if (knobControls[(size_t)i].knob != nullptr)
                knobControls[(size_t)i].knob->setBounds(box);
            else if (knobControls[(size_t)i].toggle != nullptr)
                knobControls[(size_t)i].toggle->setBounds(box);
        }
    }

    std::function<void()> onBack;
    std::function<void(int, int, float)> onKnobChanged;
    std::function<void(int, bool)> onBypassToggle;
    std::function<void(int)> onOpenNativeGui;
    std::function<void(int)> onRemove;

private:
    struct ControlEntry {
        int paramIdx = -1;
        std::unique_ptr<HardwareKnobSlider> knob;
        std::unique_ptr<HardwareToggleSwitch> toggle;
        bool hasTarget = false;
        float targetRaw = 0.0f;
        float highlight = 0.0f;
    };

    void rebuildControls() {
        knobControls.clear();
        std::vector<int> order;
        for (int i = 0; i < static_cast<int>(currentInfo.params.size()); ++i)
            if (currentInfo.params[(size_t)i].tuned) order.push_back(i);
        for (int i = 0; i < static_cast<int>(currentInfo.params.size()); ++i)
            if (!currentInfo.params[(size_t)i].tuned) order.push_back(i);

        const int maxShow = std::min(12, static_cast<int>(order.size()));
        const bool isAmpStyle = (currentInfo.slot == "amp");
        const auto kStyle = art::pickModKnobStyle(currentInfo.pluginName + " " + currentInfo.getDisplayTitle(), currentInfo.slot);

        for (int k = 0; k < maxShow; ++k) {
            const int pidx = order[(size_t)k];
            const auto& p = currentInfo.params[(size_t)pidx];
            ControlEntry ce;
            ce.paramIdx = pidx;
            const auto knobLbl = p.getDisplayLabel();

            const bool isBool = (p.minVal == 0.0f && p.maxVal == 1.0f)
                                && (p.isToggled
                                    || p.symbol.containsIgnoreCase("bright")
                                    || p.symbol.containsIgnoreCase("crunch")
                                    || p.symbol.containsIgnoreCase("switch")
                                    || p.symbol.containsIgnoreCase("hp_lp")
                                    || p.symbol.containsIgnoreCase("enable")
                                    || p.symbol.containsIgnoreCase("active"));

            if (isBool) {
                ce.toggle = std::make_unique<HardwareToggleSwitch>(knobLbl);
                ce.toggle->setToggleState(p.rawValue >= 0.5f, juce::dontSendNotification);
                ce.toggle->onClick = [this, pidx, tg = ce.toggle.get()]() {
                    if (blockIdx >= 0 && onKnobChanged)
                        onKnobChanged(blockIdx, pidx, tg->getToggleState() ? 1.0f : 0.0f);
                };
                addAndMakeVisible(*ce.toggle);
            } else {
                ce.knob = std::make_unique<HardwareKnobSlider>(knobLbl, isAmpStyle, kStyle);
                ce.knob->setDisplayMeta(knobLbl, p.minVal, p.maxVal, p.rawValue, p.tuned);
                ce.knob->setValue(p.rawValue, juce::dontSendNotification);
                ce.knob->onValueChange = [this, pidx, sl = ce.knob.get()]() {
                    if (blockIdx >= 0 && onKnobChanged)
                        onKnobChanged(blockIdx, pidx, static_cast<float>(sl->getValue()));
                };
                addAndMakeVisible(*ce.knob);
            }
            knobControls.push_back(std::move(ce));
        }
    }

    int blockIdx = -1;
    ActiveBlockInfo currentInfo;
    juce::Rectangle<float> chassisRect;
    std::vector<ControlEntry> knobControls;

    StudioIconButton backBtn{ "Back", IconKind::Back, "Back" };
    StudioIconButton powerBtn{ "Power", IconKind::Power, "Bypass" };
    StudioIconButton guiBtn{ "NativeGUI", IconKind::ExternalGui, "Plugin UI" };
    StudioIconButton removeBtn{ "Remove", IconKind::Trash, "Remove" };
};

// ---------------------------------------------------------------------------
// Sleek Borderless NDSP Category Sidebar Item
// ---------------------------------------------------------------------------
class LowerDeckComponent::SidebarCatButton final : public juce::Button {
public:
    explicit SidebarCatButton(const juce::String& labelText)
        : juce::Button(labelText), title(labelText) {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
    }
    void setSelected(bool s) {
        if (selected != s) { selected = s; repaint(); }
    }
    void paintButton(juce::Graphics& g, bool highlighted, bool down) override {
        auto b = getLocalBounds().toFloat();
        if (selected) {
            g.setColour(art::colAmber().withAlpha(0.11f));
            g.fillRoundedRectangle(b.reduced(2.0f, 1.0f), 4.0f);
            g.setColour(art::colAmber());
            g.fillRoundedRectangle(b.getX() + 2.0f, b.getY() + 5.0f, 2.5f, b.getHeight() - 10.0f, 1.25f);
        } else if (highlighted || down) {
            g.setColour(juce::Colour(0x10ffffff));
            g.fillRoundedRectangle(b.reduced(2.0f, 1.0f), 4.0f);
        }
        g.setColour(selected ? art::colAmber()
                             : (highlighted ? juce::Colour(0xffe5e9f2) : juce::Colour(0xff8e96a6)));
        g.setFont(art::displayFont(11.3f, selected, 0.08f));
        g.drawText(title, b.withTrimmedLeft(14.0f).withTrimmedRight(8.0f).toNearestInt(),
                   juce::Justification::centredLeft, true);
    }
private:
    juce::String title;
    bool selected = false;
};

// ---------------------------------------------------------------------------
// Restrained Monochrome Hairline Source Filter (ALL | LV2 | AIDA | NAM | VST)
// ---------------------------------------------------------------------------
class LowerDeckComponent::SourceFilterStrip final : public juce::Component {
public:
    SourceFilterStrip() {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
    }

    void setSelectedKey(const juce::String& k) {
        if (selectedKey != k) {
            selectedKey = k;
            repaint();
        }
    }

    void resized() override {
        segRects.clear();
        auto r = getLocalBounds().toFloat().reduced(2.5f, 2.5f);
        constexpr int n = static_cast<int>(sizeof(kSources) / sizeof(kSources[0]));
        const float weights[n] = { 0.94f, 0.94f, 1.08f, 1.04f, 0.96f };
        float sumW = 0.0f;
        for (float w : weights) sumW += w;
        float x = r.getX();
        for (int i = 0; i < n; ++i) {
            const float sw = (i == n - 1) ? (r.getRight() - x) : (r.getWidth() * (weights[i] / sumW));
            segRects.emplace_back(x, r.getY(), sw, r.getHeight());
            x += sw;
        }
    }

    void paint(juce::Graphics& g) override {
        auto b = getLocalBounds().toFloat();
        // Whisper-quiet recessed dark hairline capsule
        g.setColour(juce::Colour(0x700a0d13));
        g.fillRoundedRectangle(b, 6.0f);
        g.setColour(juce::Colour(0x16ffffff));
        g.drawRoundedRectangle(b.reduced(0.5f), 6.0f, 0.9f);

        constexpr int n = static_cast<int>(sizeof(kSources) / sizeof(kSources[0]));
        for (int i = 0; i < n && i < static_cast<int>(segRects.size()); ++i) {
            const auto& sr = segRects[(size_t)i];
            const bool isSel = (selectedKey == kSources[i].key);
            const bool isHov = (hoveredIdx == i && !isSel);

            if (isSel) {
                g.setColour(juce::Colour(0x1effffff));
                g.fillRoundedRectangle(sr, 4.5f);
                g.setColour(juce::Colour(0x28ffffff));
                g.drawRoundedRectangle(sr.reduced(0.4f), 4.5f, 0.85f);
            } else if (isHov) {
                g.setColour(juce::Colour(0x0cffffff));
                g.fillRoundedRectangle(sr, 4.5f);
            }

            g.setColour(isSel ? juce::Colour(0xfff1f4f9)
                              : (isHov ? juce::Colour(0xffc9d1df) : juce::Colour(0xff778091)));
            g.setFont(art::displayFont(10.2f, isSel, 0.08f));
            g.drawText(kSources[i].label, sr.toNearestInt(), juce::Justification::centred, false);
        }
    }

    void mouseMove(const juce::MouseEvent& e) override {
        int nh = -1;
        for (size_t i = 0; i < segRects.size(); ++i)
            if (segRects[i].contains(e.position)) { nh = static_cast<int>(i); break; }
        if (nh != hoveredIdx) { hoveredIdx = nh; repaint(); }
    }

    void mouseExit(const juce::MouseEvent&) override {
        if (hoveredIdx != -1) { hoveredIdx = -1; repaint(); }
    }

    void mouseDown(const juce::MouseEvent& e) override {
        constexpr int n = static_cast<int>(sizeof(kSources) / sizeof(kSources[0]));
        for (int i = 0; i < n && i < static_cast<int>(segRects.size()); ++i) {
            if (segRects[(size_t)i].contains(e.position)) {
                const juce::String key(kSources[i].key);
                if (selectedKey != key) {
                    selectedKey = key;
                    repaint();
                    if (onSourceSelected)
                        onSourceSelected(key);
                }
                return;
            }
        }
    }

    std::function<void(const juce::String&)> onSourceSelected;

private:
    juce::String selectedKey{ "all" };
    std::vector<juce::Rectangle<float>> segRects;
    int hoveredIdx = -1;
};

// ---------------------------------------------------------------------------
// LowerDeckComponent (Sliding Dual-Page Container)
// ---------------------------------------------------------------------------
LowerDeckComponent::LowerDeckComponent() {
    // Page 0: Gear Pool Selector
    addAndMakeVisible(poolPage);

    for (const auto& def : kCategories) {
        CatButtonEntry entry;
        entry.key = def.key;
        entry.label = def.label;
        entry.btn = std::make_unique<SidebarCatButton>(def.label);
        entry.btn->onClick = [this, k = juce::String(def.key)]() { selectCategory(k); };
        poolPage.addAndMakeVisible(*entry.btn);
        catButtons.push_back(std::move(entry));
    }

    searchInput.setMultiLine(false);
    searchInput.setJustification(juce::Justification::centredLeft);
    searchInput.setIndents(8, 0);
    searchInput.setTextToShowWhenEmpty("Search...", juce::Colour(0xff5b6475));
    searchInput.setFont(art::uiFont(12.4f, false, 0.01f));
    searchInput.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0x990c0f15));
    searchInput.setColour(juce::TextEditor::textColourId, art::colTextPrimary());
    searchInput.setColour(juce::TextEditor::outlineColourId, art::colGlassBorder());
    searchInput.setColour(juce::TextEditor::focusedOutlineColourId, art::colAmber().withAlpha(0.75f));
    searchInput.onTextChange = [this]() { rebuildFilteredGrid(); };
    searchInput.onEscapeKey = [this]() { unfocusAllComponents(); };
    poolPage.addAndMakeVisible(searchInput);

    sourceStrip = std::make_unique<SourceFilterStrip>();
    sourceStrip->onSourceSelected = [this](const juce::String& srcKey) { selectSource(srcKey); };
    poolPage.addAndMakeVisible(*sourceStrip);

    gridCanvas = std::make_unique<GearGridCanvas>();
    gridCanvas->onTileClicked = [this](const juce::String& nm) {
        if (onGearClickedToSpawn)
            onGearClickedToSpawn(nm);
    };
    gridCanvas->onTileDragStart = [this](const GearPoolItem& item, juce::Component* src, juce::Point<float> localPt) {
        if (onGearDragStart)
            onGearDragStart(item, src, localPt);
    };
    gridCanvas->onTileDragMove = [this](const GearPoolItem& item, juce::Component* src, juce::Point<float> localPt) {
        if (onGearDragMove)
            onGearDragMove(item, src, localPt);
    };
    gridCanvas->onTileDragEnd = [this](const GearPoolItem& item, juce::Component* src, juce::Point<float> localPt) {
        if (onGearDragEnd)
            onGearDragEnd(item, src, localPt);
    };
    gridViewport.setViewedComponent(gridCanvas.get(), false);
    gridViewport.setScrollBarsShown(true, false);
    gridViewport.setScrollBarThickness(6);
    gridViewport.getVerticalScrollBar().setLookAndFeel(&scrollLnf);
    poolPage.addAndMakeVisible(gridViewport);

    // Page 1: Hardware Detail Editor
    detailPage = std::make_unique<HardwareDetailPane>();
    detailPage->onBack = [this]() {
        showGearPool();
        if (onBackToGearPool)
            onBackToGearPool();
    };
    detailPage->onKnobChanged = [this](int bi, int pi, float raw) {
        if (onDetailKnobChanged)
            onDetailKnobChanged(bi, pi, raw);
    };
    detailPage->onBypassToggle = [this](int bi, bool byp) {
        if (onDetailBypassToggled)
            onDetailBypassToggled(bi, byp);
    };
    detailPage->onOpenNativeGui = [this](int bi) {
        if (onDetailOpenNativeGui)
            onDetailOpenNativeGui(bi);
    };
    detailPage->onRemove = [this](int bi) {
        showGearPool();
        if (onDetailRemoveBlock)
            onDetailRemoveBlock(bi);
    };
    addAndMakeVisible(*detailPage);

    selectCategory("all");
    startTimerHz(60);
}

LowerDeckComponent::~LowerDeckComponent() {
    stopTimer();
    gridViewport.getVerticalScrollBar().setLookAndFeel(nullptr);
}

void LowerDeckComponent::rebuildCategorySidebar() {
    for (auto& cb : catButtons)
        poolPage.removeChildComponent(cb.btn.get());
    catButtons.clear();

    for (const auto& def : kCategories) {
        CatButtonEntry entry;
        entry.key = def.key;
        entry.label = def.label;
        entry.btn = std::make_unique<SidebarCatButton>(def.label);
        entry.btn->onClick = [this, k = juce::String(def.key)]() { selectCategory(k); };
        poolPage.addAndMakeVisible(*entry.btn);
        catButtons.push_back(std::move(entry));
    }

    for (const auto& ec : extraCategories) {
        if (ec.trim().isEmpty() || ec.equalsIgnoreCase("User")) continue;
        CatButtonEntry entry;
        entry.key = "cat:" + ec;
        entry.label = ec.toUpperCase();
        entry.btn = std::make_unique<SidebarCatButton>(entry.label);
        entry.btn->onClick = [this, k = entry.key]() { selectCategory(k); };
        poolPage.addAndMakeVisible(*entry.btn);
        catButtons.push_back(std::move(entry));
    }

    bool activeExists = false;
    for (const auto& cb : catButtons)
        if (cb.key == activeCat) { activeExists = true; break; }
    if (!activeExists)
        activeCat = "all";
    layoutPages();
}

void LowerDeckComponent::setGearPool(const std::vector<GearPoolItem>& items, const juce::StringArray& customCategories) {
    allGear = items;
    if (customCategories != extraCategories) {
        extraCategories = customCategories;
        rebuildCategorySidebar();
    }
    rebuildFilteredGrid();
}

void LowerDeckComponent::showGearPool() {
    targetSlide = 0.0f;
}

void LowerDeckComponent::showBlockDetail(int blockIndex, const ActiveBlockInfo& info) {
    detailBlockIdx = blockIndex;
    detailPage->setBlock(blockIndex, info);
    targetSlide = 1.0f;
}

void LowerDeckComponent::updateActiveBlockInfo(int blockIndex, const ActiveBlockInfo& info) {
    if (blockIndex == detailBlockIdx)
        detailPage->updateValues(info);
}

void LowerDeckComponent::aiFocusGearInPool(const juce::String& pluginName, const juce::String& slot) {
    // 1) Make sure Gear Pool page is visible so user sees the AI pick the pedal off the shelf!
    targetSlide = 0.0f;
    searchInput.setText("", false);
    if (activeSource != "all") {
        activeSource = "all";
        if (sourceStrip != nullptr)
            sourceStrip->setSelectedKey("all");
    }

    // 2) Switch left category sidebar to the pedal's exact slot
    juce::String targetCat = slot.isNotEmpty() ? slot : "all";
    bool catHasIt = false;
    for (const auto& g : allGear) {
        if (g.enabled && g.name.equalsIgnoreCase(pluginName) && g.slot.equalsIgnoreCase(targetCat)) {
            catHasIt = true;
            break;
        }
    }
    if (!catHasIt)
        targetCat = "all";
    selectCategory(targetCat);

    // 3) Smoothly scroll viewport to focus that exact pedal tile & trigger highlight ring!
    gridCanvas->setAiFocusedPlugin(pluginName);
    const int cy = gridCanvas->getTileYForPlugin(pluginName);
    if (cy >= 0) {
        const int maxScroll = std::max(0, gridCanvas->getHeight() - gridViewport.getHeight());
        scrollTargetY = static_cast<float>(juce::jlimit(0, maxScroll, cy - gridViewport.getHeight() / 2));
    }
}

void LowerDeckComponent::aiClearPoolFocus() {
    gridCanvas->setAiFocusedPlugin({});
    scrollTargetY = -1.0f;
}

void LowerDeckComponent::aiAnimateDetailKnob(int paramIndex, float targetRaw) {
    detailPage->animateKnobTo(paramIndex, targetRaw);
}

void LowerDeckComponent::selectCategory(const juce::String& catKey) {
    activeCat = catKey;
    rebuildFilteredGrid();
}

void LowerDeckComponent::selectSource(const juce::String& srcKey) {
    activeSource = srcKey.isNotEmpty() ? srcKey.toLowerCase() : juce::String("all");
    if (sourceStrip != nullptr)
        sourceStrip->setSelectedKey(activeSource);
    rebuildFilteredGrid();
}

void LowerDeckComponent::rebuildFilteredGrid() {
    for (auto& cb : catButtons)
        cb.btn->setSelected(cb.key == activeCat);

    const auto q = searchInput.getText().trim().toLowerCase();
    filteredGear.clear();
    for (const auto& g : allGear) {
        if (activeSource != "all" && inferGearSource(g) != activeSource)
            continue;

        if (activeCat == "user") {
            if (g.kind != "user_vst3_slice") continue;
        } else if (activeCat.startsWith("cat:")) {
            const auto targetCat = activeCat.substring(4);
            if (!g.category.equalsIgnoreCase(targetCat)) continue;
        } else if (activeCat != "all" && g.slot != activeCat) {
            continue;
        }
        if (q.isNotEmpty()
            && !g.displayName.toLowerCase().contains(q)
            && !g.name.toLowerCase().contains(q)
            && !g.hardwareModel.toLowerCase().contains(q)
            && !g.slot.toLowerCase().contains(q)
            && !g.category.toLowerCase().contains(q)
            && !inferGearSource(g).contains(q))
            continue;
        filteredGear.push_back(g);
    }

    std::sort(filteredGear.begin(), filteredGear.end(), [](const GearPoolItem& a, const GearPoolItem& b) {
        return a.label().compareIgnoreCase(b.label()) < 0;
    });

    juce::String emptyMsg;
    if (filteredGear.empty()) {
        bool hasAnyOfSource = (activeSource == "all");
        if (!hasAnyOfSource) {
            for (const auto& g : allGear) {
                if (inferGearSource(g) == activeSource) { hasAnyOfSource = true; break; }
            }
        }
        if (q.isNotEmpty())
            emptyMsg = "No matching gears";
        else if (activeSource == "vst" && !hasAnyOfSource)
            emptyMsg = "No VST gears imported (click + to add)";
        else if (activeSource == "nam" && !hasAnyOfSource)
            emptyMsg = "No NAM models loaded";
        else if (activeSource == "aida")
            emptyMsg = "No AIDA gears in this category";
        else if (activeSource == "lv2")
            emptyMsg = "No LV2 gears in this category";
        else if (activeSource == "vst")
            emptyMsg = "No VST gears in this category";
        else if (activeSource == "nam")
            emptyMsg = "No NAM gears in this category";
        else
            emptyMsg = "No gears in this category";
    }

    gridCanvas->setItems(filteredGear, emptyMsg);
    if (gridViewport.getWidth() > 0)
        gridCanvas->updateLayout(gridViewport.getWidth() - 10);
    repaint();
}

void LowerDeckComponent::timerCallback() {
    bool moved = false;

    // 1) Smooth horizontal slide between Gear Pool (0) and Hardware Detail (1)
    if (std::abs(slidePos - targetSlide) > 0.002f) {
        slidePos += (targetSlide - slidePos) * 0.24f;
        if (std::abs(slidePos - targetSlide) <= 0.002f)
            slidePos = targetSlide;
        layoutPages();
        moved = true;
    }

    // 2) Smooth auto-scroll during AI greedy gear selection
    if (scrollTargetY >= 0.0f) {
        const float curY = static_cast<float>(gridViewport.getViewPositionY());
        const float nextY = curY + (scrollTargetY - curY) * 0.22f;
        if (std::abs(nextY - scrollTargetY) < 1.5f) {
            gridViewport.setViewPosition(0, static_cast<int>(scrollTargetY));
            scrollTargetY = -1.0f;
        } else {
            gridViewport.setViewPosition(0, static_cast<int>(nextY));
        }
        moved = true;
    }

    gridCanvas->tickPulse();
    if (detailPage->tickAnimations())
        moved = true;
    juce::ignoreUnused(moved);
}

void LowerDeckComponent::paint(juce::Graphics& g) {
    art::drawFrostedGlassPanel(g, getLocalBounds().toFloat(), 0.0f);

    // Vertical divider inside Gear Pool page (left category rail)
    if (slidePos < 0.98f) {
        const int railRight = poolPage.getX() + 156;
        g.setColour(art::colHairline());
        g.drawVerticalLine(railRight, 0.0f, static_cast<float>(getHeight()));
    }
}

void LowerDeckComponent::layoutPages() {
    const int w = getWidth();
    const int h = getHeight();
    if (w <= 0 || h <= 0) return;

    const int shift = static_cast<int>(std::round(slidePos * static_cast<float>(w)));
    poolPage.setBounds(-shift, 0, w, h);
    detailPage->setBounds(w - shift, 0, w, h);
    // Strict visibility gating prevents any scrollbar sliver from peeking across the edge!
    poolPage.setVisible(slidePos < 0.992f);
    detailPage->setVisible(slidePos > 0.008f);

    // Internal layout of Page 0 (Gear Pool)
    auto pArea = poolPage.getLocalBounds();
    auto rail = pArea.removeFromLeft(156).reduced(7, 8);
    const int btnH = std::max(26, std::min(32, rail.getHeight() / std::max(1, static_cast<int>(catButtons.size()))));
    for (auto& cb : catButtons) {
        cb.btn->setBounds(rail.removeFromTop(btnH).reduced(0, 1));
    }

    auto right = pArea.reduced(12, 9);
    auto topBar = right.removeFromTop(30);
    const int stripW = std::min(256, std::max(180, topBar.getWidth() - 170));
    if (sourceStrip != nullptr)
        sourceStrip->setBounds(topBar.removeFromRight(stripW).reduced(0, 1));
    topBar.removeFromRight(12);
    searchInput.setBounds(topBar.withWidth(std::min(290, topBar.getWidth())));
    right.removeFromTop(8);
    gridViewport.setBounds(right);
    gridCanvas->updateLayout(std::max(360, right.getWidth() - 10));
}

void LowerDeckComponent::resized() {
    layoutPages();
}

} // namespace pedalm
