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
    { "user",      "USER" },
};

} // namespace

// ---------------------------------------------------------------------------
// GearGridCanvas: Multi-column realistic hardware thumbnail grid
// ---------------------------------------------------------------------------
class LowerDeckComponent::GearGridCanvas final : public juce::Component {
public:
    GearGridCanvas() {
        setMouseCursor(juce::MouseCursor::PointingHandCursor);
    }

    void setItems(const std::vector<GearPoolItem>& items) {
        entries = items;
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
        const int w = std::max(320, availWidth);
        const int pad = 12;
        const int gap = 10;
        const int minTileW = 128;
        const int cols = std::max(3, (w - pad * 2 + gap) / (minTileW + gap));
        const float tileW = static_cast<float>(w - pad * 2 - (cols - 1) * gap) / static_cast<float>(cols);
        const float tileH = 112.0f;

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
        setSize(w, std::max(180, totalH));
    }

    void paint(juce::Graphics& g) override {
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
            auto imgZone = r.reduced(10.0f, 8.0f);
            auto lblZone = imgZone.removeFromBottom(18.0f);
            imgZone.removeFromBottom(3.0f);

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
        for (size_t i = 0; i < tileRects.size(); ++i) {
            if (tileRects[i].contains(e.position)) {
                aiFocusPlugin = entries[i].name;
                aiPulse = 1.0f;
                repaint();
                if (onTileClicked)
                    onTileClicked(entries[i].name);
                return;
            }
        }
    }

    std::function<void(const juce::String&)> onTileClicked;

private:
    std::vector<GearPoolItem> entries;
    std::vector<juce::Rectangle<float>> tileRects;
    int hoveredIdx = -1;
    juce::String aiFocusPlugin;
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
        auto hdr = b.reduced(16.0f, 10.0f).removeFromTop(28.0f);
        g.setColour(art::colTextPrimary());
        g.setFont(art::displayFont(14.8f, true, 0.05f));
        g.drawFittedText(currentInfo.getDisplayTitle(), hdr.reduced(44.0f, 0.0f).toNearestInt(),
                         juce::Justification::centredLeft, 1);

        // Large realistic 3D Hardware Chassis centered inside the panel
        if (!chassisRect.isEmpty()) {
            // Soft elevated shadow under the large hardware body
            g.setColour(juce::Colour(0x66000000));
            g.fillRoundedRectangle(chassisRect.translated(0.0f, 10.0f).expanded(4.0f), 14.0f);

            // If real MOD PNG exists, display it cleanly on a subtle lit studio showcase pad on the left + glass knob bay on right;
            // otherwise render our wide high-detail procedural amp/pedal chassis spanning the entire knob bay!
            if (currentInfo.imagePath.isNotEmpty() && art::getCachedHardwareImage(currentInfo.imagePath).isValid()) {
                art::drawFrostedGlassPanel(g, chassisRect, 12.0f);
                const float leftW = std::min(210.0f, chassisRect.getWidth() * 0.28f);
                auto showcaseBox = chassisRect.withWidth(leftW).reduced(10.0f);
                juce::ColourGradient padGrad(juce::Colour(0xffedf0f5), showcaseBox.getX(), showcaseBox.getY(),
                                             juce::Colour(0xffd7dde6), showcaseBox.getX(), showcaseBox.getBottom(), false);
                g.setGradientFill(padGrad);
                g.fillRoundedRectangle(showcaseBox, 8.0f);
                auto leftPreview = showcaseBox.reduced(10.0f);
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
                // Draw wide realistic 3D hardware chassis faceplate (Amp Head / Stompbox / Rack)
                const bool isAmp = (currentInfo.slot == "amp" || currentInfo.slot == "cab" || currentInfo.slot == "eq_filter");
                juce::ColourGradient frameGrad(isAmp ? juce::Colour(0xff2c2620) : juce::Colour(0xff232833),
                                               chassisRect.getX(), chassisRect.getY(),
                                               juce::Colour(0xff13161c), chassisRect.getX(), chassisRect.getBottom(), false);
                g.setGradientFill(frameGrad);
                g.fillRoundedRectangle(chassisRect, 12.0f);

                // Upper woven amp grille band (for amp/cab) or brushed metallic top strip (for stompbox)
                auto inner = chassisRect.reduced(12.0f, 10.0f);
                auto headerBand = inner.removeFromTop(std::min(52.0f, inner.getHeight() * 0.26f));
                g.setColour(juce::Colour(0x55000000));
                g.fillRoundedRectangle(headerBand, 6.0f);
                g.setColour(juce::Colour(0x16ffffff));
                for (float y = headerBand.getY() + 5.0f; y < headerBand.getBottom() - 2.0f; y += 5.0f)
                    g.drawHorizontalLine(static_cast<int>(y), headerBand.getX() + 6.0f, headerBand.getRight() - 6.0f);

                // Embossed hardware model script centered on grille
                g.setColour(currentInfo.bypassed ? juce::Colour(0xff6b7280) : juce::Colour(0xfff1f5f9));
                g.setFont(art::displayFont(18.0f, true, 0.08f));
                g.drawFittedText(currentInfo.getDisplayTitle(), headerBand.reduced(12.0f, 2.0f).toNearestInt(),
                                 juce::Justification::centred, 1);

                // Recessed anodized control faceplate where interactive rotary knobs sit
                inner.removeFromTop(8.0f);
                juce::ColourGradient plateGrad(juce::Colour(0xff1d212a), inner.getX(), inner.getY(),
                                               juce::Colour(0xff14171e), inner.getX(), inner.getBottom(), false);
                g.setGradientFill(plateGrad);
                g.fillRoundedRectangle(inner, 8.0f);
                g.setColour(juce::Colour(0x22ffffff));
                g.drawRoundedRectangle(inner, 8.0f, 1.0f);

                // Crisp outer chassis highlight
                g.setColour(juce::Colour(0x2effffff));
                g.drawRoundedRectangle(chassisRect.reduced(0.5f), 12.0f, 1.1f);
            }
        }
    }

    void resized() override {
        auto b = getLocalBounds().reduced(16, 10);
        auto top = b.removeFromTop(28);
        backBtn.setBounds(top.removeFromLeft(30));

        removeBtn.setBounds(top.removeFromRight(30));
        top.removeFromRight(6);
        guiBtn.setBounds(top.removeFromRight(30));
        top.removeFromRight(6);
        powerBtn.setBounds(top.removeFromRight(30));

        b.removeFromTop(8);
        const int maxW = std::min(880, b.getWidth() - 12);
        const int maxH = std::min(248, b.getHeight() - 8);
        chassisRect = b.withSizeKeepingCentre(maxW, std::max(140, maxH)).toFloat();

        if (knobControls.empty())
            return;

        juce::Rectangle<float> ctrlArea;
        if (currentInfo.imagePath.isNotEmpty() && art::getCachedHardwareImage(currentInfo.imagePath).isValid()) {
            const float leftW = std::min(210.0f, chassisRect.getWidth() * 0.28f);
            ctrlArea = chassisRect.withTrimmedLeft(leftW).reduced(14.0f, 14.0f);
        } else {
            auto inner = chassisRect.reduced(12.0f, 10.0f);
            inner.removeFromTop(std::min(52.0f, inner.getHeight() * 0.26f) + 8.0f);
            ctrlArea = inner.reduced(16.0f, 10.0f);
        }

        const int n = static_cast<int>(knobControls.size());
        const int rows = (n > 6) ? 2 : 1;
        const int cols = (n + rows - 1) / rows;
        const float cw = ctrlArea.getWidth() / static_cast<float>(std::max(1, cols));
        const float ch = ctrlArea.getHeight() / static_cast<float>(rows);
        const float kw = std::min(cw - 8.0f, (rows == 1) ? 94.0f : 80.0f);
        const float kh = std::min(ch - 4.0f, (rows == 1) ? 112.0f : 86.0f);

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

        const int maxShow = std::min(10, static_cast<int>(order.size()));
        const bool isAmpStyle = (currentInfo.slot == "amp");

        for (int k = 0; k < maxShow; ++k) {
            const int pidx = order[(size_t)k];
            const auto& p = currentInfo.params[(size_t)pidx];
            ControlEntry ce;
            ce.paramIdx = pidx;

            const bool isBool = (p.minVal == 0.0f && p.maxVal == 1.0f
                                 && (p.symbol.containsIgnoreCase("bright")
                                     || p.symbol.containsIgnoreCase("crunch")
                                     || p.symbol.containsIgnoreCase("boost")
                                     || p.symbol.containsIgnoreCase("switch")
                                     || p.symbol.containsIgnoreCase("enable")
                                     || p.symbol.containsIgnoreCase("active")));

            if (isBool) {
                ce.toggle = std::make_unique<HardwareToggleSwitch>(p.symbol);
                ce.toggle->setToggleState(p.rawValue >= 0.5f, juce::dontSendNotification);
                ce.toggle->onClick = [this, pidx, tg = ce.toggle.get()]() {
                    if (blockIdx >= 0 && onKnobChanged)
                        onKnobChanged(blockIdx, pidx, tg->getToggleState() ? 1.0f : 0.0f);
                };
                addAndMakeVisible(*ce.toggle);
            } else {
                ce.knob = std::make_unique<HardwareKnobSlider>(p.symbol, isAmpStyle);
                ce.knob->setDisplayMeta(p.symbol, p.minVal, p.maxVal, p.rawValue, p.tuned);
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
    searchInput.setTextToShowWhenEmpty("Search...", juce::Colour(0xff5b6475));
    searchInput.setFont(art::uiFont(12.4f, false, 0.01f));
    searchInput.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0x990c0f15));
    searchInput.setColour(juce::TextEditor::textColourId, art::colTextPrimary());
    searchInput.setColour(juce::TextEditor::outlineColourId, art::colGlassBorder());
    searchInput.setColour(juce::TextEditor::focusedOutlineColourId, art::colAmber().withAlpha(0.75f));
    searchInput.onTextChange = [this]() { rebuildFilteredGrid(); };
    poolPage.addAndMakeVisible(searchInput);

    gridCanvas = std::make_unique<GearGridCanvas>();
    gridCanvas->onTileClicked = [this](const juce::String& nm) {
        if (onGearClickedToSpawn)
            onGearClickedToSpawn(nm);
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

void LowerDeckComponent::rebuildFilteredGrid() {
    for (auto& cb : catButtons)
        cb.btn->setSelected(cb.key == activeCat);

    const auto q = searchInput.getText().trim().toLowerCase();
    filteredGear.clear();
    for (const auto& g : allGear) {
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
            && !g.category.toLowerCase().contains(q))
            continue;
        filteredGear.push_back(g);
    }

    std::sort(filteredGear.begin(), filteredGear.end(), [](const GearPoolItem& a, const GearPoolItem& b) {
        return a.label().compareIgnoreCase(b.label()) < 0;
    });

    gridCanvas->setItems(filteredGear);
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
        const int railRight = poolPage.getX() + 138;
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
    auto rail = pArea.removeFromLeft(138).reduced(6, 8);
    const int btnH = std::max(22, std::min(28, rail.getHeight() / std::max(1, static_cast<int>(catButtons.size()))));
    for (auto& cb : catButtons) {
        cb.btn->setBounds(rail.removeFromTop(btnH).reduced(0, 1));
    }

    auto right = pArea.reduced(10, 8);
    auto topBar = right.removeFromTop(26);
    searchInput.setBounds(topBar.withWidth(std::min(260, topBar.getWidth())));
    right.removeFromTop(8);
    gridViewport.setBounds(right);
    gridCanvas->updateLayout(std::max(300, right.getWidth() - 10));
}

void LowerDeckComponent::resized() {
    layoutPages();
}

} // namespace pedalm
