#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "HardwareArt.h"
#include "PluginProcessor.h"
#include <functional>
#include <memory>
#include <vector>

namespace pedalm {

struct GearPoolItem {
    juce::String name;           // Canonical engine / SP-DSL ID (e.g. ChowCentaur)
    juce::String displayName;    // Original hardware prototype name (e.g. Klon Centaur)
    juce::String hardwareModel;  // Full hardware origin description for search
    juce::String slot;           // amp | cab | drive | comp | gate | eq_filter | mod_pitch | delay | reverb
    juce::String kind;           // lv2 | user_vst3_slice
    juce::String source;         // lv2 | aida | nam | vst
    juce::String category;       // "" for built-in, "User" or custom category for imported
    juce::String imagePath;      // optional real MOD Desktop PNG path
    bool enabled = true;

    juce::String label() const { return displayName.isNotEmpty() ? displayName : name; }
};

class LowerDeckComponent final : public juce::Component,
                                 private juce::Timer {
public:
    LowerDeckComponent();
    ~LowerDeckComponent() override;

    // Populate Gear Library items & custom user categories from backend /api/gear_pool
    void setGearPool(const std::vector<GearPoolItem>& items, const juce::StringArray& customCategories = {});

    // Slide deck left (0 = Gear Pool) or right (1 = Hardware Detail View)
    void showGearPool();
    void showBlockDetail(int blockIndex, const ActiveBlockInfo& info);
    void updateActiveBlockInfo(int blockIndex, const ActiveBlockInfo& info);
    bool isShowingDetail() const { return targetSlide > 0.5f; }
    int getDetailBlockIndex() const { return detailBlockIdx; }

    // AI Greedy Choreography API: switches category -> scrolls smoothly -> highlights pedal tile
    void aiFocusGearInPool(const juce::String& pluginName, const juce::String& slot);
    void aiClearPoolFocus();
    void aiAnimateDetailKnob(int paramIndex, float targetRaw);

    void paint(juce::Graphics& g) override;
    void resized() override;

    std::function<void(const juce::String&)> onGearClickedToSpawn;
    std::function<void(const GearPoolItem&, juce::Component*, juce::Point<float>)> onGearDragStart;
    std::function<void(const GearPoolItem&, juce::Component*, juce::Point<float>)> onGearDragMove;
    std::function<void(const GearPoolItem&, juce::Component*, juce::Point<float>)> onGearDragEnd;
    std::function<void()> onBackToGearPool;
    std::function<void(int, int, float)> onDetailKnobChanged; // blockIdx, paramIdx, newRaw
    std::function<void(int, bool)> onDetailBypassToggled;     // blockIdx, bypassed
    std::function<void(int)> onDetailOpenNativeGui;           // blockIdx
    std::function<void(int)> onDetailRemoveBlock;             // blockIdx

private:
    class GearGridCanvas;
    class HardwareDetailPane;
    class SidebarCatButton;
    class SourceFilterStrip;

    void timerCallback() override;
    void layoutPages();
    void rebuildCategorySidebar();
    void selectCategory(const juce::String& catKey);
    void selectSource(const juce::String& srcKey);
    void rebuildFilteredGrid();

    // Slide animation state (0.0 = Gear Pool, 1.0 = Hardware Detail)
    float slidePos = 0.0f;
    float targetSlide = 0.0f;

    // Smooth viewport scroll animation for AI greedy selection
    float scrollTargetY = -1.0f;

    // --- Page 0: Gear Pool Selector ---
    juce::Component poolPage;
    juce::String activeCat{ "all" };
    juce::String activeSource{ "all" };
    juce::StringArray extraCategories;
    std::vector<GearPoolItem> allGear;
    std::vector<GearPoolItem> filteredGear;

    struct CatButtonEntry {
        juce::String key;
        juce::String label;
        std::unique_ptr<SidebarCatButton> btn;
    };
    std::vector<CatButtonEntry> catButtons;

    juce::TextEditor searchInput;
    std::unique_ptr<SourceFilterStrip> sourceStrip;
    ThinAmberScrollLookAndFeel scrollLnf;
    juce::Viewport gridViewport;
    std::unique_ptr<GearGridCanvas> gridCanvas;

    // --- Page 1: Hardware Detail View ---
    std::unique_ptr<HardwareDetailPane> detailPage;
    int detailBlockIdx = -1;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(LowerDeckComponent)
};

} // namespace pedalm
