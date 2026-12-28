#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include "PluginProcessor.h"
#include "HardwareArt.h"
#include <atomic>
#include <functional>
#include <memory>
#include <unordered_set>
#include <vector>

namespace pedalm {

struct DiscoveredPluginItem {
    juce::String name;
    juce::String bundle;
    juce::String file;
    juce::String uri;
    juce::String format;       // "vst3" | "lv2"
    juce::String manufacturer;
    juce::String category;
    juce::String sourceDir;
    juce::String status;       // "user_sliced" | "available"
    int sliceCount = 0;
    int activeSliceCount = 0;
};

struct ProposedSliceItem {
    juce::var rawJson;
    juce::String sliceId;
    juce::String name;
    juce::String officialName;
    juce::String slot;
    juce::String knobsPreview;
    bool selected = true;
    bool alreadyInPool = false;
    bool isWholePlugin = false;
};

struct GearPoolEntryItem {
    juce::String name;
    juce::String displayName;
    juce::String officialName;
    juce::String hardwareModel;
    juce::String kind;         // "user_vst3_slice" | "lv2"
    juce::String slot;
    juce::String category;     // "" for built-in, "User" or custom category for imported
    juce::String bundle;
    int nKnobs = 0;
    bool inAiPool = true;
    bool removable = false;

    juce::String label() const { return displayName.isNotEmpty() ? displayName : name; }
};

struct PoolConfigSummary {
    juce::String name;
    bool builtin = false;
    int count = 0;
    std::vector<juce::String> devices;
};

/**
 * Integrated in-plugin "Gear Settings" modal overlay.
 *   - Tab 0: "Add new gear" — scan DAW VST3 plugins, slice modules, pick/create category (default "User"), import.
 *   - Tab 1: "AI Accessibility" — Pool Config profiles ("Default" + custom user configs) & type-grouped dual-list
 *            transfer (Left: Unavailable Library <-> Right: AI Pool).
 */
class AddGearModalComponent final : public juce::Component,
                                    private juce::Timer {
public:
    AddGearModalComponent(PedaLMProcessor& proc,
                          std::function<void()> onPoolUpdatedCb,
                          std::function<void()> onCloseCb);
    ~AddGearModalComponent() override;

    void paint(juce::Graphics& g) override;
    void resized() override;
    bool keyPressed(const juce::KeyPress& key) override;
    void refreshAll();
    void setActiveTab(int tabIdx);

private:
    class PluginListModel;
    class FolderListModel;
    class DualListModel;
    class SliceRowComponent;

    struct ScanFolderEntry {
        juce::String path;
        juce::String source;
        bool custom = false;
        bool exists = true;
    };

    struct DualListRow {
        bool isHeader = false;
        juce::String headerTitle;
        int itemIndex = -1; // index into allPoolItems
    };

    struct TabBtn final : public juce::Button {
        explicit TabBtn(const juce::String& label) : juce::Button(label), title(label) {
            setMouseCursor(juce::MouseCursor::PointingHandCursor);
        }
        void setSelected(bool s) { if (selected != s) { selected = s; repaint(); } }
        void paintButton(juce::Graphics& g, bool highlighted, bool /*down*/) override {
            auto b = getLocalBounds().toFloat();
            if (selected) {
                juce::Path tabShape;
                tabShape.addRoundedRectangle(b.getX() + 0.5f, b.getY() + 0.5f,
                                             b.getWidth() - 1.0f, b.getHeight() + 4.0f,
                                             6.0f, 6.0f, true, true, false, false);
                g.setColour(juce::Colour(0xff191e27));
                g.fillPath(tabShape);
                g.setColour(juce::Colour(0x22ffffff));
                g.strokePath(tabShape, juce::PathStrokeType(1.0f));
                // Clean warm amber active tab indicator bar along bottom edge
                g.setColour(art::colAmber());
                g.fillRoundedRectangle(b.getX() + 10.0f, b.getBottom() - 2.0f, b.getWidth() - 20.0f, 2.0f, 1.0f);
                g.setColour(juce::Colour(0xfff3f6fa));
                g.setFont(art::uiFont(12.0f, true, 0.015f));
                g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
            } else {
                if (highlighted) {
                    juce::Path hoverShape;
                    hoverShape.addRoundedRectangle(b.getX() + 1.0f, b.getY() + 2.0f,
                                                   b.getWidth() - 2.0f, b.getHeight(),
                                                   5.0f, 5.0f, true, true, false, false);
                    g.setColour(juce::Colour(0x0cffffff));
                    g.fillPath(hoverShape);
                }
                g.setColour(highlighted ? juce::Colour(0xffcbd2de) : juce::Colour(0xff7f8899));
                g.setFont(art::uiFont(11.8f, false, 0.015f));
                g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
            }
        }
        juce::String title;
        bool selected = false;
    };

    struct ModalBtn final : public juce::Button {
        explicit ModalBtn(const juce::String& label) : juce::Button(label), title(label) {
            setMouseCursor(juce::MouseCursor::PointingHandCursor);
        }
        void setPrimary(bool p) { if (primary != p) { primary = p; repaint(); } }
        void setDanger(bool d) { if (danger != d) { danger = d; repaint(); } }
        void setTitle(const juce::String& t) { if (title != t) { title = t; repaint(); } }
        void paintButton(juce::Graphics& g, bool highlighted, bool down) override {
            auto b = getLocalBounds().toFloat().reduced(0.5f);
            const float alpha = isEnabled() ? 1.0f : 0.40f;
            if (primary) {
                const auto fill = down ? juce::Colour(0xffd4dae4)
                                       : (highlighted ? juce::Colour(0xfff5f7fa) : juce::Colour(0xffe6eaf0));
                g.setColour(fill.withMultipliedAlpha(alpha));
                g.fillRoundedRectangle(b, 5.0f);
                g.setColour(juce::Colour(0xff12151b).withMultipliedAlpha(alpha));
                g.setFont(art::uiFont(11.2f, true, 0.02f));
                g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
                return;
            }
            if (danger) {
                g.setColour((down ? juce::Colour(0x28d97777) : (highlighted ? juce::Colour(0x1ad97777) : juce::Colour(0xff181c24))).withMultipliedAlpha(alpha));
                g.fillRoundedRectangle(b, 5.0f);
                g.setColour((highlighted ? juce::Colour(0x66d97777) : juce::Colour(0x36d97777)).withMultipliedAlpha(alpha));
                g.drawRoundedRectangle(b, 5.0f, 0.9f);
                g.setColour((highlighted ? juce::Colour(0xfff09898) : juce::Colour(0xffd98282)).withMultipliedAlpha(alpha));
                g.setFont(art::uiFont(11.1f, false, 0.02f));
                g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
                return;
            }
            g.setColour((down ? juce::Colour(0xff252b36) : (highlighted ? juce::Colour(0xff1f242e) : juce::Colour(0xff181c24))).withMultipliedAlpha(alpha));
            g.fillRoundedRectangle(b, 5.0f);
            g.setColour((highlighted ? juce::Colour(0x34ffffff) : juce::Colour(0x1cffffff)).withMultipliedAlpha(alpha));
            g.drawRoundedRectangle(b, 5.0f, 0.9f);
            g.setColour((highlighted ? juce::Colour(0xfff1f4f9) : juce::Colour(0xffbcc4d2)).withMultipliedAlpha(alpha));
            g.setFont(art::uiFont(11.1f, false, 0.02f));
            g.drawText(title, b.toNearestInt(), juce::Justification::centred, true);
        }
        juce::String title;
        bool primary = false;
        bool danger = false;
    };

    void timerCallback() override;
    void applyPluginFilter();
    void rebuildDualLists();
    void rebuildSliceRows();
    void refreshCategoryCombos();
    void refreshPoolConfigCombo();

    void fetchPluginsAndPathsAsync();
    void fetchGearPoolAsync();
    void inspectPluginAtFilteredIndex(int filteredRow);
    void submitSelectedSlicesAsync();
    void addCustomFolder();
    void removeCustomFolderAsync(const juce::String& folderPath);
    void runFullRescanAsync();

    // AI Accessibility (Dual-List & Pool Configs)
    void moveSelectedToAiPool();
    void moveSelectedToUnavailable();
    void moveAllFilteredToAiPool();
    void clearAiPool();
    void moveItemToAiPool(const juce::String& name, bool toPool);
    void persistActivePoolConfigAsync();
    void selectPoolConfigAsync(const juce::String& configName);
    void createNewPoolConfigAsync(const juce::String& configName);
    void deleteActivePoolConfigAsync();
    void createCustomCategoryAsync(const juce::String& catName);
    void removeGearPoolDeviceAsync(const juce::String& name);

    PedaLMProcessor& processor;
    std::function<void()> onPoolUpdated;
    std::function<void()> onClose;

    // Header & true Tab Strip
    StudioIconButton closeBtn{ "Close", IconKind::Close };
    TabBtn tabAddGearBtn{ "Add new gear" };
    TabBtn tabAccessBtn{ "AI Accessibility" };
    int tabDividerY = 80;
    juce::Rectangle<int> foldersHeaderRect;

    // Tab 0 ONLY: VST Folders manager (compact '+' button + folder list + Rescan)
    StudioIconButton addFolderBtn{ "AddFolder", IconKind::Plus, "Add VST folder" };
    ModalBtn rescanBtn{ "Rescan" };
    std::unique_ptr<FolderListModel> folderListModel;
    juce::ListBox folderListBox;
    std::vector<ScanFolderEntry> scanFolders;

    // Tab 0: Add new gear (Scanner & Slicer)
    juce::TextEditor pluginSearchInput;
    juce::ComboBox formatFilterBox;
    std::unique_ptr<PluginListModel> pluginListModel;
    juce::ListBox pluginListBox;

    juce::Label inspectTitleLabel;
    juce::Label inspectSubtitleLabel;
    juce::Viewport slicesViewport;
    juce::Component slicesContainer;
    juce::OwnedArray<SliceRowComponent> sliceRows;

    ModalBtn selectAllBtn{ "All" };
    ModalBtn selectNoneBtn{ "None" };
    juce::ToggleButton fastModeToggle{ "Fast" };
    juce::ComboBox importCategoryBox;
    ModalBtn newCatBtn{ "+ Cat" };
    juce::TextEditor newCatInput;
    ModalBtn newCatConfirmBtn{ "OK" };
    bool creatingNewCat = false;
    ModalBtn addSlicesBtn{ "Add" };

    // Tab 1: AI Accessibility (Pool Configs + Type-Grouped Dual-List)
    juce::ComboBox poolConfigBox;
    ModalBtn newConfigBtn{ "+ New" };
    ModalBtn deleteConfigBtn{ "Delete" };
    juce::TextEditor newConfigInput;
    ModalBtn newConfigConfirmBtn{ "Create" };
    ModalBtn newConfigCancelBtn{ "Cancel" };
    bool creatingNewConfig = false;

    juce::TextEditor accessSearchInput;
    juce::ComboBox accessTypeFilterBox;
    juce::Label leftPaneHeader;
    juce::Label rightPaneHeader;
    std::unique_ptr<DualListModel> leftListModel;
    std::unique_ptr<DualListModel> rightListModel;
    juce::ListBox leftListBox;
    juce::ListBox rightListBox;

    ModalBtn moveRightBtn{ ">" };
    ModalBtn moveLeftBtn{ "<" };
    ModalBtn moveAllRightBtn{ ">>" };
    ModalBtn moveAllLeftBtn{ "<<" };

    // Footer status
    juce::Label statusLabel;

    int activeTab = 0;
    std::vector<DiscoveredPluginItem> allPlugins;
    std::vector<int> filteredPluginIndices;
    int selectedPluginRow = -1;

    juce::String inspectedFile;
    juce::String inspectedSourceKind;
    bool inspectedEligible = true;
    juce::String inspectedRejectReason;
    std::vector<ProposedSliceItem> proposedSlices;
    ThinAmberScrollLookAndFeel scrollLnf;

    // Pool & Config state
    std::vector<GearPoolEntryItem> allPoolItems;
    std::vector<DualListRow> leftRows;
    std::vector<DualListRow> rightRows;
    juce::String activePoolConfig{ "Default" };
    std::vector<PoolConfigSummary> poolConfigs;
    juce::StringArray customCategories; // ["User", ...]

    std::atomic<bool> busy{ false };
    juce::String activeJobId;
    int jobPollTick = 0;

    std::unique_ptr<juce::FileChooser> folderChooser;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(AddGearModalComponent)
};

} // namespace pedalm
