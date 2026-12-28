#include "GearPoolWindow.h"
#include "HttpClient.h"
#include <algorithm>
#include <map>

namespace pedalm {

namespace {

static const char* kSlotNames[] = {
    "amp", "cab", "drive", "comp", "gate", "eq_filter", "mod_pitch", "delay", "reverb"
};

static const char* kSlotDisplayNames[] = {
    "AMP", "CAB", "DRIVE", "COMP", "GATE", "EQ", "MOD", "DELAY", "REVERB"
};

static int slotOrderIndex(const juce::String& slot) {
    for (int i = 0; i < 9; ++i)
        if (slot.equalsIgnoreCase(kSlotNames[i]))
            return i;
    return 9;
}

static juce::String statusBadgeLabel(const DiscoveredPluginItem& it) {
    if (it.status == "user_sliced")
        return "Added (" + juce::String(it.sliceCount) + ")";
    return "New";
}

} // namespace

// ---------------------------------------------------------------------------
// Slice Row UI (Checkbox + Alias + Slot + Knobs)
// ---------------------------------------------------------------------------
class AddGearModalComponent::SliceRowComponent final : public juce::Component {
public:
    explicit SliceRowComponent(ProposedSliceItem& itemRef)
        : item(itemRef) {
        checkBtn.setToggleState(item.selected, juce::dontSendNotification);
        checkBtn.onClick = [this]() { item.selected = checkBtn.getToggleState(); };
        addAndMakeVisible(checkBtn);

        nameEdit.setText(item.name, false);
        nameEdit.setFont(art::uiFont(11.6f, true));
        nameEdit.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff0d1015));
        nameEdit.setColour(juce::TextEditor::textColourId, juce::Colour(0xffe6eaf0));
        nameEdit.setColour(juce::TextEditor::outlineColourId, juce::Colour(0x1cffffff));
        nameEdit.onTextChange = [this]() { item.name = nameEdit.getText().trim(); };
        addAndMakeVisible(nameEdit);

        int selId = 3;
        for (int i = 0; i < 9; ++i) {
            slotBox.addItem(kSlotDisplayNames[i], i + 1);
            if (item.slot == kSlotNames[i])
                selId = i + 1;
        }
        slotBox.setSelectedId(selId, juce::dontSendNotification);
        slotBox.onChange = [this]() {
            const int idx = slotBox.getSelectedId() - 1;
            if (idx >= 0 && idx < 9)
                item.slot = kSlotNames[idx];
        };
        addAndMakeVisible(slotBox);

        const juce::String infoStr = item.knobsPreview.isNotEmpty() ? item.knobsPreview : item.officialName;
        detailLabel.setText(infoStr, juce::dontSendNotification);
        detailLabel.setFont(art::uiFont(10.6f));
        detailLabel.setColour(juce::Label::textColourId,
                              item.alreadyInPool ? juce::Colour(0xffd8dfe9) : juce::Colour(0xff7f8899));
        addAndMakeVisible(detailLabel);
    }

    void syncCheckboxFromItem() {
        checkBtn.setToggleState(item.selected, juce::dontSendNotification);
    }

    void paint(juce::Graphics& g) override {
        auto r = getLocalBounds().toFloat().reduced(1.0f, 1.5f);
        g.setColour(item.alreadyInPool ? juce::Colour(0x14ffffff) : juce::Colour(0x0affffff));
        g.fillRoundedRectangle(r, 5.0f);
        g.setColour(item.alreadyInPool ? juce::Colour(0x28ffffff) : juce::Colour(0x14ffffff));
        g.drawRoundedRectangle(r.reduced(0.5f), 5.0f, 0.9f);
    }

    void resized() override {
        auto r = getLocalBounds().reduced(6, 4);
        auto top = r.removeFromTop(28);
        checkBtn.setBounds(top.removeFromLeft(26));
        nameEdit.setBounds(top.removeFromLeft(182));
        top.removeFromLeft(6);
        slotBox.setBounds(top.removeFromLeft(88));
        top.removeFromLeft(8);
        detailLabel.setBounds(top);
    }

private:
    ProposedSliceItem& item;
    juce::ToggleButton checkBtn;
    juce::TextEditor nameEdit;
    juce::ComboBox slotBox;
    juce::Label detailLabel;
};

// ---------------------------------------------------------------------------
// Tab 0 Collapsible VST3 Folders ListBox Model
// ---------------------------------------------------------------------------
class AddGearModalComponent::FolderListModel final : public juce::ListBoxModel {
public:
    explicit FolderListModel(AddGearModalComponent& o) : owner(o) {}

    int getNumRows() override { return static_cast<int>(owner.scanFolders.size()); }

    void paintListBoxItem(int row, juce::Graphics& g, int w, int h, bool) override {
        if (row < 0 || row >= getNumRows()) return;
        const auto& f = owner.scanFolders[(size_t)row];
        g.setColour((row % 2 == 0) ? juce::Colour(0xff0d1015) : juce::Colour(0xff10141b));
        g.fillRect(0, 0, w, h);

        int rightReserve = 10;
        if (f.custom) {
            auto delR = juce::Rectangle<float>((float)(w - 24), 4.0f, 18.0f, (float)h - 8.0f);
            g.setColour(juce::Colour(0x18d97777));
            g.fillRoundedRectangle(delR, 4.0f);
            g.setColour(juce::Colour(0xffd98282));
            g.setFont(art::uiFont(10.0f, true));
            g.drawText("x", delR.toNearestInt(), juce::Justification::centred, false);
            rightReserve += 24;
        }
        const juce::String badge = f.custom ? "Custom" : (f.source.isNotEmpty() ? f.source : "DAW");
        const int bw = 64;
        auto bR = juce::Rectangle<float>((float)(w - rightReserve - bw), 4.0f, (float)bw, (float)h - 8.0f);
        g.setColour(f.custom ? juce::Colour(0x20ffffff) : juce::Colour(0x10ffffff));
        g.fillRoundedRectangle(bR, 4.0f);
        g.setColour(f.custom ? juce::Colour(0xffe6eaf0) : juce::Colour(0xff7f8899));
        g.setFont(art::uiFont(9.4f, f.custom));
        g.drawText(badge, bR.toNearestInt(), juce::Justification::centred, true);
        rightReserve += bw + 8;

        g.setColour(f.exists ? juce::Colour(0xffcfd6e2) : juce::Colour(0xff6b7485));
        g.setFont(art::uiFont(10.8f));
        g.drawText(f.path, 10, 0, std::max(60, w - 10 - rightReserve), h, juce::Justification::centredLeft, true);
    }

    void listBoxItemClicked(int row, const juce::MouseEvent& e) override {
        if (row < 0 || row >= getNumRows()) return;
        const auto& f = owner.scanFolders[(size_t)row];
        if (f.custom && e.x >= owner.folderListBox.getWidth() - 28)
            owner.removeCustomFolderAsync(f.path);
    }

private:
    AddGearModalComponent& owner;
};

// ---------------------------------------------------------------------------
// Tab 0 Left ListBox Model: Discovered DAW VST3 Plugins
// ---------------------------------------------------------------------------
class AddGearModalComponent::PluginListModel final : public juce::ListBoxModel {
public:
    explicit PluginListModel(AddGearModalComponent& o) : owner(o) {}

    int getNumRows() override { return static_cast<int>(owner.filteredPluginIndices.size()); }

    void paintListBoxItem(int row, juce::Graphics& g, int w, int h, bool selected) override {
        if (row < 0 || row >= getNumRows()) return;
        const auto& it = owner.allPlugins[(size_t)owner.filteredPluginIndices[(size_t)row]];

        g.setColour(selected ? juce::Colour(0x1cffffff)
                             : ((row % 2 == 0) ? juce::Colour(0xff0e1116) : juce::Colour(0xff11151b)));
        g.fillRect(0, 0, w, h);
        if (selected) {
            g.setColour(juce::Colour(0xffe6eaf0));
            g.fillRect(0, 5, 2, h - 10);
        }

        // Subtle format pill
        g.setColour(juce::Colour(0x14ffffff));
        g.fillRoundedRectangle(8.0f, 9.0f, 42.0f, (float)h - 18.0f, 4.0f);
        g.setColour(juce::Colour(0xff9ba4b4));
        g.setFont(art::uiFont(9.5f, true));
        g.drawText(it.format.toUpperCase(), 8, 9, 42, h - 18, juce::Justification::centred, true);

        // Status pill on right
        const auto badgeTxt = statusBadgeLabel(it);
        const bool isAdded = (it.status == "user_sliced");
        const int bw = 74;
        g.setColour(isAdded ? juce::Colour(0x22ffffff) : juce::Colour(0x0cffffff));
        g.fillRoundedRectangle((float)(w - bw - 8), 9.0f, (float)bw, (float)h - 18.0f, 4.0f);
        g.setColour(isAdded ? juce::Colour(0xffe6eaf0) : juce::Colour(0xff727b8c));
        g.setFont(art::uiFont(9.6f, isAdded));
        g.drawText(badgeTxt, w - bw - 8, 9, bw, h - 18, juce::Justification::centred, true);

        g.setColour(selected ? juce::Colours::white : juce::Colour(0xffe6eaf0));
        g.setFont(art::uiFont(11.8f, true));
        g.drawText(it.name, 58, 4, w - bw - 72, 19, juce::Justification::left, true);

        g.setColour(juce::Colour(0xff727b8c));
        g.setFont(art::uiFont(10.0f));
        g.drawText(it.manufacturer, 58, 22, w - bw - 72, 16, juce::Justification::left, true);
    }

    void selectedRowsChanged(int lastRowSelected) override {
        if (lastRowSelected >= 0 && lastRowSelected < getNumRows())
            owner.inspectPluginAtFilteredIndex(lastRowSelected);
    }

private:
    AddGearModalComponent& owner;
};

// ---------------------------------------------------------------------------
// Tab 1 Dual-List Model: Type-Grouped Gear List (Left: Unavailable | Right: AI Pool)
// ---------------------------------------------------------------------------
class AddGearModalComponent::DualListModel final : public juce::ListBoxModel {
public:
    DualListModel(AddGearModalComponent& o, bool isRightAiPool)
        : owner(o), isRight(isRightAiPool) {}

    const std::vector<DualListRow>& rows() const {
        return isRight ? owner.rightRows : owner.leftRows;
    }

    int getNumRows() override { return static_cast<int>(rows().size()); }

    void paintListBoxItem(int row, juce::Graphics& g, int w, int h, bool selected) override {
        const auto& rlist = rows();
        if (row < 0 || row >= static_cast<int>(rlist.size())) return;
        const auto& dr = rlist[(size_t)row];

        if (dr.isHeader) {
            g.setColour(juce::Colour(0xff151922));
            g.fillRect(0, 0, w, h);
            g.setColour(juce::Colour(0x18ffffff));
            g.drawHorizontalLine(h - 1, 8.0f, (float)w - 8.0f);
            g.setColour(juce::Colour(0xff8e96a6));
            g.setFont(art::displayFont(10.0f, true, 0.08f));
            g.drawText(dr.headerTitle, 10, 0, w - 20, h, juce::Justification::centredLeft, true);
            return;
        }

        if (dr.itemIndex < 0 || dr.itemIndex >= static_cast<int>(owner.allPoolItems.size()))
            return;
        const auto& it = owner.allPoolItems[(size_t)dr.itemIndex];

        g.setColour(selected ? juce::Colour(0x20ffffff)
                             : ((row % 2 == 0) ? juce::Colour(0xff0d1015) : juce::Colour(0xff10141a)));
        g.fillRect(0, 0, w, h);
        if (selected) {
            g.setColour(juce::Colour(0xffe6eaf0));
            g.fillRect(0, 4, 2, h - 8);
        }

        int rightReserve = 10;
        if (it.removable) {
            // Subtle delete button on far right to uninstall user-imported gear
            auto delR = juce::Rectangle<float>((float)(w - 26), 5.0f, 18.0f, (float)h - 10.0f);
            g.setColour(juce::Colour(0x18d97777));
            g.fillRoundedRectangle(delR, 4.0f);
            g.setColour(juce::Colour(0xffd98282));
            g.setFont(art::uiFont(10.5f, true));
            g.drawText("x", delR.toNearestInt(), juce::Justification::centred, false);
            rightReserve += 26;
        }

        if (it.category.isNotEmpty()) {
            const int cw = std::min(72, std::max(42, it.category.length() * 6 + 14));
            auto catR = juce::Rectangle<float>((float)(w - rightReserve - cw), 5.0f, (float)cw, (float)h - 10.0f);
            g.setColour(juce::Colour(0x18ffffff));
            g.fillRoundedRectangle(catR, 4.0f);
            g.setColour(juce::Colour(0xff9ba4b4));
            g.setFont(art::uiFont(9.4f, true));
            g.drawText(it.category, catR.toNearestInt(), juce::Justification::centred, true);
            rightReserve += cw + 6;
        }

        g.setColour(selected ? juce::Colours::white : juce::Colour(0xffe6eaf0));
        g.setFont(art::uiFont(11.6f, false));
        g.drawText(it.label(), 14, 0, std::max(40, w - 14 - rightReserve), h, juce::Justification::centredLeft, true);
    }

    void listBoxItemClicked(int row, const juce::MouseEvent& e) override {
        const auto& rlist = rows();
        if (row < 0 || row >= static_cast<int>(rlist.size())) return;
        const auto& dr = rlist[(size_t)row];
        if (dr.isHeader || dr.itemIndex < 0) return;
        const auto& it = owner.allPoolItems[(size_t)dr.itemIndex];
        const int w = isRight ? owner.rightListBox.getWidth() : owner.leftListBox.getWidth();
        if (it.removable && e.x >= w - 30) {
            owner.removeGearPoolDeviceAsync(it.name);
        }
    }

    void listBoxItemDoubleClicked(int row, const juce::MouseEvent&) override {
        const auto& rlist = rows();
        if (row < 0 || row >= static_cast<int>(rlist.size())) return;
        const auto& dr = rlist[(size_t)row];
        if (dr.isHeader || dr.itemIndex < 0) return;
        const auto& it = owner.allPoolItems[(size_t)dr.itemIndex];
        owner.moveItemToAiPool(it.name, !isRight);
    }

private:
    AddGearModalComponent& owner;
    bool isRight = false;
};

// ---------------------------------------------------------------------------
// AddGearModalComponent ("Gear Settings" — Embedded in RigBot)
// ---------------------------------------------------------------------------
AddGearModalComponent::AddGearModalComponent(PedaLMProcessor& proc,
                                             std::function<void()> onPoolUpdatedCb,
                                             std::function<void()> onCloseCb)
    : processor(proc),
      onPoolUpdated(std::move(onPoolUpdatedCb)),
      onClose(std::move(onCloseCb)) {
    setLookAndFeel(&scrollLnf);
    setWantsKeyboardFocus(true);

    closeBtn.onClick = [this]() { if (onClose) onClose(); };
    addAndMakeVisible(closeBtn);

    tabAddGearBtn.onClick = [this]() { setActiveTab(0); };
    tabAccessBtn.onClick = [this]() { setActiveTab(1); };
    addAndMakeVisible(tabAddGearBtn);
    addAndMakeVisible(tabAccessBtn);

    // Tab 0 ONLY: Compact VST Folders manager ('+' icon button + folder list + Rescan)
    addFolderBtn.setBordered(true);
    addFolderBtn.setCornerRadius(4.0f);
    addFolderBtn.onClick = [this]() { addCustomFolder(); };
    rescanBtn.onClick = [this]() { runFullRescanAsync(); };
    addAndMakeVisible(addFolderBtn);
    addAndMakeVisible(rescanBtn);

    folderListModel = std::make_unique<FolderListModel>(*this);
    folderListBox.setModel(folderListModel.get());
    folderListBox.setRowHeight(26);
    folderListBox.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xff0b0e13));
    folderListBox.setColour(juce::ListBox::outlineColourId, juce::Colour(0x1cffffff));
    folderListBox.setOutlineThickness(1);
    folderListBox.getViewport()->setScrollBarThickness(5);
    folderListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(&scrollLnf);
    addAndMakeVisible(folderListBox);

    // Tab 0 Controls
    pluginSearchInput.setJustification(juce::Justification::centredLeft);
    pluginSearchInput.setIndents(7, 0);
    pluginSearchInput.setTextToShowWhenEmpty("Search...", juce::Colour(0xff5f6878));
    pluginSearchInput.setFont(art::uiFont(11.6f));
    pluginSearchInput.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff0d1015));
    pluginSearchInput.setColour(juce::TextEditor::textColourId, juce::Colour(0xffe6eaf0));
    pluginSearchInput.setColour(juce::TextEditor::outlineColourId, juce::Colour(0x1cffffff));
    pluginSearchInput.setColour(juce::TextEditor::focusedOutlineColourId, juce::Colour(0x44ffffff));
    pluginSearchInput.onTextChange = [this]() { applyPluginFilter(); };
    addAndMakeVisible(pluginSearchInput);

    formatFilterBox.addItem("All", 1);
    formatFilterBox.addItem("New", 2);
    formatFilterBox.addItem("Added", 3);
    formatFilterBox.setSelectedId(1, juce::dontSendNotification);
    formatFilterBox.onChange = [this]() { applyPluginFilter(); };
    addAndMakeVisible(formatFilterBox);

    pluginListModel = std::make_unique<PluginListModel>(*this);
    pluginListBox.setModel(pluginListModel.get());
    pluginListBox.setRowHeight(42);
    pluginListBox.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xff0d1015));
    pluginListBox.setColour(juce::ListBox::outlineColourId, juce::Colour(0x18ffffff));
    pluginListBox.setOutlineThickness(1);
    pluginListBox.getViewport()->setScrollBarThickness(5);
    pluginListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(&scrollLnf);
    addAndMakeVisible(pluginListBox);

    inspectTitleLabel.setFont(art::displayFont(13.4f, true, 0.03f));
    inspectTitleLabel.setColour(juce::Label::textColourId, juce::Colour(0xfff1f4f9));
    inspectTitleLabel.setText("Select a plugin", juce::dontSendNotification);
    addAndMakeVisible(inspectTitleLabel);

    inspectSubtitleLabel.setFont(art::uiFont(10.8f));
    inspectSubtitleLabel.setColour(juce::Label::textColourId, juce::Colour(0xff7f8899));
    inspectSubtitleLabel.setText("", juce::dontSendNotification);
    addAndMakeVisible(inspectSubtitleLabel);

    slicesViewport.setViewedComponent(&slicesContainer, false);
    slicesViewport.setScrollBarsShown(true, false);
    slicesViewport.setScrollBarThickness(5);
    slicesViewport.getVerticalScrollBar().setLookAndFeel(&scrollLnf);
    addAndMakeVisible(slicesViewport);

    selectAllBtn.onClick = [this]() {
        for (auto& s : proposedSlices) s.selected = true;
        for (auto* row : sliceRows) row->syncCheckboxFromItem();
    };
    selectNoneBtn.onClick = [this]() {
        for (auto& s : proposedSlices) s.selected = false;
        for (auto* row : sliceRows) row->syncCheckboxFromItem();
    };
    addAndMakeVisible(selectAllBtn);
    addAndMakeVisible(selectNoneBtn);

    fastModeToggle.setColour(juce::ToggleButton::textColourId, juce::Colour(0xff9ba4b4));
    addAndMakeVisible(fastModeToggle);

    customCategories.add("User");
    importCategoryBox.addItem("User", 1);
    importCategoryBox.setSelectedId(1, juce::dontSendNotification);
    addAndMakeVisible(importCategoryBox);

    newCatBtn.onClick = [this]() {
        creatingNewCat = !creatingNewCat;
        newCatInput.clear();
        resized();
        if (creatingNewCat) newCatInput.grabKeyboardFocus();
    };
    addAndMakeVisible(newCatBtn);

    newCatInput.setJustification(juce::Justification::centredLeft);
    newCatInput.setIndents(7, 0);
    newCatInput.setTextToShowWhenEmpty("Category...", juce::Colour(0xff5f6878));
    newCatInput.setFont(art::uiFont(11.2f));
    newCatInput.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff0d1015));
    newCatInput.setColour(juce::TextEditor::textColourId, juce::Colour(0xffe6eaf0));
    newCatInput.setColour(juce::TextEditor::outlineColourId, juce::Colour(0x28ffffff));
    newCatInput.onReturnKey = [this]() {
        const auto nm = newCatInput.getText().trim();
        creatingNewCat = false;
        resized();
        if (nm.isNotEmpty()) createCustomCategoryAsync(nm);
    };
    newCatInput.onEscapeKey = [this]() {
        creatingNewCat = false;
        resized();
    };
    addChildComponent(newCatInput);

    newCatConfirmBtn.setPrimary(true);
    newCatConfirmBtn.onClick = [this]() {
        const auto nm = newCatInput.getText().trim();
        creatingNewCat = false;
        resized();
        if (nm.isNotEmpty()) createCustomCategoryAsync(nm);
    };
    addChildComponent(newCatConfirmBtn);

    addSlicesBtn.setPrimary(true);
    addSlicesBtn.onClick = [this]() { submitSelectedSlicesAsync(); };
    addAndMakeVisible(addSlicesBtn);

    // Tab 1: AI Accessibility (Pool Configs + Dual-List)
    poolConfigBox.onChange = [this]() {
        const auto chosen = poolConfigBox.getText().trim();
        if (chosen.isNotEmpty() && chosen != activePoolConfig)
            selectPoolConfigAsync(chosen);
    };
    addChildComponent(poolConfigBox);

    newConfigBtn.onClick = [this]() {
        creatingNewConfig = true;
        newConfigInput.clear();
        resized();
        newConfigInput.grabKeyboardFocus();
    };
    addChildComponent(newConfigBtn);

    deleteConfigBtn.setDanger(true);
    deleteConfigBtn.onClick = [this]() { deleteActivePoolConfigAsync(); };
    addChildComponent(deleteConfigBtn);

    newConfigInput.setJustification(juce::Justification::centredLeft);
    newConfigInput.setIndents(7, 0);
    newConfigInput.setTextToShowWhenEmpty("Config name...", juce::Colour(0xff5f6878));
    newConfigInput.setFont(art::uiFont(11.4f));
    newConfigInput.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff0d1015));
    newConfigInput.setColour(juce::TextEditor::textColourId, juce::Colour(0xffe6eaf0));
    newConfigInput.setColour(juce::TextEditor::outlineColourId, juce::Colour(0x28ffffff));
    newConfigInput.onReturnKey = [this]() {
        const auto nm = newConfigInput.getText().trim();
        creatingNewConfig = false;
        resized();
        if (nm.isNotEmpty()) createNewPoolConfigAsync(nm);
    };
    newConfigInput.onEscapeKey = [this]() {
        creatingNewConfig = false;
        resized();
    };
    addChildComponent(newConfigInput);

    newConfigConfirmBtn.setPrimary(true);
    newConfigConfirmBtn.onClick = [this]() {
        const auto nm = newConfigInput.getText().trim();
        creatingNewConfig = false;
        resized();
        if (nm.isNotEmpty()) createNewPoolConfigAsync(nm);
    };
    addChildComponent(newConfigConfirmBtn);

    newConfigCancelBtn.onClick = [this]() {
        creatingNewConfig = false;
        resized();
    };
    addChildComponent(newConfigCancelBtn);

    accessSearchInput.setJustification(juce::Justification::centredLeft);
    accessSearchInput.setIndents(7, 0);
    accessSearchInput.setTextToShowWhenEmpty("Search...", juce::Colour(0xff5f6878));
    accessSearchInput.setFont(art::uiFont(11.6f));
    accessSearchInput.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff0d1015));
    accessSearchInput.setColour(juce::TextEditor::textColourId, juce::Colour(0xffe6eaf0));
    accessSearchInput.setColour(juce::TextEditor::outlineColourId, juce::Colour(0x1cffffff));
    accessSearchInput.onTextChange = [this]() { rebuildDualLists(); };
    addChildComponent(accessSearchInput);

    accessTypeFilterBox.onChange = [this]() { rebuildDualLists(); };
    addChildComponent(accessTypeFilterBox);

    leftPaneHeader.setFont(art::displayFont(11.2f, true, 0.05f));
    leftPaneHeader.setColour(juce::Label::textColourId, juce::Colour(0xff9ba4b4));
    leftPaneHeader.setText("Unavailable", juce::dontSendNotification);
    addChildComponent(leftPaneHeader);

    rightPaneHeader.setFont(art::displayFont(11.2f, true, 0.05f));
    rightPaneHeader.setColour(juce::Label::textColourId, juce::Colour(0xfff1f4f9));
    rightPaneHeader.setText("AI Pool", juce::dontSendNotification);
    addChildComponent(rightPaneHeader);

    leftListModel = std::make_unique<DualListModel>(*this, false);
    leftListBox.setModel(leftListModel.get());
    leftListBox.setRowHeight(30);
    leftListBox.setMultipleSelectionEnabled(true);
    leftListBox.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xff0d1015));
    leftListBox.setColour(juce::ListBox::outlineColourId, juce::Colour(0x18ffffff));
    leftListBox.setOutlineThickness(1);
    leftListBox.getViewport()->setScrollBarThickness(5);
    leftListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(&scrollLnf);
    addChildComponent(leftListBox);

    rightListModel = std::make_unique<DualListModel>(*this, true);
    rightListBox.setModel(rightListModel.get());
    rightListBox.setRowHeight(30);
    rightListBox.setMultipleSelectionEnabled(true);
    rightListBox.setColour(juce::ListBox::backgroundColourId, juce::Colour(0xff0d1015));
    rightListBox.setColour(juce::ListBox::outlineColourId, juce::Colour(0x22ffffff));
    rightListBox.setOutlineThickness(1);
    rightListBox.getViewport()->setScrollBarThickness(5);
    rightListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(&scrollLnf);
    addChildComponent(rightListBox);

    moveRightBtn.setPrimary(true);
    moveRightBtn.onClick = [this]() { moveSelectedToAiPool(); };
    moveLeftBtn.onClick = [this]() { moveSelectedToUnavailable(); };
    moveAllRightBtn.onClick = [this]() { moveAllFilteredToAiPool(); };
    moveAllLeftBtn.onClick = [this]() { clearAiPool(); };
    addChildComponent(moveRightBtn);
    addChildComponent(moveLeftBtn);
    addChildComponent(moveAllRightBtn);
    addChildComponent(moveAllLeftBtn);

    statusLabel.setFont(art::uiFont(10.6f));
    statusLabel.setColour(juce::Label::textColourId, juce::Colour(0xff7f8899));
    statusLabel.setText("Ready", juce::dontSendNotification);
    addAndMakeVisible(statusLabel);

    refreshCategoryCombos();
    setActiveTab(0);
    startTimerHz(2);
}

AddGearModalComponent::~AddGearModalComponent() {
    stopTimer();
    pluginListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(nullptr);
    folderListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(nullptr);
    leftListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(nullptr);
    rightListBox.getViewport()->getVerticalScrollBar().setLookAndFeel(nullptr);
    slicesViewport.getVerticalScrollBar().setLookAndFeel(nullptr);
    setLookAndFeel(nullptr);
    pluginListBox.setModel(nullptr);
    folderListBox.setModel(nullptr);
    leftListBox.setModel(nullptr);
    rightListBox.setModel(nullptr);
}

void AddGearModalComponent::setActiveTab(int tabIdx) {
    activeTab = tabIdx;
    const bool isAdd = (activeTab == 0);
    tabAddGearBtn.setSelected(isAdd);
    tabAccessBtn.setSelected(!isAdd);

    addFolderBtn.setVisible(isAdd);
    rescanBtn.setVisible(isAdd);
    folderListBox.setVisible(isAdd);
    pluginSearchInput.setVisible(isAdd);
    formatFilterBox.setVisible(isAdd);
    pluginListBox.setVisible(isAdd);
    inspectTitleLabel.setVisible(isAdd);
    inspectSubtitleLabel.setVisible(isAdd);
    slicesViewport.setVisible(isAdd);
    selectAllBtn.setVisible(isAdd);
    selectNoneBtn.setVisible(isAdd);
    fastModeToggle.setVisible(isAdd);
    importCategoryBox.setVisible(isAdd && !creatingNewCat);
    newCatBtn.setVisible(isAdd && !creatingNewCat);
    newCatInput.setVisible(isAdd && creatingNewCat);
    newCatConfirmBtn.setVisible(isAdd && creatingNewCat);
    addSlicesBtn.setVisible(isAdd);

    const bool isAcc = !isAdd;
    poolConfigBox.setVisible(isAcc && !creatingNewConfig);
    newConfigBtn.setVisible(isAcc && !creatingNewConfig);
    deleteConfigBtn.setVisible(isAcc && !creatingNewConfig);
    newConfigInput.setVisible(isAcc && creatingNewConfig);
    newConfigConfirmBtn.setVisible(isAcc && creatingNewConfig);
    newConfigCancelBtn.setVisible(isAcc && creatingNewConfig);

    accessSearchInput.setVisible(isAcc);
    accessTypeFilterBox.setVisible(isAcc);
    leftPaneHeader.setVisible(isAcc);
    rightPaneHeader.setVisible(isAcc);
    leftListBox.setVisible(isAcc);
    rightListBox.setVisible(isAcc);
    moveRightBtn.setVisible(isAcc);
    moveLeftBtn.setVisible(isAcc);
    moveAllRightBtn.setVisible(isAcc);
    moveAllLeftBtn.setVisible(isAcc);

    if (isAcc)
        fetchGearPoolAsync();
    resized();
    repaint();
}

void AddGearModalComponent::paint(juce::Graphics& g) {
    auto r = getLocalBounds().toFloat().reduced(2.0f);
    g.setColour(juce::Colour(0x58000000));
    g.fillRoundedRectangle(r.translated(0.0f, 6.0f), 8.0f);
    g.setColour(juce::Colour(0xf812151b));
    g.fillRoundedRectangle(r, 8.0f);
    g.setColour(juce::Colour(0x22ffffff));
    g.drawRoundedRectangle(r.reduced(0.5f), 8.0f, 1.0f);

    // Clean modal title ("Gear Settings")
    g.setColour(juce::Colour(0xfff1f4f9));
    g.setFont(art::displayFont(14.5f, true, 0.04f));
    g.drawText("Gear Settings", static_cast<int>(r.getX()) + 18, static_cast<int>(r.getY()) + 12, 240, 24,
               juce::Justification::centredLeft);

    // Full-width Tab Strip baseline divider separating Tabs from Tab Content Panel below
    g.setColour(juce::Colour(0x20ffffff));
    g.drawHorizontalLine(tabDividerY, r.getX() + 16.0f, r.getRight() - 16.0f);

    // Tab 0 ONLY: quiet "VST FOLDERS" section caption inside Add new gear panel
    if (activeTab == 0 && !foldersHeaderRect.isEmpty()) {
        g.setColour(juce::Colour(0xff7f8899));
        g.setFont(art::displayFont(10.0f, true, 0.08f));
        g.drawText("VST FOLDERS", foldersHeaderRect, juce::Justification::centredLeft, false);
    }

    if (activeTab == 0 && !inspectedEligible && inspectedRejectReason.isNotEmpty()) {
        auto nr = slicesViewport.getBounds().toFloat().reduced(4.0f, 8.0f).withHeight(90.0f);
        g.setColour(juce::Colour(0xff161920));
        g.fillRoundedRectangle(nr, 6.0f);
        g.setColour(juce::Colour(0x3ad97777));
        g.drawRoundedRectangle(nr.reduced(0.5f), 6.0f, 1.0f);
        g.setColour(juce::Colour(0xffe5a0a0));
        g.setFont(art::uiFont(12.0f, true));
        g.drawText("Not supported", nr.reduced(14.0f, 12.0f).removeFromTop(18.0f).toNearestInt(),
                   juce::Justification::centredLeft);
        g.setColour(juce::Colour(0xff9ba4b4));
        g.setFont(art::uiFont(11.3f));
        g.drawFittedText(inspectedRejectReason, nr.reduced(14.0f, 12.0f).withTrimmedTop(24.0f).toNearestInt(),
                         juce::Justification::topLeft, 3, 1.0f);
    }
}

void AddGearModalComponent::resized() {
    auto r = getLocalBounds().reduced(20, 16);
    auto hdr = r.removeFromTop(28);
    closeBtn.setBounds(hdr.removeFromRight(28));

    r.removeFromTop(8);

    // True Tab Strip row (ONLY the two Tabs controlling the content panel below!)
    auto tabBar = r.removeFromTop(34);
    tabAddGearBtn.setBounds(tabBar.removeFromLeft(144));
    tabBar.removeFromLeft(6);
    tabAccessBtn.setBounds(tabBar.removeFromLeft(160));
    tabDividerY = tabBar.getBottom();

    r.removeFromTop(10);
    statusLabel.setBounds(r.removeFromBottom(20));
    r.removeFromBottom(6);

    if (activeTab == 0) {
        // Tab 0 ONLY: VST Folders manager header ('VST FOLDERS' + compact '+' icon button + Rescan) + list
        auto fHdr = r.removeFromTop(26);
        foldersHeaderRect = fHdr.removeFromLeft(102);
        fHdr.removeFromLeft(2);
        addFolderBtn.setBounds(fHdr.removeFromLeft(26));
        rescanBtn.setBounds(fHdr.removeFromRight(76));

        r.removeFromTop(6);
        const int fh = juce::jlimit(56, 86, static_cast<int>(scanFolders.size()) * 26 + 4);
        folderListBox.setBounds(r.removeFromTop(fh));
        r.removeFromTop(10);

        const int leftW = std::max(300, r.getWidth() * 38 / 100);
        auto left = r.removeFromLeft(leftW);
        r.removeFromLeft(16);
        auto right = r;

        auto lTop = left.removeFromTop(30);
        formatFilterBox.setBounds(lTop.removeFromRight(88));
        lTop.removeFromRight(6);
        pluginSearchInput.setBounds(lTop);
        left.removeFromTop(6);
        pluginListBox.setBounds(left);

        inspectTitleLabel.setBounds(right.removeFromTop(24));
        inspectSubtitleLabel.setBounds(right.removeFromTop(18));
        right.removeFromTop(6);

        auto rBot = right.removeFromBottom(32);
        selectAllBtn.setBounds(rBot.removeFromLeft(46));
        rBot.removeFromLeft(6);
        selectNoneBtn.setBounds(rBot.removeFromLeft(56));
        rBot.removeFromLeft(8);
        fastModeToggle.setBounds(rBot.removeFromLeft(66));

        addSlicesBtn.setBounds(rBot.removeFromRight(82));
        rBot.removeFromRight(8);
        if (creatingNewCat) {
            newCatConfirmBtn.setBounds(rBot.removeFromRight(44));
            rBot.removeFromRight(5);
            newCatInput.setBounds(rBot.removeFromRight(130));
        } else {
            newCatBtn.setBounds(rBot.removeFromRight(56));
            rBot.removeFromRight(6);
            importCategoryBox.setBounds(rBot.removeFromRight(108));
        }
        importCategoryBox.setVisible(!creatingNewCat);
        newCatBtn.setVisible(!creatingNewCat);
        newCatInput.setVisible(creatingNewCat);
        newCatConfirmBtn.setVisible(creatingNewCat);

        right.removeFromBottom(6);
        slicesViewport.setBounds(right);
        rebuildSliceRows();
    } else {
        foldersHeaderRect = {};

        // Tab 1 ONLY: Unified search + type filter + Pool Config toolbar (ZERO VST folder controls!)
        auto fTop = r.removeFromTop(30);
        if (creatingNewConfig) {
            newConfigCancelBtn.setBounds(fTop.removeFromRight(68));
            fTop.removeFromRight(6);
            newConfigConfirmBtn.setBounds(fTop.removeFromRight(72));
            fTop.removeFromRight(6);
            newConfigInput.setBounds(fTop.removeFromRight(174));
        } else {
            deleteConfigBtn.setBounds(fTop.removeFromRight(68));
            fTop.removeFromRight(6);
            newConfigBtn.setBounds(fTop.removeFromRight(64));
            fTop.removeFromRight(6);
            poolConfigBox.setBounds(fTop.removeFromRight(174));
        }
        poolConfigBox.setVisible(!creatingNewConfig);
        newConfigBtn.setVisible(!creatingNewConfig);
        deleteConfigBtn.setVisible(!creatingNewConfig);
        newConfigInput.setVisible(creatingNewConfig);
        newConfigConfirmBtn.setVisible(creatingNewConfig);
        newConfigCancelBtn.setVisible(creatingNewConfig);

        fTop.removeFromRight(12);
        accessSearchInput.setBounds(fTop.removeFromLeft(std::min(250, std::max(140, fTop.getWidth() - 140))));
        fTop.removeFromLeft(8);
        accessTypeFilterBox.setBounds(fTop.removeFromLeft(132));
        r.removeFromTop(8);

        const int midW = 60;
        const int paneW = (r.getWidth() - midW - 18) / 2;
        auto leftCol = r.removeFromLeft(paneW);
        r.removeFromLeft(9);
        auto midCol = r.removeFromLeft(midW);
        r.removeFromLeft(9);
        auto rightCol = r;

        leftPaneHeader.setBounds(leftCol.removeFromTop(24));
        leftCol.removeFromTop(4);
        leftListBox.setBounds(leftCol);

        rightPaneHeader.setBounds(rightCol.removeFromTop(24));
        rightCol.removeFromTop(4);
        rightListBox.setBounds(rightCol);

        const int btnH = 30;
        const int gap = 8;
        const int totalH = btnH * 4 + gap * 3;
        int cy = midCol.getY() + 28 + std::max(0, (midCol.getHeight() - 28 - totalH) / 2);
        moveRightBtn.setBounds(midCol.getX(), cy, midW, btnH); cy += btnH + gap;
        moveLeftBtn.setBounds(midCol.getX(), cy, midW, btnH); cy += btnH + gap;
        moveAllRightBtn.setBounds(midCol.getX(), cy, midW, btnH); cy += btnH + gap;
        moveAllLeftBtn.setBounds(midCol.getX(), cy, midW, btnH);
    }
}

void AddGearModalComponent::refreshAll() {
    fetchPluginsAndPathsAsync();
    fetchGearPoolAsync();
}

bool AddGearModalComponent::keyPressed(const juce::KeyPress& key) {
    if (key == juce::KeyPress::escapeKey) {
        if (creatingNewConfig) { creatingNewConfig = false; resized(); return true; }
        if (creatingNewCat) { creatingNewCat = false; resized(); return true; }
        if (onClose) onClose();
        return true;
    }
    return false;
}

void AddGearModalComponent::refreshCategoryCombos() {
    const auto prevImport = importCategoryBox.getText();
    importCategoryBox.clear(juce::dontSendNotification);
    int id = 1;
    int selId = 1;
    for (const auto& c : customCategories) {
        importCategoryBox.addItem(c, id);
        if (c == prevImport) selId = id;
        ++id;
    }
    if (id == 1)
        importCategoryBox.addItem("User", 1);
    importCategoryBox.setSelectedId(selId, juce::dontSendNotification);

    const auto prevFilter = accessTypeFilterBox.getText();
    accessTypeFilterBox.clear(juce::dontSendNotification);
    accessTypeFilterBox.addItem("All Types", 1);
    int fid = 2;
    int fSel = 1;
    for (int i = 0; i < 9; ++i) {
        accessTypeFilterBox.addItem(kSlotDisplayNames[i], fid);
        if (prevFilter == kSlotDisplayNames[i]) fSel = fid;
        ++fid;
    }
    for (const auto& c : customCategories) {
        accessTypeFilterBox.addItem(c, fid);
        if (prevFilter == c) fSel = fid;
        ++fid;
    }
    accessTypeFilterBox.setSelectedId(fSel, juce::dontSendNotification);
}

void AddGearModalComponent::refreshPoolConfigCombo() {
    poolConfigBox.clear(juce::dontSendNotification);
    int id = 1;
    int selId = 1;
    bool activeBuiltin = true;
    for (const auto& pc : poolConfigs) {
        poolConfigBox.addItem(pc.name, id);
        if (pc.name == activePoolConfig) {
            selId = id;
            activeBuiltin = pc.builtin;
        }
        ++id;
    }
    if (id == 1)
        poolConfigBox.addItem("Default", 1);
    poolConfigBox.setSelectedId(selId, juce::dontSendNotification);
    deleteConfigBtn.setEnabled(!activeBuiltin);
}

void AddGearModalComponent::applyPluginFilter() {
    filteredPluginIndices.clear();
    const auto q = pluginSearchInput.getText().trim().toLowerCase();
    const int fId = formatFilterBox.getSelectedId();

    for (int i = 0; i < (int)allPlugins.size(); ++i) {
        const auto& it = allPlugins[(size_t)i];
        if (fId == 2 && it.status != "available") continue;
        if (fId == 3 && it.status != "user_sliced") continue;
        if (q.isNotEmpty()) {
            const auto blob = (it.name + " " + it.manufacturer + " " + it.bundle).toLowerCase();
            if (!blob.contains(q)) continue;
        }
        filteredPluginIndices.push_back(i);
    }
    pluginListBox.updateContent();
    pluginListBox.repaint();
}

void AddGearModalComponent::rebuildDualLists() {
    leftRows.clear();
    rightRows.clear();

    const auto q = accessSearchInput.getText().trim().toLowerCase();
    const int fId = accessTypeFilterBox.getSelectedId();
    const auto fTxt = accessTypeFilterBox.getText();

    std::map<int, std::vector<int>> leftBySlot, rightBySlot;
    int leftCnt = 0, rightCnt = 0;

    for (int i = 0; i < static_cast<int>(allPoolItems.size()); ++i) {
        const auto& it = allPoolItems[(size_t)i];
        if (fId >= 2 && fId <= 10) {
            if (!it.slot.equalsIgnoreCase(kSlotNames[fId - 2]))
                continue;
        } else if (fId > 10) {
            if (fTxt.equalsIgnoreCase("User")) {
                if (it.kind != "user_vst3_slice") continue;
            } else if (!it.category.equalsIgnoreCase(fTxt)) {
                continue;
            }
        }
        if (q.isNotEmpty()) {
            const auto blob = (it.displayName + " " + it.name + " " + it.hardwareModel + " " + it.slot + " " + it.category + " " + it.bundle).toLowerCase();
            if (!blob.contains(q)) continue;
        }
        const int sIdx = slotOrderIndex(it.slot);
        if (it.inAiPool) {
            rightBySlot[sIdx].push_back(i);
            ++rightCnt;
        } else {
            leftBySlot[sIdx].push_back(i);
            ++leftCnt;
        }
    }

    auto populateGrouped = [&](const std::map<int, std::vector<int>>& groups, std::vector<DualListRow>& dest) {
        for (const auto& [sIdx, idxs] : groups) {
            if (idxs.empty()) continue;
            DualListRow hdr;
            hdr.isHeader = true;
            hdr.headerTitle = (sIdx >= 0 && sIdx < 9 ? juce::String(kSlotDisplayNames[sIdx]) : juce::String("OTHER"))
                            + "  (" + juce::String((int)idxs.size()) + ")";
            dest.push_back(std::move(hdr));

            auto sorted = idxs;
            std::sort(sorted.begin(), sorted.end(), [&](int a, int b) {
                return allPoolItems[(size_t)a].label().compareIgnoreCase(allPoolItems[(size_t)b].label()) < 0;
            });
            for (int idx : sorted) {
                DualListRow r;
                r.isHeader = false;
                r.itemIndex = idx;
                dest.push_back(std::move(r));
            }
        }
    };

    populateGrouped(leftBySlot, leftRows);
    populateGrouped(rightBySlot, rightRows);

    leftPaneHeader.setText("Unavailable (" + juce::String(leftCnt) + ")", juce::dontSendNotification);
    rightPaneHeader.setText("AI Pool (" + juce::String(rightCnt) + ")", juce::dontSendNotification);
    if (activeTab == 1)
        statusLabel.setText(activePoolConfig + "  (" + juce::String(rightCnt) + " active)", juce::dontSendNotification);
    leftListBox.deselectAllRows();
    rightListBox.deselectAllRows();
    leftListBox.updateContent();
    rightListBox.updateContent();
    leftListBox.repaint();
    rightListBox.repaint();
}

void AddGearModalComponent::rebuildSliceRows() {
    sliceRows.clear();
    const int rowH = 38;
    const int w = std::max(360, slicesViewport.getWidth() - 12);
    int y = 2;
    for (auto& sl : proposedSlices) {
        auto* r = new SliceRowComponent(sl);
        r->setBounds(0, y, w, rowH);
        slicesContainer.addAndMakeVisible(r);
        sliceRows.add(r);
        y += rowH + 2;
    }
    slicesContainer.setSize(w, std::max(slicesViewport.getHeight(), y + 6));
}

void AddGearModalComponent::fetchPluginsAndPathsAsync() {
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    const auto url = processor.getBackendUrl() + "/api/scanner/plugins";
    processor.runBackgroundTask([safeThis, procDown, url]() {
        if (procDown->load(std::memory_order_acquire)) return;
        const auto res = httpGetJson(url, 12000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, res]() {
            if (safeThis == nullptr) return;
            if (!res.ok || !res.json.isObject()) {
                safeThis->statusLabel.setText("Unavailable", juce::dontSendNotification);
                return;
            }
            auto* obj = res.json.getDynamicObject();
            safeThis->allPlugins.clear();
            if (auto* arr = obj->getProperty("plugins").getArray()) {
                for (const auto& pv : *arr) {
                    if (auto* po = pv.getDynamicObject()) {
                        DiscoveredPluginItem it;
                        it.name = po->getProperty("name").toString();
                        it.bundle = po->getProperty("bundle").toString();
                        it.file = po->getProperty("file").toString();
                        it.uri = po->getProperty("uri").toString();
                        it.format = po->getProperty("format").toString();
                        it.manufacturer = po->getProperty("manufacturer").toString();
                        it.category = po->getProperty("category").toString();
                        it.sourceDir = po->getProperty("source_dir").toString();
                        it.status = po->getProperty("status").toString();
                        it.sliceCount = static_cast<int>(po->getProperty("slice_count"));
                        it.activeSliceCount = static_cast<int>(po->getProperty("active_slice_count"));
                        safeThis->allPlugins.push_back(std::move(it));
                    }
                }
            }
            safeThis->scanFolders.clear();
            if (auto* pObj = obj->getProperty("paths").getDynamicObject()) {
                if (auto* ents = pObj->getProperty("entries").getArray()) {
                    for (const auto& ev : *ents) {
                        if (auto* eo = ev.getDynamicObject()) {
                            if (eo->getProperty("format").toString() != "vst3") continue;
                            ScanFolderEntry fe;
                            fe.path = eo->getProperty("path").toString();
                            fe.source = eo->getProperty("daw").toString();
                            fe.custom = static_cast<bool>(eo->getProperty("custom"));
                            fe.exists = static_cast<bool>(eo->getProperty("exists"));
                            if (fe.path.isNotEmpty())
                                safeThis->scanFolders.push_back(std::move(fe));
                        }
                    }
                }
            }
            safeThis->folderListBox.updateContent();
            safeThis->folderListBox.repaint();
            if (safeThis->activeTab == 0) safeThis->resized();

            safeThis->applyPluginFilter();
            safeThis->statusLabel.setText(juce::String((int)safeThis->allPlugins.size()) + " VST3 effects found",
                                          juce::dontSendNotification);
        });
    });
}

void AddGearModalComponent::fetchGearPoolAsync() {
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    const auto url = processor.getBackendUrl() + "/api/gear_pool";
    processor.runBackgroundTask([safeThis, procDown, url]() {
        if (procDown->load(std::memory_order_acquire)) return;
        const auto res = httpGetJson(url, 8000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, res]() {
            if (safeThis == nullptr || !res.ok || !res.json.isObject()) return;
            auto* obj = res.json.getDynamicObject();
            const auto cfgNm = obj->getProperty("active_pool_config").toString();
            safeThis->activePoolConfig = cfgNm.isNotEmpty() ? cfgNm : juce::String("Default");

            safeThis->poolConfigs.clear();
            if (auto* cfgs = obj->getProperty("pool_configs").getArray()) {
                for (const auto& cv : *cfgs) {
                    if (auto* co = cv.getDynamicObject()) {
                        PoolConfigSummary ps;
                        ps.name = co->getProperty("name").toString();
                        ps.builtin = static_cast<bool>(co->getProperty("builtin"));
                        ps.count = static_cast<int>(co->getProperty("count"));
                        if (auto* da = co->getProperty("devices").getArray())
                            for (const auto& dv : *da) ps.devices.push_back(dv.toString());
                        safeThis->poolConfigs.push_back(std::move(ps));
                    }
                }
            }

            safeThis->customCategories.clear();
            if (auto* cats = obj->getProperty("custom_categories").getArray()) {
                for (const auto& cv : *cats) {
                    const auto s = cv.toString().trim();
                    if (s.isNotEmpty()) safeThis->customCategories.addIfNotAlreadyThere(s);
                }
            }
            if (safeThis->customCategories.isEmpty())
                safeThis->customCategories.add("User");

            safeThis->allPoolItems.clear();
            if (auto* arr = obj->getProperty("items").getArray()) {
                for (const auto& iv : *arr) {
                    if (auto* io = iv.getDynamicObject()) {
                        GearPoolEntryItem e;
                        e.name = io->getProperty("name").toString();
                        e.displayName = io->getProperty("display_name").toString();
                        e.officialName = io->getProperty("official_name").toString();
                        e.hardwareModel = io->getProperty("hardware_model").toString();
                        if (e.displayName.isEmpty()) e.displayName = e.name;
                        e.kind = io->getProperty("kind").toString();
                        e.slot = io->getProperty("slot").toString();
                        e.category = io->getProperty("category").toString();
                        e.bundle = io->getProperty("bundle").toString();
                        e.nKnobs = static_cast<int>(io->getProperty("n_knobs"));
                        e.inAiPool = io->hasProperty("in_ai_pool")
                                         ? static_cast<bool>(io->getProperty("in_ai_pool"))
                                         : static_cast<bool>(io->getProperty("enabled"));
                        e.removable = static_cast<bool>(io->getProperty("removable"));
                        safeThis->allPoolItems.push_back(std::move(e));
                    }
                }
            }
            safeThis->refreshCategoryCombos();
            safeThis->refreshPoolConfigCombo();
            safeThis->rebuildDualLists();
        });
    });
}

void AddGearModalComponent::inspectPluginAtFilteredIndex(int filteredRow) {
    if (filteredRow < 0 || filteredRow >= (int)filteredPluginIndices.size())
        return;
    selectedPluginRow = filteredRow;
    const auto it = allPlugins[(size_t)filteredPluginIndices[(size_t)filteredRow]];

    inspectTitleLabel.setText(it.name, juce::dontSendNotification);
    inspectSubtitleLabel.setText("Inspecting...", juce::dontSendNotification);
    statusLabel.setText("Inspecting " + it.name + "...", juce::dontSendNotification);

    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("file", it.file);
    req->setProperty("uri", it.uri);
    req->setProperty("name", it.name);
    req->setProperty("manufacturer", it.manufacturer);
    req->setProperty("category", it.category);
    req->setProperty("format", it.format);
    juce::var payload(req.release());

    const auto url = processor.getBackendUrl() + "/api/scanner/inspect";
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload, it]() {
        if (procDown->load(std::memory_order_acquire)) return;
        const auto res = httpPostJson(url, payload, 45000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, res, it]() {
            if (safeThis == nullptr) return;
            if (!res.ok || !res.json.isObject()) {
                safeThis->inspectTitleLabel.setText(it.name, juce::dontSendNotification);
                safeThis->inspectSubtitleLabel.setText("Inspect failed", juce::dontSendNotification);
                safeThis->statusLabel.setText("Error: " + res.error.substring(0, 120), juce::dontSendNotification);
                return;
            }
            auto* obj = res.json.getDynamicObject();
            safeThis->inspectedFile = obj->getProperty("file").toString();
            safeThis->inspectedSourceKind = obj->getProperty("source_kind").toString();
            safeThis->inspectedEligible = !obj->hasProperty("eligible") || static_cast<bool>(obj->getProperty("eligible"));
            safeThis->inspectedRejectReason = obj->getProperty("reject_reason").toString();
            const int pCount = static_cast<int>(obj->getProperty("param_count"));

            safeThis->proposedSlices.clear();
            if (!safeThis->inspectedEligible) {
                safeThis->inspectTitleLabel.setText(it.name, juce::dontSendNotification);
                safeThis->inspectSubtitleLabel.setText("Not supported", juce::dontSendNotification);
                safeThis->addSlicesBtn.setEnabled(false);
                safeThis->rebuildSliceRows();
                safeThis->statusLabel.setText(safeThis->inspectedRejectReason, juce::dontSendNotification);
                safeThis->repaint();
                return;
            }
            safeThis->addSlicesBtn.setEnabled(true);
            if (auto* arr = obj->getProperty("slices").getArray()) {
                for (const auto& sv : *arr) {
                    if (auto* so = sv.getDynamicObject()) {
                        ProposedSliceItem sl;
                        sl.rawJson = sv;
                        sl.sliceId = so->getProperty("slice_id").toString();
                        sl.name = so->getProperty("name").toString();
                        sl.officialName = so->getProperty("official_name").toString();
                        sl.slot = so->getProperty("slot").toString();
                        sl.selected = static_cast<bool>(so->getProperty("selected"));
                        sl.alreadyInPool = static_cast<bool>(so->getProperty("already_in_pool"));
                        sl.isWholePlugin = static_cast<bool>(so->getProperty("is_whole_plugin"));
                        juce::StringArray ks;
                        if (auto* ka = so->getProperty("knobs").getArray()) {
                            for (int i = 0; i < std::min(5, ka->size()); ++i) {
                                if (auto* ko = (*ka)[i].getDynamicObject())
                                    ks.add(ko->getProperty("symbol").toString());
                            }
                        }
                        sl.knobsPreview = ks.joinIntoString(", ");
                        safeThis->proposedSlices.push_back(std::move(sl));
                    }
                }
            }

            safeThis->inspectTitleLabel.setText(it.name, juce::dontSendNotification);
            safeThis->inspectSubtitleLabel.setText(
                juce::String((int)safeThis->proposedSlices.size()) + (safeThis->proposedSlices.size() > 1 ? " modules  " : " module  ")
                + juce::String(pCount) + " params",
                juce::dontSendNotification);
            safeThis->rebuildSliceRows();
            safeThis->statusLabel.setText("Ready", juce::dontSendNotification);
            safeThis->repaint();
        });
    });
}

void AddGearModalComponent::submitSelectedSlicesAsync() {
    if (busy.exchange(true)) return;
    if (proposedSlices.empty()) {
        busy.store(false);
        return;
    }

    const auto targetCat = importCategoryBox.getText().trim().isNotEmpty()
                               ? importCategoryBox.getText().trim()
                               : juce::String("User");
    juce::Array<juce::var> sliceArr;
    int selCount = 0;
    for (const auto& sl : proposedSlices) {
        if (!sl.selected) continue;
        ++selCount;
        juce::var cloned = sl.rawJson.clone();
        if (auto* so = cloned.getDynamicObject()) {
            so->setProperty("name", sl.name);
            so->setProperty("slot", sl.slot);
            so->setProperty("category", targetCat);
            so->setProperty("selected", true);
        }
        sliceArr.add(cloned);
    }

    if (selCount == 0) {
        statusLabel.setText("Select at least one module", juce::dontSendNotification);
        busy.store(false);
        return;
    }

    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("file", inspectedFile);
    req->setProperty("category", targetCat);
    req->setProperty("slices", sliceArr);
    req->setProperty("fast_mode", fastModeToggle.getToggleState());
    req->setProperty("async_job", true);
    req->setProperty("curated_toggle", false);
    juce::var payload(req.release());

    addSlicesBtn.setEnabled(false);
    statusLabel.setText("Analyzing...", juce::dontSendNotification);

    const auto url = processor.getBackendUrl() + "/api/scanner/slice_and_add";
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload]() {
        if (procDown->load(std::memory_order_acquire)) return;
        const auto res = httpPostJson(url, payload, 30000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, res]() {
            if (safeThis == nullptr) return;
            if (!res.ok || !res.json.isObject()) {
                safeThis->addSlicesBtn.setEnabled(true);
                safeThis->busy.store(false);
                safeThis->statusLabel.setText("Error: " + res.error.substring(0, 120), juce::dontSendNotification);
                return;
            }
            auto* obj = res.json.getDynamicObject();
            safeThis->activeJobId = obj->getProperty("job_id").toString();
            safeThis->jobPollTick = 0;
            safeThis->statusLabel.setText("Analyzing...", juce::dontSendNotification);
        });
    });
}

void AddGearModalComponent::timerCallback() {
    if (activeJobId.isEmpty())
        return;

    const auto jid = activeJobId;
    const auto url = processor.getBackendUrl() + "/api/scanner/job/" + jid;
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, jid]() {
        if (procDown->load(std::memory_order_acquire)) return;
        const auto res = httpGetJson(url, 5000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, res, jid]() {
            if (safeThis == nullptr || safeThis->activeJobId != jid || !res.ok || !res.json.isObject())
                return;
            auto* obj = res.json.getDynamicObject();
            const auto st = obj->getProperty("status").toString();
            if (st == "running") {
                ++safeThis->jobPollTick;
                safeThis->statusLabel.setText("Analyzing (" + juce::String(safeThis->jobPollTick / 2) + "s)...",
                                              juce::dontSendNotification);
                return;
            }
            safeThis->activeJobId.clear();
            safeThis->addSlicesBtn.setEnabled(true);
            safeThis->busy.store(false);

            if (st == "done") {
                safeThis->statusLabel.setText("Added", juce::dontSendNotification);
                safeThis->refreshAll();
                if (safeThis->selectedPluginRow >= 0)
                    safeThis->inspectPluginAtFilteredIndex(safeThis->selectedPluginRow);
                if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
            } else {
                safeThis->statusLabel.setText("Failed: " + obj->getProperty("error").toString().substring(0, 100),
                                              juce::dontSendNotification);
            }
        });
    });
}

void AddGearModalComponent::addCustomFolder() {
    folderChooser = std::make_unique<juce::FileChooser>("Select VST3 Folder");
    const auto chooserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectDirectories;
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    folderChooser->launchAsync(chooserFlags, [safeThis](const juce::FileChooser& fc) {
        if (safeThis == nullptr) return;
        const auto dir = fc.getResult();
        if (!dir.isDirectory()) return;

        auto req = std::make_unique<juce::DynamicObject>();
        req->setProperty("path", dir.getFullPathName());
        req->setProperty("format", "vst3");
        juce::var payload(req.release());
        const auto url = safeThis->processor.getBackendUrl() + "/api/scanner/paths/add";
        safeThis->folderListBox.setVisible(safeThis->activeTab == 0);
        safeThis->resized();
        safeThis->statusLabel.setText("Adding folder & scanning...", juce::dontSendNotification);

        auto procDown = safeThis->processor.getShutdownFlag();
        safeThis->processor.runBackgroundTask([safeThis, procDown, url, payload]() {
            if (procDown->load(std::memory_order_acquire)) return;
            httpPostJson(url, payload, 10000);
            if (procDown->load(std::memory_order_acquire)) return;
            juce::MessageManager::callAsync([safeThis]() {
                if (safeThis == nullptr) return;
                safeThis->runFullRescanAsync();
            });
        });
    });
}

void AddGearModalComponent::removeCustomFolderAsync(const juce::String& folderPath) {
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("path", folderPath);
    juce::var payload(req.release());
    const auto url = processor.getBackendUrl() + "/api/scanner/paths/remove";
    statusLabel.setText("Removing folder...", juce::dontSendNotification);

    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload]() {
        if (procDown->load(std::memory_order_acquire)) return;
        httpPostJson(url, payload, 10000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis]() {
            if (safeThis == nullptr) return;
            safeThis->runFullRescanAsync();
        });
    });
}

void AddGearModalComponent::runFullRescanAsync() {
    if (busy.exchange(true)) return;
    rescanBtn.setEnabled(false);
    statusLabel.setText("Scanning...", juce::dontSendNotification);

    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    juce::MessageManager::callAsync([safeThis]() {
        if (safeThis == nullptr) return;
        safeThis->processor.reloadConfigAndDawPaths();
        safeThis->processor.scanLocalPlugins(true);
        const auto url = safeThis->processor.getBackendUrl();
        const auto invPayload = safeThis->processor.buildInventoryPayload();
        auto procDown = safeThis->processor.getShutdownFlag();
        safeThis->processor.runBackgroundTask([safeThis, procDown, url, invPayload]() {
            if (procDown->load(std::memory_order_acquire)) return;
            PedaLMProcessor::postInventoryToUrl(url, invPayload);
            if (procDown->load(std::memory_order_acquire)) return;
            juce::MessageManager::callAsync([safeThis]() {
                if (safeThis == nullptr) return;
                safeThis->rescanBtn.setEnabled(true);
                safeThis->busy.store(false);
                safeThis->refreshAll();
                if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
            });
        });
    });
}

// ---------------------------------------------------------------------------
// AI Accessibility Dual-List & Pool Config Actions
// ---------------------------------------------------------------------------
void AddGearModalComponent::moveSelectedToAiPool() {
    bool changed = false;
    const auto sel = leftListBox.getSelectedRows();
    for (int i = 0; i < sel.size(); ++i) {
        const int r = sel[i];
        if (r >= 0 && r < static_cast<int>(leftRows.size()) && !leftRows[(size_t)r].isHeader) {
            const int idx = leftRows[(size_t)r].itemIndex;
            if (idx >= 0 && idx < static_cast<int>(allPoolItems.size())) {
                allPoolItems[(size_t)idx].inAiPool = true;
                changed = true;
            }
        }
    }
    if (changed) {
        rebuildDualLists();
        persistActivePoolConfigAsync();
    }
}

void AddGearModalComponent::moveSelectedToUnavailable() {
    bool changed = false;
    const auto sel = rightListBox.getSelectedRows();
    for (int i = 0; i < sel.size(); ++i) {
        const int r = sel[i];
        if (r >= 0 && r < static_cast<int>(rightRows.size()) && !rightRows[(size_t)r].isHeader) {
            const int idx = rightRows[(size_t)r].itemIndex;
            if (idx >= 0 && idx < static_cast<int>(allPoolItems.size())) {
                allPoolItems[(size_t)idx].inAiPool = false;
                changed = true;
            }
        }
    }
    if (changed) {
        rebuildDualLists();
        persistActivePoolConfigAsync();
    }
}

void AddGearModalComponent::moveAllFilteredToAiPool() {
    bool changed = false;
    for (const auto& dr : leftRows) {
        if (!dr.isHeader && dr.itemIndex >= 0 && dr.itemIndex < static_cast<int>(allPoolItems.size())) {
            allPoolItems[(size_t)dr.itemIndex].inAiPool = true;
            changed = true;
        }
    }
    if (changed) {
        rebuildDualLists();
        persistActivePoolConfigAsync();
    }
}

void AddGearModalComponent::clearAiPool() {
    bool changed = false;
    for (const auto& dr : rightRows) {
        if (!dr.isHeader && dr.itemIndex >= 0 && dr.itemIndex < static_cast<int>(allPoolItems.size())) {
            allPoolItems[(size_t)dr.itemIndex].inAiPool = false;
            changed = true;
        }
    }
    if (changed) {
        rebuildDualLists();
        persistActivePoolConfigAsync();
    }
}

void AddGearModalComponent::moveItemToAiPool(const juce::String& name, bool toPool) {
    bool changed = false;
    for (auto& it : allPoolItems) {
        if (it.name == name && it.inAiPool != toPool) {
            it.inAiPool = toPool;
            changed = true;
            break;
        }
    }
    if (changed) {
        rebuildDualLists();
        persistActivePoolConfigAsync();
    }
}

void AddGearModalComponent::persistActivePoolConfigAsync() {
    juce::Array<juce::var> devArr;
    for (const auto& it : allPoolItems)
        if (it.inAiPool) devArr.add(it.name);

    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("name", activePoolConfig);
    req->setProperty("devices", devArr);
    req->setProperty("make_active", true);
    juce::var payload(req.release());

    const auto url = processor.getBackendUrl() + "/api/pool_configs/save";
    statusLabel.setText("Saving...", juce::dontSendNotification);
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload]() {
        if (procDown->load(std::memory_order_acquire)) return;
        httpPostJson(url, payload, 8000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis]() {
            if (safeThis == nullptr) return;
            safeThis->statusLabel.setText("Saved", juce::dontSendNotification);
            if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
        });
    });
}

void AddGearModalComponent::selectPoolConfigAsync(const juce::String& configName) {
    activePoolConfig = configName;
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("name", configName);
    juce::var payload(req.release());
    const auto url = processor.getBackendUrl() + "/api/pool_configs/select";
    statusLabel.setText("Loading " + configName + "...", juce::dontSendNotification);

    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload]() {
        if (procDown->load(std::memory_order_acquire)) return;
        httpPostJson(url, payload, 8000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis]() {
            if (safeThis == nullptr) return;
            safeThis->fetchGearPoolAsync();
            safeThis->statusLabel.setText("Ready", juce::dontSendNotification);
            if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
        });
    });
}

void AddGearModalComponent::createNewPoolConfigAsync(const juce::String& configName) {
    // New custom pool config starts empty so user can explicitly pick their desired subset (e.g. NDSP Only)
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("name", configName);
    req->setProperty("devices", juce::Array<juce::var>());
    req->setProperty("make_active", true);
    juce::var payload(req.release());
    const auto url = processor.getBackendUrl() + "/api/pool_configs/save";

    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload, configName]() {
        if (procDown->load(std::memory_order_acquire)) return;
        httpPostJson(url, payload, 8000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, configName]() {
            if (safeThis == nullptr) return;
            safeThis->activePoolConfig = configName;
            safeThis->fetchGearPoolAsync();
            safeThis->statusLabel.setText("Created " + configName, juce::dontSendNotification);
            if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
        });
    });
}

void AddGearModalComponent::deleteActivePoolConfigAsync() {
    if (activePoolConfig == "Default")
        return;
    const auto url = processor.getBackendUrl() + "/api/pool_configs/" + juce::URL::addEscapeChars(activePoolConfig, true);
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url]() {
        if (procDown->load(std::memory_order_acquire)) return;
        httpDeleteJson(url, 8000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis]() {
            if (safeThis == nullptr) return;
            safeThis->activePoolConfig = "Default";
            safeThis->fetchGearPoolAsync();
            safeThis->statusLabel.setText("Deleted", juce::dontSendNotification);
            if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
        });
    });
}

void AddGearModalComponent::createCustomCategoryAsync(const juce::String& catName) {
    auto req = std::make_unique<juce::DynamicObject>();
    req->setProperty("name", catName);
    juce::var payload(req.release());
    const auto url = processor.getBackendUrl() + "/api/categories/add";

    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, payload, catName]() {
        if (procDown->load(std::memory_order_acquire)) return;
        httpPostJson(url, payload, 8000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, catName]() {
            if (safeThis == nullptr) return;
            safeThis->customCategories.addIfNotAlreadyThere(catName);
            safeThis->refreshCategoryCombos();
            safeThis->importCategoryBox.setText(catName, juce::dontSendNotification);
            safeThis->statusLabel.setText("Added category " + catName, juce::dontSendNotification);
            if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
        });
    });
}

void AddGearModalComponent::removeGearPoolDeviceAsync(const juce::String& name) {
    const auto url = processor.getBackendUrl() + "/api/gear_pool/" + juce::URL::addEscapeChars(name, true);
    auto safeThis = juce::Component::SafePointer<AddGearModalComponent>(this);
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, procDown, url, name]() {
        if (procDown->load(std::memory_order_acquire)) return;
        httpDeleteJson(url, 8000);
        if (procDown->load(std::memory_order_acquire)) return;
        juce::MessageManager::callAsync([safeThis, name]() {
            if (safeThis == nullptr) return;
            safeThis->statusLabel.setText("Removed " + name, juce::dontSendNotification);
            safeThis->refreshAll();
            if (safeThis->onPoolUpdated) safeThis->onPoolUpdated();
        });
    });
}

} // namespace pedalm
