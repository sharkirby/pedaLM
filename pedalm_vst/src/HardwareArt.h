#pragma once

#include <juce_gui_extra/juce_gui_extra.h>
#include <vector>

namespace pedalm {

enum class IconKind {
    Bot,
    Sparkle,
    Prev,
    Next,
    Dropdown,
    Menu,
    Scanner,
    Settings,
    Plus,
    Trash,
    Undo,
    Redo,
    Back,
    ExternalGui,
    Power,
    Speaker,
    SpeakerMuted,
    Search,
    Code,
    Close,
    RoutingSingle,
    RoutingDual,
    BrandWave,
    Save,
    Check,
    Send,
    Stop,
    Reset,
    Info,
    AudioDevice,
    Ear
};

struct HardwareVisualSpec {
    juce::String name;
    juce::String displayName;
    juce::String slot;        // amp | cab | drive | comp | gate | eq_filter | mod_pitch | delay | reverb
    juce::String format;      // ndsp_vst3_slice | user_vst3_slice | lv2 | generic_vst3
    juce::String imagePath;   // Optional real MOD Desktop RGBA PNG path
    bool bypassed = false;
    bool selected = false;
    bool aiFocused = false;
    std::vector<float> knobRaws; // Normalized [0..1] live knob positions

    juce::String labelText() const { return displayName.isNotEmpty() ? displayName : name; }
};

enum class ModKnobStyle {
    GoldAmp,
    CreamVintage,
    CairoDark,
    BlackFluted,
    NamDark
};

namespace art {

// Configure root directory for cloned MOD Desktop textures & knob filmstrips (`mod_textures/`)
void setModTexturesRoot(const juce::File& dir);
juce::Image getModTexture(const juce::String& fileName);
ModKnobStyle pickModKnobStyle(const juce::String& nameAndDisplay, const juce::String& slot);

// Restrained NDSP-inspired design tokens & boutique geometric typography
inline juce::Colour colChromeBg()       { return juce::Colour(0xff111318); }
inline juce::Colour colTopBarBg()       { return juce::Colour(0xff14171d); }
inline juce::Colour colGlassBg()        { return juce::Colour(0xe6161920); }
inline juce::Colour colGlassCard()      { return juce::Colour(0xcc1b2029); }
inline juce::Colour colGlassBorder()    { return juce::Colour(0x22ffffff); }
inline juce::Colour colHairline()       { return juce::Colour(0x16ffffff); }
inline juce::Colour colTextPrimary()    { return juce::Colour(0xffeceff4); }
inline juce::Colour colTextMuted()      { return juce::Colour(0xff848d9e); }
inline juce::Colour colAmber()          { return juce::Colour(0xffe5a93b); }
inline juce::Colour colAmberSoft()      { return juce::Colour(0x33e5a93b); }
inline juce::Colour colOkGreen()        { return juce::Colour(0xff34d399); }

// NDSP-inspired high-end geometric typography (Bahnschrift DIN display + Segoe UI Variable Text)
juce::Font displayFont(float height, bool bold = true, float tracking = 0.055f);
juce::Font uiFont(float height, bool bold = false, float tracking = 0.012f);
juce::Font monoFont(float height);

void drawIcon(juce::Graphics& g, IconKind kind, juce::Rectangle<float> bounds, juce::Colour colour, float strokeW = 1.6f);

juce::Image getCachedHardwareImage(const juce::String& path);

// Returns natural visual aspect ratio (width / height) for a hardware slot or real PNG
float getHardwareAspectRatio(const HardwareVisualSpec& spec);

// Renders either the real transparent MOD Desktop hardware PNG or a studio-grade procedural
// 3D amp head / speaker cabinet / die-cast stompbox / rack EQ with realistic studio shadows.
void drawHardwareUnit(juce::Graphics& g,
                      juce::Rectangle<float> bounds,
                      const HardwareVisualSpec& spec,
                      bool castStudioShadow = true,
                      bool isLargeDetail = false);

// Draws the bright white cyclorama photo-studio background for the upper 3D signal chain stage
void drawWhiteStudioBackdrop(juce::Graphics& g, juce::Rectangle<float> bounds);

// Draws the dark NDSP frosted glass panel background + 1px inner specular border
void drawFrostedGlassPanel(juce::Graphics& g, juce::Rectangle<float> bounds, float cornerRadius = 0.0f);

// Draws an ultra-soft multi-layer Gaussian-feathered studio ground shadow (zero hard edges!)
void drawSoftStudioShadow(juce::Graphics& g, juce::Rectangle<float> unitRect, float intensity = 1.0f);

// Draws a realistic metallic rotary hardware knob (preferring authentic 65-frame MOD Desktop filmstrips!)
void drawRotaryKnobGraphic(juce::Graphics& g,
                           juce::Rectangle<float> bounds,
                           float norm01,
                           juce::Colour accentColour,
                           bool isAmpSkirt = false,
                           bool isHighlighted = false,
                           ModKnobStyle knobStyle = ModKnobStyle::BlackFluted);

} // namespace art

// Clean transparent icon button (zero clunky boxes unless hovered/active)
class StudioIconButton final : public juce::Button {
public:
    StudioIconButton(const juce::String& name, IconKind k, const juce::String& tooltipText = {});
    void setIcon(IconKind k) { icon = k; repaint(); }
    void setAccentColour(juce::Colour c) { accentCol = c; repaint(); }
    void setActive(bool a) { activeState = a; repaint(); }
    void setShowStatusDot(bool show, juce::Colour dotCol = juce::Colour(0xff34d399)) {
        showDot = show;
        dotColour = dotCol;
        repaint();
    }
    void setBordered(bool b) { bordered = b; repaint(); }
    void setLightBackdrop(bool b) { lightBackdrop = b; repaint(); }
    void setCornerRadius(float r) { cornerRadius = r; repaint(); }

    void paintButton(juce::Graphics& g, bool highlighted, bool down) override;

private:
    IconKind icon;
    juce::Colour accentCol{ 0xffe5a93b };
    bool activeState = false;
    bool bordered = false;
    bool lightBackdrop = false;
    bool showDot = false;
    float cornerRadius = 6.0f;
    juce::Colour dotColour{ 0xff34d399 };
};

// Ultra-slim warm amber scrollbar + global NDSP typography & dark glass LookAndFeel
class ThinAmberScrollLookAndFeel final : public juce::LookAndFeel_V4 {
public:
    ThinAmberScrollLookAndFeel();
    void drawScrollbar(juce::Graphics& g,
                       juce::ScrollBar& sb,
                       int x, int y, int width, int height,
                       bool isScrollbarVertical,
                       int thumbStartPosition, int thumbSize,
                       bool isMouseOver, bool isMouseDown) override;
    int getDefaultScrollbarWidth() override { return 6; }
    juce::Font getPopupMenuFont() override { return art::uiFont(12.5f, false, 0.01f); }
    juce::Font getComboBoxFont(juce::ComboBox&) override { return art::uiFont(12.0f, false, 0.01f); }
    juce::Font getTextButtonFont(juce::TextButton&, int) override { return art::displayFont(11.8f, true, 0.04f); }
    juce::Font getLabelFont(juce::Label& l) override { return l.getFont(); }
    juce::AlertWindow* createAlertWindow(const juce::String& title, const juce::String& message,
                                         const juce::String& button1, const juce::String& button2,
                                         const juce::String& button3, juce::MessageBoxIconType iconType,
                                         int numButtons, juce::Component* associatedComponent) override;
    void drawAlertBox(juce::Graphics& g, juce::AlertWindow& alert,
                      const juce::Rectangle<int>& textArea, juce::TextLayout& textLayout) override;
    juce::Font getAlertWindowTitleFont() override { return art::displayFont(14.0f, true, 0.02f); }
    juce::Font getAlertWindowMessageFont() override { return art::uiFont(12.5f, false, 0.01f); }
};

// Interactive photorealistic rotary hardware knob for the lower Detail Hardware Editor
class HardwareKnobSlider final : public juce::Slider {
public:
    HardwareKnobSlider(const juce::String& sym, bool ampSkirtStyle = false, ModKnobStyle style = ModKnobStyle::BlackFluted);
    void setDisplayMeta(const juce::String& labelText, float minV, float maxV, float defRaw, bool tunedFlag);
    void setKnobStyle(ModKnobStyle s) { knobStyle = s; repaint(); }
    void setAiAnimatedHighlight(float alpha) { aiHighlight = alpha; repaint(); }
    void paint(juce::Graphics& g) override;

private:
    juce::String paramLabel;
    float physMin = 0.0f;
    float physMax = 1.0f;
    float defaultRaw = 0.5f;
    bool ampSkirt = false;
    ModKnobStyle knobStyle = ModKnobStyle::BlackFluted;
    bool tuned = false;
    float aiHighlight = 0.0f;
};

// Interactive chrome bat-handle hardware toggle switch
class HardwareToggleSwitch final : public juce::ToggleButton {
public:
    explicit HardwareToggleSwitch(const juce::String& labelText);
    void paintButton(juce::Graphics& g, bool highlighted, bool down) override;

private:
    juce::String title;
};

} // namespace pedalm
