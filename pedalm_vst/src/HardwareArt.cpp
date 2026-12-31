#include "HardwareArt.h"
#include <cmath>
#include <mutex>
#include <unordered_map>

namespace pedalm {
namespace art {

namespace {

struct ChassisPalette {
    juce::Colour bodyTop;
    juce::Colour bodyBot;
    juce::Colour faceTop;
    juce::Colour faceBot;
    juce::Colour accent;
    juce::Colour textCol;
    bool isTweed = false;
    bool isSilverFace = false;
};

ChassisPalette pickPalette(const juce::String& name, const juce::String& slot) {
    const auto low = name.toLowerCase();
    if (slot == "amp") {
        if (low.contains("orange") || low.contains("rockerverb") || low.contains("terror"))
            return { juce::Colour(0xffcf5a1c), juce::Colour(0xff963a0e), juce::Colour(0xffe7dcc8), juce::Colour(0xffcbbba0), juce::Colour(0xffff8a3d), juce::Colour(0xff1e140c), false, false };
        if (low.contains("vox") || low.contains("ac30") || low.contains("ac15") || low.contains("matchless") || low.contains("dc30"))
            return { juce::Colour(0xff4a1f24), juce::Colour(0xff270e12), juce::Colour(0xff942b2e), juce::Colour(0xff61191c), juce::Colour(0xffe6bc63), juce::Colour(0xfff7ecd4), false, false };
        if (low.contains("soldano") || low.contains("slo"))
            return { juce::Colour(0xff262030), juce::Colour(0xff15121b), juce::Colour(0xff2c2438), juce::Colour(0xff191522), juce::Colour(0xffd6b36a), juce::Colour(0xfff1e8d2), false, false };
        if (low.contains("marshall") || low.contains("plexi") || low.contains("jcm") || low.contains("jvm") || low.contains("jmp") || low.contains("brit") || low.contains("friedman") || low.contains("shirley"))
            return { juce::Colour(0xff222224), juce::Colour(0xff111113), juce::Colour(0xffc9a252), juce::Colour(0xff9c7830), juce::Colour(0xffe5b85c), juce::Colour(0xff1b150a), false, false };
        if (low.contains("fender") || low.contains("twin") || low.contains("deluxe") || low.contains("princeton") || low.contains("champ") || low.contains("blueamp") || low.contains("vibro") || low.contains("dumble") || low.contains("clean") || low.contains("cory")) {
            // Differentiate authentic Fender Tweed (Champ, Blues Deluxe) vs Blackface/Silverface (Twin, Princeton, Blues Jr) vs Dumble Suede
            if (low.contains("tweed") || low.contains("champ") || low.contains("blues deluxe"))
                return { juce::Colour(0xffb58d52), juce::Colour(0xff7f5f31), juce::Colour(0xffd7dce2), juce::Colour(0xffadb5bf), juce::Colour(0xffe5a93b), juce::Colour(0xff1d2129), true, true };
            if (low.contains("dumble") || low.contains("ods"))
                return { juce::Colour(0xff38312c), juce::Colour(0xff1e1a17), juce::Colour(0xffc9c5bd), juce::Colour(0xff9e9990), juce::Colour(0xffd6b268), juce::Colour(0xff191716), false, true };
            // Authentic Fender Blackface / Silverface ('68 Twin Reverb, Princeton Reverb, Twin Vibrato, Blues Junior)
            return { juce::Colour(0xff202329), juce::Colour(0xff101216), juce::Colour(0xffd2d8e0), juce::Colour(0xffa7b0bc), juce::Colour(0xff7ab8e8), juce::Colour(0xff141820), false, true };
        }
        if (low.contains("hiwatt") || low.contains("dr504") || low.contains("polytone") || low.contains("jazz"))
            return { juce::Colour(0xff2b2928), juce::Colour(0xff161514), juce::Colour(0xffdedad2), juce::Colour(0xffbbb4a8), juce::Colour(0xffe0b25c), juce::Colour(0xff1a1918), false, true };
        if (low.contains("svt") || low.contains("gk700") || low.contains("darkglass") || low.contains("bass"))
            return { juce::Colour(0xff1f2833), juce::Colour(0xff10151c), juce::Colour(0xff2b3746), juce::Colour(0xff18202b), juce::Colour(0xff59b0e3), juce::Colour(0xffeaf2fa), false, false };
        if (low.contains("5150") || low.contains("6505") || low.contains("evh") || low.contains("peavey") || low.contains("mesa") || low.contains("rect") || low.contains("mark") || low.contains("jp2c") || low.contains("misha") || low.contains("rabea") || low.contains("nolly"))
            return { juce::Colour(0xff1e2126), juce::Colour(0xff0f1115), juce::Colour(0xff2c313a), juce::Colour(0xff171a20), juce::Colour(0xffdf4a42), juce::Colour(0xffeceff4), false, false };
        return { juce::Colour(0xff262930), juce::Colour(0xff14161b), juce::Colour(0xff333842), juce::Colour(0xff1b1f26), juce::Colour(0xffe5a93b), juce::Colour(0xffeceff4), false, false };
    }
    if (slot == "cab") {
        if (low.contains("tweed") || low.contains("vibro") || low.contains("fender"))
            return { juce::Colour(0xff9d7946), juce::Colour(0xff6b4f28), juce::Colour(0xff3d362d), juce::Colour(0xff24201a), juce::Colour(0xffd4af68), juce::Colour(0xffeceff4), true, false };
        return { juce::Colour(0xff22252b), juce::Colour(0xff121418), juce::Colour(0xff2c3038), juce::Colour(0xff181b20), juce::Colour(0xffcfd5df), juce::Colour(0xffeceff4), false, false };
    }
    if (slot == "drive") {
        if (low.contains("klon") || low.contains("centaur") || low.contains("gold"))
            return { juce::Colour(0xffc9a252), juce::Colour(0xff96712b), juce::Colour(0xffd5b162), juce::Colour(0xffa68036), juce::Colour(0xff3b2314), juce::Colour(0xff28190d), false, false };
        if (low.contains("screamer") || low.contains("ts808") || low.contains("ts9") || low.contains("sd1") || low.contains("od1"))
            return { juce::Colour(0xff2c7f57), juce::Colour(0xff1b563a), juce::Colour(0xff348e63), juce::Colour(0xff1e5f40), juce::Colour(0xffa7f3d0), juce::Colour(0xfff1f5f9), false, false };
        if (low.contains("fuzz") || low.contains("muff") || low.contains("hm2") || low.contains("rat"))
            return { juce::Colour(0xff383b42), juce::Colour(0xff1e2026), juce::Colour(0xff42464f), juce::Colour(0xff23262d), juce::Colour(0xffe85d4a), juce::Colour(0xfff1f5f9), false, false };
        return { juce::Colour(0xff9a442d), juce::Colour(0xff672919), juce::Colour(0xffad4f36), juce::Colour(0xff75301f), juce::Colour(0xfffbbf24), juce::Colour(0xfff8fafc), false, false };
    }
    if (slot == "comp")
        return { juce::Colour(0xff2b5f66), juce::Colour(0xff193c42), juce::Colour(0xff336f78), juce::Colour(0xff1e474e), juce::Colour(0xff5eead4), juce::Colour(0xfff1f5f9), false, false };
    if (slot == "gate")
        return { juce::Colour(0xff3a404a), juce::Colour(0xff21252c), juce::Colour(0xff454c58), juce::Colour(0xff282d35), juce::Colour(0xff4ade80), juce::Colour(0xfff1f5f9), false, false };
    if (slot == "eq_filter")
        return { juce::Colour(0xff2c313b), juce::Colour(0xff181b22), juce::Colour(0xff353c48), juce::Colour(0xff1d2129), juce::Colour(0xff60a5fa), juce::Colour(0xfff1f5f9), false, false };
    if (slot == "mod_pitch")
        return { juce::Colour(0xff4c3d75), juce::Colour(0xff2d234a), juce::Colour(0xff5a4889), juce::Colour(0xff362a57), juce::Colour(0xffc4b5fd), juce::Colour(0xfff8fafc), false, false };
    if (slot == "delay")
        return { juce::Colour(0xff24506b), juce::Colour(0xff143145), juce::Colour(0xff2c5f7e), juce::Colour(0xff183b52), juce::Colour(0xff38bdf8), juce::Colour(0xfff1f5f9), false, false };
    if (slot == "reverb")
        return { juce::Colour(0xff32426e), juce::Colour(0xff1c2645), juce::Colour(0xff3b4f82), juce::Colour(0xff233054), juce::Colour(0xff93c5fd), juce::Colour(0xfff8fafc), false, false };
    return { juce::Colour(0xff3a404a), juce::Colour(0xff21252c), juce::Colour(0xff454c58), juce::Colour(0xff282d35), juce::Colour(0xffe5a93b), juce::Colour(0xfff1f5f9), false, false };
}

juce::String compactHardwareBadge(const juce::String& name) {
    juce::String s = name;
    if (s.startsWithIgnoreCase("Vst") && s.length() > 5)
        s = s.substring(3);
    if (s.length() > 26)
        s = s.substring(0, 26).trimEnd();
    return s;
}

} // namespace

// ---------------------------------------------------------------------------
// High-End NDSP-Style Geometric Typography (proportionally enlarged for crisp readability)
// ---------------------------------------------------------------------------
static constexpr float kUiFontScale = 1.13f;

juce::Font displayFont(float height, bool bold, float tracking) {
    auto opts = juce::FontOptions("Bahnschrift", height * kUiFontScale, bold ? juce::Font::bold : juce::Font::plain);
    return juce::Font(opts).withExtraKerningFactor(tracking);
}

juce::Font uiFont(float height, bool bold, float tracking) {
    auto opts = juce::FontOptions("Segoe UI Variable Text", height * kUiFontScale, bold ? juce::Font::bold : juce::Font::plain);
    return juce::Font(opts).withExtraKerningFactor(tracking);
}

juce::Font monoFont(float height) {
    return juce::Font(juce::FontOptions("Consolas", height * kUiFontScale, juce::Font::plain));
}

// ---------------------------------------------------------------------------
// Crisp Vector Icons
// ---------------------------------------------------------------------------
void drawIcon(juce::Graphics& g, IconKind kind, juce::Rectangle<float> b, juce::Colour colour, float strokeW) {
    g.setColour(colour);
    const float cx = b.getCentreX();
    const float cy = b.getCentreY();
    const float s = std::min(b.getWidth(), b.getHeight());
    const float r = s * 0.42f;
    const juce::PathStrokeType stroke(strokeW, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);

    switch (kind) {
        case IconKind::Bot: {
            // Minimalist geometric AI Bot icon (antenna + rounded head + visor eyes)
            const float hw = s * 0.72f;
            const float hh = s * 0.54f;
            juce::Rectangle<float> head(cx - hw * 0.5f, cy - hh * 0.38f, hw, hh);
            g.drawRoundedRectangle(head, s * 0.14f, strokeW);
            g.drawLine(cx, head.getY(), cx, head.getY() - s * 0.16f, strokeW);
            g.fillEllipse(cx - s * 0.06f, head.getY() - s * 0.24f, s * 0.12f, s * 0.12f);
            // Side ears
            g.drawLine(head.getX() - s * 0.08f, head.getCentreY() - s * 0.08f,
                       head.getX() - s * 0.08f, head.getCentreY() + s * 0.08f, strokeW);
            g.drawLine(head.getRight() + s * 0.08f, head.getCentreY() - s * 0.08f,
                       head.getRight() + s * 0.08f, head.getCentreY() + s * 0.08f, strokeW);
            // Glowing eyes
            const float eyeR = std::max(1.4f, s * 0.075f);
            g.fillEllipse(cx - hw * 0.22f - eyeR, head.getCentreY() - eyeR, eyeR * 2.0f, eyeR * 2.0f);
            g.fillEllipse(cx + hw * 0.22f - eyeR, head.getCentreY() - eyeR, eyeR * 2.0f, eyeR * 2.0f);
            break;
        }
        case IconKind::Sparkle: {
            juce::Path p;
            p.startNewSubPath(cx, cy - r);
            p.quadraticTo(cx, cy, cx + r, cy);
            p.quadraticTo(cx, cy, cx, cy + r);
            p.quadraticTo(cx, cy, cx - r, cy);
            p.quadraticTo(cx, cy, cx, cy - r);
            p.closeSubPath();
            g.fillPath(p);
            // Secondary tiny star
            const float sx = cx + r * 0.65f, sy = cy - r * 0.65f, sr = r * 0.28f;
            juce::Path p2;
            p2.startNewSubPath(sx, sy - sr);
            p2.quadraticTo(sx, sy, sx + sr, sy);
            p2.quadraticTo(sx, sy, sx, sy + sr);
            p2.quadraticTo(sx, sy, sx - sr, sy);
            p2.closeSubPath();
            g.fillPath(p2);
            break;
        }
        case IconKind::Prev: {
            juce::Path p;
            p.addTriangle(cx - r * 0.55f, cy, cx + r * 0.45f, cy - r * 0.62f, cx + r * 0.45f, cy + r * 0.62f);
            g.fillPath(p);
            break;
        }
        case IconKind::Next: {
            juce::Path p;
            p.addTriangle(cx + r * 0.55f, cy, cx - r * 0.45f, cy - r * 0.62f, cx - r * 0.45f, cy + r * 0.62f);
            g.fillPath(p);
            break;
        }
        case IconKind::Dropdown: {
            juce::Path p;
            p.startNewSubPath(cx - r * 0.65f, cy - r * 0.25f);
            p.lineTo(cx, cy + r * 0.4f);
            p.lineTo(cx + r * 0.65f, cy - r * 0.25f);
            g.strokePath(p, stroke);
            break;
        }
        case IconKind::Menu: {
            for (int i = -1; i <= 1; ++i) {
                const float y = cy + i * s * 0.22f;
                g.drawLine(cx - r * 0.85f, y, cx + r * 0.85f, y, strokeW);
            }
            break;
        }
        case IconKind::Scanner: {
            // Precision audio plug / rack grid icon
            const float box = s * 0.26f;
            const float gap = s * 0.14f;
            for (int ry = 0; ry < 2; ++ry) {
                for (int rx = 0; rx < 2; ++rx) {
                    const float x0 = cx - box - gap * 0.5f + rx * (box + gap);
                    const float y0 = cy - box - gap * 0.5f + ry * (box + gap);
                    g.drawRoundedRectangle(x0, y0, box, box, 2.0f, strokeW);
                }
            }
            break;
        }
        case IconKind::Settings: {
            const float ir = r * 0.42f;
            const float orad = r * 0.78f;
            g.drawEllipse(cx - ir, cy - ir, ir * 2.0f, ir * 2.0f, strokeW);
            g.drawEllipse(cx - orad, cy - orad, orad * 2.0f, orad * 2.0f, strokeW * 0.9f);
            for (int i = 0; i < 8; ++i) {
                const float a = i * juce::MathConstants<float>::pi * 0.25f;
                g.drawLine(cx + std::cos(a) * orad, cy + std::sin(a) * orad,
                           cx + std::cos(a) * (r * 1.04f), cy + std::sin(a) * (r * 1.04f), strokeW);
            }
            break;
        }
        case IconKind::Plus: {
            g.drawLine(cx - r * 0.72f, cy, cx + r * 0.72f, cy, strokeW);
            g.drawLine(cx, cy - r * 0.72f, cx, cy + r * 0.72f, strokeW);
            break;
        }
        case IconKind::Close: {
            const float d = r * 0.65f;
            g.drawLine(cx - d, cy - d, cx + d, cy + d, strokeW);
            g.drawLine(cx + d, cy - d, cx - d, cy + d, strokeW);
            break;
        }
        case IconKind::Trash: {
            g.drawLine(cx - r * 0.75f, cy - r * 0.52f, cx + r * 0.75f, cy - r * 0.52f, strokeW);
            g.drawLine(cx - r * 0.28f, cy - r * 0.8f, cx + r * 0.28f, cy - r * 0.8f, strokeW);
            juce::Path bin;
            bin.startNewSubPath(cx - r * 0.58f, cy - r * 0.48f);
            bin.lineTo(cx - r * 0.44f, cy + r * 0.82f);
            bin.lineTo(cx + r * 0.44f, cy + r * 0.82f);
            bin.lineTo(cx + r * 0.58f, cy - r * 0.48f);
            g.strokePath(bin, stroke);
            break;
        }
        case IconKind::Undo: {
            juce::Path p;
            p.addCentredArc(cx + r * 0.08f, cy + r * 0.1f, r * 0.65f, r * 0.58f, 0.0f, -1.6f, 2.2f, true);
            g.strokePath(p, stroke);
            juce::Path arr;
            arr.startNewSubPath(cx - r * 0.72f, cy - r * 0.45f);
            arr.lineTo(cx - r * 0.58f, cy - r * 0.02f);
            arr.lineTo(cx - r * 0.14f, cy - r * 0.14f);
            g.strokePath(arr, stroke);
            break;
        }
        case IconKind::Redo: {
            juce::Path p;
            p.addCentredArc(cx - r * 0.08f, cy + r * 0.1f, r * 0.65f, r * 0.58f, 0.0f, -2.2f, 1.6f, true);
            g.strokePath(p, stroke);
            juce::Path arr;
            arr.startNewSubPath(cx + r * 0.72f, cy - r * 0.45f);
            arr.lineTo(cx + r * 0.58f, cy - r * 0.02f);
            arr.lineTo(cx + r * 0.14f, cy - r * 0.14f);
            g.strokePath(arr, stroke);
            break;
        }
        case IconKind::Back: {
            juce::Path p;
            p.startNewSubPath(cx + r * 0.25f, cy - r * 0.65f);
            p.lineTo(cx - r * 0.45f, cy);
            p.lineTo(cx + r * 0.25f, cy + r * 0.65f);
            g.strokePath(p, stroke);
            g.drawLine(cx - r * 0.38f, cy, cx + r * 0.75f, cy, strokeW);
            break;
        }
        case IconKind::ExternalGui: {
            juce::Path box;
            box.startNewSubPath(cx + r * 0.1f, cy - r * 0.65f);
            box.lineTo(cx - r * 0.68f, cy - r * 0.65f);
            box.lineTo(cx - r * 0.68f, cy + r * 0.68f);
            box.lineTo(cx + r * 0.65f, cy + r * 0.68f);
            box.lineTo(cx + r * 0.65f, cy - r * 0.1f);
            g.strokePath(box, stroke);
            g.drawLine(cx - r * 0.05f, cy + r * 0.05f, cx + r * 0.72f, cy - r * 0.72f, strokeW);
            juce::Path arr;
            arr.startNewSubPath(cx + r * 0.25f, cy - r * 0.72f);
            arr.lineTo(cx + r * 0.72f, cy - r * 0.72f);
            arr.lineTo(cx + r * 0.72f, cy - r * 0.25f);
            g.strokePath(arr, stroke);
            break;
        }
        case IconKind::Power: {
            juce::Path arc;
            arc.addCentredArc(cx, cy + r * 0.05f, r * 0.72f, r * 0.72f, 0.0f, 0.58f, juce::MathConstants<float>::twoPi - 0.58f, true);
            g.strokePath(arc, stroke);
            g.drawLine(cx, cy - r * 0.82f, cx, cy - r * 0.05f, strokeW);
            break;
        }
        case IconKind::Speaker:
        case IconKind::SpeakerMuted: {
            juce::Path sp;
            sp.startNewSubPath(cx - r * 0.75f, cy - r * 0.28f);
            sp.lineTo(cx - r * 0.32f, cy - r * 0.28f);
            sp.lineTo(cx + r * 0.12f, cy - r * 0.72f);
            sp.lineTo(cx + r * 0.12f, cy + r * 0.72f);
            sp.lineTo(cx - r * 0.32f, cy + r * 0.28f);
            sp.lineTo(cx - r * 0.75f, cy + r * 0.28f);
            sp.closeSubPath();
            g.strokePath(sp, stroke);
            if (kind == IconKind::Speaker) {
                juce::Path w1;
                w1.addCentredArc(cx + r * 0.18f, cy, r * 0.38f, r * 0.38f, 0.0f, -0.75f, 0.75f, true);
                g.strokePath(w1, stroke);
                juce::Path w2;
                w2.addCentredArc(cx + r * 0.18f, cy, r * 0.68f, r * 0.68f, 0.0f, -0.82f, 0.82f, true);
                g.strokePath(w2, stroke);
            } else {
                g.drawLine(cx + r * 0.34f, cy - r * 0.34f, cx + r * 0.85f, cy + r * 0.34f, strokeW);
                g.drawLine(cx + r * 0.85f, cy - r * 0.34f, cx + r * 0.34f, cy + r * 0.34f, strokeW);
            }
            break;
        }
        case IconKind::Search: {
            const float mr = r * 0.56f;
            g.drawEllipse(cx - r * 0.68f, cy - r * 0.68f, mr * 2.0f, mr * 2.0f, strokeW);
            g.drawLine(cx + r * 0.22f, cy + r * 0.22f, cx + r * 0.78f, cy + r * 0.78f, strokeW);
            break;
        }
        case IconKind::Code: {
            juce::Path l;
            l.startNewSubPath(cx - r * 0.28f, cy - r * 0.52f);
            l.lineTo(cx - r * 0.78f, cy);
            l.lineTo(cx - r * 0.28f, cy + r * 0.52f);
            g.strokePath(l, stroke);
            juce::Path rt;
            rt.startNewSubPath(cx + r * 0.28f, cy - r * 0.52f);
            rt.lineTo(cx + r * 0.78f, cy);
            rt.lineTo(cx + r * 0.28f, cy + r * 0.52f);
            g.strokePath(rt, stroke);
            break;
        }
        case IconKind::RoutingSingle: {
            g.drawLine(cx - r * 0.85f, cy, cx + r * 0.85f, cy, strokeW);
            g.fillEllipse(cx - r * 0.22f, cy - r * 0.22f, r * 0.44f, r * 0.44f);
            break;
        }
        case IconKind::RoutingDual: {
            juce::Path p;
            p.startNewSubPath(cx - r * 0.85f, cy);
            p.cubicTo(cx - r * 0.3f, cy, cx - r * 0.3f, cy - r * 0.52f, cx + r * 0.25f, cy - r * 0.52f);
            p.lineTo(cx + r * 0.85f, cy - r * 0.52f);
            p.startNewSubPath(cx - r * 0.85f, cy);
            p.cubicTo(cx - r * 0.3f, cy, cx - r * 0.3f, cy + r * 0.52f, cx + r * 0.25f, cy + r * 0.52f);
            p.lineTo(cx + r * 0.85f, cy + r * 0.52f);
            g.strokePath(p, stroke);
            break;
        }
        case IconKind::BrandWave: {
            // Minimal geometric studio waveform + pedal ring
            g.drawRoundedRectangle(b.reduced(s * 0.08f), s * 0.22f, strokeW);
            juce::Path w;
            w.startNewSubPath(cx - r * 0.7f, cy);
            w.lineTo(cx - r * 0.38f, cy);
            w.lineTo(cx - r * 0.16f, cy - r * 0.55f);
            w.lineTo(cx + r * 0.16f, cy + r * 0.55f);
            w.lineTo(cx + r * 0.38f, cy);
            w.lineTo(cx + r * 0.7f, cy);
            g.strokePath(w, stroke);
            break;
        }
        case IconKind::Save: {
            juce::Path p;
            p.startNewSubPath(cx - r * 0.68f, cy - r * 0.68f);
            p.lineTo(cx + r * 0.36f, cy - r * 0.68f);
            p.lineTo(cx + r * 0.68f, cy - r * 0.36f);
            p.lineTo(cx + r * 0.68f, cy + r * 0.68f);
            p.lineTo(cx - r * 0.68f, cy + r * 0.68f);
            p.closeSubPath();
            g.strokePath(p, stroke);
            g.drawRect(cx - r * 0.34f, cy - r * 0.68f, r * 0.56f, r * 0.40f, strokeW * 0.85f);
            g.drawRoundedRectangle(cx - r * 0.40f, cy + r * 0.08f, r * 0.80f, r * 0.60f, 1.5f, strokeW * 0.85f);
            break;
        }
        case IconKind::Check: {
            juce::Path p;
            p.startNewSubPath(cx - r * 0.65f, cy + r * 0.02f);
            p.lineTo(cx - r * 0.16f, cy + r * 0.54f);
            p.lineTo(cx + r * 0.70f, cy - r * 0.48f);
            g.strokePath(p, stroke);
            break;
        }
        case IconKind::Send: {
            juce::Path p;
            p.startNewSubPath(cx - r * 0.65f, cy + r * 0.05f);
            p.lineTo(cx + r * 0.68f, cy - r * 0.62f);
            p.lineTo(cx + r * 0.12f, cy + r * 0.68f);
            p.lineTo(cx - r * 0.10f, cy + r * 0.14f);
            p.closeSubPath();
            g.fillPath(p);
            break;
        }
        case IconKind::Stop: {
            const float sz = r * 1.04f;
            g.fillRoundedRectangle(cx - sz * 0.5f, cy - sz * 0.5f, sz, sz, 2.2f);
            break;
        }
        case IconKind::Reset: {
            // Crisp circular reset/init arrow
            juce::Path arc;
            arc.addCentredArc(cx, cy, r * 0.66f, r * 0.66f, 0.0f, 0.55f, juce::MathConstants<float>::twoPi - 0.35f, true);
            g.strokePath(arc, stroke);
            juce::Path arr;
            const float ax = cx + std::sin(0.55f) * r * 0.66f;
            const float ay = cy - std::cos(0.55f) * r * 0.66f;
            arr.startNewSubPath(ax - r * 0.32f, ay - r * 0.05f);
            arr.lineTo(ax + r * 0.04f, ay + r * 0.08f);
            arr.lineTo(ax - r * 0.06f, ay - r * 0.30f);
            g.strokePath(arr, stroke);
            break;
        }
        case IconKind::Info: {
            g.drawEllipse(cx - r * 0.72f, cy - r * 0.72f, r * 1.44f, r * 1.44f, strokeW * 0.9f);
            g.fillEllipse(cx - r * 0.10f, cy - r * 0.42f, r * 0.20f, r * 0.20f);
            g.drawLine(cx, cy - r * 0.08f, cx, cy + r * 0.42f, strokeW);
            break;
        }
        case IconKind::AudioDevice: {
            // Minimalist 3-channel audio interface / mixer faders icon
            const float xs[3] = { cx - r * 0.62f, cx, cx + r * 0.62f };
            const float ky[3] = { cy - r * 0.28f, cy + r * 0.24f, cy - r * 0.10f };
            const float kr = std::max(1.8f, r * 0.22f);
            for (int i = 0; i < 3; ++i) {
                g.drawLine(xs[i], cy - r * 0.82f, xs[i], ky[i] - kr, strokeW * 0.9f);
                g.drawLine(xs[i], ky[i] + kr, xs[i], cy + r * 0.82f, strokeW * 0.9f);
                g.drawEllipse(xs[i] - kr, ky[i] - kr, kr * 2.0f, kr * 2.0f, strokeW * 0.95f);
            }
            break;
        }
        case IconKind::Ear: {
            // Minimalist acoustic Ear contour + inner helix curl (matches RigBot studio stroke weight)
            juce::Path outer;
            outer.startNewSubPath(cx - r * 0.42f, cy - r * 0.08f);
            outer.cubicTo(cx - r * 0.48f, cy - r * 0.72f, cx + r * 0.12f, cy - r * 0.92f, cx + r * 0.52f, cy - r * 0.54f);
            outer.cubicTo(cx + r * 0.82f, cy - r * 0.22f, cx + r * 0.68f, cy + r * 0.22f, cx + r * 0.30f, cy + r * 0.46f);
            outer.cubicTo(cx + r * 0.06f, cy + r * 0.62f, cx - r * 0.02f, cy + r * 0.88f, cx - r * 0.30f, cy + r * 0.82f);
            outer.cubicTo(cx - r * 0.50f, cy + r * 0.78f, cx - r * 0.54f, cy + r * 0.54f, cx - r * 0.42f, cy + r * 0.38f);
            g.strokePath(outer, stroke);

            juce::Path inner;
            inner.startNewSubPath(cx - r * 0.14f, cy - r * 0.14f);
            inner.cubicTo(cx - r * 0.14f, cy - r * 0.48f, cx + r * 0.28f, cy - r * 0.46f, cx + r * 0.30f, cy - r * 0.12f);
            inner.cubicTo(cx + r * 0.30f, cy + r * 0.12f, cx + r * 0.02f, cy + r * 0.14f, cx - r * 0.04f, cy + r * 0.36f);
            g.strokePath(inner, juce::PathStrokeType(strokeW * 0.88f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// Cloned MOD Desktop Hardware Material Textures, Knob Filmstrips & Trimmed PNG Cache
// ---------------------------------------------------------------------------
namespace {

std::mutex& modTexMtx() {
    static std::mutex m;
    return m;
}

juce::File& modTexRootStorage() {
    static juce::File root;
    return root;
}

// Trim empty transparent borders from MOD PNGs so units sit flush on the studio floor (zero floating gap!)
juce::Image trimTransparentBounds(const juce::Image& src) {
    if (!src.isValid() || src.getWidth() < 8 || src.getHeight() < 8 || !src.hasAlphaChannel())
        return src;
    const int w = src.getWidth();
    const int h = src.getHeight();
    juce::Image::BitmapData bd(src, juce::Image::BitmapData::readOnly);
    int minX = w, minY = h, maxX = -1, maxY = -1;
    for (int y = 0; y < h; ++y) {
        const auto* row = bd.getLinePointer(y);
        for (int x = 0; x < w; ++x) {
            const auto px = bd.getPixelColour(x, y);
            if (px.getAlpha() > 16) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }
        (void)row;
    }
    if (maxX <= minX || maxY <= minY)
        return src;
    minX = std::max(0, minX - 1);
    minY = std::max(0, minY - 1);
    maxX = std::min(w - 1, maxX + 1);
    maxY = std::min(h - 1, maxY + 1);
    if (minX == 0 && minY == 0 && maxX == w - 1 && maxY == h - 1)
        return src;
    return src.getClippedImage(juce::Rectangle<int>(minX, minY, maxX - minX + 1, maxY - minY + 1)).createCopy();
}

// Pre-baked mathematically C2-smooth 2D Gaussian-feathered elliptical shadow mask (zero hard edges!)
const juce::Image& getSoftGaussianShadowMask() {
    static juce::Image shadowImg;
    static std::once_flag once;
    std::call_once(once, []() {
        constexpr int W = 256;
        constexpr int H = 64;
        shadowImg = juce::Image(juce::Image::ARGB, W, H, true);
        juce::Image::BitmapData bd(shadowImg, juce::Image::BitmapData::writeOnly);
        for (int y = 0; y < H; ++y) {
            const float ny = (static_cast<float>(y) + 0.5f) / static_cast<float>(H) * 2.0f - 1.0f;
            for (int x = 0; x < W; ++x) {
                const float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(W) * 2.0f - 1.0f;
                const float r2 = nx * nx + ny * ny;
                if (r2 >= 1.0f) continue;
                const float wEdge = std::pow(1.0f - r2, 1.85f);
                const float gauss = std::exp(-3.4f * r2);
                const float a = juce::jlimit(0.0f, 1.0f, gauss * wEdge);
                bd.setPixelColour(x, y, juce::Colour::fromRGBA(12, 18, 30, static_cast<juce::uint8>(std::round(a * 255.0f))));
            }
        }
    });
    return shadowImg;
}

void drawTiledOrStretchedTexture(juce::Graphics& g,
                                 const juce::Image& tex,
                                 juce::Rectangle<float> dest,
                                 float cornerRadius,
                                 float opacity) {
    if (!tex.isValid() || opacity <= 0.005f)
        return;
    juce::Graphics::ScopedSaveState ss(g);
    juce::Path clip;
    if (cornerRadius > 0.0f) clip.addRoundedRectangle(dest, cornerRadius);
    else clip.addRectangle(dest);
    g.reduceClipRegion(clip);
    g.setOpacity(opacity);
    g.setImageResamplingQuality(juce::Graphics::highResamplingQuality);
    g.drawImage(tex, dest, juce::RectanglePlacement::stretchToFit, false);
}

} // namespace

void setModTexturesRoot(const juce::File& dir) {
    std::lock_guard<std::mutex> lk(modTexMtx());
    if (dir.isDirectory())
        modTexRootStorage() = dir;
}

juce::Image getModTexture(const juce::String& fileName) {
    if (fileName.isEmpty())
        return {};
    static std::unordered_map<std::string, juce::Image> texCache;
    const auto key = fileName.toStdString();
    {
        std::lock_guard<std::mutex> lk(modTexMtx());
        auto it = texCache.find(key);
        if (it != texCache.end())
            return it->second;
    }

    juce::Array<juce::File> searchDirs;
    {
        std::lock_guard<std::mutex> lk(modTexMtx());
        if (modTexRootStorage().isDirectory())
            searchDirs.add(modTexRootStorage());
    }
#ifdef PEDALM_REPO_ROOT
    searchDirs.add(juce::File(PEDALM_REPO_ROOT).getChildFile("pedalm_vst/assets/mod_textures"));
    searchDirs.add(juce::File(PEDALM_REPO_ROOT).getChildFile("local_assets/mod_textures"));
#endif

    juce::Image loaded;
    for (const auto& d : searchDirs) {
        const auto f = d.getChildFile(fileName);
        if (f.existsAsFile()) {
            loaded = juce::ImageFileFormat::loadFrom(f);
            if (loaded.isValid()) break;
        }
    }
    {
        std::lock_guard<std::mutex> lk(modTexMtx());
        texCache[key] = loaded;
    }
    return loaded;
}

ModKnobStyle pickModKnobStyle(const juce::String& nameAndDisplay, const juce::String& slot) {
    const auto low = nameAndDisplay.toLowerCase();
    if (low.contains("marshall") || low.contains("plexi") || low.contains("jcm") || low.contains("jvm")
        || low.contains("jmp") || low.contains("friedman") || low.contains("soldano") || low.contains("slo")
        || low.contains("vox") || low.contains("ac30") || low.contains("ac15") || low.contains("matchless")
        || low.contains("supersonic") || low.contains("rickenbacker") || low.contains("klon") || low.contains("centaur")
        || low.contains("guvnor") || low.contains("guv'nor"))
        return ModKnobStyle::GoldAmp;

    if (low.contains("tweed") || low.contains("champ") || low.contains("blues deluxe")
        || low.contains("hiwatt") || low.contains("polytone") || low.contains("chorus")
        || low.contains("echo") || low.contains("cream"))
        return ModKnobStyle::CreamVintage;

    if (low.contains("fender") || low.contains("twin") || low.contains("princeton") || low.contains("blueamp")
        || low.contains("orange") || low.contains("rockerverb"))
        return ModKnobStyle::BlackFluted;

    if (low.contains("dumble") || low.contains("ods"))
        return ModKnobStyle::CairoDark;

    if (low.contains("mesa") || low.contains("5150") || low.contains("6505") || low.contains("evh")
        || low.contains("peavey") || low.contains("svt") || low.contains("ampeg") || low.contains("darkglass")
        || low.contains("gk700") || low.contains("bottlerocket") || low.contains("bottle rocket")
        || slot == "amp" || slot == "cab")
        return ModKnobStyle::CairoDark;

    return ModKnobStyle::BlackFluted;
}

juce::Image getCachedHardwareImage(const juce::String& path) {
    if (path.isEmpty())
        return {};
    static std::mutex cacheMtx;
    static std::unordered_map<std::string, juce::Image> cache;
    const auto key = path.toStdString();
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        auto it = cache.find(key);
        if (it != cache.end())
            return it->second;
    }
    juce::Image img;
    juce::File f(path);
    if (f.existsAsFile())
        img = trimTransparentBounds(juce::ImageFileFormat::loadFrom(f));
    {
        std::lock_guard<std::mutex> lk(cacheMtx);
        cache[key] = img;
    }
    return img;
}

void drawSoftStudioShadow(juce::Graphics& g, juce::Rectangle<float> r, float intensity) {
    const auto& mask = getSoftGaussianShadowMask();
    if (!mask.isValid() || intensity <= 0.01f)
        return;

    juce::Graphics::ScopedSaveState ss(g);
    g.setImageResamplingQuality(juce::Graphics::highResamplingQuality);

    const float cx = r.getCentreX();
    const float bot = r.getBottom();
    const float w = r.getWidth();
    const float h = r.getHeight();

    // Pass 1: Wide softbox overhead diffused ambient floor spill (smoothly feathers to 0.0)
    const float w1 = w * 1.44f;
    const float h1 = std::max(24.0f, h * 0.36f);
    g.setOpacity(0.24f * intensity);
    g.drawImage(mask, juce::Rectangle<float>(cx - w1 * 0.5f, bot - h1 * 0.34f, w1, h1),
                juce::RectanglePlacement::stretchToFit, false);

    // Pass 2: Mid penumbra ground falloff directly under the unit footprint
    const float w2 = w * 1.14f;
    const float h2 = std::max(15.0f, h * 0.20f);
    g.setOpacity(0.26f * intensity);
    g.drawImage(mask, juce::Rectangle<float>(cx - w2 * 0.5f, bot - h2 * 0.38f + 1.5f, w2, h2),
                juce::RectanglePlacement::stretchToFit, false);

    // Pass 3: Soft feathered ambient-occlusion contact shadow right along the chassis bottom
    const float w3 = w * 0.96f;
    const float h3 = std::max(7.5f, h * 0.095f);
    g.setOpacity(0.32f * intensity);
    g.drawImage(mask, juce::Rectangle<float>(cx - w3 * 0.5f, bot - h3 * 0.52f + 0.8f, w3, h3),
                juce::RectanglePlacement::stretchToFit, false);
}

float getHardwareAspectRatio(const HardwareVisualSpec& spec) {
    if (spec.imagePath.isNotEmpty()) {
        auto img = getCachedHardwareImage(spec.imagePath);
        if (img.isValid() && img.getHeight() > 0)
            return juce::jlimit(0.54f, 3.6f, static_cast<float>(img.getWidth()) / static_cast<float>(img.getHeight()));
    }
    if (spec.slot == "amp")       return 1.82f;
    if (spec.slot == "cab")       return 1.32f;
    if (spec.slot == "eq_filter") return 1.48f;
    return 0.72f;
}

// ---------------------------------------------------------------------------
// White Studio Cyclorama Backdrop & NDSP Frosted Glass Panel
// ---------------------------------------------------------------------------
void drawWhiteStudioBackdrop(juce::Graphics& g, juce::Rectangle<float> b) {
    // Seamless photographic white-studio infinity cyclorama (smooth soft cove curve, no hard seam!)
    juce::ColourGradient wallGrad(juce::Colour(0xfff8f9fc), b.getCentreX(), b.getY(),
                                  juce::Colour(0xffe1e5ed), b.getCentreX(), b.getBottom(), false);
    wallGrad.addColour(0.56, juce::Colour(0xfff1f3f7));
    wallGrad.addColour(0.72, juce::Colour(0xffe5e9f0));
    wallGrad.addColour(0.82, juce::Colour(0xffeceff5));
    wallGrad.addColour(0.92, juce::Colour(0xffe6eaf2));
    g.setGradientFill(wallGrad);
    g.fillRect(b);

    // Overhead studio key-light softbox radial falloff
    juce::ColourGradient softbox(juce::Colour(0x78ffffff), b.getCentreX(), b.getY() + b.getHeight() * 0.12f,
                                 juce::Colour(0x00ffffff), b.getCentreX(), b.getY() + b.getHeight() * 0.86f, true);
    g.setGradientFill(softbox);
    g.fillRect(b);

    // Gentle studio side vignette for natural 3D depth
    juce::ColourGradient leftFalloff(juce::Colour(0x140f172a), b.getX(), b.getCentreY(),
                                     juce::Colour(0x000f172a), b.getX() + b.getWidth() * 0.15f, b.getCentreY(), false);
    g.setGradientFill(leftFalloff);
    g.fillRect(b.withWidth(b.getWidth() * 0.18f));

    juce::ColourGradient rightFalloff(juce::Colour(0x000f172a), b.getRight() - b.getWidth() * 0.15f, b.getCentreY(),
                                      juce::Colour(0x140f172a), b.getRight(), b.getCentreY(), false);
    g.setGradientFill(rightFalloff);
    g.fillRect(b.withLeft(b.getRight() - b.getWidth() * 0.18f));
}

void drawFrostedGlassPanel(juce::Graphics& g, juce::Rectangle<float> b, float cornerRadius) {
    juce::ColourGradient bg(juce::Colour(0xeb171b22), b.getX(), b.getY(),
                            juce::Colour(0xf2111419), b.getX(), b.getBottom(), false);
    g.setGradientFill(bg);
    if (cornerRadius > 0.0f)
        g.fillRoundedRectangle(b, cornerRadius);
    else
        g.fillRect(b);

    // Subtle frosted glass sheen at top edge (NDSP aesthetic)
    juce::ColourGradient sheen(juce::Colour(0x14ffffff), b.getX(), b.getY(),
                               juce::Colour(0x00ffffff), b.getX(), b.getY() + 36.0f, false);
    g.setGradientFill(sheen);
    if (cornerRadius > 0.0f)
        g.fillRoundedRectangle(b.withHeight(std::min(36.0f, b.getHeight())), cornerRadius);
    else
        g.fillRect(b.withHeight(std::min(36.0f, b.getHeight())));

    // Crisp 1px frosted border
    g.setColour(colGlassBorder());
    if (cornerRadius > 0.0f)
        g.drawRoundedRectangle(b.reduced(0.5f), cornerRadius, 1.0f);
    else
        g.drawRect(b, 1.0f);
}

// ---------------------------------------------------------------------------
// Realistic Photographed MOD Desktop Knob Filmstrip + Precision Arc Renderer
// ---------------------------------------------------------------------------
void drawRotaryKnobGraphic(juce::Graphics& g,
                           juce::Rectangle<float> b,
                           float norm01,
                           juce::Colour accentColour,
                           bool isAmpSkirt,
                           bool isHighlighted,
                           ModKnobStyle knobStyle) {
    const float v = juce::jlimit(0.0f, 1.0f, norm01);
    const float d = std::min(b.getWidth(), b.getHeight());
    const float cx = b.getCentreX();
    const float cy = b.getCentreY();
    const float rad = d * 0.44f;

    const float startAngle = -juce::MathConstants<float>::pi * 0.75f;
    const float endAngle   =  juce::MathConstants<float>::pi * 0.75f;
    const float angle      = startAngle + v * (endAngle - startAngle);

    // Outer subtle arc track (only when large enough — e.g. interactive Detail Editor knobs)
    if (d >= 30.0f) {
        const float arcR = rad * 1.07f;
        juce::Path track;
        track.addCentredArc(cx, cy, arcR, arcR, 0.0f, startAngle, endAngle, true);
        g.setColour(juce::Colour(0x28ffffff));
        g.strokePath(track, juce::PathStrokeType(2.0f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));

        juce::Path valArc;
        valArc.addCentredArc(cx, cy, arcR, arcR, 0.0f, startAngle, angle, true);
        g.setColour(isHighlighted ? juce::Colours::white : accentColour);
        g.strokePath(valArc, juce::PathStrokeType(2.4f, juce::PathStrokeType::curved, juce::PathStrokeType::rounded));
    }

    // Try authentic MOD Desktop 65/70-frame photographed hardware knob filmstrip FIRST!
    const char* stripName = "knob_black_65.png";
    switch (knobStyle) {
        case ModKnobStyle::GoldAmp:      stripName = "knob_gold_65.png";  break;
        case ModKnobStyle::CreamVintage: stripName = "knob_cream_65.png"; break;
        case ModKnobStyle::CairoDark:    stripName = "knob_cairo_65.png"; break;
        case ModKnobStyle::NamDark:      stripName = "knob_nam_50.png";   break;
        case ModKnobStyle::BlackFluted:  stripName = "knob_black_65.png"; break;
    }
    const auto strip = getModTexture(stripName);
    if (strip.isValid() && strip.getHeight() > 0 && strip.getWidth() >= strip.getHeight() * 8) {
        const int frameH = strip.getHeight();
        const int nFrames = strip.getWidth() / frameH;
        const int idx = juce::jlimit(0, nFrames - 1, static_cast<int>(std::round(v * static_cast<float>(nFrames - 1))));
        const float drawD = rad * 2.04f;
        const auto dst = juce::Rectangle<float>(cx - drawD * 0.5f, cy - drawD * 0.5f, drawD, drawD);

        juce::Graphics::ScopedSaveState ss(g);
        g.setImageResamplingQuality(juce::Graphics::highResamplingQuality);
        g.setOpacity(1.0f);
        g.drawImage(strip,
                    static_cast<int>(std::round(dst.getX())),
                    static_cast<int>(std::round(dst.getY())),
                    static_cast<int>(std::round(dst.getWidth())),
                    static_cast<int>(std::round(dst.getHeight())),
                    idx * frameH, 0, frameH, frameH, false);

        if (isHighlighted && d >= 28.0f) {
            g.setColour(accentColour.withAlpha(0.55f));
            g.drawEllipse(cx - rad * 0.94f, cy - rad * 0.94f, rad * 1.88f, rad * 1.88f, 1.3f);
        }
        return;
    }

    // Fallback procedural metallic knob
    g.setColour(juce::Colour(0x55000000));
    g.fillEllipse(cx - rad * 0.92f, cy - rad * 0.78f + d * 0.08f, rad * 1.84f, rad * 1.84f);

    const float rimR = rad * (isAmpSkirt ? 0.94f : 0.88f);
    juce::ColourGradient rimGrad(juce::Colour(0xff424854), cx - rimR * 0.5f, cy - rimR * 0.7f,
                                 juce::Colour(0xff12151b), cx + rimR * 0.5f, cy + rimR * 0.7f, false);
    g.setGradientFill(rimGrad);
    g.fillEllipse(cx - rimR, cy - rimR, rimR * 2.0f, rimR * 2.0f);

    g.setColour(isHighlighted ? accentColour.withAlpha(0.9f) : juce::Colour(0x40ffffff));
    g.drawEllipse(cx - rimR, cy - rimR, rimR * 2.0f, rimR * 2.0f, isHighlighted ? 1.4f : 0.8f);

    const float capR = rimR * (isAmpSkirt ? 0.66f : 0.76f);
    juce::ColourGradient capGrad(isAmpSkirt ? juce::Colour(0xffd4d9e2) : juce::Colour(0xff2c313c),
                                 cx - capR * 0.4f, cy - capR * 0.6f,
                                 isAmpSkirt ? juce::Colour(0xff7e8694) : juce::Colour(0xff171a21),
                                 cx + capR * 0.5f, cy + capR * 0.6f, false);
    g.setGradientFill(capGrad);
    g.fillEllipse(cx - capR, cy - capR, capR * 2.0f, capR * 2.0f);

    const float px0 = cx + std::sin(angle) * (capR * 0.20f);
    const float py0 = cy - std::cos(angle) * (capR * 0.20f);
    const float px1 = cx + std::sin(angle) * (rimR * 0.88f);
    const float py1 = cy - std::cos(angle) * (rimR * 0.88f);
    g.setColour(isAmpSkirt ? juce::Colour(0xff14161a) : juce::Colour(0xfff5f7fa));
    g.drawLine(px0, py0, px1, py1, std::max(1.4f, d * 0.055f));
}

// ---------------------------------------------------------------------------
// Realistic 3D Studio Hardware Unit Renderer
// ---------------------------------------------------------------------------
void drawHardwareUnit(juce::Graphics& g,
                      juce::Rectangle<float> bounds,
                      const HardwareVisualSpec& spec,
                      bool castStudioShadow,
                      bool isLargeDetail) {
    if (bounds.getWidth() < 12.0f || bounds.getHeight() < 12.0f)
        return;

    // Preserve realistic hardware aspect ratio centered inside bounds
    const float targetAr = getHardwareAspectRatio(spec);
    const float availAr = bounds.getWidth() / bounds.getHeight();
    juce::Rectangle<float> r = bounds;
    if (availAr > targetAr) {
        const float w = bounds.getHeight() * targetAr;
        r = bounds.withSizeKeepingCentre(w, bounds.getHeight());
    } else {
        const float h = bounds.getWidth() / targetAr;
        r = bounds.withSizeKeepingCentre(bounds.getWidth(), h);
    }

    // 1) If real MOD Desktop transparent PNG exists, compute its EXACT fitted rect first so
    //    both the soft Gaussian studio shadow and selection glow sit 100% FLUSH against the unit bottom!
    if (spec.imagePath.isNotEmpty()) {
        auto img = getCachedHardwareImage(spec.imagePath);
        if (img.isValid() && img.getHeight() > 0) {
            const float imgAr = static_cast<float>(img.getWidth()) / static_cast<float>(img.getHeight());
            juce::Rectangle<float> imgDst = r;
            if (r.getWidth() / r.getHeight() > imgAr) {
                imgDst = r.withSizeKeepingCentre(r.getHeight() * imgAr, r.getHeight());
            } else {
                imgDst = r.withSizeKeepingCentre(r.getWidth(), r.getWidth() / imgAr);
            }

            if (castStudioShadow)
                drawSoftStudioShadow(g, imgDst, 1.0f);

            juce::Graphics::ScopedSaveState ss(g);
            // CRITICAL: reset graphics opacity to 1.0 so prior shadow alpha never fades the PNG!
            g.setOpacity(spec.bypassed ? 0.45f : 1.0f);
            g.setImageResamplingQuality(juce::Graphics::highResamplingQuality);
            g.drawImage(img, imgDst, juce::RectanglePlacement::stretchToFit, false);
            if (spec.selected || spec.aiFocused) {
                g.setColour(colAmber().withAlpha(spec.aiFocused ? 0.28f : 0.16f));
                g.drawRoundedRectangle(imgDst.expanded(4.0f), 9.0f, 4.0f);
                g.setColour(colAmber());
                g.drawRoundedRectangle(imgDst.expanded(2.0f), 7.5f, 2.0f);
            }
            return;
        }
    }

    // 2) Photorealistic multi-layer Gaussian-feathered white-studio ground shadow for synthesized hardware units
    if (castStudioShadow)
        drawSoftStudioShadow(g, r, 1.0f);

    // 3) Cloned MOD Desktop Material + Photographed Knob 3D Hardware Rendering
    //    (Neural Classic Amps, Guitarix Amps without modgui, Third-Party VST3s)
    const auto fullIdentity = spec.name + " " + spec.displayName;
    const auto pal = pickPalette(fullIdentity, spec.slot);
    const auto knobStyle = pickModKnobStyle(fullIdentity, spec.slot);
    juce::Graphics::ScopedSaveState ss(g);
    g.setOpacity(spec.bypassed ? 0.50f : 1.0f);
    const bool drawFaceLabel = castStudioShadow || isLargeDetail;

    const float cr = std::max(4.5f, std::min(r.getWidth(), r.getHeight()) * 0.075f);

    // Outer 3D housing body + cloned MOD Desktop material grain (pebbled tolex / vintage wood / powder-coat!)
    juce::ColourGradient bodyGrad(pal.bodyTop, r.getX(), r.getY(),
                                  pal.bodyBot, r.getX(), r.getBottom(), false);
    g.setGradientFill(bodyGrad);
    g.fillRoundedRectangle(r, cr);

    if (spec.slot == "amp" || spec.slot == "cab") {
        const auto shellTex = pal.isTweed ? getModTexture("wood_amp_grain.png")
                                          : getModTexture("tolex_pebble.png");
        drawTiledOrStretchedTexture(g, shellTex, r, cr, pal.isTweed ? 0.42f : 0.34f);
    } else if (spec.slot != "eq_filter") {
        const auto pedalTex = getModTexture("pedal_metal_black.png");
        drawTiledOrStretchedTexture(g, pedalTex, r, cr, 0.26f);
    }

    // Subtle top key-light specular & dark bottom bevel for natural 3D depth
    juce::ColourGradient topSpec(juce::Colour(0x28ffffff), r.getX(), r.getY(),
                                 juce::Colour(0x00ffffff), r.getX(), r.getY() + r.getHeight() * 0.22f, false);
    g.setGradientFill(topSpec);
    g.fillRoundedRectangle(r, cr);

    g.setColour(juce::Colour(0x36ffffff));
    g.drawRoundedRectangle(r.reduced(0.6f), cr, 1.1f);
    g.setColour(juce::Colour(0x70000000));
    g.drawRoundedRectangle(r, cr, 1.0f);

    // Helper to fetch live knob value or balanced default
    auto knobAt = [&](int idx, float fallback) -> float {
        if (idx >= 0 && idx < static_cast<int>(spec.knobRaws.size()))
            return spec.knobRaws[(size_t)idx];
        return fallback;
    };

    if (spec.slot == "amp") {
        // Metallic amp cabinet corner protectors (4 corners, authentic MOD Desktop head feel)
        {
            const float cw = std::max(5.0f, std::min(11.0f, r.getWidth() * 0.065f));
            g.setColour(juce::Colour(0xaa0b0d12));
            g.fillRoundedRectangle(r.getX(), r.getY(), cw, cw, cr * 0.6f);
            g.fillRoundedRectangle(r.getRight() - cw, r.getY(), cw, cw, cr * 0.6f);
            g.fillRoundedRectangle(r.getX(), r.getBottom() - cw, cw, cw, cr * 0.6f);
            g.fillRoundedRectangle(r.getRight() - cw, r.getBottom() - cw, cw, cw, cr * 0.6f);
            g.setColour(juce::Colour(0x30ffffff));
            g.drawRoundedRectangle(r.getX() + 0.5f, r.getY() + 0.5f, cw - 1.0f, cw - 1.0f, cr * 0.5f, 0.7f);
            g.drawRoundedRectangle(r.getRight() - cw + 0.5f, r.getY() + 0.5f, cw - 1.0f, cw - 1.0f, cr * 0.5f, 0.7f);
        }

        // --- AMP HEAD: Upper woven MOD Desktop grille cloth + Lower metallic control panel ---
        auto inner = r.reduced(r.getWidth() * 0.052f, r.getHeight() * 0.09f);
        auto topGrille = inner.removeFromTop(inner.getHeight() * 0.45f);
        inner.removeFromTop(r.getHeight() * 0.045f);
        auto ctrlPlate = inner;

        // Upper amp grille textured with real MOD Desktop woven tweed or acoustic speaker cloth!
        const bool warmCloth = pal.isTweed || fullIdentity.toLowerCase().contains("orange")
                            || fullIdentity.toLowerCase().contains("vox") || fullIdentity.toLowerCase().contains("matchless");
        g.setColour(warmCloth ? juce::Colour(0xff5e492c) : juce::Colour(0xff14171d));
        g.fillRoundedRectangle(topGrille, cr * 0.45f);
        const auto grilleTex = getModTexture(warmCloth ? "grille_tweed.png" : "grille_cab_mesh.png");
        drawTiledOrStretchedTexture(g, grilleTex, topGrille, cr * 0.45f, warmCloth ? 0.85f : 0.42f);

        // Recessed shadow inside grille frame + authentic vintage piping
        juce::ColourGradient grilleShade(juce::Colour(0x55000000), topGrille.getX(), topGrille.getY(),
                                         juce::Colour(0x00000000), topGrille.getX(), topGrille.getY() + topGrille.getHeight() * 0.35f, false);
        g.setGradientFill(grilleShade);
        g.fillRoundedRectangle(topGrille, cr * 0.45f);
        g.setColour(pal.accent.withAlpha(0.55f));
        g.drawRoundedRectangle(topGrille, cr * 0.45f, 1.0f);

        // Centered embossed hardware badge plate on grille cloth
        if (drawFaceLabel) {
            const auto badgeText = compactHardwareBadge(spec.labelText());
            const float bw = std::min(topGrille.getWidth() * 0.86f, std::max(68.0f, badgeText.length() * 6.4f + 16.0f));
            const float bh = std::max(13.0f, topGrille.getHeight() * 0.56f);
            auto badge = topGrille.withSizeKeepingCentre(bw, bh);
            g.setColour(juce::Colour(0xc8101217));
            g.fillRoundedRectangle(badge, 3.0f);
            g.setColour(pal.accent.withAlpha(0.65f));
            g.drawRoundedRectangle(badge, 3.0f, 0.85f);
            g.setColour(pal.isTweed ? juce::Colour(0xfff7ebd0) : juce::Colour(0xfff2f5fa));
            g.setFont(displayFont(std::max(7.6f, bh * 0.52f), true, 0.055f));
            g.drawFittedText(badgeText, badge.reduced(5.0f, 1.0f).toNearestInt(), juce::Justification::centred, 1);
        } else {
            auto bar = topGrille.withSizeKeepingCentre(topGrille.getWidth() * 0.44f, std::max(4.0f, topGrille.getHeight() * 0.24f));
            g.setColour(juce::Colour(0xaa0e1117));
            g.fillRoundedRectangle(bar, 2.0f);
            g.setColour(pal.accent.withAlpha(0.85f));
            g.drawRoundedRectangle(bar, 2.0f, 0.8f);
        }

        // Lower metallic control faceplate + real MOD Desktop brushed metal / cream enamel grain!
        juce::ColourGradient plateGrad(pal.faceTop, ctrlPlate.getX(), ctrlPlate.getY(),
                                       pal.faceBot, ctrlPlate.getX(), ctrlPlate.getBottom(), false);
        g.setGradientFill(plateGrad);
        g.fillRoundedRectangle(ctrlPlate, cr * 0.35f);
        const auto plateTex = getModTexture(pal.isSilverFace ? "enamel_cream.png" : "metal_brushed_dark.png");
        drawTiledOrStretchedTexture(g, plateTex, ctrlPlate, cr * 0.35f, pal.isSilverFace ? 0.28f : 0.38f);
        g.setColour(juce::Colour(0x2effffff));
        g.drawRoundedRectangle(ctrlPlate, cr * 0.35f, 0.85f);

        // Real MOD Desktop ruby jewel pilot lamp + row of photographed 65-frame MOD amp knobs
        if (!isLargeDetail) {
            const float ledD = std::max(6.5f, ctrlPlate.getHeight() * 0.38f);
            const float ledX = ctrlPlate.getX() + ctrlPlate.getWidth() * 0.08f;
            const float ledY = ctrlPlate.getCentreY();
            const auto ledImg = getModTexture(spec.bypassed ? "led_red_off.png" : "led_red_on.png");
            if (ledImg.isValid()) {
                g.drawImage(ledImg, juce::Rectangle<float>(ledX - ledD * 0.5f, ledY - ledD * 0.5f, ledD, ledD),
                            juce::RectanglePlacement::centred, false);
            } else {
                const auto ledCol = spec.bypassed ? juce::Colour(0xff3a1a1a) : pal.accent;
                g.setColour(ledCol);
                g.fillEllipse(ledX - ledD * 0.35f, ledY - ledD * 0.35f, ledD * 0.7f, ledD * 0.7f);
            }

            const int nKnobs = 5;
            auto knobArea = ctrlPlate.withLeft(ledX + ledD * 0.85f).reduced(4.0f, 2.0f);
            const float slotW = knobArea.getWidth() / nKnobs;
            const float kd = std::min(slotW * 0.90f, knobArea.getHeight() * 0.86f);
            for (int i = 0; i < nKnobs; ++i) {
                const float kx = knobArea.getX() + (i + 0.5f) * slotW;
                drawRotaryKnobGraphic(g, juce::Rectangle<float>(kx - kd * 0.5f, knobArea.getCentreY() - kd * 0.5f, kd, kd),
                                      knobAt(i, 0.35f + 0.12f * i), pal.accent, true, false, knobStyle);
            }
        }
    } else if (spec.slot == "cab") {
        // --- SPEAKER CABINET: Real MOD Desktop acoustic speaker mesh + speaker cones + piping ---
        const auto mesh = r.reduced(r.getWidth() * 0.068f, r.getHeight() * 0.088f);
        juce::ColourGradient meshGrad(pal.faceTop, mesh.getX(), mesh.getY(),
                                      pal.faceBot, mesh.getX(), mesh.getBottom(), false);
        g.setGradientFill(meshGrad);
        g.fillRoundedRectangle(mesh, cr * 0.45f);
        const auto meshTex = getModTexture(pal.isTweed ? "grille_tweed.png" : "grille_cab_mesh.png");
        drawTiledOrStretchedTexture(g, meshTex, mesh, cr * 0.45f, pal.isTweed ? 0.75f : 0.65f);

        // White/gold piping border
        g.setColour(pal.accent.withAlpha(0.60f));
        g.drawRoundedRectangle(mesh, cr * 0.45f, 1.25f);

        // Center cabinet nameplate
        if (drawFaceLabel) {
            const float bw = std::min(mesh.getWidth() * 0.68f, 98.0f);
            const float bh = std::max(13.0f, mesh.getHeight() * 0.22f);
            auto plate = juce::Rectangle<float>(mesh.getCentreX() - bw * 0.5f, mesh.getCentreY() - bh * 0.5f, bw, bh);
            g.setColour(juce::Colour(0xdc101216));
            g.fillRoundedRectangle(plate, 2.8f);
            g.setColour(pal.accent.withAlpha(0.70f));
            g.drawRoundedRectangle(plate, 2.8f, 0.85f);
            g.setColour(juce::Colours::white);
            g.setFont(displayFont(std::max(7.4f, bh * 0.52f), true, 0.055f));
            g.drawFittedText(compactHardwareBadge(spec.labelText()), plate.reduced(3.0f, 1.0f).toNearestInt(), juce::Justification::centred, 1);
        } else {
            auto bar = mesh.withSizeKeepingCentre(mesh.getWidth() * 0.36f, std::max(4.0f, mesh.getHeight() * 0.10f));
            g.setColour(pal.accent.withAlpha(0.75f));
            g.fillRoundedRectangle(bar, 1.5f);
        }
    } else if (spec.slot == "eq_filter") {
        // --- RACK / GRAPHIC EQ UNIT ---
        const auto face = r.reduced(r.getWidth() * 0.04f, r.getHeight() * 0.08f);
        juce::ColourGradient fg(pal.faceTop, face.getX(), face.getY(), pal.faceBot, face.getX(), face.getBottom(), false);
        g.setGradientFill(fg);
        g.fillRoundedRectangle(face, cr * 0.4f);
        drawTiledOrStretchedTexture(g, getModTexture("metal_brushed_dark.png"), face, cr * 0.4f, 0.35f);

        if (!isLargeDetail) {
            const int bands = 7;
            auto slidersArea = face.reduced(face.getWidth() * 0.09f, face.getHeight() * 0.20f);
            const float sw = slidersArea.getWidth() / bands;
            for (int i = 0; i < bands; ++i) {
                const float x = slidersArea.getX() + (i + 0.5f) * sw;
                g.setColour(juce::Colour(0xff0b0e13));
                g.fillRoundedRectangle(x - 2.0f, slidersArea.getY(), 4.0f, slidersArea.getHeight(), 2.0f);
                const float v = knobAt(i, 0.5f + 0.16f * std::sin(i * 1.1f));
                const float cy = slidersArea.getBottom() - v * slidersArea.getHeight();
                g.setColour(juce::Colour(0xffdce3ee));
                g.fillRoundedRectangle(x - sw * 0.28f, cy - 3.0f, sw * 0.56f, 6.0f, 1.5f);
                g.setColour(pal.accent);
                g.drawHorizontalLine(static_cast<int>(cy), x - sw * 0.22f, x + sw * 0.22f);
            }
        }
    } else {
        // --- DIE-CAST STOMPBOX PEDAL WITH CLONED MOD DESKTOP KNOBS, LED & CHROME FOOTSWITCH ---
        const auto face = r.reduced(r.getWidth() * 0.06f, r.getHeight() * 0.05f);
        juce::ColourGradient fg(pal.faceTop, face.getX(), face.getY(), pal.faceBot, face.getX(), face.getBottom(), false);
        g.setGradientFill(fg);
        g.fillRoundedRectangle(face, cr * 0.7f);
        drawTiledOrStretchedTexture(g, getModTexture("enamel_cream.png"), face, cr * 0.7f, 0.14f);

        if (!isLargeDetail) {
            auto knobZone = face.withHeight(face.getHeight() * 0.44f).reduced(face.getWidth() * 0.07f, face.getHeight() * 0.04f);
            const int nK = std::min(4, std::max(2, static_cast<int>(spec.knobRaws.empty() ? 3 : spec.knobRaws.size())));
            const int cols = (nK <= 3) ? nK : 2;
            const int rows = (nK <= 3) ? 1 : 2;
            const float cw = knobZone.getWidth() / cols;
            const float ch = knobZone.getHeight() / rows;
            const float kd = std::min(cw * 0.90f, ch * 0.92f);
            for (int i = 0; i < nK; ++i) {
                const int cxI = i % cols;
                const int ryI = i / cols;
                const float kx = knobZone.getX() + (cxI + 0.5f) * cw;
                const float ky = knobZone.getY() + (ryI + 0.5f) * ch;
                drawRotaryKnobGraphic(g, juce::Rectangle<float>(kx - kd * 0.5f, ky - kd * 0.5f, kd, kd),
                                      knobAt(i, 0.4f + 0.15f * i), pal.accent, false, false, knobStyle);
            }
        }

        // Center real MOD Desktop Ruby LED + engraved pedal name
        const float ledY = face.getY() + face.getHeight() * 0.52f;
        const float ledD = std::max(6.5f, face.getWidth() * 0.14f);
        const auto ledImg = getModTexture(spec.bypassed ? "led_red_off.png" : "led_red_on.png");
        if (ledImg.isValid()) {
            g.drawImage(ledImg, juce::Rectangle<float>(face.getCentreX() - ledD * 0.5f, ledY - ledD * 0.5f, ledD, ledD),
                        juce::RectanglePlacement::centred, false);
        } else {
            const float ledR = ledD * 0.35f;
            g.setColour(spec.bypassed ? juce::Colour(0xff2b1616) : juce::Colour(0xffff4d4d));
            g.fillEllipse(face.getCentreX() - ledR, ledY - ledR, ledR * 2.0f, ledR * 2.0f);
        }

        if (drawFaceLabel) {
            auto titleRect = juce::Rectangle<float>(face.getX() + 4.0f, ledY + ledD * 0.52f,
                                                    face.getWidth() - 8.0f, face.getHeight() * 0.16f);
            g.setColour(pal.textCol);
            g.setFont(displayFont(std::max(7.6f, face.getWidth() * 0.135f), true, 0.05f));
            g.drawFittedText(compactHardwareBadge(spec.labelText()), titleRect.toNearestInt(), juce::Justification::centred, 1);
        } else {
            g.setColour(pal.textCol.withAlpha(0.35f));
            const float ly = ledY + ledD * 0.72f;
            g.drawHorizontalLine(static_cast<int>(ly), face.getX() + face.getWidth() * 0.22f, face.getRight() - face.getWidth() * 0.22f);
            g.setColour(pal.textCol.withAlpha(0.20f));
            g.drawHorizontalLine(static_cast<int>(ly + 3.0f), face.getX() + face.getWidth() * 0.30f, face.getRight() - face.getWidth() * 0.30f);
        }

        // Real MOD Desktop photographed chrome stomp footswitch at bottom!
        if (!isLargeDetail) {
            const float fsY = face.getBottom() - face.getHeight() * 0.14f;
            const float fsD = std::max(11.0f, face.getWidth() * 0.28f);
            const auto fsImg = getModTexture("footswitch_chrome.png");
            if (fsImg.isValid()) {
                g.drawImage(fsImg, juce::Rectangle<float>(face.getCentreX() - fsD * 0.5f, fsY - fsD * 0.5f, fsD, fsD),
                            juce::RectanglePlacement::centred, false);
            } else {
                const float fsR = fsD * 0.42f;
                g.setColour(juce::Colour(0xffa7b0be));
                g.fillEllipse(face.getCentreX() - fsR, fsY - fsR, fsR * 2.0f, fsR * 2.0f);
            }
        }
    }

    // Selection / AI Focus ring (clean amber NDSP/BIAS FX highlight)
    if (spec.selected || spec.aiFocused) {
        g.setColour(colAmber().withAlpha(spec.aiFocused ? 0.30f : 0.16f));
        g.drawRoundedRectangle(r.expanded(4.0f), cr + 3.0f, 4.5f);
        g.setColour(colAmber());
        g.drawRoundedRectangle(r.expanded(2.0f), cr + 1.5f, 2.0f);
    }
}

} // namespace art

// ---------------------------------------------------------------------------
// StudioIconButton
// ---------------------------------------------------------------------------
StudioIconButton::StudioIconButton(const juce::String& name, IconKind k, const juce::String& tooltipText)
    : juce::Button(name), icon(k) {
    if (tooltipText.isNotEmpty())
        setTooltip(tooltipText);
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void StudioIconButton::paintButton(juce::Graphics& g, bool highlighted, bool down) {
    auto b = getLocalBounds().toFloat().reduced(1.0f);
    if (lightBackdrop) {
        if (isEnabled() && (highlighted || down)) {
            const auto bg = down ? juce::Colour(0x1a0f172a)
                                 : juce::Colour(0x0e0f172a);
            g.setColour(bg);
            g.fillRoundedRectangle(b, cornerRadius);
        }
        const auto icCol = !isEnabled() ? juce::Colour(0x40161b24)
                         : activeState  ? juce::Colour(0xffc47814)
                         : highlighted  ? juce::Colour(0xff0b0e14)
                                        : juce::Colour(0xdc171c25);
        const float sz = std::min(b.getWidth(), b.getHeight()) * 0.56f;
        art::drawIcon(g, icon, b.withSizeKeepingCentre(sz, sz), icCol, 1.55f);
        return;
    }

    if (bordered || highlighted || activeState) {
        const auto bg = down        ? juce::Colour(0x28ffffff)
                      : activeState ? accentCol.withAlpha(0.18f)
                      : highlighted ? juce::Colour(0x16ffffff)
                                    : juce::Colour(0x0dffffff);
        g.setColour(bg);
        g.fillRoundedRectangle(b, cornerRadius);
        if (bordered || activeState) {
            g.setColour(activeState ? accentCol.withAlpha(0.75f) : art::colGlassBorder());
            g.drawRoundedRectangle(b, cornerRadius, 1.0f);
        }
    }

    const auto icCol = !isEnabled() ? juce::Colour(0xff475060)
                     : activeState  ? accentCol
                     : highlighted  ? juce::Colours::white
                                    : juce::Colour(0xffb8c0ce);
    const float sz = std::min(b.getWidth(), b.getHeight()) * 0.56f;
    art::drawIcon(g, icon, b.withSizeKeepingCentre(sz, sz), icCol, 1.6f);

    if (showDot) {
        const float d = 6.0f;
        g.setColour(dotColour);
        g.fillEllipse(b.getRight() - d - 3.0f, b.getY() + 3.0f, d, d);
    }
}

// ---------------------------------------------------------------------------
// HardwareKnobSlider
// ---------------------------------------------------------------------------
HardwareKnobSlider::HardwareKnobSlider(const juce::String& sym, bool ampSkirtStyle, ModKnobStyle style)
    : juce::Slider(juce::Slider::RotaryVerticalDrag, juce::Slider::NoTextBox),
      paramLabel(sym),
      ampSkirt(ampSkirtStyle),
      knobStyle(style) {
    setRange(0.0, 1.0, 0.002);
    setVelocityBasedMode(false);
    setMouseDragSensitivity(145);
    setMouseCursor(juce::MouseCursor::UpDownResizeCursor);
}

void HardwareKnobSlider::setDisplayMeta(const juce::String& labelText, float minV, float maxV, float defRaw, bool tunedFlag) {
    paramLabel = labelText;
    physMin = minV;
    physMax = maxV;
    defaultRaw = defRaw;
    tuned = tunedFlag;
    setDoubleClickReturnValue(true, static_cast<double>(defRaw));
    repaint();
}

void HardwareKnobSlider::paint(juce::Graphics& g) {
    auto b = getLocalBounds().toFloat();
    auto valRect = b.removeFromBottom(16.0f);
    auto lblRect = b.removeFromBottom(18.0f);
    auto knobRect = b.reduced(4.0f, 2.0f);

    const float norm = static_cast<float>(getValue());
    const bool hot = isMouseOverOrDragging() || aiHighlight > 0.05f;
    const auto accent = (aiHighlight > 0.05f) ? art::colAmber()
                      : tuned                 ? art::colAmber()
                                              : juce::Colour(0xff94a3b8);

    art::drawRotaryKnobGraphic(g, knobRect, norm, accent, ampSkirt, hot, knobStyle);

    g.setColour(hot ? juce::Colours::white : juce::Colour(0xffcbd5e1));
    g.setFont(art::displayFont(11.2f, true, 0.06f));
    g.drawFittedText(paramLabel.toUpperCase(), lblRect.toNearestInt(), juce::Justification::centred, 1);

    const float phys = physMin + norm * (physMax - physMin);
    const auto vStr = (std::abs(physMax - physMin) >= 50.0f) ? juce::String(phys, 1)
                    : (std::abs(physMax - physMin) >= 5.0f)  ? juce::String(phys, 1)
                                                             : juce::String(phys, 2);
    g.setColour(hot ? art::colAmber() : art::colTextMuted());
    g.setFont(art::uiFont(10.8f, false, 0.02f));
    g.drawFittedText(vStr, valRect.toNearestInt(), juce::Justification::centred, 1);
}

// ---------------------------------------------------------------------------
// HardwareToggleSwitch
// ---------------------------------------------------------------------------
HardwareToggleSwitch::HardwareToggleSwitch(const juce::String& labelText)
    : juce::ToggleButton(labelText), title(labelText) {
    setMouseCursor(juce::MouseCursor::PointingHandCursor);
}

void HardwareToggleSwitch::paintButton(juce::Graphics& g, bool highlighted, bool) {
    auto b = getLocalBounds().toFloat();
    auto lblRect = b.removeFromBottom(18.0f);
    const float cx = b.getCentreX();
    const float cy = b.getCentreY();
    const bool on = getToggleState();

    // Small status LED above switch
    const auto ledCol = on ? art::colAmber() : juce::Colour(0xff303642);
    if (on) {
        g.setColour(ledCol.withAlpha(0.32f));
        g.fillEllipse(cx - 6.0f, b.getY() + 2.0f, 12.0f, 12.0f);
    }
    g.setColour(ledCol);
    g.fillEllipse(cx - 3.0f, b.getY() + 5.0f, 6.0f, 6.0f);

    // Metallic hex nut base
    const float nutR = 9.0f;
    g.setColour(juce::Colour(0xff3c4350));
    g.fillEllipse(cx - nutR, cy - nutR + 4.0f, nutR * 2.0f, nutR * 2.0f);
    g.setColour(highlighted ? art::colAmber() : juce::Colour(0x44ffffff));
    g.drawEllipse(cx - nutR, cy - nutR + 4.0f, nutR * 2.0f, nutR * 2.0f, 1.0f);

    // Chrome toggle bat lever (up = ON, down = OFF)
    const float tipY = on ? (cy - 10.0f) : (cy + 18.0f);
    g.setColour(juce::Colour(0xffdce3ee));
    g.drawLine(cx, cy + 4.0f, cx, tipY, 4.2f);
    g.fillEllipse(cx - 3.8f, tipY - 3.8f, 7.6f, 7.6f);

    g.setColour(highlighted ? juce::Colours::white : juce::Colour(0xffcbd5e1));
    g.setFont(art::displayFont(10.4f, true, 0.07f));
    g.drawFittedText(title.toUpperCase(), lblRect.toNearestInt(), juce::Justification::centred, 1);
}

// ---------------------------------------------------------------------------
// ThinAmberScrollLookAndFeel (Ultra-Slim Warm Amber Scrollbar + NDSP Palette)
// ---------------------------------------------------------------------------
ThinAmberScrollLookAndFeel::ThinAmberScrollLookAndFeel() {
    setDefaultSansSerifTypefaceName("Segoe UI Variable Text");
    setColour(juce::PopupMenu::backgroundColourId, juce::Colour(0xf2151820));
    setColour(juce::PopupMenu::textColourId, art::colTextPrimary());
    setColour(juce::PopupMenu::highlightedBackgroundColourId, art::colAmber().withAlpha(0.22f));
    setColour(juce::PopupMenu::highlightedTextColourId, art::colAmber());
    setColour(juce::ComboBox::backgroundColourId, juce::Colour(0xff141821));
    setColour(juce::ComboBox::outlineColourId, art::colGlassBorder());
    setColour(juce::ComboBox::textColourId, art::colTextPrimary());
    setColour(juce::ComboBox::arrowColourId, art::colAmber());
    setColour(juce::AlertWindow::backgroundColourId, juce::Colour(0xff141820));
    setColour(juce::AlertWindow::textColourId, art::colTextPrimary());
    setColour(juce::AlertWindow::outlineColourId, art::colGlassBorder());
    setColour(juce::ResizableWindow::backgroundColourId, juce::Colour(0xff12151b));
    setColour(juce::Label::textColourId, juce::Colour(0xffcbd2de));
    setColour(juce::TextButton::buttonColourId, juce::Colour(0xff1c212c));
    setColour(juce::TextButton::buttonOnColourId, art::colAmber().withAlpha(0.24f));
    setColour(juce::TextButton::textColourOffId, art::colTextPrimary());
    setColour(juce::TextButton::textColourOnId, art::colAmber());
    setColour(juce::ToggleButton::textColourId, juce::Colour(0xffcbd2de));
    setColour(juce::ToggleButton::tickColourId, art::colAmber());
    setColour(juce::ToggleButton::tickDisabledColourId, juce::Colour(0xff5a6375));
    setColour(juce::ListBox::backgroundColourId, juce::Colour(0xff0d1016));
    setColour(juce::ListBox::outlineColourId, art::colGlassBorder());
    setColour(juce::ListBox::textColourId, art::colTextPrimary());
    setColour(juce::CaretComponent::caretColourId, juce::Colour(0xffe8edf5));
    setColour(juce::TextEditor::highlightColourId, art::colAmber().withAlpha(0.28f));
    setColour(juce::TextEditor::highlightedTextColourId, juce::Colours::white);
}
void ThinAmberScrollLookAndFeel::drawScrollbar(juce::Graphics& g,
                                               juce::ScrollBar&,
                                               int x, int y, int width, int height,
                                               bool isScrollbarVertical,
                                               int thumbStartPosition, int thumbSize,
                                               bool isMouseOver, bool isMouseDown) {
    if (thumbSize <= 0)
        return;

    const auto col = isMouseDown ? art::colAmber()
                   : isMouseOver ? art::colAmber().withAlpha(0.90f)
                                 : art::colAmber().withAlpha(0.55f);
    g.setColour(col);

    if (isScrollbarVertical) {
        const float barW = (isMouseOver || isMouseDown) ? 3.8f : 2.6f;
        const float bx = static_cast<float>(x) + (static_cast<float>(width) - barW) * 0.5f;
        g.fillRoundedRectangle(bx, static_cast<float>(thumbStartPosition) + 2.0f,
                               barW, std::max(14.0f, static_cast<float>(thumbSize) - 4.0f),
                               barW * 0.5f);
    } else {
        const float barH = (isMouseOver || isMouseDown) ? 3.8f : 2.6f;
        const float by = static_cast<float>(y) + (static_cast<float>(height) - barH) * 0.5f;
        g.fillRoundedRectangle(static_cast<float>(thumbStartPosition) + 2.0f, by,
                               std::max(14.0f, static_cast<float>(thumbSize) - 4.0f), barH,
                               barH * 0.5f);
    }
}

juce::AlertWindow* ThinAmberScrollLookAndFeel::createAlertWindow(
    const juce::String& title, const juce::String& message,
    const juce::String& button1, const juce::String& button2, const juce::String& button3,
    juce::MessageBoxIconType, int numButtons, juce::Component* associatedComponent) {
    // Minimal monochrome style: omit giant warning/info triangles.
    return LookAndFeel_V4::createAlertWindow(
        title, message, button1, button2, button3,
        juce::MessageBoxIconType::NoIcon, numButtons, associatedComponent);
}

void ThinAmberScrollLookAndFeel::drawAlertBox(
    juce::Graphics& g, juce::AlertWindow& alert,
    const juce::Rectangle<int>& textArea, juce::TextLayout& textLayout) {
    auto bounds = alert.getLocalBounds().toFloat();
    g.setColour(juce::Colour(0xff141820));
    g.fillRoundedRectangle(bounds, 8.0f);
    g.setColour(juce::Colour(0xff2e3545));
    g.drawRoundedRectangle(bounds.reduced(0.5f), 8.0f, 1.0f);

    g.setColour(art::colTextPrimary());
    textLayout.draw(g, textArea.toFloat());
}

} // namespace pedalm
