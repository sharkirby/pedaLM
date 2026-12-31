#include "EarMatchModal.h"
#include "HttpClient.h"
#include "NativeEngineClient.h"
#include <algorithm>
#include <cmath>

namespace pedalm {

// ---------------------------------------------------------------------------
// Custom Studio Buttons
// ---------------------------------------------------------------------------
void EarMatchModal::StudioCardButton::paintButton(juce::Graphics& g, bool highlighted, bool down) {
    auto r = getLocalBounds().toFloat().reduced(1.0f);
    const auto bg = down        ? juce::Colour(0x28e5a93b)
                  : highlighted ? juce::Colour(0xff1e2430)
                                : juce::Colour(0xff161b23);
    g.setColour(bg);
    g.fillRoundedRectangle(r, 9.0f);
    g.setColour(highlighted ? art::colAmber().withAlpha(0.75f) : juce::Colour(0x22ffffff));
    g.drawRoundedRectangle(r.reduced(0.5f), 9.0f, highlighted ? 1.25f : 1.0f);

    auto inner = r.reduced(14.0f, 12.0f);
    auto iconBox = inner.removeFromTop(28.0f).removeFromLeft(28.0f);
    g.setColour(highlighted ? art::colAmber().withAlpha(0.22f) : juce::Colour(0x14ffffff));
    g.fillEllipse(iconBox);
    art::drawIcon(g, icon, iconBox.reduced(5.5f), highlighted ? art::colAmber() : juce::Colour(0xffe5e9f2), 1.5f);

    inner.removeFromTop(8.0f);
    g.setColour(juce::Colour(0xfff1f4f9));
    g.setFont(art::displayFont(13.2f, true, 0.03f));
    g.drawText(title, inner.removeFromTop(20.0f).toNearestInt(), juce::Justification::centredLeft, true);

    inner.removeFromTop(4.0f);
    g.setColour(art::colTextMuted());
    g.setFont(art::uiFont(11.1f, false, 0.01f));
    g.drawFittedText(subtitle, inner.toNearestInt(), juce::Justification::topLeft, 3);
}

void EarMatchModal::ActionPillButton::paintButton(juce::Graphics& g, bool highlighted, bool down) {
    auto b = getLocalBounds().toFloat().reduced(0.5f);
    if (isPrimary || selected) {
        const auto fill = isPrimary
                              ? (down ? art::colAmber().darker(0.15f)
                                      : (highlighted ? art::colAmber().brighter(0.10f) : art::colAmber()))
                              : (down ? juce::Colour(0xffd4dae4)
                                      : (highlighted ? juce::Colour(0xfff5f7fa) : juce::Colour(0xffe6eaf0)));
        g.setColour(fill);
        g.fillRoundedRectangle(b, 6.0f);
        g.setColour(juce::Colour(0xff111318));
        g.setFont(art::displayFont(11.6f, true, 0.03f));
        g.drawText(label, b.reduced(6.0f, 0.0f).toNearestInt(), juce::Justification::centred, true);
        return;
    }
    const auto bg = down ? juce::Colour(0xff252b36) : (highlighted ? juce::Colour(0xff1f2530) : juce::Colour(0xff181c24));
    g.setColour(bg);
    g.fillRoundedRectangle(b, 6.0f);
    g.setColour(highlighted ? juce::Colour(0x3affffff) : juce::Colour(0x1effffff));
    g.drawRoundedRectangle(b, 6.0f, 0.95f);
    g.setColour(highlighted ? juce::Colour(0xfff1f4f9) : juce::Colour(0xffc1c9d6));
    g.setFont(art::uiFont(11.4f, false, 0.015f));
    g.drawText(label, b.reduced(6.0f, 0.0f).toNearestInt(), juce::Justification::centred, true);
}

// ---------------------------------------------------------------------------
// EarMatchModal Lifecycle
// ---------------------------------------------------------------------------
EarMatchModal::EarMatchModal(PedaLMProcessor& proc) : processor(proc) {
    // Default is 100% Built-in Native Offline ("native").
    // Advanced users may optionally override to a remote Ear server via RIGBOT_EAR_URL or ear_url.txt.
    const auto envUrl = juce::SystemStats::getEnvironmentVariable("RIGBOT_EAR_URL", "").trim();
    if (envUrl.startsWithIgnoreCase("http")) {
        earServerUrl = envUrl;
        showRemoteUrlBox = true;
    } else {
        auto cfgFile = juce::File::getSpecialLocation(juce::File::userApplicationDataDirectory)
                           .getChildFile("PedaLM").getChildFile("ear_url.txt");
        if (cfgFile.existsAsFile()) {
            const auto u = cfgFile.loadFileAsString().trim();
            if (u.startsWithIgnoreCase("http")) {
                earServerUrl = u;
                showRemoteUrlBox = true;
            }
        }
    }

    closeBtn.onClick = [this]() {
        cancelAllWork();
        releaseEarVramAsync();
        if (onRequestClose) onRequestClose();
    };
    addAndMakeVisible(closeBtn);

    urlEditor.setMultiLine(false);
    urlEditor.setText(earServerUrl, false);
    urlEditor.setFont(art::monoFont(10.8f));
    urlEditor.setColour(juce::TextEditor::backgroundColourId, juce::Colour(0xff0d1016));
    urlEditor.setColour(juce::TextEditor::textColourId, juce::Colour(0xffcbd5e1));
    urlEditor.setColour(juce::TextEditor::outlineColourId, juce::Colour(0x22ffffff));
    urlEditor.setColour(juce::TextEditor::focusedOutlineColourId, art::colAmber().withAlpha(0.75f));
    urlEditor.onReturnKey = [this]() {
        earServerUrl = urlEditor.getText().trim().trimCharactersAtEnd("/");
        checkServerHealthAsync();
    };
    urlEditor.onFocusLost = [this]() {
        const auto next = urlEditor.getText().trim().trimCharactersAtEnd("/");
        if (next.isNotEmpty() && next != earServerUrl) {
            earServerUrl = next;
            checkServerHealthAsync();
        }
    };
    addChildComponent(urlEditor);

    instGuitarBtn.setSelected(true);
    instGuitarBtn.onClick = [this]() {
        activeInstrument = "electric guitar";
        instGuitarBtn.setSelected(true);
        instBassBtn.setSelected(false);
    };
    instBassBtn.onClick = [this]() {
        activeInstrument = "electric bass";
        instGuitarBtn.setSelected(false);
        instBassBtn.setSelected(true);
    };
    addChildComponent(instGuitarBtn);
    addChildComponent(instBassBtn);

    dryGuitarCard.onClick = [this]() { pickAudioFile(false); };
    fullSongCard.onClick = [this]() { pickAudioFile(true); };
    addChildComponent(dryGuitarCard);
    addChildComponent(fullSongCard);

    cancelSepBtn.onClick = [this]() {
        cancelAllWork();
        setStage(Stage::ChooseSource);
    };
    addChildComponent(cancelSepBtn);

    backToSourceBtn.onClick = [this]() {
        processor.stopEarPreview();
        playingPreviewIdx = -1;
        setStage(Stage::ChooseSource);
    };
    matchSegmentBtn.onClick = [this]() {
        processor.stopEarPreview();
        playingPreviewIdx = -1;
        if (selectedSegmentIdx >= 0 && selectedSegmentIdx < static_cast<int>(segments.size())) {
            const auto& seg = segments[(size_t)selectedSegmentIdx];
            runEarMatchInitAsync(activeSessionId, seg.id, juce::File(), seg.label);
        }
    };
    addChildComponent(backToSourceBtn);
    addChildComponent(matchSegmentBtn);

    thresholdSlider.setSliderStyle(juce::Slider::LinearHorizontal);
    thresholdSlider.setTextBoxStyle(juce::Slider::TextBoxRight, false, 44, 20);
    thresholdSlider.setRange(80.0, 96.0, 1.0);
    thresholdSlider.setValue(90.0, juce::dontSendNotification);
    thresholdSlider.setTextValueSuffix("%");
    thresholdSlider.onValueChange = [this]() {
        targetThreshold = static_cast<float>(thresholdSlider.getValue()) / 100.0f;
        repaint();
    };
    addChildComponent(thresholdSlider);

    pauseResumeBtn.onClick = [this]() {
        refinePaused = !refinePaused;
        pauseResumeBtn.setLabel(refinePaused ? "Resume" : "Pause");
        if (refinePaused) {
            processor.stopEarLiveCapture();
            refineStatusMsg = "Paused. Play anytime after resuming, or click Done to tweak manually.";
        } else if (!refineInFlight && !refineReachedGoal) {
            processor.startEarLiveCapture(3.2);
            refineStatusMsg = "Play your guitar (~3s) to refine tone similarity...";
        }
        repaint();
    };
    builtinRefineBtn.onClick = [this]() {
        if (!refineInFlight)
            triggerLiveOptStepAsync(true);
    };
    doneManualBtn.onClick = [this]() {
        cancelAllWork();
        releaseEarVramAsync();
        if (onRequestClose) onRequestClose();
    };
    addChildComponent(pauseResumeBtn);
    addChildComponent(builtinRefineBtn);
    addChildComponent(doneManualBtn);

    startTimerHz(25);
}

EarMatchModal::~EarMatchModal() {
    aliveFlag->store(false, std::memory_order_release);
    cancelAllWork();
    stopTimer();
}

bool EarMatchModal::isNativeOffline() const {
    return !earServerUrl.trim().startsWithIgnoreCase("http");
}

juce::String EarMatchModal::getEarServerUrl() const {
    return earServerUrl.trim().trimCharactersAtEnd("/");
}

void EarMatchModal::releaseEarVramAsync() {
    if (!isNativeOffline())
        return;
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([procDown]() {
        if (procDown->load(std::memory_order_acquire)) return;
        NativeEngineClient::get().callJson("POST", "/api/ear/release", {});
    });
}

void EarMatchModal::cancelAllWork() {
    if (activeTaskCancel != nullptr)
        activeTaskCancel->store(true, std::memory_order_release);
    activeTaskCancel.reset();
    processor.stopEarLiveCapture();
    processor.stopEarPreview();
    playingPreviewIdx = -1;
    refineInFlight = false;
    if (isNativeOffline()) {
        auto procDown = processor.getShutdownFlag();
        processor.runBackgroundTask([procDown]() {
            if (procDown->load(std::memory_order_acquire)) return;
            NativeEngineClient::get().callJson("POST", "/api/ear/cancel", {});
        });
    }
}

void EarMatchModal::openFresh() {
    cancelAllWork();
    segments.clear();
    rebuildSegmentRows();
    activeSessionId.clear();
    activeSourceLabel.clear();
    currentSim = 0.0f;
    bestSim = 0.0f;
    refineRound = 0;
    refinePaused = false;
    refineReachedGoal = false;
    refineLogLines.clear();
    setStage(Stage::ChooseSource);
    checkServerHealthAsync();
}

void EarMatchModal::enterLiveRefineStage(const juce::String& sessionId,
                                         const juce::String& sourceLabel,
                                         float initSimEst) {
    activeSessionId = sessionId;
    activeSourceLabel = sourceLabel;
    currentSim = initSimEst;
    bestSim = initSimEst;
    refineRound = 0;
    refinePaused = false;
    refineInFlight = false;
    refineReachedGoal = (initSimEst >= targetThreshold);
    pauseResumeBtn.setLabel("Pause");
    refineLogLines.clear();
    if (initSimEst > 0.01f)
        refineLogLines.add("Initial Ear Model Est: " + juce::String(std::round(initSimEst * 100.0f), 0) + "%");
    if (refineReachedGoal) {
        refineStatusMsg = "Initial match already reached target threshold! Click Done to play or tweak.";
        processor.stopEarLiveCapture();
    } else {
        refineStatusMsg = "Initial rig loaded! Play your guitar (~3s) to refine similarity on your instrument...";
        processor.startEarLiveCapture(3.2);
    }
    setStage(Stage::LiveRefine);
}

void EarMatchModal::setStage(Stage s) {
    stage = s;
    const bool isChoose = (s == Stage::ChooseSource);
    const bool isSep = (s == Stage::Separating);
    const bool isSeg = (s == Stage::SelectSegment);
    const bool isRef = (s == Stage::LiveRefine);

    urlEditor.setVisible(isChoose && showRemoteUrlBox);
    instGuitarBtn.setVisible(isChoose);
    instBassBtn.setVisible(isChoose);
    dryGuitarCard.setVisible(isChoose);
    fullSongCard.setVisible(isChoose);

    cancelSepBtn.setVisible(isSep);

    for (auto& r : segmentRows) {
        if (r.selectBtn) r.selectBtn->setVisible(isSeg);
        if (r.previewBtn) r.previewBtn->setVisible(isSeg);
    }
    backToSourceBtn.setVisible(isSeg);
    matchSegmentBtn.setVisible(isSeg);

    thresholdSlider.setVisible(isRef);
    pauseResumeBtn.setVisible(isRef && !refineReachedGoal);
    builtinRefineBtn.setVisible(isRef && !refineReachedGoal);
    doneManualBtn.setVisible(isRef);

    layoutCurrentStage();
    repaint();
}

void EarMatchModal::checkServerHealthAsync() {
    const bool native = isNativeOffline();
    const auto url = getEarServerUrl() + "/api/ear/health";
    auto safeThis = juce::Component::SafePointer<EarMatchModal>(this);
    auto alive = aliveFlag;
    auto procDown = processor.getShutdownFlag();
    processor.runBackgroundTask([safeThis, alive, procDown, native, url]() {
        if (!alive->load(std::memory_order_acquire) || procDown->load(std::memory_order_acquire))
            return;
        bool ok = false;
        juce::var json;
        if (native) {
            auto r = NativeEngineClient::get().callJson("GET", "/api/ear/health");
            ok = r.ok;
            json = r.json;
        } else {
            auto r = httpGetJson(url, 2500);
            ok = r.ok;
            json = r.json;
        }
        juce::MessageManager::callAsync([safeThis, alive, ok, json]() {
            if (safeThis == nullptr || !alive->load(std::memory_order_acquire)) return;
            safeThis->serverReachable = ok && json.isObject() && static_cast<bool>(json.getProperty("ready", false));
            safeThis->serverModelTag = ok && json.isObject()
                                           ? json.getProperty("model_tag", "").toString()
                                           : juce::String();
            safeThis->repaint();
        });
    });
}

void EarMatchModal::pickAudioFile(bool fullSongMode) {
    const juce::String title = fullSongMode ? "Select Full Song Audio Track" : "Select Isolated / Dry Guitar Audio";
    fileChooser = std::make_unique<juce::FileChooser>(title, juce::File(), "*.wav;*.mp3;*.flac;*.ogg;*.aiff;*.m4a");
    auto chooserFlags = juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles;
    auto safeThis = juce::Component::SafePointer<EarMatchModal>(this);
    fileChooser->launchAsync(chooserFlags, [safeThis, fullSongMode](const juce::FileChooser& fc) {
        if (safeThis == nullptr) return;
        const auto f = fc.getResult();
        if (!f.existsAsFile()) return;
        if (fullSongMode)
            safeThis->runFullSongSeparateAsync(f);
        else
            safeThis->runEarMatchInitAsync({}, {}, f, f.getFileNameWithoutExtension());
    });
}

void EarMatchModal::runFullSongSeparateAsync(const juce::File& file) {
    cancelAllWork();
    auto cancel = std::make_shared<std::atomic<bool>>(false);
    activeTaskCancel = cancel;
    separatingFileName = file.getFileName();
    setStage(Stage::Separating);

    const bool native = isNativeOffline();
    const auto url = getEarServerUrl() + "/api/ear/separate";
    const auto inst = activeInstrument;
    auto safeThis = juce::Component::SafePointer<EarMatchModal>(this);
    auto alive = aliveFlag;
    auto procDown = processor.getShutdownFlag();

    processor.runBackgroundTask([safeThis, alive, procDown, cancel, native, url, file, inst]() {
        if (!alive->load() || procDown->load() || cancel->load()) return;
        bool ok = false;
        juce::var json;
        juce::String errStr;
        if (native) {
            auto req = std::make_unique<juce::DynamicObject>();
            req->setProperty("audio_path", file.getFullPathName());
            req->setProperty("filename", file.getFileName());
            req->setProperty("instrument", inst);
            auto r = NativeEngineClient::get().callJson("POST", "/api/ear/separate", juce::var(req.release()));
            ok = r.ok; json = r.json; errStr = r.error;
        } else {
            juce::MemoryBlock mb;
            if (!file.loadFileAsData(mb) || mb.getSize() == 0) {
                juce::MessageManager::callAsync([safeThis, cancel]() {
                    if (safeThis == nullptr || cancel->load()) return;
                    safeThis->setStage(Stage::ChooseSource);
                    if (safeThis->onEarInitFailed) safeThis->onEarInitFailed("Failed to read audio file");
                });
                return;
            }
            auto req = std::make_unique<juce::DynamicObject>();
            req->setProperty("filename", file.getFileName());
            req->setProperty("instrument", inst);
            req->setProperty("audio_b64", juce::Base64::toBase64(mb.getData(), mb.getSize()));
            auto r = httpPostJson(url, juce::var(req.release()), 180000);
            ok = r.ok; json = r.json; errStr = r.error;
        }
        if (!alive->load() || procDown->load() || cancel->load()) return;

        juce::MessageManager::callAsync([safeThis, alive, cancel, ok, json, errStr]() {
            if (safeThis == nullptr || !alive->load() || cancel->load()) return;
            if (!ok || !json.isObject() || !static_cast<bool>(json.getProperty("ok", false))) {
                const auto err = json.isObject() ? json.getProperty("error", errStr).toString() : errStr;
                safeThis->setStage(Stage::ChooseSource);
                if (safeThis->onEarInitFailed) safeThis->onEarInitFailed("Separation failed: " + err);
                return;
            }
            safeThis->activeSessionId = json.getProperty("session_id", "").toString();
            safeThis->segments.clear();
            if (auto* arr = json.getProperty("segments", {}).getArray()) {
                for (const auto& sv : *arr) {
                    if (auto* o = sv.getDynamicObject()) {
                        EarDetectedSegment seg;
                        seg.id = o->getProperty("id").toString();
                        seg.label = o->getProperty("label").toString();
                        seg.role = o->getProperty("role").toString();
                        seg.gainTag = o->getProperty("gain_tag").toString();
                        seg.windowStartS = static_cast<float>(o->getProperty("window_start_s"));
                        seg.energyShare = static_cast<float>(o->getProperty("energy_share"));
                        seg.crestDb = static_cast<float>(o->getProperty("crest_db"));
                        seg.centroidHz = static_cast<float>(o->getProperty("centroid_hz"));
                        seg.previewWavB64 = o->getProperty("preview_wav_b64").toString();
                        safeThis->segments.push_back(std::move(seg));
                    }
                }
            }
            safeThis->selectedSegmentIdx = safeThis->segments.size() > 1 ? 1 : 0; // Prefer specific spatial track if detected
            safeThis->rebuildSegmentRows();
            safeThis->setStage(Stage::SelectSegment);
        });
    });
}

void EarMatchModal::runEarMatchInitAsync(const juce::String& sessionId,
                                         const juce::String& segmentId,
                                         const juce::File& directFile,
                                         const juce::String& sourceLabel) {
    cancelAllWork();
    auto cancel = std::make_shared<std::atomic<bool>>(false);
    activeTaskCancel = cancel;
    activeSourceLabel = sourceLabel;
    setStage(Stage::Listening);

    if (onBeginListening)
        onBeginListening("Ear Match: " + sourceLabel);

    const bool native = isNativeOffline();
    const auto url = getEarServerUrl() + "/api/ear/match_init";
    const auto inst = activeInstrument;
    auto safeThis = juce::Component::SafePointer<EarMatchModal>(this);
    auto alive = aliveFlag;
    auto procDown = processor.getShutdownFlag();

    processor.runBackgroundTask([safeThis, alive, procDown, cancel, native, url, sessionId, segmentId, directFile, sourceLabel, inst]() {
        if (!alive->load() || procDown->load() || cancel->load()) return;

        auto req = std::make_unique<juce::DynamicObject>();
        req->setProperty("instrument", inst);
        if (sessionId.isNotEmpty()) {
            req->setProperty("session_id", sessionId);
            req->setProperty("segment_id", segmentId.isNotEmpty() ? segmentId : juce::String("full_stereo"));
        } else if (directFile.existsAsFile()) {
            if (native) {
                req->setProperty("audio_path", directFile.getFullPathName());
                req->setProperty("filename", directFile.getFileName());
            } else {
                juce::MemoryBlock mb;
                if (!directFile.loadFileAsData(mb) || mb.getSize() == 0) {
                    juce::MessageManager::callAsync([safeThis, cancel]() {
                        if (safeThis == nullptr || cancel->load()) return;
                        if (safeThis->onEarInitFailed) safeThis->onEarInitFailed("Cannot read guitar audio file");
                    });
                    return;
                }
                req->setProperty("filename", directFile.getFileName());
                req->setProperty("audio_b64", juce::Base64::toBase64(mb.getData(), mb.getSize()));
            }
        }

        bool ok = false;
        juce::var json;
        juce::String errStr;
        if (native) {
            auto r = NativeEngineClient::get().callJson("POST", "/api/ear/match_init", juce::var(req.release()));
            ok = r.ok; json = r.json; errStr = r.error;
        } else {
            auto r = httpPostJson(url, juce::var(req.release()), 120000);
            ok = r.ok; json = r.json; errStr = r.error;
        }
        if (!alive->load() || procDown->load() || cancel->load()) return;

        EarInitResult out;
        out.sourceLabel = sourceLabel;
        if (ok && json.isObject() && static_cast<bool>(json.getProperty("ok", false))) {
            out.ok = true;
            out.sessionId = json.getProperty("session_id", "").toString();
            out.modelTag = json.getProperty("model_tag", "").toString();
            out.think = json.getProperty("think", "").toString();
            out.dsl = json.getProperty("dsl", "").toString();
            out.rawText = json.getProperty("raw_text", "").toString();
            out.initSimEst = static_cast<float>(json.getProperty("init_sim_est", 0.0));
        } else {
            out.error = json.isObject() ? json.getProperty("error", errStr).toString() : errStr;
        }

        juce::MessageManager::callAsync([safeThis, alive, cancel, out]() {
            if (safeThis == nullptr || !alive->load() || cancel->load()) return;
            if (out.ok && out.dsl.isNotEmpty()) {
                safeThis->activeSessionId = out.sessionId;
                if (safeThis->onEarInitCompleted)
                    safeThis->onEarInitCompleted(out);
            } else {
                if (safeThis->onEarInitFailed)
                    safeThis->onEarInitFailed(out.error.isNotEmpty() ? out.error : juce::String("Ear model returned empty DSL"));
            }
        });
    });
}

void EarMatchModal::triggerLiveOptStepAsync(bool useBuiltinProbe) {
    if (refineInFlight || activeSessionId.isEmpty())
        return;
    refineInFlight = true;
    processor.stopEarLiveCapture();

    const bool native = isNativeOffline();
    juce::String dryB64, wetB64;
    double sr = 48000.0;
    if (!useBuiltinProbe && !native) {
        if (!processor.exportEarCaptureWavBase64(dryB64, wetB64, sr)) {
            refineInFlight = false;
            processor.startEarLiveCapture(3.2);
            return;
        }
    }

    const int nextRound = refineRound + 1;
    refineStatusMsg = useBuiltinProbe
                          ? ("Round " + juce::String(nextRound) + ": Refining knobs offline with built-in guitar sample...")
                          : ("Round " + juce::String(nextRound) + ": Refining knobs offline on your guitar playing...");
    repaint();

    auto cancel = std::make_shared<std::atomic<bool>>(false);
    activeTaskCancel = cancel;
    const auto url = getEarServerUrl() + "/api/ear/opt_step";
    const auto sid = activeSessionId;
    const auto curDsl = processor.getCurrentDsl();
    const auto inst = activeInstrument;
    const float thr = targetThreshold;

    auto safeThis = juce::Component::SafePointer<EarMatchModal>(this);
    auto alive = aliveFlag;
    auto procDown = processor.getShutdownFlag();

    processor.runBackgroundTask([this, safeThis, alive, procDown, cancel, native, url, sid, curDsl, inst, thr, dryB64, wetB64, sr, useBuiltinProbe]() {
        if (!alive->load() || procDown->load() || cancel->load()) return;

        bool ok = false;
        float curSim = 0.0f, newSim = 0.0f;
        bool reached = false;
        juce::String newDsl, errMsg;
        juce::var changedParams;

        if (native) {
            auto r = processor.runNativeEarRefineStep(sid, inst, thr, useBuiltinProbe, cancel);
            ok = r.ok;
            curSim = r.currentSim;
            newSim = r.newSim;
            reached = r.reachedThreshold;
            newDsl = r.newDsl;
            changedParams = r.changedParams;
            errMsg = r.error;
        } else {
            auto req = std::make_unique<juce::DynamicObject>();
            req->setProperty("session_id", sid);
            req->setProperty("current_dsl", curDsl);
            req->setProperty("instrument", inst);
            req->setProperty("target_threshold", thr);
            req->setProperty("max_evals", 36);
            req->setProperty("use_builtin_probe", useBuiltinProbe);
            if (!useBuiltinProbe) {
                req->setProperty("user_dry_wav_b64", dryB64);
                req->setProperty("user_wet_wav_b64", wetB64);
                req->setProperty("sample_rate", sr);
            }
            auto res = httpPostJson(url, juce::var(req.release()), 60000);
            if (res.ok && res.json.isObject() && static_cast<bool>(res.json.getProperty("ok", false))) {
                ok = true;
                curSim = static_cast<float>(res.json.getProperty("current_sim", 0.0));
                newSim = static_cast<float>(res.json.getProperty("new_sim", curSim));
                reached = static_cast<bool>(res.json.getProperty("reached_threshold", false));
                newDsl = res.json.getProperty("dsl", "").toString();
                changedParams = res.json.getProperty("changed_params", {});
            } else {
                errMsg = res.json.isObject() ? res.json.getProperty("error", res.error).toString() : res.error;
            }
        }
        if (!alive->load() || procDown->load() || cancel->load()) return;

        juce::MessageManager::callAsync([safeThis, alive, cancel, ok, curSim, newSim, reached, newDsl, changedParams, errMsg, useBuiltinProbe]() {
            if (safeThis == nullptr || !alive->load() || cancel->load()) return;
            safeThis->refineInFlight = false;
            if (!ok) {
                safeThis->refineStatusMsg = "Refinement step failed: " + errMsg;
                safeThis->repaint();
                return;
            }

            safeThis->refineRound++;

            safeThis->currentSim = newSim;
            safeThis->bestSim = std::max(safeThis->bestSim, newSim);
            safeThis->refineLogLines.add(
                "Round " + juce::String(safeThis->refineRound) + ": "
                + juce::String(std::round(curSim * 100.0f), 0) + "% -> "
                + juce::String(std::round(newSim * 100.0f), 0) + "%");
            if (safeThis->refineLogLines.size() > 4)
                safeThis->refineLogLines.remove(0);

            if (newDsl.isNotEmpty() && safeThis->onLiveRefineParamsUpdated)
                safeThis->onLiveRefineParamsUpdated(newDsl, changedParams);

            if (reached || safeThis->refineRound >= 6) {
                safeThis->refineReachedGoal = true;
                safeThis->processor.stopEarLiveCapture();
                safeThis->refineStatusMsg = reached
                                                ? ("Matched! Similarity reached " + juce::String(std::round(newSim * 100.0f), 0) + "% (target met).")
                                                : ("Refinement finished at " + juce::String(std::round(newSim * 100.0f), 0) + "%. Click Done to play!");
                safeThis->setStage(Stage::LiveRefine);
            } else if (!safeThis->refinePaused && !useBuiltinProbe) {
                safeThis->refineStatusMsg = "Knobs updated! Play another ~3s phrase to keep refining, or click Done.";
                safeThis->processor.startEarLiveCapture(3.2);
            } else {
                safeThis->refineStatusMsg = "Knobs updated! Play your guitar or click Refine again, or click Done.";
                if (!safeThis->refinePaused)
                    safeThis->processor.startEarLiveCapture(3.2);
            }
            safeThis->repaint();
        });
    });
}

void EarMatchModal::rebuildSegmentRows() {
    for (auto& r : segmentRows) {
        if (r.selectBtn) removeChildComponent(r.selectBtn.get());
        if (r.previewBtn) removeChildComponent(r.previewBtn.get());
    }
    segmentRows.clear();

    for (int i = 0; i < static_cast<int>(segments.size()); ++i) {
        const auto& seg = segments[(size_t)i];
        SegmentRow row;
        row.selectBtn = std::make_unique<ActionPillButton>(seg.label, false);
        row.selectBtn->setSelected(i == selectedSegmentIdx);
        row.selectBtn->onClick = [this, i]() {
            selectedSegmentIdx = i;
            for (int k = 0; k < static_cast<int>(segmentRows.size()); ++k)
                if (segmentRows[(size_t)k].selectBtn)
                    segmentRows[(size_t)k].selectBtn->setSelected(k == selectedSegmentIdx);
            repaint();
        };

        row.previewBtn = std::make_unique<ActionPillButton>("Preview", false);
        row.previewBtn->onClick = [this, i]() {
            if (playingPreviewIdx == i && processor.isEarPreviewPlaying()) {
                processor.stopEarPreview();
                playingPreviewIdx = -1;
            } else {
                processor.playEarPreviewWavBase64(segments[(size_t)i].previewWavB64);
                playingPreviewIdx = i;
            }
            for (int k = 0; k < static_cast<int>(segmentRows.size()); ++k)
                if (segmentRows[(size_t)k].previewBtn)
                    segmentRows[(size_t)k].previewBtn->setLabel(k == playingPreviewIdx ? "Stop" : "Preview");
        };

        addChildComponent(*row.selectBtn);
        addChildComponent(*row.previewBtn);
        segmentRows.push_back(std::move(row));
    }
}

void EarMatchModal::timerCallback() {
    if (!isVisible())
        return;

    animPhase += 0.14f;
    if (stage == Stage::Separating) {
        repaint();
    } else if (stage == Stage::SelectSegment) {
        if (playingPreviewIdx >= 0 && !processor.isEarPreviewPlaying()) {
            if (playingPreviewIdx < static_cast<int>(segmentRows.size()) && segmentRows[(size_t)playingPreviewIdx].previewBtn)
                segmentRows[(size_t)playingPreviewIdx].previewBtn->setLabel("Preview");
            playingPreviewIdx = -1;
        }
    } else if (stage == Stage::LiveRefine) {
        if (!refinePaused && !refineInFlight && !refineReachedGoal && processor.isEarCaptureReady()) {
            triggerLiveOptStepAsync(false);
        }
        repaint();
    }
}

void EarMatchModal::layoutCurrentStage() {
    auto r = getLocalBounds().reduced(18, 16);
    closeBtn.setBounds(getWidth() - 38, 12, 26, 26);

    auto body = r.withTrimmedTop(40);
    if (stage == Stage::ChooseSource) {
        auto instRow = body.removeFromTop(28);
        instGuitarBtn.setBounds(instRow.removeFromLeft(130));
        instRow.removeFromLeft(8);
        instBassBtn.setBounds(instRow.removeFromLeft(120));

        body.removeFromTop(14);
        auto cardRow = body.removeFromTop(134);
        const int halfW = (cardRow.getWidth() - 12) / 2;
        dryGuitarCard.setBounds(cardRow.removeFromLeft(halfW));
        cardRow.removeFromLeft(12);
        fullSongCard.setBounds(cardRow);

        auto foot = getLocalBounds().reduced(18, 12).removeFromBottom(26);
        urlEditor.setBounds(foot.removeFromRight(220));
    } else if (stage == Stage::Separating) {
        cancelSepBtn.setBounds(getWidth() / 2 - 56, getHeight() - 48, 112, 30);
    } else if (stage == Stage::SelectSegment) {
        int y = body.getY() + 22;
        for (size_t i = 0; i < segmentRows.size() && i < 4; ++i) {
            const int rowW = body.getWidth();
            if (segmentRows[i].selectBtn)
                segmentRows[i].selectBtn->setBounds(body.getX(), y, rowW - 86, 34);
            if (segmentRows[i].previewBtn)
                segmentRows[i].previewBtn->setBounds(body.getRight() - 78, y, 78, 34);
            y += 42;
        }
        auto foot = getLocalBounds().reduced(18, 14).removeFromBottom(32);
        backToSourceBtn.setBounds(foot.removeFromLeft(88));
        matchSegmentBtn.setBounds(foot.removeFromRight(180));
    } else if (stage == Stage::LiveRefine) {
        thresholdSlider.setBounds(getWidth() - 196, 62, 178, 24);
        auto foot = getLocalBounds().reduced(18, 14).removeFromBottom(32);
        doneManualBtn.setBounds(foot.removeFromRight(164));
        foot.removeFromRight(8);
        if (!refineReachedGoal) {
            pauseResumeBtn.setBounds(foot.removeFromLeft(78));
            foot.removeFromLeft(8);
            builtinRefineBtn.setBounds(foot.removeFromLeft(176));
        }
    }
}

void EarMatchModal::resized() {
    layoutCurrentStage();
}

void EarMatchModal::paint(juce::Graphics& g) {
    auto r = getLocalBounds().toFloat().reduced(2.0f);
    // Frosted studio overlay box
    g.setColour(juce::Colour(0x58000000));
    g.fillRoundedRectangle(r.translated(0.0f, 6.0f), 10.0f);
    g.setColour(juce::Colour(0xf812151b));
    g.fillRoundedRectangle(r, 10.0f);
    g.setColour(juce::Colour(0x28ffffff));
    g.drawRoundedRectangle(r.reduced(0.5f), 10.0f, 1.0f);

    // Header
    auto hdr = r.reduced(16.0f, 12.0f).removeFromTop(26.0f);
    auto badge = hdr.removeFromLeft(24.0f);
    g.setColour(art::colAmber().withAlpha(0.18f));
    g.fillEllipse(badge);
    art::drawIcon(g, IconKind::Ear, badge.reduced(4.5f), art::colAmber(), 1.5f);
    hdr.removeFromLeft(8.0f);
    g.setColour(juce::Colour(0xfff1f4f9));
    g.setFont(art::displayFont(14.0f, true, 0.04f));
    juce::String title = "Ear Tone Match";
    if (stage == Stage::Separating) title = "Separating Guitar Tracks";
    else if (stage == Stage::SelectSegment) title = "Select Guitar Segment";
    else if (stage == Stage::LiveRefine) title = "Play Guitar to Refine Tone";
    g.drawText(title, hdr.withTrimmedRight(30.0f).toNearestInt(), juce::Justification::centredLeft, true);

    g.setColour(juce::Colour(0x14ffffff));
    g.drawHorizontalLine(46, r.getX() + 14.0f, r.getRight() - 14.0f);

    if (stage == Stage::ChooseSource) {
        auto foot = getLocalBounds().toFloat().reduced(18.0f, 12.0f).removeFromBottom(26.0f);
        auto dot = juce::Rectangle<float>(foot.getX(), foot.getCentreY() - 4.0f, 8.0f, 8.0f);
        g.setColour(serverReachable ? art::colOkGreen() : juce::Colour(0xffef4444));
        g.fillEllipse(dot);
        g.setColour(serverReachable ? juce::Colour(0xffcbd5e1) : juce::Colour(0xfffca5a5));
        g.setFont(art::uiFont(10.8f));
        const juce::String statusTxt = serverReachable
                                           ? (isNativeOffline()
                                                  ? "Built-in Offline Ready · PedaLM-Ear-0.6B-GRPO (Auto VRAM Swap)"
                                                  : ("Ear Server Online (" + (serverModelTag.isNotEmpty() ? serverModelTag : juce::String("PedaLM-Ear")) + ")"))
                                           : (isNativeOffline()
                                                  ? "Native Ear assets missing in Resources\\local_assets\\ear_models"
                                                  : "Ear Server Offline");
        g.drawText(statusTxt, foot.withTrimmedLeft(14.0f).withTrimmedRight(showRemoteUrlBox ? 230.0f : 4.0f).toNearestInt(),
                   juce::Justification::centredLeft, true);
    } else if (stage == Stage::Separating) {
        auto box = r.reduced(24.0f, 64.0f);
        g.setColour(juce::Colour(0xffe5e9f2));
        g.setFont(art::uiFont(12.2f, true));
        g.drawText("Running BS-RoFormer-SW guitar separation on:", box.removeFromTop(22.0f).toNearestInt(),
                   juce::Justification::centred, true);
        g.setColour(art::colAmber());
        g.setFont(art::monoFont(11.4f));
        g.drawText(separatingFileName, box.removeFromTop(22.0f).toNearestInt(), juce::Justification::centred, true);

        auto bar = box.removeFromTop(26.0f).reduced(24.0f, 9.0f);
        g.setColour(juce::Colour(0xff1e2430));
        g.fillRoundedRectangle(bar, 4.0f);
        const float sweep = 0.5f + 0.5f * std::sin(animPhase);
        const float segW = bar.getWidth() * 0.34f;
        const float sx = bar.getX() + (bar.getWidth() - segW) * sweep;
        g.setColour(art::colAmber());
        g.fillRoundedRectangle(sx, bar.getY(), segW, bar.getHeight(), 4.0f);
    } else if (stage == Stage::SelectSegment) {
        g.setColour(art::colTextMuted());
        g.setFont(art::uiFont(11.2f));
        g.drawText("Detected guitar tracks (click Preview to audition, then Match):",
                   juce::Rectangle<int>(18, 54, getWidth() - 36, 18), juce::Justification::centredLeft, true);
    } else if (stage == Stage::LiveRefine) {
        // Large Similarity Readout
        const int simPct = static_cast<int>(std::round(currentSim * 100.0f));
        const int thrPct = static_cast<int>(std::round(targetThreshold * 100.0f));
        const auto simCol = refineReachedGoal ? art::colOkGreen() : art::colAmber();

        g.setColour(art::colTextMuted());
        g.setFont(art::uiFont(10.8f));
        g.drawText("TONE SIMILARITY", juce::Rectangle<int>(20, 56, 160, 16), juce::Justification::centredLeft, false);
        g.drawText("STOP THRESHOLD", juce::Rectangle<int>(getWidth() - 196, 48, 178, 14), juce::Justification::centredLeft, false);

        g.setColour(simCol);
        g.setFont(art::displayFont(30.0f, true, 0.02f));
        g.drawText(juce::String(simPct) + "%", juce::Rectangle<int>(20, 70, 120, 34), juce::Justification::centredLeft, false);

        g.setColour(juce::Colour(0xff94a3b8));
        g.setFont(art::uiFont(11.2f));
        g.drawText("Target: " + juce::String(thrPct) + "%  |  Best: " + juce::String(static_cast<int>(std::round(bestSim * 100.0f))) + "%",
                   juce::Rectangle<int>(126, 82, 220, 20), juce::Justification::centredLeft, true);

        // Similarity progress bar with threshold tick
        auto sBar = juce::Rectangle<float>(20.0f, 112.0f, static_cast<float>(getWidth()) - 40.0f, 10.0f);
        g.setColour(juce::Colour(0xff1c212c));
        g.fillRoundedRectangle(sBar, 5.0f);
        g.setColour(simCol);
        g.fillRoundedRectangle(sBar.withWidth(sBar.getWidth() * juce::jlimit(0.0f, 1.0f, currentSim)), 5.0f);
        const float tx = sBar.getX() + sBar.getWidth() * targetThreshold;
        g.setColour(juce::Colours::white.withAlpha(0.85f));
        g.drawLine(tx, sBar.getY() - 2.0f, tx, sBar.getBottom() + 2.0f, 1.6f);

        // Live Guitar Input Meter + Capture Progress
        auto capBox = juce::Rectangle<float>(20.0f, 134.0f, static_cast<float>(getWidth()) - 40.0f, 64.0f);
        g.setColour(juce::Colour(0xff161b23));
        g.fillRoundedRectangle(capBox, 8.0f);
        g.setColour(juce::Colour(0x1cffffff));
        g.drawRoundedRectangle(capBox.reduced(0.5f), 8.0f, 1.0f);

        g.setColour(juce::Colour(0xffe5e9f2));
        g.setFont(art::uiFont(11.4f, true));
        g.drawText(refineStatusMsg, capBox.reduced(12.0f, 8.0f).removeFromTop(20.0f).toNearestInt(),
                   juce::Justification::centredLeft, true);

        auto meterRow = capBox.reduced(12.0f, 10.0f).removeFromBottom(20.0f);
        const float lvl = processor.getEarLiveInputLevel();
        const float capProg = refineInFlight ? (0.5f + 0.5f * std::sin(animPhase)) : processor.getEarCaptureProgress();
        g.setColour(art::colTextMuted());
        g.setFont(art::uiFont(10.4f));
        g.drawText("IN", meterRow.removeFromLeft(22.0f).toNearestInt(), juce::Justification::centredLeft, false);
        auto inBar = meterRow.removeFromLeft(108.0f).reduced(0.0f, 5.0f);
        g.setColour(juce::Colour(0xff0d1016));
        g.fillRoundedRectangle(inBar, 3.0f);
        g.setColour(lvl > 0.05f ? art::colOkGreen() : juce::Colour(0xff475569));
        g.fillRoundedRectangle(inBar.withWidth(inBar.getWidth() * juce::jlimit(0.0f, 1.0f, lvl)), 3.0f);

        meterRow.removeFromLeft(14.0f);
        g.setColour(art::colTextMuted());
        g.drawText(refineInFlight ? "OPT" : "CAP", meterRow.removeFromLeft(30.0f).toNearestInt(), juce::Justification::centredLeft, false);
        auto cBar = meterRow.reduced(0.0f, 5.0f);
        g.setColour(juce::Colour(0xff0d1016));
        g.fillRoundedRectangle(cBar, 3.0f);
        g.setColour(refineInFlight ? art::colAmber() : juce::Colour(0xff60a5fa));
        g.fillRoundedRectangle(cBar.withWidth(cBar.getWidth() * juce::jlimit(0.0f, 1.0f, capProg)), 3.0f);

        // Compact Refinement History Log
        int ly = 208;
        g.setColour(juce::Colour(0xff94a3b8));
        g.setFont(art::monoFont(10.8f));
        for (const auto& line : refineLogLines) {
            g.drawText(line, juce::Rectangle<int>(22, ly, getWidth() - 44, 15), juce::Justification::centredLeft, true);
            ly += 15;
        }
    }
}

} // namespace pedalm
