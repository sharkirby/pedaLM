#pragma once

#include <juce_core/juce_core.h>
#include <string>
#include <vector>

namespace pedalm::engine {

/** Returns `%APPDATA%\PedaLM` (creating it if absent). */
juce::File getPedaLMAppDataDir();

/** Load/save `%APPDATA%\PedaLM\config.json`. */
juce::var loadUserConfig();
void saveUserConfig(const juce::var& cfg);

/** Discover all DAW-configured + OS standard + custom VST3/LV2/VST2 plugin paths. */
juce::var discoverAllPluginPaths();

/** Persist a custom VST3/LV2 directory in `%APPDATA%\PedaLM\config.json` and return updated discovery info. */
juce::var addCustomPluginPath(const std::string& pathStr, const std::string& format, std::string& errOut);

/** Remove a custom VST3/LV2 directory and return updated discovery info. */
juce::var removeCustomPluginPath(const std::string& pathStr);

/** Fast filesystem scan of `.vst3` bundles across all provided VST3 directories (skipping host-locked Cubase bundles & PedaLM itself). */
juce::Array<juce::var> scanVst3BundlesOnDisk(const std::vector<std::string>& vst3Dirs);

/** Strict VST3 Audio-FX & Guitar-FX Complexity (>36 knobs OOD) Gatekeeper. */
juce::var evaluatePluginGuitarFxSuitability(const std::string& pluginName,
                                            const std::string& manufacturer,
                                            const std::string& category,
                                            const juce::Array<juce::var>& params,
                                            bool isSuite,
                                            const juce::Array<juce::var>& proposals,
                                            bool isCurated = false,
                                            bool isInstrument = false,
                                            int numInputs = 2);

/** Analyze live VST3 parameters and propose selectable modular single-pedal slices. */
juce::var proposeSlicesFromParams(const std::string& pluginName,
                                  const std::string& filePath,
                                  const juce::Array<juce::var>& params,
                                  const std::string& manufacturer = "",
                                  const std::string& category = "",
                                  const juce::Array<juce::var>* curatedSlices = nullptr,
                                  bool isInstrument = false,
                                  int numInputs = 2);

/** Heuristic check for known instrument / synth plugin names to exclude from FX-only scanner. */
bool isLikelyNonEffectName(const std::string& pluginName, const std::string& category = "");

/** Helper string transforms used across registry & slicer. */
std::string toSnakeAscii(const std::string& s);
std::string toPascalAscii(const std::string& s);
std::string sanitizeDslName(const std::string& raw, const std::string& prefix = "");
std::string inferSlotFromMeta(const std::string& name, const std::vector<std::string>& paramKeys, const std::string& category = "");
bool isIgnoredParamKey(const std::string& vstKey);

} // namespace pedalm::engine
