#pragma once

#include <juce_core/juce_core.h>
#include <atomic>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace pedalm::engine {

/** Format Qwen3 chat template bit-exact to `model_v14_2/chat_template.jinja`. */
std::string formatQwen3Chat(const std::string& sysPrompt, const std::vector<std::pair<std::string, std::string>>& messages);

/** Pure C++ V12/V13 Psycho-Card v3.0 renderer (bit-exact with Python `render_card_v12`). */
std::string renderCardV12(const juce::var& profile, bool includeL0 = true, int maxK = 8);

struct ProbeJobState {
    std::string id;
    std::string file;
    std::string status; // "running" | "done" | "error"
    int totalSlices = 0;
    int doneSlices = 0;
    double startedAt = 0.0;
    double finishedAt = 0.0;
    juce::var result;
    std::string error;
};

class GearRegistry {
public:
    explicit GearRegistry(const juce::File& resourcesDir, const juce::File& dllDir);
    ~GearRegistry();

    juce::File getAssetsDir() const { return assetsDir; }
    juce::File getProbeWorkerExe() const { return probeWorkerExe; }

    // Inventory & Catalog
    juce::var updateInventory(const juce::var& invPayload);
    juce::var inventorySummary() const;
    juce::var getCatalog(const std::string& poolMode) const;

    // Name resolution & Hardware Display Metadata & Active Pool & Prompt building
    std::string resolveCanonicalName(const std::string& rawName) const;
    std::string getDisplayName(const std::string& canonical) const;
    std::string getHardwareOrigin(const std::string& canonical) const;
    std::string getPackName(const std::string& canonical) const;
    std::string getInstalledPackName() const;
    juce::File getUserLv2Dir() const;
    std::vector<std::string> getActivePoolDeviceNames(const std::vector<std::string>& mustInclude = {},
                                                      int maxDevices = 180) const;
    std::vector<std::string> selectActivePool(const std::string& query,
                                              const std::string& poolMode = "default",
                                              const std::vector<std::string>& mustInclude = {},
                                              int maxDevices = 180) const;
    std::vector<std::string> getLastOrSelectPool(const std::string& query,
                                                 const std::string& poolMode,
                                                 const std::vector<std::string>& mustInclude,
                                                 int maxDevices);
    void setLastPool(const std::string& poolMode, const std::vector<std::string>& names);
    std::vector<std::string> getAllLv2NamesSorted() const;

    // Pool Configs (AI Accessibility Profiles) & Custom Categories
    juce::var selectPoolConfig(const std::string& name);
    juce::var savePoolConfig(const std::string& name, const std::vector<std::string>& devices, bool makeActive = true);
    juce::var deletePoolConfig(const std::string& name);
    juce::var addCustomCategory(const std::string& name);
    juce::var setDeviceCategory(const std::string& deviceName, const std::string& category);
    std::string getActivePoolConfigName() const;
    bool isDeviceInActivePool(const std::string& name) const;

    std::pair<std::string, std::map<std::string, std::vector<std::string>>> buildPromptAndParams(
        const std::vector<std::string>& activeNames, int maxK = 8) const;

    // Graph compilation
    juce::var compileFxNode(const std::string& nodeId,
                            const std::string& pluginName,
                            const std::map<std::string, double>& userParams,
                            std::string& errOut) const;
    juce::var compileSpTree(const juce::var& spTree, std::string& errOut) const;

    // Gear Pool & Scanner
    juce::var getGearPoolJson() const;
    juce::var getScannerPluginsJson() const;
    juce::var inspectPlugin(const juce::var& req, int& httpStatusOut);
    juce::var sliceAndAdd(const juce::var& req, std::function<void()> onPoolChanged, int& httpStatusOut);
    juce::var getProbeJob(const std::string& jobId, bool& foundOut) const;
    void setDevicesEnabled(const std::vector<std::string>& names, bool enabled);
    bool removeUserDevice(const std::string& name);

    // Presets
    juce::var getPresetsJson() const;
    juce::var savePreset(const std::string& category, const std::string& name, const std::string& dsl);

    // Settings persistence (`%APPDATA%\PedaLM\settings.json`) & shared KV-Cache helpers
    static bool detectHasNvidiaCudaGpu();
    static std::string loadSavedComputeDevice();
    static void saveComputeDevice(const std::string& dev);
    static double loadSavedTemperature();
    static double saveTemperature(double temp);
    static juce::File runtimeKvCacheDir();
    static std::string computeKvCacheKey(const std::string& modelFileName, const std::string& sysPrompt);
    static std::string kvBinFilenameForKey(const std::string& key);
    static std::string kvMetaFilenameForKey(const std::string& key);
    static void pruneOldKvCaches(const std::string& keepKey, int maxKeep = 2);
    static std::vector<std::string> loadSavedUserPoolNames();

    void rebuildUnifiedIndex();

private:
    void resolveAssetPaths(const juce::File& resourcesDir, const juce::File& dllDir);
    void loadStaticAssets();
    void ensureDefaultUserConfigs() const;
    void loadUserPoolDisk();
    void saveUserPoolDisk() const;
    void detectDefaultLocalBundles();

    juce::var runProbeWorker(const std::vector<std::string>& args, int timeoutMs, std::string& errOut) const;
    juce::var inspectVst3WithWorker(const std::string& filePath,
                                    const std::string& pluginName,
                                    const std::string& manufacturer,
                                    const std::string& category,
                                    bool force,
                                    std::string& errOut);
    juce::var probeAndAddSlicesSync(const std::string& filePath,
                                    const juce::Array<juce::var>& slices,
                                    bool fastMode,
                                    std::function<void()> onDone,
                                    std::string& errOut);

    juce::File assetsDir;
    juce::File probeWorkerExe;
    juce::File userPoolJsonFile;
    juce::File userCardsJsonlFile;
    juce::File inspectCacheFile;

    mutable std::recursive_mutex mtx;

    // Static assets (pure built-in MOD LV2 catalog — zero NDSP / third-party prior!)
    struct GearCatalogMeta {
        std::string displayName;
        std::string hardwareOrigin;
        std::string pack;
        std::string bundle;
    };
    struct Lv2AssetSpec {
        std::string stateProp;
        std::string relPath;
    };
    juce::File resolveLv2AssetFile(const std::string& canonicalName) const;
    juce::File resolveGearArtFile(const std::string& canonicalName) const;
    std::string resolveGearImagePath(const std::string& canonicalName, const std::string& lv2Uri, bool isAssetBacked) const;
    std::unordered_map<std::string, juce::var> lv2Profiles;
    std::unordered_map<std::string, GearCatalogMeta> canonicalToMeta;
    std::unordered_map<std::string, std::string> displayNameLowToCanonical;
    juce::Array<juce::var> factoryPresets;
    juce::var lv2PortIndex;
    std::unordered_map<std::string, std::string> canonicalToUri;
    std::unordered_map<std::string, std::string> uriToCanonical;
    std::unordered_set<std::string> knownLv2Uris;
    std::unordered_map<std::string, std::map<std::string, double>> canonicalToFixedLv2;
    std::unordered_map<std::string, Lv2AssetSpec> canonicalToLv2Asset;

    // Installed & scanned state (pluggable `%APPDATA%\PedaLM\lv2\` auto-discovery)
    juce::File userLv2Dir;
    std::string installedPackName{ "unmanaged" };
    bool managedLv2Mode = false;
    std::unordered_set<std::string> installedLv2Uris;
    std::unordered_map<std::string, std::string> lv2UriToImage;
    juce::Array<juce::var> scannedVst3Items;
    juce::Array<juce::var> scannedLv2Items;
    std::unordered_map<std::string, juce::var> genericVst3Devices;
    std::unordered_map<std::string, juce::var> genericVst3Profiles;

    // User Gear Pool, Pool Configs (AI Accessibility) & Custom Categories
    struct PoolConfig {
        std::string name;
        bool builtin = false;
        std::vector<std::string> devices;
    };
    std::unordered_map<std::string, juce::var> userProfiles;
    std::unordered_map<std::string, juce::var> userBindings;
    std::unordered_set<std::string> disabledDevices; // Exclusions from builtin "Default" config
    std::string activePoolConfigName{ "Default" };
    std::map<std::string, PoolConfig> poolConfigs;
    std::vector<std::string> customCategories;
    std::unordered_map<std::string, std::string> deviceCategories;
    std::unordered_map<std::string, juce::var> inspectCache;

    // Unified active index
    std::unordered_map<std::string, juce::var> allProfiles;
    std::unordered_map<std::string, std::string> nameToKind; // "user_vst3_slice" | "ndsp" | "lv2" | "generic_vst3"
    std::unordered_map<std::string, std::vector<std::string>> lastPoolByMode;

    // Async probe jobs (pool-owned, joined in destructor — zero detached threads)
    mutable std::mutex jobsMtx;
    std::unordered_map<std::string, ProbeJobState> jobs;
    std::atomic<int> jobCounter{ 0 };
    std::unique_ptr<juce::ThreadPool> probePool;
};

} // namespace pedalm::engine
