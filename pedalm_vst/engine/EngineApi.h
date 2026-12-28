#pragma once

#ifdef _WIN32
  #ifdef PEDALM_ENGINE_EXPORTS
    #define PEDALM_API __declspec(dllexport)
  #else
    #define PEDALM_API __declspec(dllimport)
  #endif
#else
  #define PEDALM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef void* PedaLMEngineHandle;

/** Callback for streaming NDJSON events. Return non-zero to continue, 0 to cancel. */
typedef int (*PedaLMStreamCallback)(const char* json_line_utf8, void* user_data);

/**
 * Acquire (or increment refcount on) the process-wide native PedaLM Engine singleton.
 * `resources_dir_utf8` may point to `Contents/Resources` (containing `local_assets/`)
 * or the repo root / parent directory; pass NULL or "" for auto-detection relative to DLL.
 * Never spawns `llama-server.exe` until `pedalm_engine_start_llm()` is called, so DAW
 * plugin scanning stays instant (~15ms).
 */
PEDALM_API PedaLMEngineHandle pedalm_engine_acquire(const char* resources_dir_utf8);

/**
 * Release a previously acquired engine handle.
 * Pass `force_shutdown_llm = 1` (used by tests / explicit shutdown) to terminate the
 * child `llama-server.exe` when refcount reaches 0. Passing 0 keeps `llama-server.exe`
 * warm across track reloads in the same DAW process (auto-cleaned by Win32 Job Object
 * when the host process exits).
 */
PEDALM_API void pedalm_engine_release(PedaLMEngineHandle handle, int force_shutdown_llm);

/**
 * Asynchronously launch/connect `llama-server.exe` and auto-restore on-disk KV-Cache.
 * Safe to call repeatedly; returns 1 if engine boot is active or ready, 0 on fatal error.
 */
PEDALM_API int pedalm_engine_start_llm(PedaLMEngineHandle handle);

/**
 * Synchronous in-process JSON API call (0ms HTTP overhead, thread-safe).
 * Supports all PedaLM routes:
 *   GET    /api/health
 *   GET    /api/catalog?pool_mode=...
 *   GET    /api/presets
 *   POST   /api/presets
 *   POST   /api/inventory
 *   POST   /api/compile_dsl
 *   POST   /api/orchestrate
 *   POST   /api/compute_device
 *   POST   /api/settings
 *   POST   /api/kv_cache/refresh
 *   POST   /api/kv_cache/bake_default_121
 *   GET    /api/gear_pool
 *   POST   /api/gear_pool/toggle
 *   DELETE /api/gear_pool/<device_name>
 *   GET    /api/scanner/paths
 *   POST   /api/scanner/paths/add
 *   POST   /api/scanner/paths/remove
 *   GET    /api/scanner/plugins
 *   POST   /api/scanner/inspect
 *   POST   /api/scanner/slice_and_add
 *   GET    /api/scanner/job/<job_id>
 *   POST   /api/debug/suitability_check
 *   POST   /api/debug/trie_check
 *
 * Caller MUST free the returned UTF-8 JSON string via `pedalm_engine_free_str()`.
 */
PEDALM_API char* pedalm_engine_call(PedaLMEngineHandle handle,
                                    const char* method_utf8,
                                    const char* path_utf8,
                                    const char* body_json_utf8,
                                    int* out_http_status);

/**
 * Streaming in-process API call (for `POST /api/orchestrate_stream`).
 * Invokes `callback(json_line_utf8, user_data)` for each real-time event (`think_delta`,
 * `dsl_start`, `block_spawn`, `param_delta`, `retry_notice`, `done`).
 * Returns HTTP-like status code (200 on completion, 400/503 on validation/not-ready error).
 */
PEDALM_API int pedalm_engine_stream(PedaLMEngineHandle handle,
                                    const char* path_utf8,
                                    const char* body_json_utf8,
                                    PedaLMStreamCallback callback,
                                    void* user_data);

/** Free a string returned by `pedalm_engine_call`. */
PEDALM_API void pedalm_engine_free_str(char* str);

/** Return engine version banner (static string, do not free). */
PEDALM_API const char* pedalm_engine_version(void);

#ifdef __cplusplus
}
#endif
