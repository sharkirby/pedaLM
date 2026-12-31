cmake_minimum_required(VERSION 3.22)

# Single source of truth for RigBot semantic version (root VERSION file, e.g. 0.1.0-alpha.1)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/../VERSION" RIGBOT_VERSION_RAW)
string(STRIP "${RIGBOT_VERSION_RAW}" RIGBOT_VERSION)
if (NOT RIGBOT_VERSION)
    set(RIGBOT_VERSION "0.1.0-alpha.1")
endif()
# CMake project(VERSION) requires strictly numeric MAJOR.MINOR.PATCH
string(REGEX REPLACE "-.*$" "" RIGBOT_VERSION_NUMERIC "${RIGBOT_VERSION}")
if (NOT RIGBOT_VERSION_NUMERIC MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    set(RIGBOT_VERSION_NUMERIC "0.1.0")
endif()

project(RigBot VERSION ${RIGBOT_VERSION_NUMERIC} LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if (MSVC)
    add_compile_options(/utf-8 /Zc:char8_t-)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# Fetch/use local shallow-cloned JUCE 8.0.15
add_subdirectory(third_party/JUCE)

# 1) Native C++20 PedaLM Engine DLL (`PedaLMEngine.dll`) — 100% Zero-Python Backend!
add_library(PedaLMEngine SHARED
    engine/EngineApi.h
    engine/NdspHwNames.h
    engine/SpDsl.h
    engine/SpDsl.cpp
    engine/DawScanner.h
    engine/DawScanner.cpp
    engine/GearRegistry.h
    engine/GearRegistry.cpp
    engine/LlamaBridge.h
    engine/LlamaBridge.cpp
    engine/EarBridge.h
    engine/EarBridge.cpp
    engine/EngineMain.cpp
)

target_compile_definitions(PedaLMEngine PRIVATE
    PEDALM_ENGINE_EXPORTS=1
    JUCE_STANDALONE_APPLICATION=0
    JUCE_GLOBAL_MODULE_SETTINGS_INCLUDED=1
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_REPORT_APP_USAGE=0
    PEDALM_FORCE_GDI_RENDERER=1
    RIGBOT_VERSION_STRING="${RIGBOT_VERSION}"
    PEDALM_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)

target_link_libraries(PedaLMEngine PRIVATE
    juce::juce_core
    juce::juce_recommended_config_flags
)
if (WIN32)
    target_link_libraries(PedaLMEngine PRIVATE winhttp iphlpapi advapi32)
endif()

# 2) Native C++ Crash-Isolated VST3 Prober (`PedaLMProbeWorker.exe`) — Zero Python/Pedalboard/SciPy!
juce_add_console_app(PedaLMProbeWorker
    PRODUCT_NAME "PedaLMProbeWorker"
)

target_sources(PedaLMProbeWorker PRIVATE
    engine/ProbeWorkerMain.cpp
)

target_compile_definitions(PedaLMProbeWorker PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_PLUGINHOST_VST3=1
    JUCE_PLUGINHOST_LV2=0
    JUCE_PLUGINHOST_VST=0
    JUCE_PLUGINHOST_ARA=0
    JUCE_PLUGINHOST_LADSPA=0
    JUCE_VST3_HOST_CROSS_PLATFORM_UID=1
    JUCE_DISABLE_CAUTIOUS_PARAMETER_ID_CHECKING=1
    JUCE_STANDALONE_APPLICATION=1
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_REPORT_APP_USAGE=0
)

target_link_libraries(PedaLMProbeWorker PRIVATE
    juce::juce_audio_formats
    juce::juce_audio_processors
    juce::juce_dsp
    juce::juce_gui_basics
    juce::juce_recommended_config_flags
)

# 2b) Native C++20 Zero-Python Multimodal Ear Inference Worker (`PedaLMEarWorker.exe`)
juce_add_console_app(PedaLMEarWorker
    PRODUCT_NAME "PedaLMEarWorker"
)

target_sources(PedaLMEarWorker PRIVATE
    engine/EarAudioDsp.h
    engine/SpDsl.h
    engine/SpDsl.cpp
    engine/EarWorkerMain.cpp
)

target_include_directories(PedaLMEarWorker PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama_include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime_dml/build/native/include"
)

target_compile_definitions(PedaLMEarWorker PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_STANDALONE_APPLICATION=1
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_REPORT_APP_USAGE=0
    JUCE_USE_MP3AUDIOFORMAT=1
    JUCE_USE_WINDOWS_MEDIA_FORMAT=1
    JUCE_USE_FLAC=1
    JUCE_USE_OGGVORBIS=1
)

target_link_libraries(PedaLMEarWorker PRIVATE
    juce::juce_audio_formats
    juce::juce_core
    juce::juce_recommended_config_flags
)

# 3) Main VST3 + Standalone Plugin (`RigBot.vst3` & `RigBot.exe`)
juce_add_plugin(PedaLMRack
    COMPANY_NAME "RigBot"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    PLUGIN_MANUFACTURER_CODE RgBt
    PLUGIN_CODE RgBt
    FORMATS VST3 Standalone
    PRODUCT_NAME "RigBot"
    VST3_CATEGORIES Fx Guitar Distortion Delay Reverb
)

target_sources(PedaLMRack PRIVATE
    src/GraphNodes.h
    src/NativeEngineClient.h
    src/NativeEngineClient.cpp
    src/HttpClient.h
    src/HardwareArt.h
    src/HardwareArt.cpp
    src/StudioStageComponent.h
    src/StudioStageComponent.cpp
    src/LowerDeckComponent.h
    src/LowerDeckComponent.cpp
    src/PluginProcessor.h
    src/PluginProcessor.cpp
    src/GearPoolWindow.h
    src/GearPoolWindow.cpp
    src/EarMatchModal.h
    src/EarMatchModal.cpp
    src/PluginEditor.h
    src/PluginEditor.cpp
)

target_compile_definitions(PedaLMRack PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_PLUGINHOST_VST3=1
    JUCE_PLUGINHOST_LV2=1
    JUCE_PLUGINHOST_VST=0
    JUCE_PLUGINHOST_ARA=0
    JUCE_PLUGINHOST_LADSPA=0
    JUCE_VST3_HOST_CROSS_PLATFORM_UID=1
    JUCE_DISABLE_CAUTIOUS_PARAMETER_ID_CHECKING=1
    JUCE_ASIO=1
    JUCE_WASAPI=1
    JUCE_WASAPI_EXCLUSIVE=1
    JUCE_DIRECTSOUND=1
    JUCE_DISPLAY_SPLASH_SCREEN=0
    JUCE_REPORT_APP_USAGE=0
    PEDALM_FORCE_GDI_RENDERER=1
    RIGBOT_VERSION_STRING="${RIGBOT_VERSION}"
    PEDALM_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)

target_link_libraries(PedaLMRack
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_dsp
        juce::juce_gui_extra
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_warning_flags
)

# Standalone-only ASIO & Audio Device settings bridge (zero effect on VST3 target!)
if (TARGET PedaLMRack_Standalone)
    target_sources(PedaLMRack_Standalone PRIVATE
        src/StandaloneAudioHook.cpp
    )
endif()

# 4) Headless / GUI-capable Self-Test Harness sharing exact PedaLMProcessor C++ engine
juce_add_console_app(PedaLMSelfTest
    PRODUCT_NAME "PedaLMSelfTest"
)

target_sources(PedaLMSelfTest PRIVATE
    src/GraphNodes.h
    src/NativeEngineClient.h
    src/NativeEngineClient.cpp
    src/HttpClient.h
    src/HardwareArt.h
    src/HardwareArt.cpp
    src/StudioStageComponent.h
    src/StudioStageComponent.cpp
    src/LowerDeckComponent.h
    src/LowerDeckComponent.cpp
    src/PluginProcessor.h
    src/PluginProcessor.cpp
    src/GearPoolWindow.h
    src/GearPoolWindow.cpp
    src/EarMatchModal.h
    src/EarMatchModal.cpp
    src/PluginEditor.h
    src/PluginEditor.cpp
    src/SelfTestMain.cpp
)

target_compile_definitions(PedaLMSelfTest PRIVATE
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_PLUGINHOST_VST3=1
    JUCE_PLUGINHOST_LV2=1
    JUCE_PLUGINHOST_VST=0
    JUCE_PLUGINHOST_ARA=0
    JUCE_PLUGINHOST_LADSPA=0
    JUCE_VST3_HOST_CROSS_PLATFORM_UID=1
    JUCE_DISABLE_CAUTIOUS_PARAMETER_ID_CHECKING=1
    JUCE_ASIO=1
    JUCE_WASAPI=1
    JUCE_WASAPI_EXCLUSIVE=1
    JUCE_DIRECTSOUND=1
    JUCE_STANDALONE_APPLICATION=1
    PEDALM_FORCE_GDI_RENDERER=1
    PEDALM_BUILD_SELFTEST=1
    PEDALM_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}/.."
)

target_link_libraries(PedaLMSelfTest
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_processors
        juce::juce_dsp
        juce::juce_gui_extra
        juce::juce_recommended_config_flags
)
