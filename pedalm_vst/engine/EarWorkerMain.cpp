/**
 * PedaLMEarWorker.exe — 100% Zero-Python Native C++20 Multimodal Ear Inference Worker
 *
 * Executed as a crash-isolated, Win32-Job-Object-managed child process by `PedaLMEngine.dll`.
 * Strict single-stage VRAM isolation guarantees Windows OS reclaims 100% of CUDA / DirectML
 * VRAM between stages (`separate` -> `match_init` -> `score_server`), ensuring Text PedaLM
 * and Ear PedaLM NEVER coexist in VRAM!
 *
 * Modes:
 *   --mode separate     --models <dir> --device <gpu|cpu> --req <in.json> --resp <out.json>
 *   --mode match_init   --models <dir> --llama-dir <dir> --device <gpu|cpu> --req <in.json> --resp <out.json>
 *   --mode score_server --models <dir> --device <gpu|cpu>
 */

#include "EarAudioDsp.h"
#include "SpDsl.h"

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <onnxruntime_c_api.h>
#include <dml_provider_factory.h>
#include <ggml-backend.h>
#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace pedalm::ear;

double nowSec() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ---------------------------------------------------------------------------
// Dynamic ONNX Runtime Loader (DirectML GPU + CPU fallback, zero static link!)
// ---------------------------------------------------------------------------
struct OrtRuntime {
    HMODULE hOrt = nullptr;
    const OrtApi* api = nullptr;
    const OrtDmlApi* dml = nullptr;
    OrtEnv* env = nullptr;
    OrtMemoryInfo* memInfo = nullptr;
    bool useDml = false;

    bool init(const juce::File& ortDir, bool wantGpu, std::string& errOut) {
        if (ortDir.isDirectory()) {
            SetDllDirectoryW(ortDir.getFullPathName().toWideCharPointer());
            // Preload DirectML.dll side-by-side if shipped (guarantees Win10 compatibility)
            const auto dmlDll = ortDir.getChildFile("DirectML.dll");
            if (dmlDll.existsAsFile())
                LoadLibraryW(dmlDll.getFullPathName().toWideCharPointer());
        }
        const auto ortDll = ortDir.getChildFile("onnxruntime.dll");
        hOrt = ortDll.existsAsFile()
                   ? LoadLibraryW(ortDll.getFullPathName().toWideCharPointer())
                   : LoadLibraryW(L"onnxruntime.dll");
        if (!hOrt) {
            errOut = "Failed to load onnxruntime.dll (Win32 err=" + std::to_string(GetLastError()) + ")";
            return false;
        }
        using FnGetApiBase = const OrtApiBase*(ORT_API_CALL*)();
        auto fnBase = reinterpret_cast<FnGetApiBase>(GetProcAddress(hOrt, "OrtGetApiBase"));
        if (!fnBase) {
            errOut = "onnxruntime.dll missing OrtGetApiBase";
            return false;
        }
        api = fnBase()->GetApi(ORT_API_VERSION);
        if (!api) {
            // Fallback to ORT API v17 if runtime differs slightly
            api = fnBase()->GetApi(17);
        }
        if (!api) {
            errOut = "Failed to acquire OrtApi";
            return false;
        }
        OrtStatus* st = api->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "RigBotEar", &env);
        if (st) {
            errOut = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return false;
        }
        st = api->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &memInfo);
        if (st) {
            errOut = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return false;
        }
        if (wantGpu) {
            const void* rawDml = nullptr;
            OrtStatus* dst = api->GetExecutionProviderApi("DML", ORT_API_VERSION, &rawDml);
            if (!dst && rawDml) {
                dml = static_cast<const OrtDmlApi*>(rawDml);
                useDml = true;
            } else if (dst) {
                api->ReleaseStatus(dst);
            }
        }
        return true;
    }

    OrtSession* createSession(const juce::File& onnxPath, bool tryGpu, std::string& errOut, std::string* providerUsedOut = nullptr) {
        if (!onnxPath.existsAsFile()) {
            errOut = "Missing ONNX model: " + onnxPath.getFullPathName().toStdString();
            return nullptr;
        }
        OrtSessionOptions* opts = nullptr;
        if (auto* st = api->CreateSessionOptions(&opts)) {
            errOut = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return nullptr;
        }
        api->SetSessionGraphOptimizationLevel(opts, ORT_ENABLE_ALL);
        const int nThreads = std::clamp(juce::SystemStats::getNumPhysicalCpus(), 2, 8);
        api->SetIntraOpNumThreads(opts, nThreads);

        bool attachedDml = false;
        std::string dmlNote;
        if (tryGpu && useDml && dml != nullptr) {
            api->DisableMemPattern(opts);
            api->SetSessionExecutionMode(opts, ORT_SEQUENTIAL);
            OrtStatus* dst = nullptr;
            if (dml->SessionOptionsAppendExecutionProvider_DML2 != nullptr) {
                OrtDmlDeviceOptions dmlOpts{};
                dmlOpts.Preference = OrtDmlPerformancePreference::HighPerformance;
                dmlOpts.Filter = OrtDmlDeviceFilter::Gpu;
                dst = dml->SessionOptionsAppendExecutionProvider_DML2(opts, &dmlOpts);
            } else {
                dst = dml->SessionOptionsAppendExecutionProvider_DML(opts, 0);
            }
            if (dst) {
                dmlNote = api->GetErrorMessage(dst);
                api->ReleaseStatus(dst);
            } else {
                attachedDml = true;
            }
        }

        OrtSession* sess = nullptr;
        OrtStatus* st = api->CreateSession(env, onnxPath.getFullPathName().toWideCharPointer(), opts, &sess);
        api->ReleaseSessionOptions(opts);
        if (st && attachedDml) {
            dmlNote = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            attachedDml = false;
            OrtSessionOptions* cpuOpts = nullptr;
            api->CreateSessionOptions(&cpuOpts);
            api->SetSessionGraphOptimizationLevel(cpuOpts, ORT_ENABLE_ALL);
            api->SetIntraOpNumThreads(cpuOpts, nThreads);
            st = api->CreateSession(env, onnxPath.getFullPathName().toWideCharPointer(), cpuOpts, &sess);
            api->ReleaseSessionOptions(cpuOpts);
        }
        if (st) {
            errOut = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return nullptr;
        }
        if (providerUsedOut)
            *providerUsedOut = attachedDml ? "DirectML(HighPerf)" : ("CPU" + (dmlNote.empty() ? std::string() : (" [dml_err: " + dmlNote + "]")));
        return sess;
    }

    bool runFloat(OrtSession* sess,
                  const char* inName,
                  const float* inData,
                  const std::vector<int64_t>& inShape,
                  const char* outName,
                  std::vector<float>& outData,
                  std::vector<int64_t>& outShape,
                  std::string& errOut) {
        size_t inCount = 1;
        for (auto d : inShape) inCount *= static_cast<size_t>(d);

        OrtValue* inTensor = nullptr;
        if (auto* st = api->CreateTensorWithDataAsOrtValue(
                memInfo,
                const_cast<float*>(inData),
                inCount * sizeof(float),
                inShape.data(),
                inShape.size(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &inTensor)) {
            errOut = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return false;
        }

        const char* inNames[] = { inName };
        const char* outNames[] = { outName };
        OrtValue* outTensor = nullptr;
        OrtStatus* st = api->Run(sess, nullptr, inNames, &inTensor, 1, outNames, 1, &outTensor);
        api->ReleaseValue(inTensor);
        if (st) {
            errOut = api->GetErrorMessage(st);
            api->ReleaseStatus(st);
            return false;
        }

        OrtTensorTypeAndShapeInfo* info = nullptr;
        api->GetTensorTypeAndShape(outTensor, &info);
        size_t nDims = 0;
        api->GetDimensionsCount(info, &nDims);
        outShape.resize(nDims);
        api->GetDimensions(info, outShape.data(), nDims);
        size_t outCount = 0;
        api->GetTensorShapeElementCount(info, &outCount);
        api->ReleaseTensorTypeAndShapeInfo(info);

        float* rawOut = nullptr;
        api->GetTensorMutableData(outTensor, reinterpret_cast<void**>(&rawOut));
        outData.assign(rawOut, rawOut + outCount);
        api->ReleaseValue(outTensor);
        return true;
    }

    ~OrtRuntime() {
        if (api) {
            if (memInfo) api->ReleaseMemoryInfo(memInfo);
            if (env) api->ReleaseEnv(env);
        }
    }
};

// ---------------------------------------------------------------------------
// Dynamic llama.dll Loader (zero duplicate CUDA/ggml DLLs!)
// ---------------------------------------------------------------------------
struct LlamaDynApi {
    HMODULE hGgml = nullptr;
    HMODULE hLlama = nullptr;

    void (*ggml_backend_load_all_from_path)(const char*) = nullptr;
    void (*llama_backend_init)() = nullptr;
    void (*llama_backend_free)() = nullptr;
    llama_model_params (*llama_model_default_params)() = nullptr;
    llama_context_params (*llama_context_default_params)() = nullptr;
    llama_sampler_chain_params (*llama_sampler_chain_default_params)() = nullptr;
    llama_model* (*llama_model_load_from_file)(const char*, llama_model_params) = nullptr;
    void (*llama_model_free)(llama_model*) = nullptr;
    llama_context* (*llama_init_from_model)(llama_model*, llama_context_params) = nullptr;
    void (*llama_free)(llama_context*) = nullptr;
    const llama_vocab* (*llama_model_get_vocab)(const llama_model*) = nullptr;
    int32_t (*llama_model_n_embd)(const llama_model*) = nullptr;
    int32_t (*llama_tokenize)(const llama_vocab*, const char*, int32_t, llama_token*, int32_t, bool, bool) = nullptr;
    int32_t (*llama_token_to_piece)(const llama_vocab*, llama_token, char*, int32_t, int32_t, bool) = nullptr;
    bool (*llama_vocab_is_eog)(const llama_vocab*, llama_token) = nullptr;
    llama_batch (*llama_batch_init)(int32_t, int32_t, int32_t) = nullptr;
    void (*llama_batch_free)(llama_batch) = nullptr;
    int32_t (*llama_decode)(llama_context*, llama_batch) = nullptr;
    llama_sampler* (*llama_sampler_chain_init)(llama_sampler_chain_params) = nullptr;
    void (*llama_sampler_chain_add)(llama_sampler*, llama_sampler*) = nullptr;
    llama_sampler* (*llama_sampler_init_grammar)(const llama_vocab*, const char*, const char*) = nullptr;
    llama_sampler* (*llama_sampler_init_greedy)() = nullptr;
    llama_token (*llama_sampler_sample)(llama_sampler*, llama_context*, int32_t) = nullptr;
    void (*llama_sampler_free)(llama_sampler*) = nullptr;

    bool load(const juce::File& llamaDir, std::string& errOut) {
        if (!llamaDir.isDirectory()) {
            errOut = "llama_cpp directory not found: " + llamaDir.getFullPathName().toStdString();
            return false;
        }
        SetDllDirectoryW(llamaDir.getFullPathName().toWideCharPointer());
        hGgml = LoadLibraryW(llamaDir.getChildFile("ggml.dll").getFullPathName().toWideCharPointer());
        hLlama = LoadLibraryW(llamaDir.getChildFile("llama.dll").getFullPathName().toWideCharPointer());
        if (!hGgml || !hLlama) {
            errOut = "Failed to load ggml.dll / llama.dll from " + llamaDir.getFullPathName().toStdString();
            return false;
        }
        auto symG = [&](const char* nm) { return GetProcAddress(hGgml, nm); };
        auto symL = [&](const char* nm) { return GetProcAddress(hLlama, nm); };

        ggml_backend_load_all_from_path    = reinterpret_cast<decltype(ggml_backend_load_all_from_path)>(symG("ggml_backend_load_all_from_path"));
        llama_backend_init                 = reinterpret_cast<decltype(llama_backend_init)>(symL("llama_backend_init"));
        llama_backend_free                 = reinterpret_cast<decltype(llama_backend_free)>(symL("llama_backend_free"));
        llama_model_default_params         = reinterpret_cast<decltype(llama_model_default_params)>(symL("llama_model_default_params"));
        llama_context_default_params       = reinterpret_cast<decltype(llama_context_default_params)>(symL("llama_context_default_params"));
        llama_sampler_chain_default_params = reinterpret_cast<decltype(llama_sampler_chain_default_params)>(symL("llama_sampler_chain_default_params"));
        llama_model_load_from_file         = reinterpret_cast<decltype(llama_model_load_from_file)>(symL("llama_model_load_from_file"));
        llama_model_free                   = reinterpret_cast<decltype(llama_model_free)>(symL("llama_model_free"));
        llama_init_from_model              = reinterpret_cast<decltype(llama_init_from_model)>(symL("llama_init_from_model"));
        llama_free                         = reinterpret_cast<decltype(llama_free)>(symL("llama_free"));
        llama_model_get_vocab              = reinterpret_cast<decltype(llama_model_get_vocab)>(symL("llama_model_get_vocab"));
        llama_model_n_embd                 = reinterpret_cast<decltype(llama_model_n_embd)>(symL("llama_model_n_embd"));
        llama_tokenize                     = reinterpret_cast<decltype(llama_tokenize)>(symL("llama_tokenize"));
        llama_token_to_piece               = reinterpret_cast<decltype(llama_token_to_piece)>(symL("llama_token_to_piece"));
        llama_vocab_is_eog                 = reinterpret_cast<decltype(llama_vocab_is_eog)>(symL("llama_vocab_is_eog"));
        llama_batch_init                   = reinterpret_cast<decltype(llama_batch_init)>(symL("llama_batch_init"));
        llama_batch_free                   = reinterpret_cast<decltype(llama_batch_free)>(symL("llama_batch_free"));
        llama_decode                       = reinterpret_cast<decltype(llama_decode)>(symL("llama_decode"));
        llama_sampler_chain_init           = reinterpret_cast<decltype(llama_sampler_chain_init)>(symL("llama_sampler_chain_init"));
        llama_sampler_chain_add            = reinterpret_cast<decltype(llama_sampler_chain_add)>(symL("llama_sampler_chain_add"));
        llama_sampler_init_grammar         = reinterpret_cast<decltype(llama_sampler_init_grammar)>(symL("llama_sampler_init_grammar"));
        llama_sampler_init_greedy          = reinterpret_cast<decltype(llama_sampler_init_greedy)>(symL("llama_sampler_init_greedy"));
        llama_sampler_sample               = reinterpret_cast<decltype(llama_sampler_sample)>(symL("llama_sampler_sample"));
        llama_sampler_free                 = reinterpret_cast<decltype(llama_sampler_free)>(symL("llama_sampler_free"));

        if (!llama_backend_init || !llama_model_load_from_file || !llama_init_from_model ||
            !llama_decode || !llama_tokenize || !llama_sampler_chain_init || !llama_sampler_init_greedy) {
            errOut = "llama.dll missing required C symbols";
            return false;
        }
        if (ggml_backend_load_all_from_path)
            ggml_backend_load_all_from_path(llamaDir.getFullPathName().toRawUTF8());
        llama_backend_init();
        return true;
    }
};

// ---------------------------------------------------------------------------
// JUCE Audio I/O Helpers (WAV / MP3 / FLAC / OGG / AIFF / M4A)
// ---------------------------------------------------------------------------
juce::AudioFormatManager& getAudioFormats() {
    static juce::AudioFormatManager fm;
    static const bool inited = [&]() {
        fm.registerBasicFormats();
        return true;
    }();
    juce::ignoreUnused(inited);
    return fm;
}

bool loadAudioFileToStereo(const juce::File& file, StereoAudio& out, std::string& errOut, double maxSeconds = 0.0) {
    if (!file.existsAsFile()) {
        errOut = "Audio file not found: " + file.getFullPathName().toStdString();
        return false;
    }
    std::unique_ptr<juce::AudioFormatReader> reader(getAudioFormats().createReaderFor(file));
    if (!reader || reader->lengthInSamples <= 0) {
        errOut = "Unsupported or unreadable audio file: " + file.getFileName().toStdString();
        return false;
    }
    const int sr = std::max(8000, static_cast<int>(std::llround(reader->sampleRate)));
    int64_t nSamp = reader->lengthInSamples;
    if (maxSeconds > 0.0)
        nSamp = std::min<int64_t>(nSamp, static_cast<int64_t>(std::llround(maxSeconds * sr)));
    const int n = static_cast<int>(nSamp);

    juce::AudioBuffer<float> buf(std::max(1, static_cast<int>(reader->numChannels)), n);
    reader->read(&buf, 0, n, 0, true, true);

    out.sampleRate = sr;
    out.L.assign(buf.getReadPointer(0), buf.getReadPointer(0) + n);
    if (buf.getNumChannels() >= 2)
        out.R.assign(buf.getReadPointer(1), buf.getReadPointer(1) + n);
    else
        out.R = out.L;
    return true;
}

bool decodeAudioBase64ToStereo(const juce::String& b64, const juce::String& filename, StereoAudio& out, std::string& errOut, double maxSeconds = 0.0) {
    juce::MemoryOutputStream decoded;
    if (!juce::Base64::convertFromBase64(decoded, b64) || decoded.getDataSize() < 44) {
        errOut = "Invalid base64 audio payload";
        return false;
    }
    juce::String ext = juce::File::createFileWithoutCheckingPath(filename).getFileExtension();
    if (ext.isEmpty()) ext = ".wav";
    auto tmpFile = juce::File::createTempFile(ext);
    tmpFile.replaceWithData(decoded.getData(), decoded.getDataSize());
    const bool ok = loadAudioFileToStereo(tmpFile, out, errOut, maxSeconds);
    tmpFile.deleteFile();
    return ok;
}

bool saveStereoWavFile(const StereoAudio& audio, const juce::File& dstFile) {
    dstFile.getParentDirectory().createDirectory();
    const int n = audio.numSamples();
    if (n <= 0) return false;
    juce::AudioBuffer<float> buf(2, n);
    std::memcpy(buf.getWritePointer(0), audio.L.data(), static_cast<size_t>(n) * sizeof(float));
    std::memcpy(buf.getWritePointer(1), audio.R.data(), static_cast<size_t>(n) * sizeof(float));

    juce::WavAudioFormat wav;
    std::unique_ptr<juce::OutputStream> os = std::make_unique<juce::FileOutputStream>(dstFile);
    if (auto* fos = dynamic_cast<juce::FileOutputStream*>(os.get())) {
        if (!fos->openedOk()) return false;
        fos->setPosition(0);
        fos->truncate();
    }
    auto writer = wav.createWriterFor(
        os,
        juce::AudioFormatWriterOptions()
            .withSampleRate(static_cast<double>(audio.sampleRate))
            .withNumChannels(2)
            .withBitsPerSample(16));
    if (!writer) return false;
    writer->writeFromAudioSampleBuffer(buf, 0, n);
    return true;
}

juce::String encodeStereoWavBase64(const StereoAudio& audio) {
    const int n = audio.numSamples();
    if (n <= 0) return {};
    juce::AudioBuffer<float> buf(2, n);
    std::memcpy(buf.getWritePointer(0), audio.L.data(), static_cast<size_t>(n) * sizeof(float));
    std::memcpy(buf.getWritePointer(1), audio.R.data(), static_cast<size_t>(n) * sizeof(float));

    juce::WavAudioFormat wav;
    juce::MemoryBlock mb;
    std::unique_ptr<juce::OutputStream> os = std::make_unique<juce::MemoryOutputStream>(mb, false);
    auto writer = wav.createWriterFor(
        os,
        juce::AudioFormatWriterOptions()
            .withSampleRate(static_cast<double>(audio.sampleRate))
            .withNumChannels(2)
            .withBitsPerSample(16));
    if (!writer) return {};
    writer->writeFromAudioSampleBuffer(buf, 0, n);
    writer.reset();
    return juce::Base64::toBase64(mb.getData(), mb.getSize());
}

void writeJsonFile(const juce::File& dst, const juce::var& v) {
    dst.getParentDirectory().createDirectory();
    dst.replaceWithText(juce::JSON::toString(v, true));
}

juce::var makeErrVar(const std::string& msg) {
    auto* o = new juce::DynamicObject();
    o->setProperty("ok", false);
    o->setProperty("error", juce::String::fromUTF8(msg.c_str()));
    return juce::var(o);
}

// ---------------------------------------------------------------------------
// MODE 1: Full-Song BS-RoFormer-SW Separation + STFT Panning Decomposition
// ---------------------------------------------------------------------------
int runSeparateMode(const juce::File& modelsDir, const juce::File& ortDir, bool wantGpu,
                    const juce::File& reqFile, const juce::File& respFile) {
    const double t0 = nowSec();
    const auto req = juce::JSON::parse(reqFile.loadFileAsString());
    auto* ro = req.getDynamicObject();
    if (!ro) {
        writeJsonFile(respFile, makeErrVar("Invalid separate request JSON"));
        return 1;
    }

    const juce::File sessionDir(ro->getProperty("session_dir").toString());
    const juce::String sessionId = ro->getProperty("session_id").toString();
    const juce::String instrument = ro->getProperty("instrument").toString().isNotEmpty()
                                        ? ro->getProperty("instrument").toString()
                                        : juce::String("electric guitar");
    const bool isBass = instrument.containsIgnoreCase("bass");

    StereoAudio mix;
    std::string err;
    const juce::String audioPath = ro->getProperty("audio_path").toString();
    if (audioPath.isNotEmpty()) {
        if (!loadAudioFileToStereo(juce::File(audioPath), mix, err, 45.0)) {
            writeJsonFile(respFile, makeErrVar(err));
            return 1;
        }
    } else {
        if (!decodeAudioBase64ToStereo(ro->getProperty("audio_b64").toString(),
                                       ro->getProperty("filename").toString(),
                                       mix, err, 45.0)) {
            writeJsonFile(respFile, makeErrVar(err));
            return 1;
        }
    }

    // 1. Resample to 44.1 kHz stereo & compute periodic-Hann STFT (matches BS-RoFormer-SW training!)
    const StereoAudio mix44 = resampleStereo(mix, kRoformerSr);
    const auto stL = computeStftComplex(mix44.L, kRoformerNFft, kRoformerHop, true);
    const auto stR = computeStftComplex(mix44.R, kRoformerNFft, kRoformerHop, true);
    const int totalFrames = stL.nFrames;

    // 2. Load BS-RoFormer-SW pruned Guitar+Bass ONNX
    OrtRuntime ort;
    if (!ort.init(ortDir, wantGpu, err)) {
        writeJsonFile(respFile, makeErrVar(err));
        return 1;
    }
    std::string sepProvider;
    OrtSession* sess = ort.createSession(modelsDir.getChildFile("bs_roformer_guitar_bass_fp16.onnx"), wantGpu, err, &sepProvider);
    if (!sess) {
        writeJsonFile(respFile, makeErrVar(err));
        return 1;
    }

    // 3. 50% Hann-overlapped chunk inference at fixed T=512 frames (~5.94s per chunk)
    constexpr int kChunkT = 512;
    constexpr int kHopT = 256;
    const int stemIdx = isBass ? 1 : 0; // 0 = guitar, 1 = bass

    std::vector<float> maskAcc(static_cast<size_t>(totalFrames) * kRoformerFlatDim, 0.0f);
    std::vector<float> weightAcc(static_cast<size_t>(totalFrames), 0.0f);
    std::vector<float> chunkWin(kChunkT, 1.0f);
    for (int t = 0; t < kChunkT; ++t) {
        // Raised-cosine fade on boundaries for seamless overlap-add
        chunkWin[static_cast<size_t>(t)] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * (t + 0.5) / kChunkT)) + 1e-4f;
    }

    std::vector<int> starts;
    if (totalFrames <= kChunkT) {
        starts.push_back(0);
    } else {
        for (int s = 0; s < totalFrames; s += kHopT) {
            if (s + kChunkT >= totalFrames) {
                starts.push_back(std::max(0, totalFrames - kChunkT));
                break;
            }
            starts.push_back(s);
        }
    }

    std::vector<float> specIn(static_cast<size_t>(kChunkT) * kRoformerFlatDim, 0.0f);
    std::vector<float> maskOut;
    std::vector<int64_t> outShape;
    for (int startT : starts) {
        std::fill(specIn.begin(), specIn.end(), 0.0f);
        const int copyT = std::min(kChunkT, totalFrames - startT);
        for (int t = 0; t < copyT; ++t) {
            const auto* rowL = &stL.data[static_cast<size_t>(startT + t) * kRoformerNBins];
            const auto* rowR = &stR.data[static_cast<size_t>(startT + t) * kRoformerNBins];
            float* dst = &specIn[static_cast<size_t>(t) * kRoformerFlatDim];
            for (int f = 0; f < kRoformerNBins; ++f) {
                const int base = f * 4;
                dst[base + 0] = rowL[f].real();
                dst[base + 1] = rowL[f].imag();
                dst[base + 2] = rowR[f].real();
                dst[base + 3] = rowR[f].imag();
            }
        }
        if (!ort.runFloat(sess, "spec_flat", specIn.data(), { 1, kChunkT, kRoformerFlatDim },
                          "mask_flat", maskOut, outShape, err)) {
            ort.api->ReleaseSession(sess);
            writeJsonFile(respFile, makeErrVar("BS-RoFormer inference failed: " + err));
            return 1;
        }
        // maskOut shape: (1, 2, 512, 4100)
        const size_t stemOffset = static_cast<size_t>(stemIdx) * kChunkT * kRoformerFlatDim;
        for (int t = 0; t < copyT; ++t) {
            const float w = (starts.size() == 1) ? 1.0f : chunkWin[static_cast<size_t>(t)];
            const float* src = &maskOut[stemOffset + static_cast<size_t>(t) * kRoformerFlatDim];
            float* dst = &maskAcc[static_cast<size_t>(startT + t) * kRoformerFlatDim];
            for (int d = 0; d < kRoformerFlatDim; ++d)
                dst[d] += src[d] * w;
            weightAcc[static_cast<size_t>(startT + t)] += w;
        }
    }
    ort.api->ReleaseSession(sess); // Release separator VRAM immediately!

    // 4. Apply complex mask & iSTFT -> 44.1 kHz stem -> resample to 48 kHz
    ComplexStft outL{ kRoformerNBins, totalFrames, std::vector<std::complex<float>>(stL.data.size()) };
    ComplexStft outR{ kRoformerNBins, totalFrames, std::vector<std::complex<float>>(stR.data.size()) };
    for (int t = 0; t < totalFrames; ++t) {
        const float invW = 1.0f / std::max(weightAcc[static_cast<size_t>(t)], 1e-6f);
        const float* mRow = &maskAcc[static_cast<size_t>(t) * kRoformerFlatDim];
        const auto* sRowL = &stL.data[static_cast<size_t>(t) * kRoformerNBins];
        const auto* sRowR = &stR.data[static_cast<size_t>(t) * kRoformerNBins];
        auto* dRowL = &outL.data[static_cast<size_t>(t) * kRoformerNBins];
        auto* dRowR = &outR.data[static_cast<size_t>(t) * kRoformerNBins];
        for (int f = 0; f < kRoformerNBins; ++f) {
            const int base = f * 4;
            const std::complex<float> ml(mRow[base + 0] * invW, mRow[base + 1] * invW);
            const std::complex<float> mr(mRow[base + 2] * invW, mRow[base + 3] * invW);
            dRowL[f] = sRowL[f] * ml;
            dRowR[f] = sRowR[f] * mr;
        }
    }
    StereoAudio stem44;
    stem44.sampleRate = kRoformerSr;
    stem44.L = computeIstftComplex(outL, kRoformerNFft, kRoformerHop, mix44.numSamples(), true);
    stem44.R = computeIstftComplex(outR, kRoformerNFft, kRoformerHop, mix44.numSamples(), true);
    const StereoAudio stem48 = resampleStereo(stem44, kEarSr);

    // 5. Spatial panning decomposition (multi-guitar detection) + preview WAV encoding
    sessionDir.createDirectory();
    juce::Array<juce::var> segArr;
    bool multiDetected = false;

    if (isBass) {
        auto win = pickBestToneWindow(stem48, stem48);
        auto clip = loudnessNormBodyStereo(win.clip, kEarActSec, -18.0);
        auto stats = computeAcousticStats(clip);
        saveStereoWavFile(clip, sessionDir.getChildFile("full_stereo.wav"));
        auto* so = new juce::DynamicObject();
        so->setProperty("id", "full_stereo");
        so->setProperty("label", "Full Bass Stem (" + juce::String(stats.gainTag) + " @ " + juce::String(win.startSec, 1) + "s)");
        so->setProperty("role", "full_stereo");
        so->setProperty("gain_tag", juce::String(stats.gainTag));
        so->setProperty("window_start_s", std::round(win.startSec * 10.0) / 10.0);
        so->setProperty("duration_s", kEarTotSec);
        so->setProperty("energy_share", 1.0);
        so->setProperty("crest_db", std::round(stats.crestDb * 10.0) / 10.0);
        so->setProperty("centroid_hz", std::round(stats.centroidHz));
        so->setProperty("preview_wav_b64", encodeStereoWavBase64(clip));
        segArr.add(juce::var(so));
    } else {
        const auto decomp = decomposeStereoGuitarPanning(stem48);
        multiDetected = decomp.multiGuitarDetected;
        for (const auto& tr : decomp.tracks) {
            saveStereoWavFile(tr.bestClip, sessionDir.getChildFile(juce::String(tr.role) + ".wav"));
            auto* so = new juce::DynamicObject();
            so->setProperty("id", juce::String(tr.role));
            so->setProperty("label", juce::String(tr.title) + " (" + juce::String(tr.stats.gainTag) + " @ " + juce::String(tr.windowStartSec, 1) + "s)");
            so->setProperty("role", juce::String(tr.role));
            so->setProperty("gain_tag", juce::String(tr.stats.gainTag));
            so->setProperty("window_start_s", std::round(tr.windowStartSec * 10.0) / 10.0);
            so->setProperty("duration_s", kEarTotSec);
            so->setProperty("energy_share", std::round(tr.energyShare * 1000.0) / 1000.0);
            so->setProperty("crest_db", std::round(tr.stats.crestDb * 10.0) / 10.0);
            so->setProperty("centroid_hz", std::round(tr.stats.centroidHz));
            so->setProperty("preview_wav_b64", encodeStereoWavBase64(tr.bestClip));
            segArr.add(juce::var(so));
        }
    }

    auto* out = new juce::DynamicObject();
    out->setProperty("ok", !segArr.isEmpty());
    out->setProperty("session_id", sessionId);
    out->setProperty("multi_guitar_detected", multiDetected);
    out->setProperty("segments", segArr);
    out->setProperty("provider", juce::String::fromUTF8(sepProvider.c_str()));
    out->setProperty("elapsed_s", std::round((nowSec() - t0) * 100.0) / 100.0);
    writeJsonFile(respFile, juce::var(out));
    return 0;
}

// ---------------------------------------------------------------------------
// MODE 2: Ear Match Init (ONNX ear_frontend + fx_encoder -> llama.dll batch.embd + GBNF!)
// ---------------------------------------------------------------------------
int runMatchInitMode(const juce::File& modelsDir, const juce::File& ortDir, const juce::File& llamaDir,
                     bool wantGpu, const juce::File& reqFile, const juce::File& respFile) {
    const double t0 = nowSec();
    const auto req = juce::JSON::parse(reqFile.loadFileAsString());
    auto* ro = req.getDynamicObject();
    if (!ro) {
        writeJsonFile(respFile, makeErrVar("Invalid match_init request JSON"));
        return 1;
    }

    const juce::File sessionDir(ro->getProperty("session_dir").toString());
    const juce::String sessionId = ro->getProperty("session_id").toString();
    const juce::String segId = ro->getProperty("segment_id").toString();
    const std::string instrument = ro->getProperty("instrument").toString().isNotEmpty()
                                       ? ro->getProperty("instrument").toString().toStdString()
                                       : std::string("electric guitar");
    const std::string gbnfGrammar = ro->getProperty("gbnf_grammar").toString().toStdString();

    sessionDir.createDirectory();
    StereoAudio target48;
    std::string err;

    const auto segWav = segId.isNotEmpty() ? sessionDir.getChildFile(segId + ".wav") : juce::File();
    if (segWav.existsAsFile()) {
        if (!loadAudioFileToStereo(segWav, target48, err)) {
            writeJsonFile(respFile, makeErrVar(err));
            return 1;
        }
        target48 = loudnessNormBodyStereo(ensureStereoLength(resampleStereo(target48, kEarSr), kEarTotSamples), kEarActSec, -18.0);
    } else {
        StereoAudio raw;
        const juce::String audioPath = ro->getProperty("audio_path").toString();
        const bool ok = audioPath.isNotEmpty()
                            ? loadAudioFileToStereo(juce::File(audioPath), raw, err, 60.0)
                            : decodeAudioBase64ToStereo(ro->getProperty("audio_b64").toString(),
                                                        ro->getProperty("filename").toString(), raw, err, 60.0);
        if (!ok) {
            writeJsonFile(respFile, makeErrVar(err));
            return 1;
        }
        const auto raw48 = resampleStereo(raw, kEarSr);
        const auto win = pickBestToneWindow(raw48, raw48);
        target48 = loudnessNormBodyStereo(win.clip, kEarActSec, -18.0);
    }
    saveStereoWavFile(target48, sessionDir.getChildFile("target.wav"));

    // 1. Compute 48 kHz Stereo Log-Mel (1, 2, 128, 360) & Acoustic Stats
    const auto mel = computeStereoLogMel(target48);
    const auto stats = computeAcousticStats(target48);

    // 2. Run ONNX ear_frontend_fp16 (47 x 1024) + frozen fx_encoder_v2_fp16 (256-d)
    //    Run on CPU (~0.5s total) so zero D3D12 shader compile overhead & zero DirectML VRAM before CUDA!
    std::vector<float> audEmb;
    std::vector<float> targetFxEmb;
    {
        OrtRuntime ort;
        if (!ort.init(ortDir, false, err)) {
            writeJsonFile(respFile, makeErrVar(err));
            return 1;
        }
        OrtSession* feSess = ort.createSession(modelsDir.getChildFile("ear_frontend_fp16.onnx"), false, err);
        if (!feSess) {
            writeJsonFile(respFile, makeErrVar(err));
            return 1;
        }
        std::vector<int64_t> feShape;
        const bool okFe = ort.runFloat(feSess, "mel", mel.data(), { 1, 2, kEarNMels, kEarMaxFrames },
                                       "aud_emb", audEmb, feShape, err);
        ort.api->ReleaseSession(feSess);
        if (!okFe || audEmb.size() != 47u * 1024u) {
            writeJsonFile(respFile, makeErrVar("ear_frontend ONNX failed: " + err));
            return 1;
        }

        OrtSession* fxSess = ort.createSession(modelsDir.getChildFile("fx_encoder_v2_fp16.onnx"), false, err);
        if (!fxSess) {
            writeJsonFile(respFile, makeErrVar(err));
            return 1;
        }
        std::vector<int64_t> fxShape;
        const bool okFx = ort.runFloat(fxSess, "mel", mel.data(), { 1, 2, kEarNMels, kEarMaxFrames },
                                       "emb", targetFxEmb, fxShape, err);
        ort.api->ReleaseSession(fxSess);
        if (!okFx || targetFxEmb.empty()) {
            writeJsonFile(respFile, makeErrVar("fx_encoder ONNX failed: " + err));
            return 1;
        }
    }

    // Persist target_meta.json for fast Live Refinement scoring
    {
        auto* meta = new juce::DynamicObject();
        meta->setProperty("session_id", sessionId);
        meta->setProperty("instrument", juce::String(instrument));
        meta->setProperty("crest_db", stats.crestDb);
        meta->setProperty("centroid_hz", stats.centroidHz);
        juce::Array<juce::var> embArr, ltasArr;
        for (float v : targetFxEmb) embArr.add(v);
        for (float v : stats.ltas32) ltasArr.add(v);
        meta->setProperty("fx_emb", embArr);
        meta->setProperty("ltas32", ltasArr);
        writeJsonFile(sessionDir.getChildFile("target_meta.json"), juce::var(meta));
    }

    // 3. Locate Ear GGUF (prefer Q8_0 -> Q6_K -> Q4_K_M -> any *.gguf)
    juce::File earGguf;
    for (const char* nm : {
             "pedalm_ear_0.6b_grpo_v1_q8_0.gguf",
             "pedalm_ear_0.6b_grpo_v1_q6_k.gguf",
             "pedalm_ear_0.6b_grpo_v1_q4_k_m.gguf",
         }) {
        auto c = modelsDir.getChildFile(nm);
        if (c.existsAsFile()) { earGguf = c; break; }
    }
    if (!earGguf.existsAsFile()) {
        auto found = modelsDir.findChildFiles(juce::File::findFiles, false, "*.gguf");
        if (!found.isEmpty()) earGguf = found[0];
    }
    if (!earGguf.existsAsFile()) {
        writeJsonFile(respFile, makeErrVar("Missing PedaLM-Ear GGUF in " + modelsDir.getFullPathName().toStdString()));
        return 1;
    }

    // 4. Load llama.dll & run multimodal prefix -> 47 audio embds -> suffix -> GBNF greedy decode!
    LlamaDynApi ll;
    if (!ll.load(llamaDir, err)) {
        writeJsonFile(respFile, makeErrVar(err));
        return 1;
    }

    llama_model_params mparams = ll.llama_model_default_params();
    mparams.n_gpu_layers = wantGpu ? 99 : 0;
    llama_model* model = ll.llama_model_load_from_file(earGguf.getFullPathName().toRawUTF8(), mparams);
    if (!model && wantGpu) {
        // Automatic clean CPU fallback if GPU lacks VRAM or CUDA driver
        mparams.n_gpu_layers = 0;
        model = ll.llama_model_load_from_file(earGguf.getFullPathName().toRawUTF8(), mparams);
    }
    if (!model) {
        writeJsonFile(respFile, makeErrVar("Failed to load Ear GGUF: " + earGguf.getFileName().toStdString()));
        return 1;
    }

    llama_context_params cparams = ll.llama_context_default_params();
    cparams.n_ctx = 1024;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    cparams.n_threads = std::clamp(juce::SystemStats::getNumPhysicalCpus(), 2, 8);
    cparams.n_threads_batch = cparams.n_threads;

    const llama_vocab* vocab = ll.llama_model_get_vocab(model);
    const int32_t nEmbd = ll.llama_model_n_embd(model);
    if (nEmbd != 1024) {
        ll.llama_model_free(model);
        writeJsonFile(respFile, makeErrVar("Unexpected Ear LLM hidden dim: " + std::to_string(nEmbd)));
        return 1;
    }

    auto tokenizeStr = [&](const std::string& text) -> std::vector<llama_token> {
        std::vector<llama_token> toks(text.size() + 16);
        int32_t n = ll.llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                      toks.data(), static_cast<int32_t>(toks.size()), false, true);
        if (n < 0) {
            toks.resize(static_cast<size_t>(-n));
            n = ll.llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                                  toks.data(), static_cast<int32_t>(toks.size()), false, true);
        }
        toks.resize(std::max(0, n));
        return toks;
    };

    const std::string sysPrompt =
        "You are PedaLM-Ear, a neural guitar and bass audio-to-rig tone-matching assistant. "
        "Given target audio representations and the instrument type, diagnose the acoustic timbre "
        "(gain, EQ balance, space, stereo width, signal chain slots) in <think>...</think> and "
        "output the matching canonical 140-device LV2/AIDA-X SP-DSL pedalboard chain in ```dsl ... ```.";
    const std::string prefixStr = "<|im_start|>system\n" + sysPrompt + "<|im_end|>\n<|im_start|>user\n<|audio_start|>";
    const std::string suffixStr =
        "<|audio_end|>\nInstrument: " + instrument + "\n"
        "Match the target tone into a canonical LV2/AIDA-X SP-DSL pedalboard chain."
        "<|im_end|>\n<|im_start|>assistant\n";

    const auto prefToks = tokenizeStr(prefixStr);
    const auto sufToks = tokenizeStr(suffixStr);

    auto runDecodePass = [&](bool useGrammar) -> std::string {
        llama_context* ctx = ll.llama_init_from_model(model, cparams);
        if (!ctx) return {};
        int32_t curPos = 0;

        auto decodeTokenSlice = [&](const std::vector<llama_token>& toks, bool lastLogits) -> bool {
            if (toks.empty()) return true;
            llama_batch b = ll.llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
            b.n_tokens = static_cast<int32_t>(toks.size());
            for (int32_t i = 0; i < b.n_tokens; ++i) {
                b.token[i] = toks[static_cast<size_t>(i)];
                b.pos[i] = curPos++;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = (lastLogits && i == b.n_tokens - 1) ? 1 : 0;
            }
            const int32_t rc = ll.llama_decode(ctx, b);
            ll.llama_batch_free(b);
            return rc == 0;
        };

        auto decodeAudioEmbd = [&](const std::vector<float>& emb, int32_t nAudioToks) -> bool {
            llama_batch b = ll.llama_batch_init(nAudioToks, nEmbd, 1);
            b.n_tokens = nAudioToks;
            std::memcpy(b.embd, emb.data(), static_cast<size_t>(nAudioToks) * static_cast<size_t>(nEmbd) * sizeof(float));
            for (int32_t i = 0; i < nAudioToks; ++i) {
                b.pos[i] = curPos++;
                b.n_seq_id[i] = 1;
                b.seq_id[i][0] = 0;
                b.logits[i] = 0;
            }
            const int32_t rc = ll.llama_decode(ctx, b);
            ll.llama_batch_free(b);
            return rc == 0;
        };

        const bool decOk = decodeTokenSlice(prefToks, false)
                        && decodeAudioEmbd(audEmb, 47)
                        && decodeTokenSlice(sufToks, true);
        if (!decOk) {
            ll.llama_free(ctx);
            return {};
        }

        llama_sampler* smpl = ll.llama_sampler_chain_init(ll.llama_sampler_chain_default_params());
        if (useGrammar && !gbnfGrammar.empty() && ll.llama_sampler_init_grammar) {
            if (auto* g = ll.llama_sampler_init_grammar(vocab, gbnfGrammar.c_str(), "root"))
                ll.llama_sampler_chain_add(smpl, g);
        }
        ll.llama_sampler_chain_add(smpl, ll.llama_sampler_init_greedy());

        std::string gen;
        gen.reserve(1024);
        constexpr int kMaxNewTokens = 448;
        llama_batch stepBatch = ll.llama_batch_init(1, 0, 1);
        for (int step = 0; step < kMaxNewTokens; ++step) {
            const llama_token tok = ll.llama_sampler_sample(smpl, ctx, -1);
            if (ll.llama_vocab_is_eog(vocab, tok))
                break;
            char piece[256];
            const int32_t nch = ll.llama_token_to_piece(vocab, tok, piece, sizeof(piece), 0, false);
            if (nch > 0)
                gen.append(piece, static_cast<size_t>(nch));
            if (gen.size() > 2600)
                break;
            stepBatch.n_tokens = 1;
            stepBatch.token[0] = tok;
            stepBatch.pos[0] = curPos++;
            stepBatch.n_seq_id[0] = 1;
            stepBatch.seq_id[0][0] = 0;
            stepBatch.logits[0] = 1;
            if (ll.llama_decode(ctx, stepBatch) != 0)
                break;
        }
        ll.llama_batch_free(stepBatch);
        ll.llama_sampler_free(smpl);
        ll.llama_free(ctx);
        return gen;
    };

    // Fast path: GRPO model has ~100% valid SP-DSL -> decode in ~3s without 151K-vocab GBNF compile overhead;
    // automatically retry with full GBNF grammar ONLY if parsing fails!
    std::string generated = runDecodePass(false);
    auto parsedCheck = pedalm::engine::extractBoardFromText(generated, false);
    if (!parsedCheck.ok && !gbnfGrammar.empty()) {
        generated = runDecodePass(true);
    }

    ll.llama_model_free(model);
    ll.llama_backend_free();

    const std::string think = pedalm::engine::extractThinkText(generated);
    const std::string dsl = pedalm::engine::extractSpDslCode(generated);

    auto* out = new juce::DynamicObject();
    out->setProperty("ok", !dsl.empty());
    out->setProperty("session_id", sessionId);
    out->setProperty("model_tag", "PedaLM-Ear-0.6B-GRPO (Native Offline)");
    out->setProperty("think", juce::String::fromUTF8(think.c_str()));
    out->setProperty("dsl", juce::String::fromUTF8(dsl.c_str()));
    out->setProperty("raw_text", juce::String::fromUTF8(generated.c_str()));
    out->setProperty("target_crest_db", std::round(stats.crestDb * 10.0) / 10.0);
    out->setProperty("target_centroid_hz", std::round(stats.centroidHz));
    out->setProperty("latency_ms", std::round((nowSec() - t0) * 1000.0));
    if (dsl.empty())
        out->setProperty("error", "Ear model returned empty SP-DSL");
    writeJsonFile(respFile, juce::var(out));
    return 0;
}

// ---------------------------------------------------------------------------
// MODE 3: Lightweight Persistent Batched FX-Encoder Scoring Daemon (Live Refine)
// Holds ONLY 28.6 MB fx_encoder_v2_fp16.onnx (zero LLM VRAM!).
// ---------------------------------------------------------------------------
int runScoreServerMode(const juce::File& modelsDir, const juce::File& ortDir, bool wantGpu) {
    OrtRuntime ort;
    std::string err;
    if (!ort.init(ortDir, wantGpu, err)) {
        std::cout << juce::JSON::toString(makeErrVar(err), true) << std::endl;
        return 1;
    }
    OrtSession* fxSess = ort.createSession(modelsDir.getChildFile("fx_encoder_v2_fp16.onnx"), wantGpu, err);
    if (!fxSess) {
        std::cout << juce::JSON::toString(makeErrVar(err), true) << std::endl;
        return 1;
    }

    std::cout << "{\"ready\":true,\"ok\":true}" << std::endl;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const auto req = juce::JSON::parse(juce::String::fromUTF8(line.c_str()));
        auto* ro = req.getDynamicObject();
        if (!ro) {
            std::cout << juce::JSON::toString(makeErrVar("Bad JSON line"), true) << std::endl;
            continue;
        }
        const auto cmd = ro->getProperty("cmd").toString();
        if (cmd == "quit")
            break;

        const juce::File sessionDir(ro->getProperty("session_dir").toString());
        const auto metaFile = sessionDir.getChildFile("target_meta.json");
        if (!metaFile.existsAsFile()) {
            std::cout << juce::JSON::toString(makeErrVar("Missing target_meta.json"), true) << std::endl;
            continue;
        }
        const auto metaVar = juce::JSON::parse(metaFile.loadFileAsString());
        auto* mo = metaVar.getDynamicObject();
        if (!mo) {
            std::cout << juce::JSON::toString(makeErrVar("Corrupt target_meta.json"), true) << std::endl;
            continue;
        }

        std::vector<float> targetEmb;
        if (auto* ea = mo->getProperty("fx_emb").getArray()) {
            targetEmb.reserve(static_cast<size_t>(ea->size()));
            for (const auto& v : *ea) targetEmb.push_back(static_cast<float>(v));
        }
        AcousticStats targetStats;
        targetStats.crestDb = static_cast<float>(mo->getProperty("crest_db"));
        if (auto* la = mo->getProperty("ltas32").getArray()) {
            for (int i = 0; i < std::min(32, la->size()); ++i)
                targetStats.ltas32[static_cast<size_t>(i)] = static_cast<float>((*la)[i]);
        }

        std::vector<StereoAudio> clips;
        if (auto* paths = ro->getProperty("wav_paths").getArray()) {
            for (const auto& pv : *paths) {
                StereoAudio a;
                std::string lerr;
                if (loadAudioFileToStereo(juce::File(pv.toString()), a, lerr))
                    clips.push_back(std::move(a));
                else
                    clips.push_back(StereoAudio{});
            }
        } else if (auto* b64s = ro->getProperty("wavs_b64").getArray()) {
            for (const auto& bv : *b64s) {
                StereoAudio a;
                std::string lerr;
                if (decodeAudioBase64ToStereo(bv.toString(), "clip.wav", a, lerr))
                    clips.push_back(std::move(a));
                else
                    clips.push_back(StereoAudio{});
            }
        }

        const int B = static_cast<int>(clips.size());
        if (B == 0) {
            auto* out = new juce::DynamicObject();
            out->setProperty("ok", true);
            out->setProperty("scores", juce::Array<juce::var>());
            std::cout << juce::JSON::toString(juce::var(out), true) << std::endl;
            continue;
        }

        const size_t melStride = static_cast<size_t>(2 * kEarNMels * kEarMaxFrames);
        std::vector<float> batchMel(static_cast<size_t>(B) * melStride, 0.0f);
        std::vector<AcousticStats> clipStats(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            if (!clips[static_cast<size_t>(b)].empty()) {
                auto m = computeStereoLogMel(clips[static_cast<size_t>(b)]);
                std::memcpy(&batchMel[static_cast<size_t>(b) * melStride], m.data(), melStride * sizeof(float));
                clipStats[static_cast<size_t>(b)] = computeAcousticStats(clips[static_cast<size_t>(b)]);
            }
        }

        std::vector<float> batchEmb;
        std::vector<int64_t> embShape;
        if (!ort.runFloat(fxSess, "mel", batchMel.data(), { B, 2, kEarNMels, kEarMaxFrames },
                          "emb", batchEmb, embShape, err)) {
            std::cout << juce::JSON::toString(makeErrVar("fx_encoder batch failed: " + err), true) << std::endl;
            continue;
        }

        const int embDim = (embShape.size() >= 2) ? static_cast<int>(embShape[1]) : 256;
        juce::Array<juce::var> scoresArr;
        for (int b = 0; b < B; ++b) {
            std::vector<float> ce(batchEmb.begin() + static_cast<ptrdiff_t>(b * embDim),
                                  batchEmb.begin() + static_cast<ptrdiff_t>((b + 1) * embDim));
            const auto sc = computeCompositeSimilarity(ce, targetEmb, clipStats[static_cast<size_t>(b)], targetStats);
            auto* so = new juce::DynamicObject();
            so->setProperty("sim", std::round(sc.sim * 10000.0) / 10000.0);
            so->setProperty("fx_cos", std::round(sc.fxCos * 10000.0) / 10000.0);
            so->setProperty("ltas_mae_db", std::round(sc.ltasMaeDb * 100.0) / 100.0);
            so->setProperty("crest_err_db", std::round(sc.crestErrDb * 100.0) / 100.0);
            scoresArr.add(juce::var(so));
        }

        auto* out = new juce::DynamicObject();
        out->setProperty("ok", true);
        out->setProperty("scores", scoresArr);
        std::cout << juce::JSON::toString(juce::var(out), true) << std::endl;
    }

    ort.api->ReleaseSession(fxSess);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
#endif

    std::string mode;
    juce::File modelsDir, ortDir, llamaDir, reqFile, respFile;
    bool wantGpu = true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto nextArg = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (arg == "--mode") mode = nextArg();
        else if (arg == "--models") modelsDir = juce::File(juce::String::fromUTF8(nextArg().c_str()));
        else if (arg == "--ort-dir") ortDir = juce::File(juce::String::fromUTF8(nextArg().c_str()));
        else if (arg == "--llama-dir") llamaDir = juce::File(juce::String::fromUTF8(nextArg().c_str()));
        else if (arg == "--req") reqFile = juce::File(juce::String::fromUTF8(nextArg().c_str()));
        else if (arg == "--resp") respFile = juce::File(juce::String::fromUTF8(nextArg().c_str()));
        else if (arg == "--device") wantGpu = (nextArg() != "cpu");
    }

    const auto exeDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
    if (!ortDir.isDirectory()) ortDir = exeDir.getChildFile("local_assets/onnxruntime");
    if (!ortDir.isDirectory()) ortDir = exeDir;
    if (!modelsDir.isDirectory()) modelsDir = exeDir.getChildFile("local_assets/ear_models");
    if (!llamaDir.isDirectory()) llamaDir = exeDir.getChildFile("local_assets/llama_cpp");

    if (mode == "separate")
        return runSeparateMode(modelsDir, ortDir, wantGpu, reqFile, respFile);
    if (mode == "match_init")
        return runMatchInitMode(modelsDir, ortDir, llamaDir, wantGpu, reqFile, respFile);
    if (mode == "score_server")
        return runScoreServerMode(modelsDir, ortDir, wantGpu);

    std::cerr << "Usage: PedaLMEarWorker --mode <separate|match_init|score_server> ..." << std::endl;
    return 2;
}
