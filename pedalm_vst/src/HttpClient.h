#pragma once
#include "NativeEngineClient.h"
#include <juce_core/juce_core.h>

namespace pedalm {

struct HttpJsonResult {
    bool ok = false;
    int statusCode = 0;
    juce::var json;
    juce::String error;
    juce::String rawBody;
};

namespace detail {

inline bool extractNativeApiPath(const juce::String& urlStr, juce::String& apiPathOut) {
    if (urlStr.startsWithIgnoreCase("native://")) {
        const auto afterScheme = urlStr.substring(9);
        const int slash = afterScheme.indexOfChar('/');
        apiPathOut = (slash >= 0) ? afterScheme.substring(slash) : juce::String("/");
        return true;
    }
    if (urlStr.startsWithIgnoreCase("http://127.0.0.1:18765")) {
        apiPathOut = urlStr.substring(22);
        if (apiPathOut.isEmpty()) apiPathOut = "/";
        return true;
    }
    return false;
}

inline HttpJsonResult toHttpResult(const NativeCallResult& n) {
    HttpJsonResult r;
    r.ok = n.ok;
    r.statusCode = n.statusCode;
    r.json = n.json;
    r.error = n.error;
    r.rawBody = n.rawBody;
    return r;
}

} // namespace detail

inline HttpJsonResult httpGetJson(const juce::String& urlStr, int timeoutMs = 4000) {
    juce::String apiPath;
    if (detail::extractNativeApiPath(urlStr, apiPath))
        return detail::toHttpResult(NativeEngineClient::get().callJson("GET", apiPath));

    HttpJsonResult res;
    juce::URL url(urlStr);
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inAddress)
                       .withConnectionTimeoutMs(timeoutMs)
                       .withStatusCode(&statusCode)
                       .withExtraHeaders("Accept: application/json\r\n");
    if (auto stream = url.createInputStream(options)) {
        res.statusCode = statusCode;
        res.rawBody = stream->readEntireStreamAsString();
        auto parsed = juce::JSON::parse(res.rawBody);
        if (!parsed.isVoid()) {
            res.json = parsed;
            res.ok = (statusCode >= 200 && statusCode < 300);
        } else {
            res.error = "Invalid JSON response";
        }
    } else {
        res.error = "Cannot connect to " + urlStr;
    }
    return res;
}

inline HttpJsonResult httpPostJson(const juce::String& urlStr, const juce::var& payload, int timeoutMs = 60000) {
    juce::String apiPath;
    if (detail::extractNativeApiPath(urlStr, apiPath))
        return detail::toHttpResult(NativeEngineClient::get().callJson("POST", apiPath, payload));

    HttpJsonResult res;
    const juce::String body = juce::JSON::toString(payload, true);
    juce::URL url = juce::URL(urlStr).withPOSTData(body);
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
                       .withHttpRequestCmd("POST")
                       .withConnectionTimeoutMs(timeoutMs)
                       .withStatusCode(&statusCode)
                       .withExtraHeaders("Content-Type: application/json\r\nAccept: application/json\r\n");
    if (auto stream = url.createInputStream(options)) {
        res.statusCode = statusCode;
        res.rawBody = stream->readEntireStreamAsString();
        auto parsed = juce::JSON::parse(res.rawBody);
        if (!parsed.isVoid()) {
            res.json = parsed;
            res.ok = (statusCode >= 200 && statusCode < 300);
        } else {
            res.error = "Invalid JSON response (" + juce::String(statusCode) + "): " + res.rawBody.substring(0, 200);
        }
    } else {
        res.error = "HTTP POST failed to " + urlStr;
    }
    return res;
}

inline HttpJsonResult httpDeleteJson(const juce::String& urlStr, int timeoutMs = 10000) {
    juce::String apiPath;
    if (detail::extractNativeApiPath(urlStr, apiPath))
        return detail::toHttpResult(NativeEngineClient::get().callJson("DELETE", apiPath));

    HttpJsonResult res;
    juce::URL url(urlStr);
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inAddress)
                       .withHttpRequestCmd("DELETE")
                       .withConnectionTimeoutMs(timeoutMs)
                       .withStatusCode(&statusCode)
                       .withExtraHeaders("Accept: application/json\r\n");
    if (auto stream = url.createInputStream(options)) {
        res.statusCode = statusCode;
        res.rawBody = stream->readEntireStreamAsString();
        auto parsed = juce::JSON::parse(res.rawBody);
        if (!parsed.isVoid()) {
            res.json = parsed;
            res.ok = (statusCode >= 200 && statusCode < 300);
        } else {
            res.error = "Invalid JSON response (" + juce::String(statusCode) + ")";
        }
    } else {
        res.error = "HTTP DELETE failed to " + urlStr;
    }
    return res;
}

template <typename LineCallback>
inline bool httpPostStreamLines(const juce::String& urlStr,
                                const juce::var& payload,
                                LineCallback&& onLine,
                                int timeoutMs = 120000) {
    juce::String apiPath;
    if (detail::extractNativeApiPath(urlStr, apiPath))
        return NativeEngineClient::get().streamLines(apiPath, payload, onLine);

    const juce::String body = juce::JSON::toString(payload, true);
    juce::URL url = juce::URL(urlStr).withPOSTData(body);
    int statusCode = 0;
    auto options = juce::URL::InputStreamOptions(juce::URL::ParameterHandling::inPostData)
                       .withHttpRequestCmd("POST")
                       .withConnectionTimeoutMs(timeoutMs)
                       .withStatusCode(&statusCode)
                       .withExtraHeaders("Content-Type: application/json\r\nAccept: application/x-ndjson\r\n");
    if (auto stream = url.createInputStream(options)) {
        if (statusCode < 200 || statusCode >= 300)
            return false;
        juce::MemoryBlock lineBuf;
        char ch = 0;
        while (!stream->isExhausted()) {
            if (stream->read(&ch, 1) != 1)
                break;
            if (ch == '\n') {
                if (lineBuf.getSize() > 0) {
                    const auto lineStr = juce::String::fromUTF8(static_cast<const char*>(lineBuf.getData()),
                                                                static_cast<int>(lineBuf.getSize())).trim();
                    lineBuf.reset();
                    if (lineStr.isNotEmpty() && !onLine(lineStr))
                        break;
                }
            } else if (ch != '\r') {
                lineBuf.append(&ch, 1);
            }
        }
        if (lineBuf.getSize() > 0) {
            const auto lineStr = juce::String::fromUTF8(static_cast<const char*>(lineBuf.getData()),
                                                        static_cast<int>(lineBuf.getSize())).trim();
            if (lineStr.isNotEmpty())
                onLine(lineStr);
        }
        return true;
    }
    return false;
}

} // namespace pedalm
