#pragma once

#include <juce_core/juce_core.h>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace pedalm::engine {

struct SpDslParseResult {
    bool ok = false;
    juce::var board; // { topology, input, output, nodes, edges, blocks, sp_tree }
    std::string error;
};

/** Parse SP-DSL text (serial lines, `->` inline chains, `split:` / `A(w,pan):`, `dry`/`thru`) into SP-Tree + DAG. */
SpDslParseResult parseSpDsl(const std::string& code, int maxFxNodes = 10);

/** Extract ```dsl ... ``` fenced code (or bare lines after </think>) from model output. */
std::string extractSpDslCode(const std::string& text);

/** Extract `<think>...</think>` reasoning text from model output. */
std::string extractThinkText(const std::string& text);

/** Unified extractor: SP-DSL primary, optional JSON fallback. */
SpDslParseResult extractBoardFromText(const std::string& text, bool allowJsonFallback = false);

/** Compile a Prefix-Trie GBNF grammar for llama.cpp covering the exact active plugin & parameter pool. */
std::string buildSpDslGbnf(const std::map<std::string, std::vector<std::string>>& pluginParams);

/** Real-time Trie deadlock / infinite-loop watchdog. Returns `{isError, reason}`. */
std::pair<bool, std::string> detectTrieLoopOrStall(const std::string& buf, size_t maxThinkChars = 2400);

} // namespace pedalm::engine
