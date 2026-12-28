#include "SpDsl.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace pedalm::engine {
namespace {

std::string trimStr(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::string rtrimStr(const std::string& s) {
    size_t b = s.size();
    while (b > 0 && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(0, b);
}

std::string toLowerAscii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string stripComment(const std::string& line) {
    const auto pos = line.find('#');
    return rtrimStr(pos == std::string::npos ? line : line.substr(0, pos));
}

bool parseNumber(const std::string& raw, double& outVal) {
    std::string s = trimStr(raw);
    // Strip optional trailing unit suffix (Hz, dB, ms, s, %)
    std::string low = toLowerAscii(s);
    auto stripSuffix = [&](const char* suf) {
        const size_t n = std::strlen(suf);
        if (low.size() > n && low.compare(low.size() - n, n, suf) == 0) {
            s = trimStr(s.substr(0, s.size() - n));
            low = toLowerAscii(s);
            return true;
        }
        return false;
    };
    if (!stripSuffix("hz") && !stripSuffix("db") && !stripSuffix("ms")) {
        if (!stripSuffix("s")) stripSuffix("%");
    }
    if (s.empty()) return false;
    char* endPtr = nullptr;
    const double v = std::strtod(s.c_str(), &endPtr);
    if (endPtr == s.c_str() || *endPtr != '\0' || !std::isfinite(v))
        return false;
    outVal = v;
    return true;
}

bool parseKvArgs(const std::string& argStr, std::vector<std::pair<std::string, double>>& out, std::string& err) {
    out.clear();
    const std::string s = trimStr(argStr);
    if (s.empty()) return true;

    size_t start = 0;
    while (start <= s.size()) {
        size_t comma = s.find(',', start);
        std::string part = trimStr(comma == std::string::npos ? s.substr(start) : s.substr(start, comma - start));
        if (!part.empty()) {
            const size_t eq = part.find('=');
            if (eq == std::string::npos) {
                err = "missing_equals:" + part;
                return false;
            }
            const std::string k = trimStr(part.substr(0, eq));
            const std::string v = trimStr(part.substr(eq + 1));
            if (k.empty()) {
                err = "empty_param_name:" + part;
                return false;
            }
            double fv = 0.0;
            if (!parseNumber(v, fv)) {
                err = "non_numeric_param:" + k + "=" + v;
                return false;
            }
            // Overwrite if duplicate key
            bool found = false;
            for (auto& kv : out) {
                if (kv.first == k) { kv.second = fv; found = true; break; }
            }
            if (!found) out.emplace_back(k, fv);
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return true;
}

juce::var makeParamsObj(const std::vector<std::pair<std::string, double>>& kvs) {
    auto* obj = new juce::DynamicObject();
    for (const auto& [k, v] : kvs)
        obj->setProperty(juce::Identifier(juce::String::fromUTF8(k.c_str())), v);
    return juce::var(obj);
}

bool parseFxAtom(const std::string& atom, juce::var& outNode, std::string& err) {
    const std::string s = trimStr(atom);
    const std::string low = toLowerAscii(s);
    if (low == "dry" || low == "thru" || low == "bypass" || low == "pass") {
        auto* o = new juce::DynamicObject();
        o->setProperty("type", "dry");
        outNode = juce::var(o);
        return true;
    }
    // Match `name(args)` where args has no parens (allows plugin names containing parens before last `(...)`)
    if (s.size() < 3 || s.back() != ')') {
        err = "invalid_call_syntax:" + s.substr(0, 60);
        return false;
    }
    const size_t lp = s.rfind('(');
    if (lp == std::string::npos || lp == 0) {
        err = "invalid_call_syntax:" + s.substr(0, 60);
        return false;
    }
    std::string name = trimStr(s.substr(0, lp));
    const std::string args = s.substr(lp + 1, s.size() - lp - 2);
    if (name.size() >= 2 && ((name.front() == '"' && name.back() == '"') || (name.front() == '\'' && name.back() == '\''))) {
        name = trimStr(name.substr(1, name.size() - 2));
    }
    const std::string nameLow = toLowerAscii(name);
    if (name.empty() || nameLow == "def" || nameLow == "return" || nameLow == "fx" || nameLow == "mix" || nameLow == "pedalboard") {
        err = "reserved_or_empty_name:" + name;
        return false;
    }
    std::vector<std::pair<std::string, double>> kvs;
    if (!parseKvArgs(args, kvs, err))
        return false;

    auto* o = new juce::DynamicObject();
    o->setProperty("type", "fx");
    o->setProperty("plugin", juce::String::fromUTF8(name.c_str()));
    o->setProperty("params", makeParamsObj(kvs));
    outNode = juce::var(o);
    return true;
}

bool parseInlineChain(const std::string& expr, juce::Array<juce::var>& outItems, std::string& err) {
    outItems.clear();
    size_t start = 0;
    while (start <= expr.size()) {
        size_t arrow = expr.find("->", start);
        std::string part = trimStr(arrow == std::string::npos ? expr.substr(start) : expr.substr(start, arrow - start));
        if (!part.empty()) {
            juce::var node;
            if (!parseFxAtom(part, node, err))
                return false;
            if (node.getDynamicObject()->getProperty("type").toString() != "dry")
                outItems.add(node);
        }
        if (arrow == std::string::npos) break;
        start = arrow + 2;
    }
    return true;
}

bool matchSplitHeader(const std::string& txt, std::string& argsOut) {
    static const std::regex kSplitRe(R"(^split(?:\(([^()]*)\))?\s*:$)", std::regex::icase);
    std::smatch m;
    if (std::regex_match(txt, m, kSplitRe)) {
        argsOut = m[1].matched ? m[1].str() : std::string();
        return true;
    }
    return false;
}

bool matchBranchHeader(const std::string& txt, std::string& labelOut, std::string& argsOut, std::string& restOut) {
    static const std::regex kBranchRe(R"(^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^()]*)\))?\s*:\s*(.*)$)");
    std::smatch m;
    if (std::regex_match(txt, m, kBranchRe)) {
        labelOut = m[1].str();
        argsOut = m[2].matched ? m[2].str() : std::string();
        restOut = trimStr(m[3].str());
        return true;
    }
    return false;
}

bool parseBlock(const std::vector<std::pair<int, std::string>>& lines,
                size_t& pos,
                int baseIndent,
                juce::Array<juce::var>& outItems,
                std::string& err) {
    outItems.clear();
    const size_t n = lines.size();
    while (pos < n) {
        const int ind = lines[pos].first;
        const std::string& txt = lines[pos].second;
        if (ind < baseIndent) break;
        if (ind > baseIndent) {
            err = "unexpected_indent:" + txt.substr(0, 40);
            return false;
        }
        std::string splitArgsStr;
        if (matchSplitHeader(txt, splitArgsStr)) {
            std::vector<std::pair<std::string, double>> sArgs;
            if (!parseKvArgs(splitArgsStr, sArgs, err)) return false;
            ++pos;
            if (pos >= n || lines[pos].first <= baseIndent) {
                err = "empty_split_block";
                return false;
            }
            const int brIndent = lines[pos].first;
            juce::Array<juce::var> branches;
            while (pos < n && lines[pos].first == brIndent) {
                std::string bLabel, bArgsStr, bRest;
                if (!matchBranchHeader(lines[pos].second, bLabel, bArgsStr, bRest)) {
                    err = "invalid_branch_header:" + lines[pos].second.substr(0, 40);
                    return false;
                }
                std::vector<std::pair<std::string, double>> bArgs;
                if (!parseKvArgs(bArgsStr, bArgs, err)) return false;
                ++pos;
                juce::Array<juce::var> subItems;
                if (!bRest.empty()) {
                    if (!parseInlineChain(bRest, subItems, err)) return false;
                } else if (pos < n && lines[pos].first > brIndent) {
                    if (!parseBlock(lines, pos, lines[pos].first, subItems, err)) return false;
                }
                auto* brObj = new juce::DynamicObject();
                brObj->setProperty("name", juce::String::fromUTF8(bLabel.c_str()));
                bool hasW = false;
                double wVal = 0.0;
                double panVal = 0.0;
                for (const auto& [k, v] : bArgs) {
                    if (k == "w" || k == "weight") { hasW = true; wVal = v; }
                    else if (k == "pan") { panVal = v; }
                }
                if (hasW) brObj->setProperty("w", wVal);
                brObj->setProperty("pan", panVal);
                brObj->setProperty("items", subItems);
                branches.add(juce::var(brObj));
            }
            if (branches.size() < 2) {
                err = "split_requires_at_least_2_branches";
                return false;
            }
            auto* spObj = new juce::DynamicObject();
            spObj->setProperty("type", "split");
            for (const auto& [k, v] : sArgs) {
                if (k == "crossover") spObj->setProperty("crossover", v);
            }
            spObj->setProperty("branches", branches);
            outItems.add(juce::var(spObj));
        } else {
            juce::Array<juce::var> subItems;
            if (!parseInlineChain(txt, subItems, err)) return false;
            for (const auto& it : subItems) outItems.add(it);
            ++pos;
        }
    }
    return true;
}

SpDslParseResult spTreeToDag(const juce::var& treeVar, int maxFxNodes) {
    SpDslParseResult res;
    juce::Array<juce::var> nodes;
    juce::Array<juce::var> edges;
    juce::Array<juce::var> blocks;
    bool isParallel = false;
    int fxCnt = 0;
    int mixCnt = 0;

    std::function<bool(const juce::Array<juce::var>&, const std::string&, std::string&, std::string&)> emitSeq;
    emitSeq = [&](const juce::Array<juce::var>& items, const std::string& curIn, std::string& curOut, std::string& err) -> bool {
        std::string cur = curIn;
        for (const auto& itVar : items) {
            auto* it = itVar.getDynamicObject();
            if (!it) continue;
            const auto typeStr = it->getProperty("type").toString();
            if (typeStr == "fx") {
                ++fxCnt;
                if (fxCnt > maxFxNodes) {
                    err = "too_many_fx_nodes";
                    return false;
                }
                const std::string nid = "n" + std::to_string(fxCnt);
                auto* nObj = new juce::DynamicObject();
                nObj->setProperty("id", juce::String(nid));
                nObj->setProperty("kind", "fx");
                nObj->setProperty("plugin", it->getProperty("plugin"));
                nObj->setProperty("params", it->getProperty("params").clone());
                nodes.add(juce::var(nObj));

                juce::Array<juce::var> edge;
                edge.add(juce::String(cur));
                edge.add(juce::String(nid));
                edges.add(edge);

                auto* bObj = new juce::DynamicObject();
                bObj->setProperty("slot", fxCnt);
                bObj->setProperty("plugin", it->getProperty("plugin"));
                bObj->setProperty("params", it->getProperty("params").clone());
                blocks.add(juce::var(bObj));

                cur = nid;
            } else if (typeStr == "split") {
                isParallel = true;
                auto* brArr = it->getProperty("branches").getArray();
                if (!brArr || brArr->isEmpty()) continue;
                std::vector<std::string> brOuts;
                juce::Array<juce::var> weights;
                juce::Array<juce::var> pans;
                for (const auto& brVar : *brArr) {
                    auto* br = brVar.getDynamicObject();
                    if (!br) continue;
                    std::string bout;
                    auto* brItems = br->getProperty("items").getArray();
                    juce::Array<juce::var> emptyArr;
                    if (!emitSeq(brItems ? *brItems : emptyArr, cur, bout, err))
                        return false;
                    brOuts.push_back(bout);
                    double w = br->hasProperty("w") ? static_cast<double>(br->getProperty("w"))
                                                    : (1.0 / static_cast<double>(brArr->size()));
                    double p = br->hasProperty("pan") ? static_cast<double>(br->getProperty("pan")) : 0.0;
                    weights.add(w);
                    pans.add(p);
                }
                ++mixCnt;
                const std::string mid = "mix_" + std::to_string(mixCnt);
                auto* mObj = new juce::DynamicObject();
                mObj->setProperty("id", juce::String(mid));
                mObj->setProperty("kind", "mix");
                mObj->setProperty("weights", weights);
                mObj->setProperty("pans", pans);
                nodes.add(juce::var(mObj));
                for (const auto& bo : brOuts) {
                    juce::Array<juce::var> edge;
                    edge.add(juce::String(bo));
                    edge.add(juce::String(mid));
                    edges.add(edge);
                }
                cur = mid;
            }
        }
        curOut = cur;
        return true;
    };

    std::string outId, err;
    auto* topItems = treeVar.getDynamicObject()->getProperty("items").getArray();
    juce::Array<juce::var> emptyArr;
    if (!emitSeq(topItems ? *topItems : emptyArr, "in", outId, err)) {
        res.error = err;
        return res;
    }
    if (blocks.isEmpty()) {
        res.error = "empty_board";
        return res;
    }

    auto* board = new juce::DynamicObject();
    board->setProperty("topology", isParallel ? "sp_tree" : "serial");
    board->setProperty("input", "in");
    board->setProperty("output", juce::String(outId));
    board->setProperty("nodes", nodes);
    board->setProperty("edges", edges);
    board->setProperty("blocks", blocks);
    board->setProperty("sp_tree", treeVar);
    res.ok = true;
    res.board = juce::var(board);
    res.error = "ok";
    return res;
}

std::string gbnfEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        switch (c) {
            case '\\': out += "\\\\"; break;
            case '"':  out += "\\\""; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

} // namespace

SpDslParseResult parseSpDsl(const std::string& code, int maxFxNodes) {
    SpDslParseResult res;
    std::vector<std::pair<int, std::string>> rawLines;
    std::istringstream iss(code);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string exp;
        exp.reserve(line.size());
        for (char c : line) {
            if (c == '\t') exp += "  ";
            else exp.push_back(c);
        }
        std::string s = stripComment(exp);
        std::string trimmed = trimStr(s);
        if (trimmed.empty()) continue;
        int indent = 0;
        while (indent < static_cast<int>(exp.size()) && exp[static_cast<size_t>(indent)] == ' ')
            ++indent;
        rawLines.emplace_back(indent, trimmed);
    }

    if (rawLines.empty()) {
        res.error = "empty_dsl";
        return res;
    }
    const std::string& first = rawLines[0].second;
    static const std::regex kNotDslRe(R"(^(?:def |import |from |x\s*=\s*fx\())");
    if (first[0] == '{' || first[0] == '[' || std::regex_search(first, kNotDslRe)) {
        res.error = "not_sp_dsl";
        return res;
    }

    size_t pos = 0;
    juce::Array<juce::var> items;
    std::string err;
    if (!parseBlock(rawLines, pos, rawLines[0].first, items, err)) {
        res.error = err;
        return res;
    }
    if (pos != rawLines.size()) {
        res.error = "unparsed_trailing_lines:" + std::to_string(pos) + "/" + std::to_string(rawLines.size());
        return res;
    }

    auto* tree = new juce::DynamicObject();
    tree->setProperty("type", "seq");
    tree->setProperty("items", items);
    return spTreeToDag(juce::var(tree), maxFxNodes);
}

std::string extractSpDslCode(const std::string& text) {
    if (text.empty()) return {};
    std::string s = text;
    const auto thClose = s.rfind("</think>");
    if (thClose != std::string::npos)
        s = trimStr(s.substr(thClose + 8));
    else
        s = trimStr(s);

    // Find fenced ```dsl\n ... ```
    static const std::regex kFenceRe(R"(```(?:dsl|chain|sp|text)?[ \t]*\r?\n([\s\S]*?)```)", std::regex::icase);
    std::smatch m;
    if (std::regex_search(s, m, kFenceRe)) {
        const std::string body = trimStr(m[1].str());
        if (!body.empty() && body[0] != '{' && body[0] != '[' && body.rfind("def ", 0) != 0)
            return body;
    }
    // Bare lines fallback after </think>
    if (!s.empty() && s[0] != '{' && s[0] != '[' && s.find("def pedalboard") == std::string::npos)
        return s;
    return {};
}

std::string extractThinkText(const std::string& text) {
    const auto a = text.find("<think>");
    if (a == std::string::npos) return {};
    const auto b = text.find("</think>", a + 7);
    if (b == std::string::npos) return trimStr(text.substr(a + 7));
    return trimStr(text.substr(a + 7, b - (a + 7)));
}

SpDslParseResult extractBoardFromText(const std::string& text, bool allowJsonFallback) {
    SpDslParseResult res;
    if (text.empty()) {
        res.error = "empty_output";
        return res;
    }
    const std::string code = extractSpDslCode(text);
    if (!code.empty()) {
        auto parsed = parseSpDsl(code);
        if (parsed.ok) {
            parsed.error = "sp_dsl";
            return parsed;
        }
        res.error = parsed.error;
    }
    if (allowJsonFallback) {
        std::string s = text;
        const auto thClose = s.rfind("</think>");
        if (thClose != std::string::npos) s = trimStr(s.substr(thClose + 8));
        auto parsed = juce::JSON::parse(juce::String::fromUTF8(s.c_str()));
        if (auto* o = parsed.getDynamicObject()) {
            if (o->getProperty("blocks").isArray()) {
                res.ok = true;
                res.board = parsed;
                res.error = "json";
                return res;
            }
        }
    }
    if (res.error.empty()) res.error = "parse_failed";
    return res;
}

std::string buildSpDslGbnf(const std::map<std::string, std::vector<std::string>>& pluginParams) {
    if (pluginParams.empty())
        return {};

    std::ostringstream out;
    out << "root ::= ws think-opt ws dsl-block ws\n"
        << "ws ::= [ \\t\\n\\r]*\n"
        << "think-opt ::= (\"<think>\" think-body \"</think>\")?\n"
        << "think-body ::= ([^<] | \"<\" [^/] | \"</\" [^t] | \"</t\" [^h] | \"</th\" [^i] | \"</thi\" [^n] | \"</thin\" [^k] | \"</think\" [^>])*\n"
        << "dsl-block ::= \"```\" (\"dsl\")? \"\\n\" stmt-list \"```\"\n"
        << "stmt-list ::= stmt (\"\\n\" stmt)* \"\\n\"?\n"
        << "stmt ::= fx-chain | split-block\n"
        << "fx-chain ::= fx-call (\" -> \" fx-call)*\n"
        << "split-block ::= \"split:\\n\" branch (\"\\n\" branch)+\n"
        << "branch ::= \"  \" [A-D] (\"(\" br-args \")\")? \":\" ( \" \" inline-branch | \"\\n\" branch-lines )\n"
        << "br-args ::= br-arg (\",\" \" \"? br-arg)*\n"
        << "br-arg ::= (\"w\" | \"pan\") \"=\" num\n"
        << "inline-branch ::= \"dry\" | \"thru\" | fx-chain\n"
        << "branch-lines ::= \"    \" fx-chain (\"\\n    \" fx-chain)*\n"
        << "num ::= \"-\"? [0-9]{1,5} (\".\" [0-9]{1,4})?\n";

    std::map<char, std::vector<std::string>> buckets;
    int idx = 0;
    for (const auto& [rawNm, rawSyms] : pluginParams) {
        const std::string nm = trimStr(rawNm);
        if (nm.empty()) continue;
        std::vector<std::string> uniqSyms;
        std::unordered_set<std::string> seen;
        for (const auto& s : rawSyms) {
            const std::string cs = trimStr(s);
            if (!cs.empty() && seen.insert(cs).second)
                uniqSyms.push_back(cs);
        }

        const std::string escNm = gbnfEscape(nm);
        if (!uniqSyms.empty()) {
            out << "call-" << idx << " ::= \"" << escNm << "(\" (arg-" << idx
                << " (\",\" \" \"? arg-" << idx << "){0,11})? \")\"\n";
            out << "arg-" << idx << " ::= (";
            for (size_t si = 0; si < uniqSyms.size(); ++si) {
                if (si > 0) out << " | ";
                out << "\"" << gbnfEscape(uniqSyms[si]) << "\"";
            }
            out << ") \"=\" num\n";
        } else {
            out << "call-" << idx << " ::= \"" << escNm << "()\"\n";
        }
        buckets[nm[0]].push_back("call-" + std::to_string(idx));
        ++idx;
    }

    if (buckets.empty()) return {};

    std::vector<std::string> bucketRules;
    int bi = 0;
    for (const auto& [ch, calls] : buckets) {
        const std::string bname = "trie-b-" + std::to_string(bi++);
        bucketRules.push_back(bname);
        out << bname << " ::= ";
        for (size_t i = 0; i < calls.size(); ++i) {
            if (i > 0) out << " | ";
            out << calls[i];
        }
        out << "\n";
    }

    out << "fx-call ::= ";
    for (size_t i = 0; i < bucketRules.size(); ++i) {
        if (i > 0) out << " | ";
        out << bucketRules[i];
    }
    out << "\n";
    return out.str();
}

std::pair<bool, std::string> detectTrieLoopOrStall(const std::string& buf, size_t maxThinkChars) {
    if (buf.empty()) return { false, {} };

    // 1) Character-level degenerate repetition (e.g. "000000000000..." or ",,,,,,,,")
    if (buf.size() >= 24) {
        const std::string tail = buf.substr(buf.size() - 24);
        std::unordered_set<char> uniq(tail.begin(), tail.end());
        if (uniq.size() <= 2 && !trimStr(tail).empty()) {
            return { true, "Trie decoding stalled in character loop ('" + tail.substr(0, 12) + "...')" };
        }
    }

    // 2) N-gram phrase repetition inside recent 260 chars (len 8..48 repeated >= 4x consecutively)
    const std::string recent = buf.size() > 260 ? buf.substr(buf.size() - 260) : buf;
    const size_t rn = recent.size();
    const size_t maxPlen = std::min<size_t>(48, rn / 4);
    for (size_t plen = 8; plen <= maxPlen; ++plen) {
        const std::string pat = recent.substr(rn - plen);
        if (trimStr(pat).empty()) continue;
        bool match4 = true;
        for (size_t k = 1; k < 4; ++k) {
            if (recent.compare(rn - plen * (k + 1), plen, pat) != 0) {
                match4 = false;
                break;
            }
        }
        if (match4) {
            std::string snippet = pat.substr(0, 28);
            std::replace(snippet.begin(), snippet.end(), '\n', ' ');
            return { true, "Trie decoding detected repetitive phrase loop ('" + snippet + "')" };
        }
    }

    // 3) Runaway `<think>` without closing `</think>`
    if (buf.find("<think>") != std::string::npos
        && buf.find("</think>") == std::string::npos
        && buf.size() > maxThinkChars) {
        return { true, "Reasoning exceeded limit without closing (>" + std::to_string(maxThinkChars) + " chars); retrying" };
    }

    // 4) Inside ```dsl block: duplicate parameter spam or plugin call flood
    static const std::regex kDslOpenRe(R"(```(?:dsl)?[ \t]*\r?\n)");
    std::smatch dm;
    if (std::regex_search(buf, dm, kDslOpenRe)) {
        const std::string dslSeg = buf.substr(static_cast<size_t>(dm.position() + dm.length()));
        const auto lastLp = dslSeg.rfind('(');
        const auto lastRp = dslSeg.rfind(')');
        if (lastLp != std::string::npos && (lastRp == std::string::npos || lastLp > lastRp)) {
            const std::string activeArgs = dslSeg.substr(lastLp + 1);
            static const std::regex kParamRe(R"(([A-Za-z_][A-Za-z0-9_]*)\s*=\s*-?\d+(?:\.\d+)?)");
            std::unordered_map<std::string, int> counts;
            for (auto it = std::sregex_iterator(activeArgs.begin(), activeArgs.end(), kParamRe);
                 it != std::sregex_iterator(); ++it) {
                const std::string sym = (*it)[1].str();
                int c = ++counts[sym];
                if (c >= 3) {
                    return { true, "Trie constrained parameter loop (param '" + sym + "' repeated " + std::to_string(c) + "x)" };
                }
            }
        }

        static const std::regex kBlockRe(R"(([A-Za-z][A-Za-z0-9_-]*)\s*\()");
        std::vector<std::string> blocks;
        for (auto it = std::sregex_iterator(dslSeg.begin(), dslSeg.end(), kBlockRe);
             it != std::sregex_iterator(); ++it) {
            const std::string b = (*it)[1].str();
            if (toLowerAscii(b) != "split")
                blocks.push_back(b);
        }
        if (blocks.size() > 12) {
            return { true, "Trie constrained block overflow (" + std::to_string(blocks.size()) + " blocks exceeds safe cap)" };
        }
        if (blocks.size() >= 4) {
            const std::string& last = blocks.back();
            if (blocks[blocks.size() - 2] == last
                && blocks[blocks.size() - 3] == last
                && blocks[blocks.size() - 4] == last) {
                return { true, "Trie constrained block loop ('" + last + "' generated 4x consecutively)" };
            }
        }
    }

    return { false, {} };
}

} // namespace pedalm::engine
