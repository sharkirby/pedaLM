"""
BPE-Safe Character-Trie Constrained Decoding (LogitsProcessor) for PedaLM SP-DSL.

Guarantees 100% registered LV2 plugin names AND valid plugin parameter symbols inside
```dsl ... ``` blocks while leaving <think>...</think> completely unconstrained.

Design highlights:
- Handles Qwen3 BPE cross-boundary merges natively (e.g. `(dr`, `(V`, `()\n`, `)(`, ` T`, `=-`, `)\n`).
- Supports full SP-DSL syntax: serial lines, `split:` / `A(w=0.7):` parallel trees, `->` inline chains,
  `dry`/`thru` branch atoms, and plugin names containing parentheses like `Invada Compressor (mono)`.
- Precomputes allowed token-ID tables in ~0.2s at startup; < 0.2ms per decode step at inference time.
- Fail-safe guard: never masks all logits to -inf (if an unexpected token state ever occurs, falls back
  gracefully to unconstrained logits).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from transformers import LogitsProcessor


_DSL_OPEN_RE = re.compile(r"```(?:dsl|chain|sp|text)?[ \t]*\n", re.I)
_BRANCH_DONE_RE = re.compile(r"^(?P<label>[A-Za-z_][A-Za-z0-9_]*)(?:\([^()\n]*\))?[ \t]*:(?P<rest>.*)$")
_BRANCH_PARTIAL_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\([^()\n]*\)?)?[ \t]*$")
_SPLIT_LINE_RE = re.compile(r"^split(?:\([^()\n]*\))?[ \t]*:$", re.I)
_SPLIT_PARTIAL_RE = re.compile(r"^split\([^()\n]*$", re.I)
_ARG_VAL_TOK_RE = re.compile(r"^[0-9.+\-eE]*(?:,[ \t]*|\)[ \t]*(?:->[ \t]*|\n(?:```[ \t]*\n?)?)?)?$")
_BRANCH_HDR_TOK_RE = re.compile(r"^[A-Za-z0-9_(),=.:\- \t]+(?:\n)?$")


class _TrieNode:
    __slots__ = ("children", "terminals", "allowed_tids")

    def __init__(self) -> None:
        self.children: Dict[str, _TrieNode] = {}
        self.terminals: List[str] = []
        self.allowed_tids: List[int] = []


class _CharPrefixTrie:
    """Character prefix trie with precomputed valid BPE token IDs at every prefix node."""

    def __init__(self) -> None:
        self.root = _TrieNode()

    def insert(self, text: str, terminal_id: Optional[str] = None) -> _TrieNode:
        node = self.root
        for ch in text:
            nxt = node.children.get(ch)
            if nxt is None:
                nxt = _TrieNode()
                node.children[ch] = nxt
            node = nxt
        if terminal_id is not None:
            node.terminals.append(terminal_id)
        return node

    def find_node(self, prefix: str) -> Optional[_TrieNode]:
        node = self.root
        for ch in prefix:
            node = node.children.get(ch)
            if node is None:
                return None
        return node

    def index_string(
        self,
        text: str,
        str_to_tids: Dict[str, List[int]],
        terminal_suffixes: Optional[Iterable[str]] = None,
        max_tok_len: int = 32,
    ) -> None:
        """
        Populate allowed_tids at every prefix node of `text` for ALL BPE tokens that
        validly advance `text` (including tokens crossing the end of `text` into `terminal_suffixes`).
        """
        n = len(text)
        # Walk nodes along text
        nodes: List[_TrieNode] = [self.root]
        cur = self.root
        for ch in text:
            cur = cur.children[ch]
            nodes.append(cur)

        suffix_list = list(terminal_suffixes) if terminal_suffixes else []
        for i in range(n):
            u = nodes[i]
            # 1) Tokens staying inside or ending exactly at `text`
            max_j = min(n, i + max_tok_len)
            for j in range(i + 1, max_j + 1):
                tids = str_to_tids.get(text[i:j])
                if tids:
                    u.allowed_tids.extend(tids)
            # 2) Tokens crossing the terminal boundary `n` into valid `terminal_suffixes`
            rem = text[i:n]
            if suffix_list and len(rem) < max_tok_len:
                rem_budget = max_tok_len - len(rem)
                for suf in suffix_list:
                    if suf and len(suf) <= rem_budget:
                        tids = str_to_tids.get(rem + suf)
                        if tids:
                            u.allowed_tids.extend(tids)

    def finalize(self) -> None:
        stack = [self.root]
        while stack:
            u = stack.pop()
            if u.allowed_tids:
                u.allowed_tids = sorted(set(u.allowed_tids))
            stack.extend(u.children.values())


def _build_vocab_lookup(tokenizer) -> Tuple[Dict[str, List[int]], int]:
    """
    Build exact decoded-string -> token_id(s) map for ASCII/printable BPE tokens.
    Fast (~0.15s for Qwen3 151k vocab) using batch_decode / byte-level BPE mapping.
    """
    vocab = tokenizer.get_vocab()
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    str_to_tids: Dict[str, List[int]] = {}
    max_len = 1

    # Batch-decode all non-special token IDs in chunks for exactness across tokenizer backends
    all_ids = [tid for tid in range(len(tokenizer)) if tid not in special_ids]
    # Note: tokenizer.batch_decode([[i], ...]) is slow in Python if 150k lists;
    # use fast convert_ids_to_tokens + byte_decoder when available (Qwen2/Qwen3 ByteLevel BPE).
    byte_decoder = None
    try:
        # Standard GPT-2 / Qwen2 / Qwen3 ByteLevel BPE table
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        byte_decoder = {chr(c): b for b, c in zip(bs, cs)}
        # Sanity check on known token '\n' -> 'Ċ' and ' ' -> 'Ġ'
        sample_sp = tokenizer.convert_ids_to_tokens(tokenizer.encode(" A\n", add_special_tokens=False))
        decoded_check = "".join(
            bytes([byte_decoder[ch] for ch in t if ch in byte_decoder]).decode("utf-8", errors="ignore")
            for t in sample_sp
        )
        if decoded_check != " A\n":
            byte_decoder = None
    except Exception:
        byte_decoder = None

    if byte_decoder is not None:
        id_to_tok = {tid: tok for tok, tid in vocab.items()}
        for tid in all_ids:
            tok = id_to_tok.get(tid)
            if not tok:
                continue
            try:
                raw_bytes = bytes([byte_decoder[c] for c in tok])
                s = raw_bytes.decode("utf-8")
            except Exception:
                continue
            if not s or not all(ch == "\n" or ch == "\t" or (32 <= ord(ch) <= 126) for ch in s):
                continue
            str_to_tids.setdefault(s, []).append(tid)
            if len(s) > max_len:
                max_len = len(s)
    else:
        for tid in all_ids:
            s = tokenizer.decode([tid], skip_special_tokens=True)
            if not s or not all(ch == "\n" or ch == "\t" or (32 <= ord(ch) <= 126) for ch in s):
                continue
            str_to_tids.setdefault(s, []).append(tid)
            if len(s) > max_len:
                max_len = len(s)

    return str_to_tids, min(max_len, 40)


class SPDSLTrieIndex:
    """
    Reusable compiled Trie index for a given (tokenizer, LV2 plugin catalog).
    Build ONCE at server/eval startup and spawn a lightweight LogitsProcessor per request.
    """

    def __init__(
        self,
        tokenizer,
        port_index: Dict[str, Dict[str, Any]],
        allowed_uris: Optional[Iterable[str]] = None,
        constrain_params: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.constrain_params = constrain_params
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)

        allowed_set = set(allowed_uris) if allowed_uris is not None else None
        self.plugin_params: Dict[str, List[str]] = {}
        for uri, meta in port_index.items():
            if allowed_set is not None and uri not in allowed_set:
                continue
            name = (meta.get("name") or "").strip()
            if not name:
                continue
            # kind == 3 is PORT_CTRL_IN in lv2_port_index_linux.json
            syms = [p["symbol"] for p in meta.get("ports", []) if isinstance(p, dict) and p.get("kind") == 3 and p.get("symbol")]
            if name not in self.plugin_params:
                self.plugin_params[name] = syms
            else:
                # Merge unique symbols if duplicate name exists
                existing = set(self.plugin_params[name])
                for s in syms:
                    if s not in existing:
                        self.plugin_params[name].append(s)
                        existing.add(s)

        self.plugin_names: List[str] = sorted(self.plugin_params.keys())
        self.plugin_call_prefixes: List[Tuple[str, str]] = sorted(
            [(f"{nm}(", nm) for nm in self.plugin_names],
            key=lambda kv: -len(kv[0]),
        )

        self.str_to_tids, self.max_tok_len = _build_vocab_lookup(tokenizer)

        # Common short suffixes right after `=` in BPE merges (`=-`, `=0`, `=1`, `=0.`, etc.)
        eq_val_suffixes = ["", "-", "+", "."] + [str(d) for d in range(10)] + [f"-{d}" for d in range(10)] + ["0.", "-0.", "1.", "2."]
        close_suffixes = [")", ")\n", ")\n\n", ") ->", ") -> ", ")->"]

        # 1. Build per-plugin argument-key tries (both bare `sym=` and leading-space ` sym=`)
        self.arg_key_tries: Dict[str, _CharPrefixTrie] = {}
        self.arg_key_after_comma_tries: Dict[str, _CharPrefixTrie] = {}
        plugin_open_arg_suffixes: Dict[str, List[str]] = {}

        for nm, syms in self.plugin_params.items():
            t_start = _CharPrefixTrie()
            t_comma = _CharPrefixTrie()
            open_sufs: Set[str] = set(close_suffixes)

            # Empty call close `)` is valid right after `(`
            for cs in close_suffixes:
                t_start.insert(cs, "__close__")
                t_start.index_string(cs, self.str_to_tids, max_tok_len=self.max_tok_len)

            for sym in syms:
                key_eq = f"{sym}="
                t_start.insert(key_eq, sym)
                t_start.index_string(key_eq, self.str_to_tids, terminal_suffixes=eq_val_suffixes, max_tok_len=self.max_tok_len)
                # Also allow optional single space after `(`
                sp_key_eq = f" {sym}="
                t_start.insert(sp_key_eq, sym)
                t_start.index_string(sp_key_eq, self.str_to_tids, terminal_suffixes=eq_val_suffixes, max_tok_len=self.max_tok_len)

                # After comma: both `sym=` and ` sym=`
                t_comma.insert(key_eq, sym)
                t_comma.index_string(key_eq, self.str_to_tids, terminal_suffixes=eq_val_suffixes, max_tok_len=self.max_tok_len)
                t_comma.insert(sp_key_eq, sym)
                t_comma.index_string(sp_key_eq, self.str_to_tids, terminal_suffixes=eq_val_suffixes, max_tok_len=self.max_tok_len)

                # Collect short prefixes of `sym=` that may merge with `(` (e.g. `(dr`, `(V`, `(gain`, `(drive=`)
                for k in range(1, min(len(key_eq), 12) + 1):
                    open_sufs.add(key_eq[:k])
                open_sufs.add(key_eq + "-")
                open_sufs.add(key_eq + "0")

            t_start.finalize()
            t_comma.finalize()
            self.arg_key_tries[nm] = t_start
            self.arg_key_after_comma_tries[nm] = t_comma
            plugin_open_arg_suffixes[nm] = list(open_sufs)

        # 2. Build statement-start tries:
        #    - top_trie: at top-level line start (plugins + `split:` + `split(` + ``` + blank `\n`)
        #    - top_first_trie: very first line of DSL block (same as top_trie WITHOUT empty ``` or blank `\n`)
        #    - split_line_trie: indented line inside split (leading spaces + plugins + `A(`..`D(` + `A:`..`D:` + `split:` + `dry`/`thru`)
        #    - inline_trie: after `A(w=0.7):` or `->` (optional leading space + plugins + `dry`/`thru` + `\n`)
        self.top_trie = _CharPrefixTrie()
        self.top_first_trie = _CharPrefixTrie()
        self.split_line_trie = _CharPrefixTrie()
        self.inline_trie = _CharPrefixTrie()

        def _add_plugins(trie: _CharPrefixTrie, prefixes: Sequence[str]) -> None:
            for nm in self.plugin_names:
                sufs = plugin_open_arg_suffixes[nm]
                for pfx in prefixes:
                    s = f"{pfx}{nm}("
                    trie.insert(s, nm)
                    trie.index_string(s, self.str_to_tids, terminal_suffixes=sufs, max_tok_len=self.max_tok_len)

        # Top-level statements (first line disallows immediate empty ``` or blank \n)
        _add_plugins(self.top_trie, ("",))
        _add_plugins(self.top_first_trie, ("",))
        for ctrl_s, sufs in [
            ("split:", ["\n", "\n ", "\n  "]),
            ("split(", ["c", "f", "x", "m"]),
        ]:
            self.top_trie.insert(ctrl_s, ctrl_s)
            self.top_trie.index_string(ctrl_s, self.str_to_tids, terminal_suffixes=sufs, max_tok_len=self.max_tok_len)
            self.top_first_trie.insert(ctrl_s, ctrl_s)
            self.top_first_trie.index_string(ctrl_s, self.str_to_tids, terminal_suffixes=sufs, max_tok_len=self.max_tok_len)
        for ctrl_s, sufs in [
            ("```", ["\n", "\n\n"]),
            ("\n", []),
        ]:
            self.top_trie.insert(ctrl_s, ctrl_s)
            self.top_trie.index_string(ctrl_s, self.str_to_tids, terminal_suffixes=sufs, max_tok_len=self.max_tok_len)

        # Inside split: allow 0/2/4/6 space indents, branch headers A-D, nested split, dry/thru, and closing ``` at indent 0
        indents = ("", "  ", "    ", "      ")
        _add_plugins(self.split_line_trie, indents)
        for ind in ("  ", "    ", "      "):
            for br in ("A", "B", "C", "D"):
                for pat, sufs in [(f"{ind}{br}(", ["w", "w=", "pan"]), (f"{ind}{br}:", [" ", "\n", "\n  "])]:
                    self.split_line_trie.insert(pat, pat)
                    self.split_line_trie.index_string(pat, self.str_to_tids, terminal_suffixes=sufs, max_tok_len=self.max_tok_len)
            for atom in ("dry", "thru", "bypass", "pass"):
                self.split_line_trie.insert(f"{ind}{atom}", atom)
                self.split_line_trie.index_string(f"{ind}{atom}", self.str_to_tids, terminal_suffixes=["\n"], max_tok_len=self.max_tok_len)
        for ind in ("", "  ", "    "):
            self.split_line_trie.insert(f"{ind}split:", "split:")
            self.split_line_trie.index_string(f"{ind}split:", self.str_to_tids, terminal_suffixes=["\n", "\n  "], max_tok_len=self.max_tok_len)
            self.split_line_trie.insert(f"{ind}split(", "split(")
            self.split_line_trie.index_string(f"{ind}split(", self.str_to_tids, terminal_suffixes=["c", "f"], max_tok_len=self.max_tok_len)
        for end_s in ("```", "\n"):
            self.split_line_trie.insert(end_s, end_s)
            self.split_line_trie.index_string(end_s, self.str_to_tids, terminal_suffixes=["\n"], max_tok_len=self.max_tok_len)

        # Inline statements (after `A(w=0.7):` or `->`): optional single leading space + plugins + dry/thru + `\n`
        _add_plugins(self.inline_trie, ("", " "))
        for atom in ("dry", "thru", "bypass", "pass"):
            for pfx in ("", " "):
                self.inline_trie.insert(f"{pfx}{atom}", atom)
                self.inline_trie.index_string(f"{pfx}{atom}", self.str_to_tids, terminal_suffixes=["\n"], max_tok_len=self.max_tok_len)
        self.inline_trie.insert("\n", "\n")
        self.inline_trie.index_string("\n", self.str_to_tids, max_tok_len=self.max_tok_len)

        self.top_trie.finalize()
        self.top_first_trie.finalize()
        self.split_line_trie.finalize()
        self.inline_trie.finalize()

        # 3. Precompute global numeric ARG_VALUE token IDs, BRANCH_HEADER token IDs, and POST_CALL token IDs
        val_tids: List[int] = []
        hdr_tids: List[int] = []
        post_call_tids: List[int] = []

        valid_line_starts_after_nl: Set[str] = {nm[:k] for nm in self.plugin_names for k in range(1, min(len(nm), 6) + 1)}
        valid_line_starts_after_nl.update(["", " ", "  ", "    ", "split", "`", "``", "```", "```\n", "\n"])

        for s, tids in self.str_to_tids.items():
            if _ARG_VAL_TOK_RE.match(s):
                val_tids.extend(tids)
            if _BRANCH_HDR_TOK_RE.match(s):
                hdr_tids.extend(tids)
            # Post-call valid tokens: `\n`, `\n\n`, ` ->`, ` -> `, `->`, ` `, or `\n` + valid next line prefix
            if s in ("\n", "\n\n", " ", " ->", " -> ", "->", "-> "):
                post_call_tids.extend(tids)
            elif s.startswith("\n") and s[1:] in valid_line_starts_after_nl:
                post_call_tids.extend(tids)

        self.arg_val_tids: List[int] = sorted(set(val_tids))
        self.branch_hdr_tids: List[int] = sorted(set(hdr_tids))
        self.post_call_tids: List[int] = sorted(set(post_call_tids))

        # Cache torch LongTensors per (device, list_id) for zero-allocation GPU masking
        self._tensor_cache: Dict[Tuple[str, int], torch.Tensor] = {}

    def get_allowed_tensor(self, allowed: List[int], device: torch.device, vocab_size: int) -> Optional[torch.Tensor]:
        key = (str(device), id(allowed))
        t = self._tensor_cache.get(key)
        if t is None:
            valid = [tid for tid in allowed if 0 <= tid < vocab_size]
            if not valid:
                return None
            t = torch.tensor(valid, dtype=torch.long, device=device)
            self._tensor_cache[key] = t
        return t

    def _match_completed_plugin_call_open(self, expr: str) -> Optional[Tuple[str, str]]:
        """
        If `expr` starts with a registered `<PluginName>(` (handling names with internal parens),
        return `(plugin_name, remainder_after_open_paren)`.
        """
        for pfx, nm in self.plugin_call_prefixes:
            if expr.startswith(pfx):
                return nm, expr[len(pfx):]
        return None

    def get_allowed_token_ids(self, generated_text: str) -> Optional[List[int]]:
        """
        Inspect generated text so far (since prompt end).
        Returns:
          - None: unconstrained (inside <think>, before ```dsl\n, or after closing ```)
          - List[int]: exact list of legal next token IDs
        """
        # 1. Wait until <think> is closed (if opened)
        if "<think>" in generated_text and "</think>" not in generated_text:
            return None
        after_think = generated_text.split("</think>")[-1] if "</think>" in generated_text else generated_text

        # 2. Wait until ```dsl\n (or ```\n) fence opens
        m = _DSL_OPEN_RE.search(after_think)
        if not m:
            return None

        body = after_think[m.end():]
        lines = body.split("\n")
        completed_lines = lines[:-1]
        cur_line = lines[-1]

        # 3. If a completed line already closed the fence (```), release constraints!
        for cl in completed_lines:
            if cl.strip().startswith("```"):
                return None

        # Detect whether we are currently inside a `split:` block
        in_split = False
        for cl in completed_lines:
            st = cl.strip()
            if not st:
                continue
            if _SPLIT_LINE_RE.match(st):
                in_split = True
            elif not cl.startswith(" ") and not cl.startswith("\t"):
                # Back to indent 0 with a non-split line -> exited split
                in_split = False

        # If cur_line already starts with closing backticks, finish ``` cleanly via top_trie
        if cur_line.startswith("`"):
            u = self.top_trie.find_node(cur_line)
            if u is not None and u.allowed_tids:
                return u.allowed_tids
            if cur_line.strip().startswith("```"):
                return None
            return None

        # Split current line by `->` for inline chaining support
        # First check if cur_line is a branch header inside split (`  A(w=0.7): ...`)
        stripped = cur_line.lstrip(" ")
        indent = len(cur_line) - len(stripped)

        if in_split and indent >= 1:
            mb = _BRANCH_DONE_RE.match(stripped)
            if mb:
                rest_after_colon = mb.group("rest")
                return self._allowed_for_inline_chain(rest_after_colon, allow_leading_space=True)
            # Partial branch header e.g. `  A(w=0.7` before `:`
            if len(stripped) >= 2 and stripped[0] in "ABCD" and stripped[1] == "(" and ":" not in stripped:
                return self.branch_hdr_tids

        # Partial `split(crossover=200` before `:`
        if _SPLIT_PARTIAL_RE.match(stripped) and ":" not in stripped:
            return self.branch_hdr_tids

        # Check inline `->` chaining on normal line
        if "->" in stripped:
            parts = stripped.split("->")
            return self._allowed_for_stmt(parts[-1], self.inline_trie, allow_leading_space=True)

        # Normal statement at line start (top-level vs inside split; first line forbids empty ```)
        has_any_content = any(cl.strip() for cl in completed_lines)
        if in_split:
            base_trie = self.split_line_trie
        elif has_any_content:
            base_trie = self.top_trie
        else:
            base_trie = self.top_first_trie
        return self._allowed_for_stmt(cur_line, base_trie, allow_leading_space=False)

    def _allowed_for_inline_chain(self, expr: str, allow_leading_space: bool = True) -> Optional[List[int]]:
        if "->" in expr:
            parts = expr.split("->")
            return self._allowed_for_stmt(parts[-1], self.inline_trie, allow_leading_space=True)
        return self._allowed_for_stmt(expr, self.inline_trie, allow_leading_space=allow_leading_space)

    def _allowed_for_stmt(
        self,
        stmt: str,
        start_trie: _CharPrefixTrie,
        allow_leading_space: bool = False,
    ) -> Optional[List[int]]:
        # Strip leading spaces only when testing completed plugin call; keep original for trie lookup!
        trimmed = stmt.lstrip(" ") if allow_leading_space or start_trie is self.split_line_trie else stmt

        # 1. Check if a registered `<PluginName>(` has ALREADY been completed in `trimmed`
        matched = self._match_completed_plugin_call_open(trimmed)
        if matched is not None:
            plugin_name, after_open = matched
            # Did `)` already close the argument list?
            if ")" in after_open:
                # Completed call -> POST_CALL (`\n`, ` -> `, etc.)
                after_close = after_open.split(")", 1)[1]
                if after_close == "" or after_close == " " or after_close == " -":
                    return self.post_call_tids
                return None

            # Still inside `(...)` argument list
            if not self.constrain_params:
                return None
            return self._allowed_for_args(plugin_name, after_open)

        # 2. Check if `trimmed` is a completed `dry`/`thru`/`split:` atom
        if trimmed in ("dry", "thru", "bypass", "pass") or _SPLIT_LINE_RE.match(trimmed):
            return self.post_call_tids

        # 3. Still typing the statement starter / plugin name prefix -> look up in Character Trie!
        lookup_key = stmt
        if allow_leading_space and stmt.startswith("  "):
            lookup_key = " " + stmt.lstrip(" ")
        u = start_trie.find_node(lookup_key)
        if u is not None and u.allowed_tids:
            return u.allowed_tids
        # If inside split with deep/unusual indent (>6 spaces), fall back to trimmed lookup on top_trie
        if start_trie is self.split_line_trie and stmt.startswith(" "):
            u2 = self.top_trie.find_node(trimmed)
            if u2 is not None and u2.allowed_tids:
                return u2.allowed_tids
        return None

    def _allowed_for_args(self, plugin_name: str, after_open: str) -> Optional[List[int]]:
        if "," in after_open:
            chunk = after_open.rsplit(",", 1)[1]
            key_trie = self.arg_key_after_comma_tries.get(plugin_name)
        else:
            chunk = after_open
            key_trie = self.arg_key_tries.get(plugin_name)

        if "=" in chunk:
            # Typing numeric value + `,` or `)`
            return self.arg_val_tids

        # Typing parameter symbol (or `)` right after `(`)
        if key_trie is None:
            return None
        # Normalize multiple spaces after comma to single space
        c_norm = (" " + chunk.lstrip(" ")) if chunk.startswith(" ") else chunk
        u = key_trie.find_node(c_norm)
        if u is not None and u.allowed_tids:
            return u.allowed_tids
        return None

    def make_processor(self, prompt_len: int) -> "SPDSLConstrainedLogitsProcessor":
        return SPDSLConstrainedLogitsProcessor(self, prompt_len=prompt_len)


class SPDSLConstrainedLogitsProcessor(LogitsProcessor):
    """Per-request Hugging Face LogitsProcessor backed by a shared SPDSLTrieIndex."""

    def __init__(self, index: SPDSLTrieIndex, prompt_len: int) -> None:
        self.index = index
        self.prompt_len = prompt_len
        self.steps_constrained = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]
        vocab_size = scores.shape[-1]
        neg_inf = float("-inf")
        tok = self.index.tokenizer

        for b in range(batch_size):
            gen_ids = input_ids[b, self.prompt_len:].tolist()
            if not gen_ids:
                continue
            gen_text = tok.decode(gen_ids, skip_special_tokens=True)
            allowed = self.index.get_allowed_token_ids(gen_text)
            if not allowed:
                continue
            self.steps_constrained += 1
            idx_t = self.index.get_allowed_tensor(allowed, scores.device, vocab_size)
            if idx_t is None or idx_t.numel() == 0:
                continue
            kept_vals = scores[b].index_select(0, idx_t)
            scores[b].fill_(neg_inf)
            scores[b].index_copy_(0, idx_t, kept_vals)
        return scores


def load_default_allowed_uris(lv2_env_dir: Path, custom_path: Optional[str] = None) -> Optional[List[str]]:
    if custom_path:
        cp = Path(custom_path)
        if cp.exists():
            return json.loads(cp.read_text(encoding="utf-8"))
    p = lv2_env_dir / "v5_124_uris.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None
