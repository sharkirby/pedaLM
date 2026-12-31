"""
Line DSL + Series-Parallel Tree (SP-Tree) <-> Port-DAG IR <-> V5 Pedalboard JSON.

Syntax:
  Serial (1 line per device; default parameters may be omitted):
      dm-TubeScreamer(drive=0.45, tone=0.6)
      GxPlexi(VOLUME=0.5, TREBLE=0.62)
      GxUltraCab()

  Parallel split/merge (Helix Native / Quad Cortex style SP-Tree, arbitrarily nestable):
      GxPlexi(VOLUME=0.5)
      split:
        A(w=0.7):
          TAP Stereo Echo(ldelay=320, lfeedback=40)
        B(w=0.3):
          Dragonfly Hall Reverb(dry_level=0, late_level=80)

  Also supports single-line branch bodies (`A(w=0.7): TAP Stereo Echo(ldelay=320)`),
  optional `pan` (`A(w=0.5, pan=-0.5):`), `->` chaining on a single line, and
  plugin names containing parentheses such as `Invada Compressor (mono)(thr=-14)`.
"""

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

_DEFAULTS_CACHE: Optional[Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]] = None


def _resolve_port_index_path() -> Path:
    env_p = os.environ.get("PEDALM_PORT_INDEX_CACHE", "").strip()
    if env_p and Path(env_p).exists():
        return Path(env_p)
    return Path(__file__).resolve().parent / "lv2_port_index_linux.json"

_CALL_RE = re.compile(r"^(?P<name>.+?)\((?P<args>[^()]*)\)$")
_SPLIT_RE = re.compile(r"^split(?:\((?P<args>[^()]*)\))?\s*:$", re.I)
_BRANCH_RE = re.compile(r"^(?P<label>[A-Za-z_][A-Za-z0-9_]*)(?:\((?P<args>[^()]*)\))?\s*:\s*(?P<rest>.*)$")
_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def _load_defaults() -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    global _DEFAULTS_CACHE
    if _DEFAULTS_CACHE is None:
        by_uri: Dict[str, Dict[str, float]] = {}
        by_name: Dict[str, Dict[str, float]] = {}
        idx_path = _resolve_port_index_path()
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            for uri, meta in idx.items():
                df = {p["symbol"]: float(p["default"]) for p in meta.get("ports", []) if p.get("kind") == 3 and p.get("default") is not None}
                by_uri[uri] = df
                by_name.setdefault(meta["name"].lower(), df)
            aidax_p = idx_path.parent / "aidax_19_assets.json"
            if aidax_p.exists():
                try:
                    araw = json.loads(aidax_p.read_text(encoding="utf-8"))
                    for spec in araw.get("devices", []):
                        base_df = dict(by_uri.get(spec.get("base_uri", ""), {}))
                        for k, v in (spec.get("default_params") or {}).items():
                            base_df[k] = float(v)
                        for k, v in (spec.get("fixed_params") or {}).items():
                            base_df[k] = float(v)
                        by_uri[spec["uri"]] = base_df
                        by_name[spec["name"].lower()] = base_df
                except Exception:
                    pass
            _DEFAULTS_CACHE = (by_uri, by_name)
        else:
            return (by_uri, by_name)
    return _DEFAULTS_CACHE


def plugin_defaults(plugin_name: str, uri: Optional[str] = None) -> Dict[str, float]:
    by_uri, by_name = _load_defaults()
    if uri and uri in by_uri:
        return by_uri[uri]
    return by_name.get(plugin_name.lower(), {})


def _fmt_num(v: Any) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not math.isfinite(v):
            return "0"
        s = f"{v:.4f}".rstrip("0").rstrip(".")
        return "0" if s in ("", "-0") else s
    return str(v)


def _format_params(
    plugin: str,
    params: Optional[Dict[str, Any]],
    uri: Optional[str] = None,
    omit_defaults: bool = True,
    keep_symbols: Optional[Set[str]] = None,
    keep_in_text: Optional[str] = None,
) -> str:
    ps = params or {}
    df = plugin_defaults(plugin, uri) if omit_defaults else {}
    keep_lo = {s.lower() for s in (keep_symbols or set())}
    parts: List[str] = []
    for k, v in ps.items():
        if not isinstance(v, (int, float, bool)):
            continue
        fv = float(v)
        if omit_defaults and k in df and abs(fv - df[k]) <= 1e-4:
            kl = k.lower()
            if kl not in keep_lo:
                if not (keep_in_text and re.search(r"(?<![A-Za-z0-9_])" + re.escape(k) + r"(?![A-Za-z0-9_])", keep_in_text, re.I)):
                    continue
        parts.append(f"{k}={_fmt_num(v)}")
    return ", ".join(parts)


def sp_tree_to_dsl(
    tree: Dict[str, Any],
    omit_defaults: bool = True,
    keep_symbols: Optional[Set[str]] = None,
    keep_in_text: Optional[str] = None,
    indent: int = 0,
) -> str:
    pad = " " * indent
    lines: List[str] = []
    for item in tree.get("items", []):
        kind = item.get("type", "fx")
        if kind == "fx":
            arg_s = _format_params(
                item["plugin"], item.get("params"), item.get("uri"),
                omit_defaults=omit_defaults, keep_symbols=keep_symbols, keep_in_text=keep_in_text,
            )
            lines.append(f"{pad}{item['plugin']}({arg_s})")
        elif kind == "split":
            hdr_args = []
            if item.get("crossover"):
                hdr_args.append(f"crossover={_fmt_num(item['crossover'])}")
            hdr = f"split({', '.join(hdr_args)}):" if hdr_args else "split:"
            lines.append(f"{pad}{hdr}")
            for bi, br in enumerate(item.get("branches", [])):
                label = br.get("name") or chr(ord("A") + bi)
                bargs = []
                if br.get("w") is not None:
                    bargs.append(f"w={_fmt_num(br['w'])}")
                if br.get("pan") is not None and abs(float(br["pan"])) > 1e-4:
                    bargs.append(f"pan={_fmt_num(br['pan'])}")
                bhdr = f"{label}({', '.join(bargs)})" if bargs else label
                sub = br.get("items", [])
                if len(sub) == 1 and sub[0].get("type", "fx") == "fx":
                    s0 = sub[0]
                    a0 = _format_params(
                        s0["plugin"], s0.get("params"), s0.get("uri"),
                        omit_defaults=omit_defaults, keep_symbols=keep_symbols, keep_in_text=keep_in_text,
                    )
                    lines.append(f"{pad}  {bhdr}: {s0['plugin']}({a0})")
                elif not sub:
                    lines.append(f"{pad}  {bhdr}: dry")
                else:
                    lines.append(f"{pad}  {bhdr}:")
                    lines.append(sp_tree_to_dsl({"type": "seq", "items": sub}, omit_defaults=omit_defaults,
                                                keep_symbols=keep_symbols, keep_in_text=keep_in_text, indent=indent + 4))
    return "\n".join(lines)


def board_json_to_sp_dsl(
    board_json: Dict[str, Any],
    omit_defaults: bool = True,
    keep_symbols: Optional[Set[str]] = None,
    keep_in_text: Optional[str] = None,
) -> str:
    if board_json.get("sp_tree"):
        return sp_tree_to_dsl(board_json["sp_tree"], omit_defaults=omit_defaults,
                              keep_symbols=keep_symbols, keep_in_text=keep_in_text)
    items = [
        {"type": "fx", "plugin": b["plugin"], "uri": b.get("uri"), "params": b.get("params", {})}
        for b in board_json.get("blocks", [])
    ]
    return sp_tree_to_dsl({"type": "seq", "items": items}, omit_defaults=omit_defaults,
                          keep_symbols=keep_symbols, keep_in_text=keep_in_text)


def format_sp_dsl_fenced(code: str) -> str:
    return f"```dsl\n{code.strip()}\n```"


# ---------------- Parser: Line DSL -> SP-Tree IR + Port-DAG IR ----------------

def _strip_comment(line: str) -> str:
    return line.split("#", 1)[0].rstrip()


def _parse_kv_args(arg_str: str) -> Tuple[Optional[Dict[str, float]], str]:
    s = arg_str.strip()
    if not s:
        return {}, "ok"
    out: Dict[str, float] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            return None, f"missing_equals:{part}"
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        if not k:
            return None, f"empty_param_name:{part}"
        # allow unit suffix like 200Hz only for split crossover; normal values are numeric
        v_clean = re.sub(r"(?i)(hz|db|ms|s|%)$", "", v).strip()
        if not _NUM_RE.match(v_clean):
            return None, f"non_numeric_param:{k}={v}"
        fv = float(v_clean)
        if not math.isfinite(fv):
            return None, f"non_finite_param:{k}"
        out[k] = fv
    return out, "ok"


def _parse_fx_atom(atom: str) -> Tuple[Optional[Dict[str, Any]], str]:
    s = atom.strip()
    if s.lower() in ("dry", "thru", "bypass", "pass"):
        return {"type": "dry"}, "ok"
    m = _CALL_RE.match(s)
    if not m:
        return None, f"invalid_call_syntax:{s[:60]}"
    name = m.group("name").strip()
    if (name.startswith('"') and name.endswith('"')) or (name.startswith("'") and name.endswith("'")):
        name = name[1:-1].strip()
    if not name or name.lower() in ("def", "return", "fx", "mix", "pedalboard"):
        return None, f"reserved_or_empty_name:{name}"
    params, err = _parse_kv_args(m.group("args"))
    if params is None:
        return None, err
    return {"type": "fx", "plugin": name, "params": params}, "ok"


def _parse_inline_chain(expr: str) -> Tuple[Optional[List[Dict[str, Any]]], str]:
    items: List[Dict[str, Any]] = []
    for part in expr.split("->"):
        part = part.strip()
        if not part:
            continue
        node, err = _parse_fx_atom(part)
        if node is None:
            return None, err
        if node["type"] != "dry":
            items.append(node)
    return items, "ok"


def _parse_block(lines: List[Tuple[int, str]], pos: int, base_indent: int) -> Tuple[Optional[List[Dict[str, Any]]], int, str]:
    items: List[Dict[str, Any]] = []
    n = len(lines)
    while pos < n:
        ind, txt = lines[pos]
        if ind < base_indent:
            break
        if ind > base_indent:
            return None, pos, f"unexpected_indent:{txt[:40]}"
        ms = _SPLIT_RE.match(txt)
        if ms:
            s_args, err = _parse_kv_args(ms.group("args") or "")
            if s_args is None:
                return None, pos, err
            pos += 1
            if pos >= n or lines[pos][0] <= base_indent:
                return None, pos, "empty_split_block"
            br_indent = lines[pos][0]
            branches: List[Dict[str, Any]] = []
            while pos < n and lines[pos][0] == br_indent:
                _, btxt = lines[pos]
                mb = _BRANCH_RE.match(btxt)
                if not mb:
                    return None, pos, f"invalid_branch_header:{btxt[:40]}"
                b_args, berr = _parse_kv_args(mb.group("args") or "")
                if b_args is None:
                    return None, pos, berr
                rest = mb.group("rest").strip()
                pos += 1
                if rest:
                    sub, serr = _parse_inline_chain(rest)
                    if sub is None:
                        return None, pos, serr
                else:
                    if pos < n and lines[pos][0] > br_indent:
                        sub, pos, serr = _parse_block(lines, pos, lines[pos][0])
                        if sub is None:
                            return None, pos, serr
                    else:
                        sub = []
                branches.append({
                    "name": mb.group("label"),
                    "w": b_args.get("w", b_args.get("weight")),
                    "pan": b_args.get("pan", 0.0),
                    "items": sub,
                })
            if len(branches) < 2:
                return None, pos, "split_requires_at_least_2_branches"
            items.append({"type": "split", "crossover": s_args.get("crossover"), "branches": branches})
        else:
            sub, err = _parse_inline_chain(txt)
            if sub is None:
                return None, pos, err
            items.extend(sub)
            pos += 1
    return items, pos, "ok"


def _sp_tree_to_dag(tree: Dict[str, Any], max_fx_nodes: int = 10) -> Tuple[Optional[Dict[str, Any]], str]:
    nodes: List[Dict[str, Any]] = []
    edges: List[List[str]] = []
    blocks: List[Dict[str, Any]] = []
    is_parallel = False
    fx_cnt = 0
    mix_cnt = 0

    def emit_seq(items: List[Dict[str, Any]], cur_in: str) -> Tuple[Optional[str], str]:
        nonlocal is_parallel, fx_cnt, mix_cnt
        cur = cur_in
        for it in items:
            if it["type"] == "fx":
                fx_cnt += 1
                if fx_cnt > max_fx_nodes:
                    return None, "too_many_fx_nodes"
                nid = f"n{fx_cnt}"
                nodes.append({"id": nid, "kind": "fx", "plugin": it["plugin"], "params": dict(it["params"])})
                edges.append([cur, nid])
                blocks.append({"slot": fx_cnt, "plugin": it["plugin"], "params": dict(it["params"])})
                cur = nid
            elif it["type"] == "split":
                is_parallel = True
                br_outs: List[str] = []
                weights: List[float] = []
                pans: List[float] = []
                for br in it["branches"]:
                    bout, err = emit_seq(br["items"], cur)
                    if bout is None:
                        return None, err
                    br_outs.append(bout)
                    weights.append(float(br["w"]) if br.get("w") is not None else 1.0 / len(it["branches"]))
                    pans.append(float(br.get("pan") or 0.0))
                mix_cnt += 1
                mid = f"mix_{mix_cnt}"
                nodes.append({"id": mid, "kind": "mix", "weights": weights, "pans": pans})
                for bo in br_outs:
                    edges.append([bo, mid])
                cur = mid
        return cur, "ok"

    out_id, err = emit_seq(tree.get("items", []), "in")
    if out_id is None:
        return None, err
    if not blocks:
        return None, "empty_board"
    return {
        "topology": "sp_tree" if is_parallel else "serial",
        "input": "in",
        "output": out_id,
        "nodes": nodes,
        "edges": edges,
        "blocks": blocks,
        "sp_tree": tree,
    }, "ok"


def parse_sp_dsl(code: str, max_fx_nodes: int = 10) -> Tuple[Optional[Dict[str, Any]], str]:
    raw_lines: List[Tuple[int, str]] = []
    for raw in (code or "").splitlines():
        raw_exp = raw.replace("\t", "  ")
        s = _strip_comment(raw_exp)
        if not s.strip():
            continue
        indent = len(raw_exp) - len(raw_exp.lstrip(" "))
        raw_lines.append((indent, s.strip()))
    if not raw_lines:
        return None, "empty_dsl"
    # Reject obvious Python-DSL / JSON inputs early so fallback handles them cleanly
    first = raw_lines[0][1]
    if first.startswith("{") or first.startswith("[") or re.match(r"^(def |import |from |x\s*=\s*fx\()", first):
        return None, "not_sp_dsl"
    items, pos, err = _parse_block(raw_lines, 0, raw_lines[0][0])
    if items is None:
        return None, err
    if pos != len(raw_lines):
        return None, f"unparsed_trailing_lines:{pos}/{len(raw_lines)}"
    return _sp_tree_to_dag({"type": "seq", "items": items}, max_fx_nodes=max_fx_nodes)


def extract_sp_dsl_code(text: str) -> Optional[str]:
    if not text:
        return None
    s = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
    m = re.search(r"```(?:dsl|chain|sp|text)?\s*\n(.*?)```", s, flags=re.I | re.S)
    if m:
        body = m.group(1).strip()
        if body and not re.match(r"^(def |\{|\[)", body):
            return body
    # Bare lines fallback after </think>
    if s and not s.startswith("{") and not s.startswith("[") and "def pedalboard" not in s:
        return s
    return None


def extract_board_from_text(
    text: str,
    allow_json_fallback: bool = True,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Unified extractor: Line DSL (SP-Tree) primary -> optional JSON fallback."""
    if not text:
        return None, "empty_output"
    code = extract_sp_dsl_code(text)
    if code:
        dag, reason = parse_sp_dsl(code)
        if dag is not None:
            return dag, "sp_dsl"
    if allow_json_fallback:
        s = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I | re.S).strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, dict) and isinstance(obj.get("blocks"), list):
                return obj, "json"
        except Exception:
            pass
        m = re.search(r"\{.*\"blocks\"\s*:\s*\[.*\].*\}", s, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and isinstance(obj.get("blocks"), list):
                    return obj, "json"
            except Exception:
                pass
    return None, "parse_failed"
