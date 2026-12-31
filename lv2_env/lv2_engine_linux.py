"""
Linux Headless Offline LV2 DSP Engine + Guitar-Native Psychoacoustic Reward Kernel.
Runs on Linux GPU server (2x RTX 5090 / 32 CPU cores) for SFT evaluation, Guitar-AFx-Rep,
and closed-loop Multi-Turn GRPO RL with zero API cost.
"""

import ctypes
import json
import math
import os
import urllib.parse
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdflib import Graph, Namespace, RDF, RDFS

LV2_ENV_DIR = Path(os.environ.get("PEDALM_LV2_ENV_DIR", str(Path(__file__).resolve().parent)))
HOST_SO_PATH = LV2_ENV_DIR / "lv2_offline_host.so"
PORT_INDEX_CACHE = Path(os.environ.get("PEDALM_PORT_INDEX_CACHE", str(LV2_ENV_DIR / "lv2_port_index_linux.json")))
CATALOG_PATH = LV2_ENV_DIR / "lv2_fx_catalog_full.json"

LV2 = Namespace("http://lv2plug.in/ns/lv2core#")
ATOM = Namespace("http://lv2plug.in/ns/ext/atom#")
PPROP = Namespace("http://lv2plug.in/ns/ext/port-props#")
UNITS = Namespace("http://lv2plug.in/ns/extensions/units#")
MOD = Namespace("http://moddevices.com/ns/mod#")
DOAP = Namespace("http://usefulinc.com/ns/doap#")

PORT_AUDIO_IN = 1
PORT_AUDIO_OUT = 2
PORT_CTRL_IN = 3
PORT_CTRL_OUT = 4
PORT_ATOM_IN = 5
PORT_ATOM_OUT = 6
PORT_CV_IN = 7
PORT_CV_OUT = 8


def _resolve_ttl_ref_linux(bundle_dir: Path, uri_obj) -> Optional[Path]:
    s = urllib.parse.unquote(str(uri_obj))
    if s.startswith("file://"):
        p = Path(s[7:])
        if p.exists():
            return p
    cand = bundle_dir / os.path.basename(s)
    if cand.exists():
        return cand
    return None


def _discover_lv2_bundles() -> List[Path]:
    bundles: List[Path] = []
    # Priority 0: Explicit PEDALM_LV2_PLUGIN_DIR (e.g., extracted compact 124-plugin bundle in HF Docker Space)
    custom_dir = os.environ.get("PEDALM_LV2_PLUGIN_DIR", "").strip()
    if custom_dir and Path(custom_dir).exists():
        bundles.extend(sorted(p for p in Path(custom_dir).rglob("*.lv2") if p.is_dir()))
    # Priority 1: Bundled plugins/ or MOD Desktop Linux bundles
    for local_root in (LV2_ENV_DIR / "plugins", LV2_ENV_DIR / "mod_desktop_linux"):
        if local_root.exists():
            bundles.extend(sorted(p for p in local_root.rglob("*.lv2") if p.is_dir()))
    # Priority 2: System /usr/lib/lv2 and /usr/local/lib/lv2
    for sys_root in (Path("/usr/local/lib/lv2"), Path("/usr/lib/lv2")):
        if sys_root.exists():
            bundles.extend(sorted(p for p in sys_root.glob("*.lv2") if p.is_dir()))
    return bundles


def build_or_load_port_index(force_rebuild: bool = False) -> Dict[str, Dict[str, Any]]:
    if PORT_INDEX_CACHE.exists() and not force_rebuild:
        cached = json.loads(PORT_INDEX_CACHE.read_text(encoding="utf-8"))
        # Auto-invalidate stale cache if binaries moved (e.g. Docker container migration)
        sample_paths = [v.get("so_path", "") for v in list(cached.values())[:5] if v.get("so_path")]
        if sample_paths and all(Path(p).exists() for p in sample_paths):
            return cached

    cat_names = {}
    if CATALOG_PATH.exists():
        cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        for p in cat.get("plugins", []):
            cat_names[p["uri"]] = {"name": p.get("name"), "group": p.get("group"), "brand": p.get("brand")}

    index: Dict[str, Dict[str, Any]] = {}
    for bundle in _discover_lv2_bundles():
        man = bundle / "manifest.ttl"
        if not man.exists():
            continue
        mg = Graph()
        try:
            mg.parse(man.as_uri(), format="turtle")
        except Exception:
            continue

        plugins_in_manifest = set(mg.subjects(RDF.type, LV2.Plugin))
        for s, _, _ in mg.triples((None, LV2.binary, None)):
            plugins_in_manifest.add(s)
        if not plugins_in_manifest:
            continue

        full_g = Graph()
        for t in mg:
            full_g.add(t)

        seen_files = {man.resolve()}
        for subj in plugins_in_manifest:
            for obj in mg.objects(subj, RDFS.seeAlso):
                p = _resolve_ttl_ref_linux(bundle, obj)
                if p and p.suffix.lower() == ".ttl" and "modgui" not in p.name.lower():
                    rp = p.resolve()
                    if rp not in seen_files:
                        seen_files.add(rp)
                        try:
                            full_g.parse(p.as_uri(), format="turtle")
                        except Exception:
                            pass

        for subj in plugins_in_manifest:
            uri = str(subj)
            if uri in index:
                # Keep higher-priority bundle (MOD Desktop Linux over /usr/lib/lv2)
                continue
            bin_obj = next(full_g.objects(subj, LV2.binary), None)
            so_path = _resolve_ttl_ref_linux(bundle, bin_obj) if bin_obj else None
            if not so_path or not so_path.exists():
                sos = [d for d in bundle.glob("*.so") if "_ui" not in d.name.lower() and "gui" not in d.name.lower()]
                so_path = sos[0] if sos else None
            if not so_path or not so_path.exists():
                continue

            ports = []
            for port_node in full_g.objects(subj, LV2.port):
                idx_lit = next(full_g.objects(port_node, LV2["index"]), None)
                if idx_lit is None:
                    continue
                pidx = int(idx_lit)
                sym = str(next(full_g.objects(port_node, LV2.symbol), f"port_{pidx}"))
                pname = str(next(full_g.objects(port_node, LV2.name), sym))
                ptypes = {str(t) for t in full_g.objects(port_node, RDF.type)}
                pprops = {str(p) for p in full_g.objects(port_node, LV2.portProperty)}
                is_in = str(LV2.InputPort) in ptypes
                is_out = str(LV2.OutputPort) in ptypes
                if str(LV2.AudioPort) in ptypes:
                    kind = PORT_AUDIO_IN if is_in else PORT_AUDIO_OUT
                elif str(LV2.ControlPort) in ptypes:
                    kind = PORT_CTRL_IN if is_in else PORT_CTRL_OUT
                elif str(ATOM.AtomPort) in ptypes:
                    kind = PORT_ATOM_IN if is_in else PORT_ATOM_OUT
                elif str(LV2.CVPort) in ptypes or str(MOD.CVPort) in ptypes:
                    kind = PORT_CV_IN if is_in else PORT_CV_OUT
                else:
                    kind = PORT_CTRL_OUT if is_out else PORT_CTRL_IN

                def _f(pred, fallback=None):
                    v = next(full_g.objects(port_node, pred), None)
                    if v is None:
                        return fallback
                    try:
                        return float(v)
                    except Exception:
                        return fallback

                pmin = _f(LV2.minimum, 0.0)
                pmax = _f(LV2.maximum, 1.0)
                pdef = _f(LV2.default, pmin if pmin is not None else 0.0)
                ports.append({
                    "index": pidx,
                    "symbol": sym,
                    "name": pname,
                    "kind": kind,
                    "min": pmin,
                    "max": pmax,
                    "default": pdef,
                    "is_toggled": str(LV2.toggled) in pprops,
                    "is_integer": str(LV2.integer) in pprops,
                    "is_log": str(PPROP.logarithmic) in pprops,
                })

            ports.sort(key=lambda x: x["index"])
            if not ports:
                continue
            meta = cat_names.get(uri, {})
            doap_name = next(full_g.objects(subj, DOAP.name), None)
            index[uri] = {
                "uri": uri,
                "name": meta.get("name") or (str(doap_name) if doap_name else bundle.stem),
                "group": meta.get("group", "unknown"),
                "brand": meta.get("brand", ""),
                "bundle_path": str(bundle) + "/",
                "so_path": str(so_path),
                "n_audio_in": sum(1 for p in ports if p["kind"] == PORT_AUDIO_IN),
                "n_audio_out": sum(1 for p in ports if p["kind"] == PORT_AUDIO_OUT),
                "ports": ports,
            }

    try:
        PORT_INDEX_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PORT_INDEX_CACHE.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass
    return index


class LV2LinuxEngine:
    def __init__(self, sample_rate: int = 48000, force_rebuild: bool = False):
        self.sr = sample_rate
        self.index = build_or_load_port_index(force_rebuild=force_rebuild)
        self.by_name = {}
        v5_path = LV2_ENV_DIR / "v5_124_uris.json"
        v5_set = set(json.loads(v5_path.read_text(encoding="utf-8"))) if v5_path.exists() else set()
        # Priority 1: V5 canonical URIs; Priority 2: earlier-discovered MOD Desktop bundles (never overwrite!)
        for u in v5_set:
            if u in self.index:
                self.by_name.setdefault(self.index[u]["name"].lower(), self.index[u])
        for v in self.index.values():
            self.by_name.setdefault(v["name"].lower(), v)
        _canon_p = LV2_ENV_DIR / "canonical_aliases.json"
        if _canon_p.exists():
            _creg = json.loads(_canon_p.read_text(encoding="utf-8"))
            for _cn, _cu in (_creg.get("canonical_to_uri") or {}).items():
                if _cu in self.index:
                    self.by_name.setdefault(_cn.lower(), self.index[_cu])
            self._virtual_presets = {}
            for _vn, _vp in (_creg.get("virtual_presets") or {}).items():
                _vu = _vp.get("uri")
                if _vu in self.index:
                    _vm = dict(self.index[_vu])
                    _vm["name"] = _vn
                    _vm["fixed_params"] = dict(_vp.get("fixed_params") or {})
                    self.by_name[_vn.lower()] = _vm
                    self._virtual_presets[_vn.lower()] = _vm
        _aidax_p = LV2_ENV_DIR / "aidax_19_assets.json"
        if _aidax_p.exists() and "http://aidadsp.cc/plugins/aidadsp-bundle/rt-neural-generic" in self.index:
            self.load_asset_devices(_aidax_p, overwrite=True)
        self._so = ctypes.CDLL(str(HOST_SO_PATH))
        self._fn = self._so.lv2_process_plugin
        self._fn.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_double, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
            ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
            ctypes.c_char_p, ctypes.c_int,
        ]
        self._fn.restype = ctypes.c_int
        self._fn_ex = getattr(self._so, "lv2_process_plugin_ex", None)
        if self._fn_ex is not None:
            self._fn_ex.argtypes = [
                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_double, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32, ctypes.POINTER(ctypes.c_float),
                ctypes.c_uint32,
                ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_char_p, ctypes.c_int,
            ]
            self._fn_ex.restype = ctypes.c_int

    def register_asset_device(self, spec: Dict[str, Any], overwrite: bool = False) -> Dict[str, Any]:
        """Register an external-asset-backed LV2 device (NAM / AIDA-X / Cab IR / Conv IR)
        isomorphically with native LV2 plugins in this engine instance (opt-in, does not mutate active pools)."""
        base_meta = self.resolve(spec["base_uri"])
        uri = str(spec["uri"])
        name = str(spec["name"])
        hide_ports = {s.lower() for s in (spec.get("hide_ports") or [])}
        fixed_params = {k.lower(): float(v) for k, v in (spec.get("fixed_params") or {}).items()}
        default_params = {k.lower(): float(v) for k, v in (spec.get("default_params") or {}).items()}
        ports = []
        for p in base_meta["ports"]:
            pc = dict(p)
            sym_l = pc["symbol"].lower()
            if sym_l in default_params:
                pc["default"] = default_params[sym_l]
            if sym_l in fixed_params:
                pc["default"] = fixed_params[sym_l]
            if sym_l in hide_ports:
                pc["hidden"] = True
            ports.append(pc)
        entry = {
            "uri": uri,
            "base_uri": base_meta["uri"],
            "name": name,
            "group": spec.get("group") or base_meta.get("group", "amp_cab_sim"),
            "brand": spec.get("brand") or base_meta.get("brand", ""),
            "bundle_path": base_meta["bundle_path"],
            "so_path": base_meta["so_path"],
            "n_audio_in": base_meta["n_audio_in"],
            "n_audio_out": base_meta["n_audio_out"],
            "ports": ports,
            "default_patch_paths": dict(spec.get("patch_paths") or {}),
            "default_params": dict(spec.get("default_params") or {}),
            "fixed_params": dict(spec.get("fixed_params") or {}),
            "asset_meta": dict(spec.get("asset_meta") or {}),
        }
        if overwrite or uri not in self.index:
            self.index[uri] = entry
        if overwrite or name.lower() not in self.by_name:
            self.by_name[name.lower()] = entry
        return entry

    def load_asset_devices(self, path_or_specs: Any, overwrite: bool = False) -> List[Dict[str, Any]]:
        if isinstance(path_or_specs, (str, Path)):
            raw = json.loads(Path(path_or_specs).read_text(encoding="utf-8"))
            specs = raw.get("devices", raw) if isinstance(raw, dict) else raw
        else:
            specs = list(path_or_specs)
        return [self.register_asset_device(s, overwrite=overwrite) for s in specs]

    def resolve(self, key: str) -> Dict[str, Any]:
        if key in self.index:
            return self.index[key]
        lk = key.lower()
        if lk in self.by_name:
            return self.by_name[lk]
        for k, v in self.by_name.items():
            if lk == k.split(" - ")[0].strip():
                return v
        raise KeyError(f"LV2 plugin not found on Linux: {key}")

    def run_plugin(
        self,
        key: str,
        audio_lr: np.ndarray,
        params: Optional[Dict[str, float]] = None,
        patch_paths: Optional[Dict[str, str]] = None,
    ) -> np.ndarray:
        meta = self.resolve(key)
        params = dict(params or {})
        for dk, dv in (meta.get("default_params") or {}).items():
            params.setdefault(dk, float(dv))
        if meta.get("fixed_params"):
            params = {**params, **meta["fixed_params"]}
        merged_patch_paths: Dict[str, str] = dict(meta.get("default_patch_paths") or {})
        if patch_paths:
            merged_patch_paths.update(patch_paths)
        n_frames = audio_lr.shape[1]
        ports = meta["ports"]
        n_ports = max(p["index"] for p in ports) + 1
        port_kinds = np.zeros(n_ports, dtype=np.int32)
        ctrl_values = np.zeros(n_ports, dtype=np.float32)
        p_low = {k.lower(): k for k in params}

        for p in ports:
            idx = p["index"]
            port_kinds[idx] = p["kind"]
            if p["kind"] == PORT_CTRL_IN:
                val = p["default"]
                sym = p["symbol"]
                if sym in params:
                    val = float(params[sym])
                elif sym.lower() in p_low:
                    val = float(params[p_low[sym.lower()]])
                if p["min"] is not None:
                    val = max(p["min"], val)
                if p["max"] is not None:
                    val = min(p["max"], val)
                ctrl_values[idx] = val

        n_ain, n_aout = meta["n_audio_in"], meta["n_audio_out"]
        if n_ain == 0 or n_aout == 0:
            return audio_lr.copy()

        if n_ain == 1:
            ain = np.ascontiguousarray(0.5 * (audio_lr[0] + audio_lr[1]), dtype=np.float32).reshape(1, n_frames)
        elif n_ain == 2:
            ain = np.ascontiguousarray(audio_lr[:2], dtype=np.float32)
        else:
            ain = np.zeros((n_ain, n_frames), dtype=np.float32)
            ain[0], ain[1] = audio_lr[0], audio_lr[1]

        aout = np.zeros((n_aout, n_frames), dtype=np.float32)
        err_buf = ctypes.create_string_buffer(512)
        exec_uri = (meta.get("base_uri") or meta["uri"]).encode("utf-8")
        if merged_patch_paths:
            if self._fn_ex is None:
                raise RuntimeError("lv2_offline_host.so lacks lv2_process_plugin_ex (rebuild via lv2_env/build_host.sh)")
            items = [(str(k).encode("utf-8"), str(v).encode("utf-8")) for k, v in merged_patch_paths.items() if k and v]
            n_pp = len(items)
            c_keys = (ctypes.c_char_p * n_pp)(*[k for k, _ in items])
            c_vals = (ctypes.c_char_p * n_pp)(*[v for _, v in items])
            rc = self._fn_ex(
                meta["so_path"].encode("utf-8"),
                meta["bundle_path"].encode("utf-8"),
                exec_uri,
                float(self.sr), int(n_frames), int(n_ports),
                port_kinds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctrl_values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n_ain), ain.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n_aout), aout.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n_pp), c_keys, c_vals,
                err_buf, 512,
            )
        else:
            rc = self._fn(
                meta["so_path"].encode("utf-8"),
                meta["bundle_path"].encode("utf-8"),
                exec_uri,
                float(self.sr), int(n_frames), int(n_ports),
                port_kinds.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                ctrl_values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n_ain), ain.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                int(n_aout), aout.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                err_buf, 512,
            )
        if rc != 0:
            raise RuntimeError(f"LV2 {meta['name']} failed (rc={rc}): {err_buf.value.decode('utf-8', errors='replace')}")
        aout = np.nan_to_num(aout, nan=0.0, posinf=0.0, neginf=0.0)
        return np.vstack([aout[0], aout[0]]) if n_aout == 1 else aout[:2].copy()

    def run_serial_chain(self, blocks: List[Dict[str, Any]], di_lr: np.ndarray) -> np.ndarray:
        cur = di_lr.copy()
        for b in blocks:
            key = b.get("uri") or b["plugin"]
            cur = self.run_plugin(key, cur, b.get("params", {}), patch_paths=b.get("patch_paths"))
        return cur

    def run_dag(self, dag: Dict[str, Any], di_lr: np.ndarray) -> np.ndarray:
        """Execute an acyclic Port-DAG IR (`nodes`, `edges`, `input`, `output`) via LV2 host."""
        nodes = dag.get("nodes")
        edges = dag.get("edges")
        if not nodes or not edges:
            return self.run_serial_chain(dag.get("blocks", []), di_lr)

        inp_id = dag.get("input", "in")
        out_id = dag.get("output", nodes[-1]["id"])
        preds: Dict[str, List[str]] = {n["id"]: [] for n in nodes}
        for u, v in edges:
            if v in preds:
                preds[v].append(u)

        # Nodes are already topologically sorted by parse_dsl_to_dag; enforce Kahn order defensively
        id_set = {n["id"] for n in nodes}
        node_map = {n["id"]: n for n in nodes}
        indeg = {nid: sum(1 for p in ps if p in id_set) for nid, ps in preds.items()}
        adj: Dict[str, List[str]] = {nid: [] for nid in id_set}
        for u, v in edges:
            if u in id_set and v in id_set:
                adj[u].append(v)
        queue = [n["id"] for n in nodes if indeg[n["id"]] == 0]
        order: List[str] = []
        qi = 0
        while qi < len(queue):
            u = queue[qi]
            qi += 1
            order.append(u)
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        if len(order) != len(nodes):
            raise ValueError("Cyclic DAG passed to run_dag")

        bufs: Dict[str, np.ndarray] = {inp_id: di_lr.copy()}
        for nid in order:
            n = node_map[nid]
            in_ids = preds.get(nid, [inp_id]) or [inp_id]
            in_bufs = [bufs[p] for p in in_ids if p in bufs]
            if not in_bufs:
                in_bufs = [bufs[inp_id]]
            kind = n.get("kind", "fx")
            if kind == "fx":
                sig = in_bufs[0] if len(in_bufs) == 1 else np.sum(in_bufs, axis=0).astype(np.float32)
                key = n.get("uri") or n["plugin"]
                bufs[nid] = self.run_plugin(key, sig, n.get("params", {}), patch_paths=n.get("patch_paths"))
            elif kind == "mix":
                weights = n.get("weights") or [1.0 / len(in_bufs)] * len(in_bufs)
                acc = np.zeros_like(in_bufs[0], dtype=np.float32)
                for w, b in zip(weights, in_bufs):
                    acc += float(w) * b
                bufs[nid] = acc
            else:
                raise ValueError(f"Unknown DAG node kind: {kind}")
        return bufs[out_id]


def load_di_wav(path: str, target_peak_db: float = -8.0, max_sec: float = 3.5, tail_sec: float = 1.0) -> Tuple[np.ndarray, int, float]:
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    lr = np.vstack([x[:, 0], x[:, 0]]) if x.shape[1] == 1 else x[:, :2].T.copy()
    active_sec = lr.shape[1] / sr
    if max_sec is not None and lr.shape[1] > int(max_sec * sr):
        lr = lr[:, : int(max_sec * sr)]
        fade_n = min(int(0.02 * sr), lr.shape[1])
        lr[:, -fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        active_sec = max_sec
    peak = float(np.max(np.abs(lr)) + 1e-12)
    lr = (lr * (10.0 ** (target_peak_db / 20.0) / peak)).astype(np.float32)
    if tail_sec > 0:
        lr = np.hstack([lr, np.zeros((2, int(tail_sec * sr)), dtype=np.float32)])
    return lr, sr, float(active_sec)


def compute_guitar_psychoacoustics(audio_lr: np.ndarray, sr: int = 48000, active_sec: float = 3.5) -> Dict[str, Any]:
    """Guitar/Bass-native 6-band spectral + dynamics + reverb tail + stereo feature vector for RL reward."""
    act_n = min(audio_lr.shape[1], int(active_sec * sr))
    act = audio_lr[:, :act_n]
    tail = audio_lr[:, act_n:] if audio_lr.shape[1] > act_n else np.zeros((2, 1), dtype=np.float32)
    mono = 0.5 * (act[0] + act[1])
    tail_mono = 0.5 * (tail[0] + tail[1])

    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)) + 1e-12)
    peak = float(np.max(np.abs(act.astype(np.float64))) + 1e-12)
    rms_db = 20.0 * math.log10(rms)
    peak_db = 20.0 * math.log10(peak)
    crest_db = peak_db - rms_db
    tail_rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(tail_mono.astype(np.float64) ** 2)) + 1e-12))
    tail_ratio_db = tail_rms_db - rms_db

    mid = mono
    side = 0.5 * (act[0] - act[1])
    stereo_width = float(np.sqrt(np.mean(side ** 2)) / (np.sqrt(np.mean(mid ** 2)) + 1e-12))

    # 6 guitar/bass-critical spectral bands
    win = np.hanning(2048).astype(np.float32)
    mags = [np.abs(np.fft.rfft(mono[s:s+2048] * win)) for s in range(0, max(1, len(mono) - 2048), 1024) if len(mono[s:s+2048]) == 2048]
    mag = np.mean(mags, axis=0) if mags else np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(2048, 1.0 / sr) if mags else np.fft.rfftfreq(len(mono), 1.0 / sr)
    p = mag ** 2
    ps = float(np.sum(p) + 1e-12)
    centroid_hz = float(np.sum(freqs * mag) / (np.sum(mag) + 1e-12))
    flatness = float(np.exp(np.mean(np.log(mag + 1e-12))) / (np.mean(mag) + 1e-12))

    bands = [
        float(np.sum(p[freqs < 120]) / ps),                        # sub
        float(np.sum(p[(freqs >= 120) & (freqs < 300)]) / ps),     # low
        float(np.sum(p[(freqs >= 300) & (freqs < 800)]) / ps),     # low_mid
        float(np.sum(p[(freqs >= 800) & (freqs < 2500)]) / ps),    # high_mid (bite/bark)
        float(np.sum(p[(freqs >= 2500) & (freqs < 6000)]) / ps),   # presence
        float(np.sum(p[freqs >= 6000]) / ps),                      # fizz/air
    ]
    is_valid = not (rms_db < -65.0 or peak_db > 15.0 or (tail_ratio_db > 4.0 and tail_rms_db > -25.0))
    return {
        "valid": is_valid,
        "rms_db": round(rms_db, 2),
        "peak_db": round(peak_db, 2),
        "crest_db": round(crest_db, 2),
        "centroid_hz": round(centroid_hz, 1),
        "flatness": round(flatness, 4),
        "tail_vs_body_db": round(tail_ratio_db, 2),
        "stereo_width": round(stereo_width, 4),
        "bands_6": [round(b, 4) for b in bands],
    }


def split_active_tail_mr_stft(a_lr: np.ndarray, b_lr: np.ndarray, sr: int = 48000, active_sec: float = 3.5) -> Tuple[float, float]:
    """Separate active-body MR-STFT (EQ/drive/cab) and tail MR-STFT (reverb/delay decay)."""
    def _mr(x, y):
        n = min(len(x), len(y))
        if n < 512:
            return 0.0
        xn = x[:n] / (np.sqrt(np.mean(x[:n] ** 2)) + 1e-8)
        yn = y[:n] / (np.sqrt(np.mean(y[:n] ** 2)) + 1e-8)
        tot = 0.0
        for nfft in (512, 2048):
            hop = nfft // 2
            win = np.hanning(nfft).astype(np.float32)
            d = [np.mean(np.abs(np.log1p(np.abs(np.fft.rfft(xn[s:s+nfft]*win))) - np.log1p(np.abs(np.fft.rfft(yn[s:s+nfft]*win)))))
                 for s in range(0, max(1, n - nfft), hop) if s + nfft <= n]
            if d:
                tot += float(np.mean(d))
        return tot / 2.0

    am = 0.5 * (a_lr[0] + a_lr[1])
    bm = 0.5 * (b_lr[0] + b_lr[1])
    act_n = min(len(am), len(bm), int(active_sec * sr))
    d_act = _mr(am[:act_n], bm[:act_n])
    # Tail distance uses body-normalized scaling so dry vs wet tail difference is preserved!
    rms_a = float(np.sqrt(np.mean(am[:act_n] ** 2)) + 1e-8)
    rms_b = float(np.sqrt(np.mean(bm[:act_n] ** 2)) + 1e-8)
    ta = am[act_n:] / rms_a
    tb = bm[act_n:] / rms_b
    nt = min(len(ta), len(tb))
    if nt >= 1024:
        win = np.hanning(1024).astype(np.float32)
        d_tail = float(np.mean([
            np.mean(np.abs(np.log1p(10.0 * np.abs(np.fft.rfft(ta[s:s+1024]*win))) - np.log1p(10.0 * np.abs(np.fft.rfft(tb[s:s+1024]*win)))))
            for s in range(0, nt - 1024, 512)
        ]))
    else:
        d_tail = 0.0
    return d_act, d_tail
