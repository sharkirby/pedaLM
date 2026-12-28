"""
Isomorphic Staging Registry for External-Asset-Backed LV2 Devices
(Neural Amp Modeler `.nam`, AIDA-X `.json`/`.aidax`, MOD Cabinet Loader IRs, MOD Convolution Loader IRs).

Design goals:
  1. 100% isomorphic with native LV2 plugins: every bound (plugin + asset file) gets a first-class
     `uri`, `name`, `group`, `ports`, and `patch_paths` entry so `LV2LinuxEngine.resolve/run_plugin/
     run_serial_chain/run_dag`, `sp_dsl`, and `card_pipeline.common.Device` operate seamlessly.
  2. Strictly isolated in a staging manifest (NOT injected into `v5_124_uris.json` or active training/demo pools).
  3. Explicitly records tunability tier & license provenance on every entry so downstream training/release
     pipelines can filter clean open-source assets vs local-research-only assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

NAM_BASE_URI = "http://github.com/mikeoliphant/neural-amp-modeler-lv2"
NAM_PROP_URI = "http://github.com/mikeoliphant/neural-amp-modeler-lv2#model"

AIDAX_BASE_URI = "http://aidadsp.cc/plugins/aidadsp-bundle/rt-neural-generic"
AIDAX_PROP_URI = "http://aidadsp.cc/plugins/aidadsp-bundle/rt-neural-generic#json"

CAB_LOADER_BASE_URI = "https://mod.audio/plugins/CabinetLoader"
CAB_LOADER_PROP_URI = "https://mod.audio/plugins/CabinetLoader#irfile"

CONV_LOADER_BASE_URI = "https://mod.audio/plugins/ConvolutionLoader"
CONV_LOADER_PROP_URI = "https://mod.audio/plugins/ConvolutionLoader#irfile"

PEDAL_KW = (
    "ts9", "ts808", "klon", "rat", "muff", "fuzz", "sd-1", "sd1", "bd-2", "od",
    "overdrive", "boost", "drive", "dist", "pedal", "tubescreamer", "screamer",
)


def _slug(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip()).strip("_").lower()
    if len(s) > 56:
        h = hashlib.md5(text.encode("utf-8")).hexdigest()[:6]
        s = f"{s[:56].rstrip('_')}_{h}"
    return s or "unnamed"


def _pretty_title(stem: str) -> str:
    s = re.sub(r"[_\-]+", " ", stem).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def make_aidax_spec(
    model_path: Path,
    *,
    display_name: Optional[str] = None,
    license_tag: str = "GPL-3.0-or-later",
    source: str = "mod_desktop_bundled",
    redistributable: bool = True,
) -> Dict[str, Any]:
    stem = model_path.stem
    clean = re.sub(r"_deerinkstudios$", "", stem, flags=re.IGNORECASE)
    name = display_name or f"AIDA-X {_pretty_title(clean).title()}"
    # Check whether the AIDA-X JSON uses parametric inputs (in_rate / input_size > 1)
    hide_ports = ["NETBYPASS", "EQBYPASS", "DCBLOCKER", "ANTIALIASING", "enabled"]
    try:
        j = json.loads(model_path.read_text(encoding="utf-8"))
        in_size = int(j.get("in_shape", [1, 1, 1])[-1]) if isinstance(j.get("in_shape"), list) else int(j.get("input_size", 1))
        if in_size <= 1:
            hide_ports.extend(["PARAM1", "PARAM2"])
    except Exception:
        hide_ports.extend(["PARAM1", "PARAM2"])

    return {
        "uri": f"pedalm://asset/aida-x/{_slug(stem)}",
        "name": name,
        "base_uri": AIDAX_BASE_URI,
        "group": "amp_cab_sim",
        "brand": "AIDA-X",
        "patch_paths": {AIDAX_PROP_URI: str(model_path.resolve())},
        "fixed_params": {"NETBYPASS": 0.0, "EQBYPASS": 0.0, "DCBLOCKER": 1.0, "enabled": 1.0},
        "hide_ports": hide_ports,
        "asset_meta": {
            "kind": "aidax_amp_model",
            "tunability": "high_eq_amp",
            "file_path": str(model_path.resolve()),
            "source": source,
            "license": license_tag,
            "redistributable": redistributable,
        },
    }


def make_nam_spec(
    model_path: Path,
    *,
    display_name: Optional[str] = None,
    license_tag: str = "GPL-3.0-community",
    source: str = "user_nam",
    redistributable: bool = False,
) -> Dict[str, Any]:
    stem = model_path.stem
    low = stem.lower()
    is_pedal = any(k in low for k in PEDAL_KW) and not any(
        a in low for a in (
            "amp", "5150", "6505", "jcm", "jvm", "plexi", "fender", "mesa", "mark",
            "vox", "ceriatone", "dumble", "tw40", "marshall", "soldano", "engl",
            "friedman", "bogner", "orange", "hiwatt", "laney", "ampeg", "svt", "cab",
        )
    )
    group = "stompbox_drive" if is_pedal else "amp_cab_sim"
    name = display_name or f"NAM {_pretty_title(stem)}"
    return {
        "uri": f"pedalm://asset/nam/{_slug(stem)}",
        "name": name,
        "base_uri": NAM_BASE_URI,
        "group": group,
        "brand": "NAM",
        "patch_paths": {NAM_PROP_URI: str(model_path.resolve())},
        "fixed_params": {"quality_scale": 0.0},
        "hide_ports": ["quality_scale"],
        "asset_meta": {
            "kind": "nam_capture",
            "tunability": "low_io_trim_only",
            "file_path": str(model_path.resolve()),
            "source": source,
            "license": license_tag,
            "redistributable": redistributable,
        },
    }


def make_cab_ir_spec(
    ir_path: Path,
    *,
    display_name: Optional[str] = None,
    license_tag: str = "UNKNOWN_LOCAL_ONLY",
    source: str = "user_cab_ir",
    redistributable: bool = False,
) -> Dict[str, Any]:
    stem = ir_path.stem
    name = display_name or f"CabIR {_pretty_title(stem)}"
    return {
        "uri": f"pedalm://asset/cab-ir/{_slug(stem)}",
        "name": name,
        "base_uri": CAB_LOADER_BASE_URI,
        "group": "amp_cab_sim",
        "brand": "MOD Cabinet Loader",
        "patch_paths": {CAB_LOADER_PROP_URI: str(ir_path.resolve())},
        "fixed_params": {"lv2_enabled": 1.0},
        "default_params": {"level": -6.0},
        "hide_ports": ["lv2_enabled"],
        "asset_meta": {
            "kind": "cabinet_ir",
            "tunability": "low_level_only",
            "file_path": str(ir_path.resolve()),
            "source": source,
            "license": license_tag,
            "redistributable": redistributable,
        },
    }


def make_conv_ir_spec(
    ir_path: Path,
    *,
    display_name: Optional[str] = None,
    license_tag: str = "ISC",
    source: str = "mod_desktop_bundled",
    redistributable: bool = True,
) -> Dict[str, Any]:
    stem = ir_path.stem
    name = display_name or f"ConvIR {_pretty_title(stem).title()}"
    return {
        "uri": f"pedalm://asset/conv-ir/{_slug(stem)}",
        "name": name,
        "base_uri": CONV_LOADER_BASE_URI,
        "group": "ambient_mod_fx",
        "brand": "MOD Convolution Loader",
        "patch_paths": {CONV_LOADER_PROP_URI: str(ir_path.resolve())},
        "fixed_params": {"lv2_enabled": 1.0, "trails": 1.0, "buffered": 0.0},
        "default_params": {"drylevel": 0.0, "wetlevel": -14.0},
        "hide_ports": ["lv2_enabled", "trails", "buffered"],
        "asset_meta": {
            "kind": "convolution_reverb_ir",
            "tunability": "medium_mix_hpf",
            "file_path": str(ir_path.resolve()),
            "source": source,
            "license": license_tag,
            "redistributable": redistributable,
        },
    }


def discover_staging_assets(
    lv2_env_dir: Path,
    nam_dir: Optional[Path] = None,
    cab_ir_dir: Optional[Path] = None,
    conv_ir_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Build isomorphic staging device specs from bundled MOD Linux assets + optional external directories."""
    specs: List[Dict[str, Any]] = []
    seen_uris = set()

    def _add(spec: Dict[str, Any]) -> None:
        if spec["uri"] not in seen_uris:
            seen_uris.add(spec["uri"])
            specs.append(spec)

    mod_root = lv2_env_dir / "mod_desktop_linux"
    if mod_root.exists():
        # 1. Bundled AIDA-X models (rt-neural-generic.lv2/models/**/*.json)
        for jp in sorted(mod_root.rglob("rt-neural-generic.lv2/models/**/*.json")):
            _add(make_aidax_spec(jp))
        # 2. Bundled Convolution Loader reverb IRs
        for ip in sorted(mod_root.rglob("MOD-ConvolutionLoader.lv2/*.flac")) + sorted(mod_root.rglob("MOD-ConvolutionLoader.lv2/*.wav")):
            _add(make_conv_ir_spec(ip))

    if nam_dir and nam_dir.exists():
        for np_file in sorted(nam_dir.rglob("*.nam")):
            _add(make_nam_spec(np_file))

    if cab_ir_dir and cab_ir_dir.exists():
        for ir_file in sorted(list(cab_ir_dir.rglob("*.wav")) + list(cab_ir_dir.rglob("*.WAV")) + list(cab_ir_dir.rglob("*.flac"))):
            _add(make_cab_ir_spec(ir_file))

    if conv_ir_dir and conv_ir_dir.exists():
        for ir_file in sorted(list(conv_ir_dir.rglob("*.wav")) + list(conv_ir_dir.rglob("*.flac"))):
            _add(make_conv_ir_spec(ir_file, license_tag="UNKNOWN_LOCAL_ONLY", source="user_conv_ir", redistributable=False))

    return specs


def main() -> None:
    ap = argparse.ArgumentParser(description="Build isomorphic staging manifest for NAM / AIDA-X / IR LV2 devices")
    ap.add_argument("--lv2-env-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--nam-dir", default="", help="Optional directory containing .nam files")
    ap.add_argument("--cab-ir-dir", default="", help="Optional directory containing cabinet IR .wav/.flac files")
    ap.add_argument("--conv-ir-dir", default="", help="Optional directory containing reverb/FX IR files")
    ap.add_argument("--out", default="", help="Output JSON manifest (default: <lv2-env-dir>/staging_asset_devices.json)")
    args = ap.parse_args()

    env_dir = Path(args.lv2_env_dir)
    specs = discover_staging_assets(
        env_dir,
        nam_dir=Path(args.nam_dir) if args.nam_dir else None,
        cab_ir_dir=Path(args.cab_ir_dir) if args.cab_ir_dir else None,
        conv_ir_dir=Path(args.conv_ir_dir) if args.conv_ir_dir else None,
    )
    out_path = Path(args.out) if args.out else (env_dir / "staging_asset_devices.json")
    payload = {
        "schema_version": "pedalm.asset_devices.v1",
        "pool_status": "staging_isolated_not_in_v5_124",
        "count": len(specs),
        "devices": specs,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(specs)} isomorphic staging asset devices to {out_path}")
    for s in specs[:12]:
        print(f"  [{s['group']:14s}] {s['name']:36s} | {s['uri']} | tunability={s['asset_meta']['tunability']}")


if __name__ == "__main__":
    main()
