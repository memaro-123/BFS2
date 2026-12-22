#!/usr/bin/env python3
"""Task 6: BIAS FX 2 Windows preset harvester & schema mapper."""

from __future__ import annotations

import argparse
import glob
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from audio_utils import setup_failure_logger

SEARCH_PATTERNS = [
    "/mnt/c/Users/*/Documents/PositiveGrid",
    "/mnt/c/Users/*/OneDrive/Documents/PositiveGrid",
    "/mnt/c/Users/Public/Documents/PositiveGrid",
    "/mnt/c/ProgramData/PositiveGrid",
    "/mnt/c/Program Files/PositiveGrid",
    "/mnt/c/Users/andre/Documents/PositiveGrid",
    "/mnt/c/Users/*/AppData/Roaming/PositiveGrid",
]

CATEGORY_NORMALIZATION = {
    "DRIVE": "Overdrive/Distortion",
    "DISTORTION": "Overdrive/Distortion",
    "BOOST": "Overdrive/Distortion",
    "MODULATION": "Modulation",
    "MOD": "Modulation",
    "DELAY": "Delay",
    "REVERB": "Reverb",
    "EQ": "EQ",
    "COMPRESSOR": "Compressor",
    "NOISE GATE": "Noise Gate",
    "PITCH/FILTER": "Pitch/Filter",
    "AMP": "Amp",
    "CABINET": "Cabinet",
}


def discover_positivegrid_jsons() -> list[Path]:
    """Recursively find all .json files across configured Windows PositiveGrid roots."""
    roots: list[Path] = []
    for pattern in SEARCH_PATTERNS:
        for match in glob.glob(pattern):
            p = Path(match)
            if p.exists() and p.is_dir():
                roots.append(p)

    seen_roots: set[Path] = set()
    unique_roots: list[Path] = []
    for r in sorted(roots):
        rr = r.resolve()
        if rr not in seen_roots:
            seen_roots.add(rr)
            unique_roots.append(r)

    json_files: list[Path] = []
    seen_files: set[Path] = set()
    for root in unique_roots:
        for jp in root.rglob("*.json"):
            if jp.is_file():
                rjp = jp.resolve()
                if rjp not in seen_files:
                    seen_files.add(rjp)
                    json_files.append(jp)
    return sorted(json_files)


def load_catalog_metadata(json_files: list[Path], logger) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load official Positive Grid device lists (FxList, AmpList, cabFx2List) if present."""
    fx_meta: dict[str, dict[str, Any]] = {}
    amp_meta: dict[str, dict[str, Any]] = {}
    cab_meta: dict[str, dict[str, Any]] = {}

    for jp in json_files:
        name = jp.name.lower()
        try:
            if name == "fxlist.json":
                data = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
                for group in data.get("BIAS_FX_2", []):
                    group_cat = CATEGORY_NORMALIZATION.get(
                        str(group.get("category", "")).upper(),
                        group.get("category", "FX"),
                    )
                    for item in group.get("fxList", []):
                        dsp_id = item.get("dspId")
                        if dsp_id:
                            fx_meta[dsp_id] = {
                                "name": item.get("displayName", dsp_id),
                                "type": group_cat,
                                "sub_category": item.get("category", ""),
                                "store_category": item.get("storeCategory", "Fx"),
                            }
            elif name == "amplist.json":
                data = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
                for section in ("BIAS_AMP", "BIAS_AMP_2", "BIAS_FX_2"):
                    for group in data.get(section, []):
                        for item in group.get("ampList", []):
                            dsp_id = item.get("dspId")
                            if dsp_id:
                                amp_meta[dsp_id] = {
                                    "name": item.get("displayName", dsp_id),
                                    "type": "Amp",
                                    "sub_category": item.get("category", group.get("category", "")),
                                    "source": section,
                                }
            elif name == "cabfx2list.json":
                data = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, list):
                    for group in data:
                        for cab in group.get("cabs", []):
                            uuid = cab.get("uuid")
                            if uuid:
                                cab_meta[uuid] = {
                                    "name": cab.get("name", uuid),
                                    "type": "Cabinet",
                                    "sub_category": cab.get("category", ""),
                                    "description": cab.get("description", ""),
                                    "value": cab.get("value"),
                                }
        except Exception as exc:
            logger.info("Catalog JSON parse failed %s | %s", jp, exc)

    combined = {}
    combined.update(fx_meta)
    combined.update(amp_meta)
    return combined, cab_meta


def infer_device_type(dsp_id: str, amp_type: str | None, catalog: dict[str, dict[str, Any]]) -> str:
    """Determine canonical device category from catalog metadata or dspId heuristics."""
    if amp_type == "AmpCab" or "cab" in dsp_id.lower():
        return "Cabinet"
    if dsp_id in catalog:
        return catalog[dsp_id]["type"]
    low = dsp_id.lower()
    if "biasamp" in low or amp_type == "AmpHead" or low.startswith("bias.preamp") or "poweramp" in low or "transformer" in low:
        return "Amp"
    if any(k in low for k in ("drive", "dist", "ts9", "klon", "fuzz", "boost", "rat", "muff", "ds1", "metal")):
        return "Overdrive/Distortion"
    if "eq" in low or "tonestack" in low:
        return "EQ"
    if any(k in low for k in ("delay", "echo", "pingpong")):
        return "Delay"
    if any(k in low for k in ("reverb", "spring", "hall", "plate", "ambient", "room")):
        return "Reverb"
    if any(k in low for k in ("chorus", "flang", "phas", "trem", "vibrato", "rotary", "leslie", "mod")):
        return "Modulation"
    if "gate" in low:
        return "Noise Gate"
    if "comp" in low:
        return "Compressor"
    if any(k in low for k in ("wah", "pitch", "oct", "filter")):
        return "Pitch/Filter"
    return "Other"


def _iter_sigpath_blocks(blocks: Any):
    """Yield signal-chain block dicts recursively (handles splitters/mixers with nested channels)."""
    if isinstance(blocks, list):
        for b in blocks:
            if isinstance(b, dict):
                yield b
                if "channels" in b and isinstance(b["channels"], list):
                    for ch in b["channels"]:
                        if isinstance(ch, dict) and "sigPath" in ch:
                            yield from _iter_sigpath_blocks(ch["sigPath"])
                        elif isinstance(ch, list):
                            yield from _iter_sigpath_blocks(ch)
                if "sigPath" in b:
                    yield from _iter_sigpath_blocks(b["sigPath"])
    elif isinstance(blocks, dict):
        if "items" in blocks:
            yield from _iter_sigpath_blocks(blocks["items"])
        elif "blocks" in blocks:
            yield from _iter_sigpath_blocks(blocks["blocks"])


def _update_param_stats(param_stats: dict[str, dict[str, Any]], key: str, value: Any) -> None:
    """Update min/max/type/default statistics for a single parameter key."""
    entry = param_stats[key]
    if isinstance(value, bool):
        dtype = "bool"
        num_val = float(int(value))
    elif isinstance(value, int):
        dtype = "int"
        num_val = float(value)
    elif isinstance(value, float):
        dtype = "float"
        num_val = value
    else:
        dtype = type(value).__name__
        num_val = None

    entry["types"].add(dtype)
    if entry["default_samples"] is None and value is not None:
        entry["default_samples"] = value
    if num_val is not None:
        entry["min"] = num_val if entry["min"] is None else min(entry["min"], num_val)
        entry["max"] = num_val if entry["max"] is None else max(entry["max"], num_val)
        entry["count"] += 1


def extract_blocks_from_preset(
    data: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    devices: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Extract all FX/Amp/Cab blocks from a preset JSON and update device schema stats."""
    chain_summary: list[dict[str, Any]] = []

    def record_block(block: dict[str, Any], scope: str) -> None:
        dsp_id = str(block.get("dspId") or block.get("id") or "").strip()
        if not dsp_id:
            return
        amp_type = block.get("AmpType")
        model_id = (
            block.get("ampId")
            or block.get("modId")
            or block.get("delayId")
            or block.get("id")
            or dsp_id
        )
        # Disambiguate BiasAmp2 head vs cab blocks in catalog
        catalog_key = f"{dsp_id}:{amp_type}" if (dsp_id == "BiasAmp2" and amp_type) else dsp_id
        dev_type = infer_device_type(dsp_id, amp_type, catalog)
        model_name = catalog.get(str(model_id), {}).get("name") or catalog.get(dsp_id, {}).get("name") or block.get("name") or block.get("ModulePresetName") or dsp_id

        dev = devices.setdefault(
            catalog_key,
            {
                "id": dsp_id,
                "catalog_key": catalog_key,
                "type": dev_type,
                "name": catalog.get(dsp_id, {}).get("name", model_name),
                "amp_type": amp_type,
                "model_ids": set(),
                "model_names": set(),
                "occurrences": 0,
                "params": defaultdict(lambda: {"types": set(), "min": None, "max": None, "default_samples": None, "count": 0}),
            },
        )
        dev["occurrences"] += 1
        if model_id:
            dev["model_ids"].add(str(model_id))
        if model_name:
            dev["model_names"].add(str(model_name))

        raw_params = block.get("param") if "param" in block else block.get("params")
        param_keys: list[str] = []
        if isinstance(raw_params, list):
            for idx, p in enumerate(raw_params):
                if isinstance(p, dict):
                    pkey = f"param_{p.get('id', idx)}"
                    pval = p.get("value")
                else:
                    pkey = f"param_{idx}"
                    pval = p
                param_keys.append(pkey)
                _update_param_stats(dev["params"], pkey, pval)
        elif isinstance(raw_params, dict):
            for pkey, pval in raw_params.items():
                param_keys.append(str(pkey))
                _update_param_stats(dev["params"], str(pkey), pval)

        chain_summary.append(
            {
                "scope": scope,
                "dspId": dsp_id,
                "type": dev_type,
                "AmpType": amp_type,
                "model_id": str(model_id),
                "active": block.get("active", block.get("isActive")),
                "param_count": len(param_keys),
            }
        )

    if "sigPath" in data:
        for b in _iter_sigpath_blocks(data["sigPath"]):
            record_block(b, "fx2_sigPath")

    for emb in data.get("embedded", []) if isinstance(data.get("embedded"), list) else []:
        if isinstance(emb, dict) and "ampData" in emb:
            amp_blocks = emb.get("ampData", {}).get("sigPath", {}).get("blocks", {})
            for b in _iter_sigpath_blocks(amp_blocks):
                record_block(b, "embedded_BiasAmp2")

    return chain_summary


def build_rig_config_template(devices_out: dict[str, Any]) -> dict[str, Any]:
    """Map discovered BIAS FX 2 devices and parameters into the 24 Canonical Control Slots."""
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for key, info in devices_out.items():
        by_type[info["type"]].append(info)
    for lst in by_type.values():
        lst.sort(key=lambda x: (-x["occurrences"], x["id"]))

    def pick_ids(types: list[str], limit: int = 8) -> list[str]:
        picked: list[str] = []
        for t in types:
            for item in by_type.get(t, []):
                if item["id"] not in picked:
                    picked.append(item["id"])
                if len(picked) >= limit:
                    return picked
        return picked

    slot_specs = [
        # 0-3: Pre-FX / Overdrive
        (0, "Pre-FX/OD", "Compressor / Sustain", ["Compressor"], "param_0"),
        (1, "Pre-FX/OD", "Overdrive / Boost Drive", ["Overdrive/Distortion"], "param_0"),
        (2, "Pre-FX/OD", "Overdrive / Distortion Tone", ["Overdrive/Distortion"], "param_1"),
        (3, "Pre-FX/OD", "Overdrive / Output Level", ["Overdrive/Distortion", "Pitch/Filter"], "param_2"),
        # 4-9: Amp Core
        (4, "Amp Core", "Amp Gain / Preamp Drive", ["Amp"], "param_0"),
        (5, "Amp Core", "Amp Bass EQ", ["Amp", "EQ"], "param_1"),
        (6, "Amp Core", "Amp Mid EQ", ["Amp", "EQ"], "param_2"),
        (7, "Amp Core", "Amp Treble EQ", ["Amp", "EQ"], "param_3"),
        (8, "Amp Core", "Amp Presence", ["Amp"], "param_4"),
        (9, "Amp Core", "Amp Master Volume", ["Amp"], "param_5"),
        # 10-13: Amp Secondary / Cab
        (10, "Amp Secondary/Cab", "Post-Amp Graphic/Parametric EQ", ["EQ"], "param_0"),
        (11, "Amp Secondary/Cab", "Cab Model / Speaker Selection", ["Cabinet"], "param_0"),
        (12, "Amp Secondary/Cab", "Cab Mic Type & Position", ["Cabinet"], "param_4"),
        (13, "Amp Secondary/Cab", "Cab Mic Blend / Low-High Cut", ["Cabinet"], "param_7"),
        # 14-19: Mod / Delay
        (14, "Mod/Delay", "Modulation Rate / Speed", ["Modulation"], "param_0"),
        (15, "Mod/Delay", "Modulation Depth / Intensity", ["Modulation"], "param_1"),
        (16, "Mod/Delay", "Modulation Mix", ["Modulation"], "param_2"),
        (17, "Mod/Delay", "Delay Time", ["Delay"], "param_0"),
        (18, "Mod/Delay", "Delay Feedback", ["Delay"], "param_1"),
        (19, "Mod/Delay", "Delay Mix", ["Delay"], "param_2"),
        # 20-23: Reverb / Gate
        (20, "Reverb/Gate", "Reverb Decay / Size", ["Reverb"], "param_0"),
        (21, "Reverb/Gate", "Reverb Tone / Damping", ["Reverb"], "param_1"),
        (22, "Reverb/Gate", "Reverb Mix", ["Reverb"], "param_2"),
        (23, "Reverb/Gate", "Noise Gate Threshold", ["Noise Gate"], "param_0"),
    ]

    slots = []
    for slot_idx, group, role, types, default_param in slot_specs:
        cands = pick_ids(types, limit=8)
        param_ranges = {}
        for cid in cands[:3]:
            for dev in devices_out.values():
                if dev["id"] == cid and default_param in dev["params"]:
                    pinfo = dev["params"][default_param]
                    param_ranges[cid] = {
                        "param_key": default_param,
                        "min": pinfo["min"],
                        "max": pinfo["max"],
                        "default": pinfo["default"],
                    }
                    break
        slots.append(
            {
                "slot": slot_idx,
                "group": group,
                "role": role,
                "device_types": types,
                "candidate_dsp_ids": cands,
                "default_param_key": default_param,
                "observed_ranges": param_ranges,
            }
        )

    return {
        "schema_version": "1.0",
        "num_canonical_slots": 24,
        "slot_groups": {
            "0-3": "Pre-FX/OD",
            "4-9": "Amp Core",
            "10-13": "Amp Secondary/Cab",
            "14-19": "Mod/Delay",
            "20-23": "Reverb/Gate",
        },
        "slots": slots,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Scrape BIAS FX 2 presets and generate schema catalog.")
    parser.add_argument("--out-dir", type=Path, default=root / "dataset_ready")
    args = parser.parse_args()

    logger = setup_failure_logger(root / "failed_files.log")
    out_dir = args.out_dir
    ref_dir = out_dir / "reference_presets"
    ref_dir.mkdir(parents=True, exist_ok=True)

    json_files = discover_positivegrid_jsons()
    print(f"Discovered {len(json_files)} JSON files under Windows PositiveGrid directories.")

    catalog, cab_meta = load_catalog_metadata(json_files, logger)
    devices: dict[str, dict[str, Any]] = {}
    sample_chains: list[dict[str, Any]] = []
    clean_presets: list[tuple[int, str, Path]] = []

    parsed_presets = 0
    for jp in json_files:
        if jp.name.lower() in {"fxlist.json", "amplist.json", "cabfx2list.json", "meta.json", "cate.json"}:
            continue
        try:
            data = json.loads(jp.read_text(encoding="utf-8", errors="ignore"))
        except Exception as exc:
            logger.info("BIAS JSON parse failed %s | %s", jp, exc)
            continue

        if not isinstance(data, dict) or ("sigPath" not in data and "embedded" not in data):
            continue

        parsed_presets += 1
        chain = extract_blocks_from_preset(data, catalog, devices)
        if chain and len(sample_chains) < 5:
            sample_chains.append(
                {
                    "preset_name": data.get("name", jp.parent.name),
                    "source_file": str(jp),
                    "top_level_keys": sorted(data.keys()),
                    "signal_chain": chain,
                }
            )

        # Track compact BIAS FX 2 presets (have sigPath list with 4-10 blocks) as reference templates
        sp = data.get("sigPath")
        if isinstance(sp, list) and 4 <= len(sp) <= 10:
            pname = str(data.get("name") or jp.parent.name)
            clean_presets.append((len(sp), pname, jp))

    # Serialize devices cleanly
    devices_out: dict[str, Any] = {}
    for key, info in sorted(devices.items()):
        params_out = {}
        for pkey, pstat in sorted(info["params"].items()):
            params_out[pkey] = {
                "types": sorted(pstat["types"]),
                "min": pstat["min"],
                "max": pstat["max"],
                "default": pstat["default_samples"],
                "observations": pstat["count"],
            }
        devices_out[key] = {
            "id": info["id"],
            "type": info["type"],
            "name": info["name"],
            "amp_type": info["amp_type"],
            "model_ids": sorted(info["model_ids"]),
            "model_names": sorted(info["model_names"]),
            "occurrences": info["occurrences"],
            "params": params_out,
        }

    # Include catalog-only devices that may not appear in scanned presets
    catalog_summary = {
        "fx_and_amp_entries": len(catalog),
        "cab_entries": len(cab_meta),
        "devices_from_catalog": catalog,
        "cabinets_from_catalog": cab_meta,
    }

    schema_catalog = {
        "scanned_json_files": len(json_files),
        "parsed_preset_files": parsed_presets,
        "unique_device_blocks": len(devices_out),
        "devices": devices_out,
        "sample_signal_chains": sample_chains,
        "official_catalog_metadata": catalog_summary,
    }

    catalog_path = out_dir / "bias_schema_catalog.json"
    catalog_path.write_text(json.dumps(schema_catalog, indent=2), encoding="utf-8")

    rig_template = build_rig_config_template(devices_out)
    rig_path = out_dir / "rig_config_template.json"
    rig_path.write_text(json.dumps(rig_template, indent=2), encoding="utf-8")

    # Copy 5 clean, minimal factory/user presets to reference_presets/
    clean_presets.sort(key=lambda x: (x[0], x[1]))
    copied_refs = 0
    used_names: set[str] = set()
    for _, pname, src_path in clean_presets:
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in pname).strip("_") or "preset"
        if safe in used_names:
            continue
        used_names.add(safe)
        copied_refs += 1
        dst_path = ref_dir / f"ref_{copied_refs:02d}_{safe[:40]}.json"
        shutil.copy2(src_path, dst_path)
        if copied_refs >= 5:
            break

    print(
        f"Parsed {parsed_presets} presets -> {len(devices_out)} unique device blocks. "
        f"Wrote {catalog_path.name}, {rig_path.name}, and {copied_refs} reference presets."
    )


if __name__ == "__main__":
    main()
