"""Diff paired user-exported BIAS presets (one-knob-change pairs) and verdict
the slot-map hypotheses in ``rendering/config.py`` against the changed fields.

Exports may be inner presets (top-level ``sigPath``/``embedded``) or full
outer presets (``appModel...presetData`` string); both normalize to inner.
Volatile fields (UUIDs, preset name) are ignored. Scenes copies are reported
separately and never count as primary evidence.

Optional ``--render-check`` (Windows): wrap each exported inner preset into a
template outer, plugin-load it, readback-check prominent params, and render
one DI clip. This proves the exported rig *works* in our wrapper context and
that sigPath edits (not mirrored embedded values) are audible where relevant.
"""
import json

from . import config

VOLATILE_KEYS = {"id", "uniqueid"}

# pair_id, file_a (low/off), file_b (high/on), kind
PAIRS = [
    ("gain", "gain_min.json", "gain_max.json", "param"),
    ("cabmic", "cabmic_min.json", "cabmic_max.json", "param"),
    ("drive", "bank2_drive_off.json", "bank2_drive_on.json", "insert"),
]

# Expected primary leaf paths per pair, derived from current config hypotheses.
def expected_paths(pair_id):
    if pair_id == "gain":
        return {"sigPath:AmpHead.param[0]", "embedded:bias.preamp.params[13]"}
    if pair_id == "cabmic":
        return {f"sigPath:AmpCab.param[{config.SLOT13_CAB_PARAM}]"}
    return set()


def normalize(obj):
    """Return inner preset dict from an exported JSON object (either format)."""
    if isinstance(obj, dict) and "sigPath" in obj:
        return obj
    try:
        inner = obj["appModel"]["project"]["liveSigPath"]["presetData"]
        return json.loads(inner)
    except Exception:
        raise ValueError("unrecognized preset export format (no sigPath / presetData)")


def load_export(path):
    return normalize(json.load(open(path, "r", encoding="utf-8")))


def _flatten(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in VOLATILE_KEYS:
                continue
            if path == "" and k == "name":
                continue
            _flatten(v, f"{path}.{k}" if path else k, out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _flatten(v, f"{path}[{i}]", out)
    else:
        out[path] = obj
    return out


def _module_label(inner, idx):
    mods = inner.get("sigPath", [])
    if idx >= len(mods):
        return "?"
    mod = mods[idx]
    kind = mod.get("AmpType") or mod.get("dspId", "?")
    return kind


def _param_id(inner, module_idx, param_idx):
    try:
        return inner["sigPath"][module_idx]["param"][param_idx].get("id", param_idx)
    except Exception:
        return param_idx


def _emb_param_id(inner, block_idx, param_idx):
    try:
        items = inner["embedded"][0]["ampData"]["sigPath"]["blocks"]["items"]
        return items[block_idx]["params"][param_idx].get("id", param_idx)
    except Exception:
        return param_idx


def _emb_block_id(inner, block_idx):
    try:
        return inner["embedded"][0]["ampData"]["sigPath"]["blocks"]["items"][block_idx]["id"]
    except Exception:
        return "?"


def label_path(raw_path, inner_a, inner_b):
    """Turn a flattened leaf path into a semantic primary path where possible."""
    parts = raw_path.split(".")
    # sigPath[i].param[j].value / sigPath[i].active / sigPath[i].dspId ...
    if parts[0].startswith("sigPath["):
        try:
            mod_idx = int(parts[0][len("sigPath["):-1])
        except ValueError:
            return raw_path
        label = _module_label(inner_a, mod_idx)
        if len(parts) >= 3 and parts[1].startswith("param["):
            try:
                p_idx = int(parts[1][len("param["):-1])
            except ValueError:
                p_idx = parts[1]
            return f"sigPath:{label}.param[{_param_id(inner_a, mod_idx, p_idx)}]"
        return f"sigPath:{label}." + ".".join(parts[1:])
    # embedded[0].ampData.sigPath.blocks.items[i].params[j].value
    if parts[0].startswith("embedded[") and len(parts) >= 6 and parts[-2].startswith("params["):
        try:
            b_idx = int(parts[4][len("items["):-1])
            p_idx = int(parts[5][len("params["):-1])
            return f"embedded:{_emb_block_id(inner_a, b_idx)}.params[{_emb_param_id(inner_a, b_idx, p_idx)}]"
        except Exception:
            return raw_path
    return raw_path


def diff_pair(inner_a, inner_b):
    fa = _flatten(inner_a, "", {})
    fb = _flatten(inner_b, "", {})
    entries = []
    for key in sorted(set(fa) | set(fb)):
        va, vb = fa.get(key), fb.get(key)
        if va == vb:
            continue
        where = "scenes" if key.startswith("scenes") else "primary"
        entries.append({"where": where, "raw": key, "label": label_path(key, inner_a, inner_b),
                        "a": va, "b": vb})
    return entries


def verdict(pair_id, entries, inner_a, inner_b):
    primary = {e["label"] for e in entries if e["where"] == "primary"}
    if pair_id == "drive":
        sig_a = [m["dspId"] for m in inner_a["sigPath"]]
        sig_b = [m["dspId"] for m in inner_b["sigPath"]]
        added = [d for d in sig_b if d not in sig_a]
        removed = [d for d in sig_a if d not in sig_b]
        known = set(config.PEDALS.values())
        if len(added) == 1 and not removed and added[0] in known:
            return ("CONFIRMED", f"drive inserts exactly one known pedal module: {added[0]} "
                                 f"at sigPath position {sig_b.index(added[0])}; amp/cab modules unchanged in order")
        return ("AMBIGUOUS", f"sigPath A={sig_a} B={sig_b} added={added} removed={removed}")
    expected = expected_paths(pair_id)
    if not primary:
        return ("NO_DIFF", "no primary field differs (only scenes/name?)")
    if primary == expected:
        return ("CONFIRMED", f"changed fields exactly match hypothesis: {sorted(primary)}")
    if primary < expected or expected < primary:
        return ("PARTIAL", f"hypothesis {sorted(expected)} vs actual {sorted(primary)}")
    return ("CORRECTED", f"hypothesis {sorted(expected)} DISPROVED; actual changed fields: {sorted(primary)}")


def analyze_pair(pair_id, path_a, path_b):
    inner_a = load_export(path_a)
    inner_b = load_export(path_b)
    entries = diff_pair(inner_a, inner_b)
    status, detail = verdict(pair_id, entries, inner_a, inner_b)
    return {"pair": pair_id, "file_a": str(path_a), "file_b": str(path_b),
            "entries": entries, "verdict": status, "detail": detail,
            "inner_a": inner_a, "inner_b": inner_b}


def render_check_file(host, builder, inner, label):
    """Wrap exported inner into clean template, load, readback cab params,
    render one DI clip. Returns metrics dict (Windows/pedalboard only)."""
    import copy as _copy

    from . import audio as audio_mod
    from .preset import build_preset, get_inner, set_inner, split_preset

    tpl = builder.template("clean_blackface")
    outer = _copy.deepcopy(tpl.outer)
    set_inner(outer, _copy.deepcopy(inner))
    data = build_preset(tpl.bytes, outer)
    tmp = config.RENDERS_DIR / f".tmp_rigdiff_{label}.vstpreset"
    config.RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    open(tmp, "wb").write(data)
    host.load_preset_file(tmp)
    _s, _e, rb_outer = split_preset(host.readback_preset_data())
    rb = get_inner(rb_outer)
    info = {"label": label, "sigPath": [(m["dspId"], bool(m["active"])) for m in rb["sigPath"]]}
    for occ, kind in ((0, "AmpHead"), (1, "AmpCab")):
        mods = [m for m in rb["sigPath"] if m["dspId"] == "BiasAmp2"]
        if occ < len(mods):
            info[kind] = {p["id"]: p["value"] for p in mods[occ]["param"]}
    try:
        from .preset import embedded_block, get_param
        info["cab2_p7"] = get_param(embedded_block(rb, "bias.cab2")["params"], 7)
        info["cab2_p9"] = get_param(embedded_block(rb, "bias.cab2")["params"], 9)
    except Exception:
        info["cab2_p7"] = info["cab2_p9"] = None
    di = sorted(config.DI_ROOT.glob("chugs/*.wav"))[0]
    dry, sr = audio_mod.read_di(di)
    wet = audio_mod.render_aligned(host, dry, sr, 0)
    info.update(audio_mod.audio_metrics(wet))
    return info
