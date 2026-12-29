"""Stage 2 preset builder extension supporting all VERIFIED_PARAM_MAP overrides."""

from __future__ import annotations

from typing import Dict, Tuple

from rendering import config as render_config
from rendering.preset import (
    PresetBuilder,
    _find_module,
    build_preset,
    get_inner,
    get_param,
    set_inner,
    set_param,
    split_preset,
)


def template_has_param(builder: PresetBuilder, amp: str, dsp_id: str, occurrence: int, pid: int) -> bool:
    tpl = builder.template(amp)
    inner = get_inner(tpl.outer)
    try:
        mod = _find_module(inner["sigPath"], dsp_id, occurrence=occurrence)
    except KeyError:
        return False
    return get_param(mod["param"], pid) is not None


def _resolve_target(key: str) -> Tuple[str, int]:
    if key == "AmpCab":
        return "BiasAmp2", 1
    if key == "AmpHead":
        return "BiasAmp2", 0
    return key, 0


def build_stage2_preset(builder: PresetBuilder, spec: dict):
    """Build a Pass-4 preset and apply Stage 2 ``aux.device_params`` overrides."""
    preset_bytes, expected, signature = builder.build(4, spec)
    device_params: Dict[str, Dict[int, float]] = spec.get("aux", {}).get("device_params") or {}
    if not device_params:
        return preset_bytes, expected, signature

    tpl = builder.template(spec["rig_ids"]["amp"])
    _s, _e, outer = split_preset(preset_bytes)
    inner = get_inner(outer)

    for target_key, overrides in device_params.items():
        if not overrides:
            continue
        dsp_id, occ = _resolve_target(target_key)
        try:
            mod = _find_module(inner["sigPath"], dsp_id, occurrence=occ)
        except KeyError:
            continue
        if not mod.get("active"):
            continue
        locked_sync_pid = render_config.BPM_SYNC_OFF_PARAM.get(dsp_id)
        for pid_raw, val in overrides.items():
            pid = int(pid_raw)
            if locked_sync_pid is not None and pid == locked_sync_pid:
                continue
            if get_param(mod["param"], pid) is not None:
                set_param(mod["param"], pid, float(val))

    expected["modules"] = [
        (m["dspId"], bool(m["active"]), {q["id"]: q["value"] for q in m["param"]})
        for m in inner["sigPath"]
    ]
    set_inner(outer, inner)
    return build_preset(tpl.bytes, outer, tpl.positions), expected, signature