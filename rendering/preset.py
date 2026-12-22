"""``.vstpreset`` split/build, catalog defaults, pass builders, readback verify.

See ``PRESET_FORMAT.md`` for the reverse-engineered container layout and rules.
Golden rules enforced here:
  1. Edit only inner ``presetData`` sigPath (+ embedded non-panel targets,
     + globalSettings EQ). Scenes are never touched.
  2. PG-style dumps, splice, fix all five size fields (offsets 40, 68, 216,
     tail ``Comp0``+12, tail ``Cont``+4) by the JSON length delta.
  3. Every loaded preset is read back and verified against intent before any
     audio is rendered; a mismatch is a hard failure (silent retention of the
     previous preset is the known failure mode of this loader).
"""
import copy
import json
import struct
import uuid
from datetime import datetime
from pathlib import Path

from . import config

TOL = 1e-3


def pg_dumps(obj):
    return json.dumps(obj, indent=3, separators=(',', ' : '))


def split_preset(data):
    """Return (json_start, json_end, outer_dict) for ``.vstpreset`` bytes.

    The outer JSON starts at fixed offset 224 (right after the 8-byte
    big-endian BiF2 payload-size field at 216). Searching for the first
    ``{`` from 200 is unsafe: that size field's low byte is ``{`` (0x7b)
    whenever ``json_len + 62`` ends in 0x7b, which happens for some
    rebuilt presets.
    """
    start = 224
    if len(data) <= start or data[start:start + 1] != b'{':
        start = data.find(b'{', 224)
    if start < 0:
        raise ValueError("no JSON start found")
    # Fast path: presets are ASCII JSON, so char offsets == byte offsets and
    # the C-accelerated raw_decode finds the object end far faster than the
    # per-char Python scan below (semantics identical; fallback otherwise).
    try:
        text = data[start:].decode('utf-8')
        if text[:1] == '{':
            obj, end_idx = json.JSONDecoder().raw_decode(text)
            if text[:end_idx].isascii():
                return start, start + end_idx, obj
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(data)):
        c = chr(data[i])
        if in_str:
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == '{':
                depth += 1
            elif c == '}':
                depth -= 1
                if depth == 0:
                    return start, i + 1, json.loads(data[start:i + 1].decode('utf-8'))
    raise ValueError("no JSON end found")


def build_preset(template_bytes, outer, positions=None):
    """Splice ``outer`` into ``template_bytes``, fixing all five size fields.

    ``positions`` may be a cached ``(start, end, f1, f2)`` for
    ``template_bytes`` (see :func:`template_positions`); the values are
    pure functions of the template bytes, so caching cannot change output.
    """
    if positions is None:
        positions = template_positions(template_bytes)
    start, end, f1, f2 = positions
    new_json = pg_dumps(outer).encode('utf-8')
    delta = len(new_json) - (end - start)
    out = bytearray(template_bytes[:start] + new_json + template_bytes[end:])
    struct.pack_into('<Q', out, 40, struct.unpack_from('<Q', template_bytes, 40)[0] + delta)
    struct.pack_into('>I', out, 68, struct.unpack_from('>I', template_bytes, 68)[0] + delta)
    struct.pack_into('>Q', out, 216, struct.unpack_from('>Q', template_bytes, 216)[0] + delta)
    struct.pack_into('<Q', out, f1 + delta, struct.unpack_from('<Q', template_bytes, f1)[0] + delta)
    struct.pack_into('<Q', out, f2 + delta, struct.unpack_from('<Q', template_bytes, f2)[0] + delta)
    return bytes(out)


def template_positions(template_bytes):
    """Cached ``split_preset`` offsets + tail size-field offsets for a template."""
    start, end, _old = split_preset(template_bytes)
    tail = template_bytes[end:]
    f1 = end + tail.find(b'Comp0') + 12
    f2 = end + tail.find(b'Cont') + 4
    if f1 < end or f2 < end:
        raise ValueError("tail size fields not found")
    return (start, end, f1, f2)


def get_inner(outer):
    return json.loads(outer['appModel']['project']['liveSigPath']['presetData'])


def set_inner(outer, inner):
    outer['appModel']['project']['liveSigPath']['presetData'] = pg_dumps(inner)


def set_param(params, pid, value):
    for q in params:
        if q.get('id', q.get('index')) == pid:
            q['value'] = value
            return
    params.append({"id": pid, "value": value})


def get_param(params, pid, default=None):
    for q in params:
        if q.get('id', q.get('index')) == pid:
            return q.get('value', default)
    return default


def _live_path(outer):
    return outer['appModel']['project']['liveSigPath']


def _global_eq_slot(outer):
    gs = _live_path(outer)['globalSettings']
    return gs['output_setting'][gs['Selected']]


def embedded_block(inner, block_id):
    for block in inner['embedded'][0]['ampData']['sigPath']['blocks']['items']:
        if block['id'] == block_id:
            return block
    raise KeyError(block_id)


def _find_module(sigpath, dsp_id, occurrence=0):
    seen = 0
    for mod in sigpath:
        if mod['dspId'] == dsp_id:
            if seen == occurrence:
                return mod
            seen += 1
    raise KeyError(dsp_id)


class Catalog:
    """Param counts/defaults from ``bias_schema_catalog.json`` (observed ranges
    are *not* device limits; defaults are the safe fallback values)."""

    def __init__(self, path=None):
        path = path or config.CATALOG_PATH
        raw = json.load(open(path, 'r', encoding='utf-8'))
        self.devices = raw['devices']

    def param_ids(self, dsp_id):
        entry = self.devices.get(dsp_id)
        if entry is None:
            return []
        ids = []
        for key in entry.get('params', {}):
            if key.startswith('param_'):
                ids.append(int(key.split('_', 1)[1]))
        return sorted(ids)

    def defaults(self, dsp_id):
        entry = self.devices.get(dsp_id)
        if entry is None:
            return {}
        out = {}
        for key, spec in entry.get('params', {}).items():
            if key.startswith('param_'):
                out[int(key.split('_', 1)[1])] = spec.get('default', 0.5)
        return out

    def module(self, dsp_id, overrides=None, active=True):
        defaults = self.defaults(dsp_id)
        params = [{"id": pid, "value": float(defaults.get(pid, 0.5))} for pid in self.param_ids(dsp_id)]
        for pid in (overrides or {}):
            set_param(params, pid, float(overrides[pid]))
        mod = {"dspId": dsp_id, "id": str(uuid.uuid4()).upper(), "active": bool(active),
               "ModulePresetName": "", "selected": False, "param": params}
        return mod


class Template:
    def __init__(self, amp):
        self.amp = amp
        path = config.TEMPLATES_DIR / f"{amp}.vstpreset"
        self.bytes = open(path, 'rb').read()
        _s, _e, self.outer = split_preset(self.bytes)
        tail = self.bytes[_e:]
        _f1 = _e + tail.find(b'Comp0') + 12
        _f2 = _e + tail.find(b'Cont') + 4
        if _f1 < _e or _f2 < _e:
            raise ValueError("tail size fields not found")
        self.positions = (_s, _e, _f1, _f2)
        inner = get_inner(self.outer)
        self.gate = _find_module(inner['sigPath'], config.ANALYTICAL['gate_noise'])
        self.amp_head = _find_module(inner['sigPath'], 'BiasAmp2', 0)
        self.cab = _find_module(inner['sigPath'], 'BiasAmp2', 1)


class PresetBuilder:
    """Builds ``.vstpreset`` bytes for a pass spec, plus an ``expected``
    description used to verify the plugin's readback after load."""

    def __init__(self, catalog):
        self.catalog = catalog
        self._templates = {}

    def template(self, amp):
        if amp not in self._templates:
            self._templates[amp] = Template(amp)
        return self._templates[amp]

    # -- slot application -------------------------------------------------
    def _apply_amp_slots(self, inner, slots, amp_active=True):
        amp_mod = _find_module(inner['sigPath'], 'BiasAmp2', 0)
        cab_mod = _find_module(inner['sigPath'], 'BiasAmp2', 1)
        amp_mod['active'] = bool(amp_active)
        cab_mod['active'] = bool(amp_active)
        expected = {'modules': [], 'embedded': {}, 'eq': None}
        if amp_active:
            for slot, pid in config.AMP_PANEL_PARAMS.items():
                set_param(amp_mod['param'], pid, float(slots[slot]))
                expected['amp_panel'] = expected.get('amp_panel', {})
                expected['amp_panel'][pid] = float(slots[slot])
            # Slot 11: resonance/depth -> embedded poweramp pair (hypothesis).
            block_id, pids = config.SLOT11_EMBEDDED
            block = embedded_block(inner, block_id)
            for pid in pids:
                set_param(block['params'], pid, float(slots[11]))
                expected['embedded'][(block_id, pid)] = float(slots[11])
            # Slot 12: bright/sag binary -> embedded preamp (hypothesis).
            block_id, pid = config.SLOT12_EMBEDDED
            set_param(embedded_block(inner, block_id)['params'], pid, float(slots[12]))
            expected['embedded'][(block_id, pid)] = float(slots[12])
            # Slot 13: cab mic position -> cab sigPath param (hypothesis).
            set_param(cab_mod['param'], config.SLOT13_CAB_PARAM, float(slots[13]))
            expected['cab'] = {config.SLOT13_CAB_PARAM: float(slots[13])}
        return expected

    def _apply_global_eq(self, outer, enabled, values=None):
        slot = _global_eq_slot(outer)
        slot['eq_enabled'] = bool(enabled)
        expected = {'enabled': bool(enabled)}
        if enabled and values is not None:
            vals = []
            for q, v in zip(slot['eq_params'], values):
                q['value'] = float(v)
                vals.append(float(v))
            expected['values'] = vals
        return expected

    @staticmethod
    def _force_bpm_sync_off(mod):
        """Renderings always run bpm_sync OFF (config.BPM_SYNC_OFF_PARAM)."""
        pid = config.BPM_SYNC_OFF_PARAM.get(mod['dspId'])
        if pid is not None:
            set_param(mod['param'], pid, float(config.BPM_SYNC_OFF_VALUE))

    def _signature(self, inner, outer):
        active = tuple(m['dspId'] for m in inner['sigPath'] if m.get('active'))
        eq = bool(_global_eq_slot(outer).get('eq_enabled'))
        return (active, eq)

    # -- per-pass builders --------------------------------------------------
    def build_pass1(self, spec):
        amp = spec['rig_ids']['amp']
        tpl = self.template(amp)
        outer = copy.deepcopy(tpl.outer)
        inner = get_inner(outer)
        gate = _find_module(inner['sigPath'], config.ANALYTICAL['gate_noise'])
        gate['active'] = False
        exp = self._apply_amp_slots(inner, spec['slots'], amp_active=True)
        exp['eq'] = self._apply_global_eq(outer, False)
        set_inner(outer, inner)
        return build_preset(tpl.bytes, outer, tpl.positions), self._expected(inner, exp), self._signature(inner, outer)

    def build_pass2(self, spec):
        pedal_key = spec['rig_ids']['pedal']
        dsp_id = config.PEDALS[pedal_key]
        tpl = self.template('clean_blackface')
        outer = copy.deepcopy(tpl.outer)
        inner = get_inner(outer)
        gate = _find_module(inner['sigPath'], config.ANALYTICAL['gate_noise'])
        gate['active'] = False
        self._apply_amp_slots(inner, spec['slots'], amp_active=False)
        slots = spec['slots']
        # Verified per-pedal slot->pN order (VERIFIED_MAPPINGS.md); DS-1 is
        # (tone, output, gain) -> p1/p0/p2, every other drive pedal is p0/p1/p2.
        drive_ids = config.DRIVE_PARAM_IDS_BY_PEDAL.get(pedal_key, config.DRIVE_PARAM_IDS)
        overrides = {pid: float(slots[2 + i]) for i, pid in enumerate(drive_ids)}
        pedal = self.catalog.module(dsp_id, overrides, active=True)
        sigpath = inner['sigPath']
        amp_index = next(i for i, m in enumerate(sigpath) if m['dspId'] == 'BiasAmp2')
        sigpath.insert(amp_index, pedal)
        exp = self._apply_global_eq(outer, False)
        expected = {'modules': [(m['dspId'], bool(m['active']), {q['id']: q['value'] for q in m['param']}) for m in sigpath],
                    'embedded': {}, 'eq': exp}
        set_inner(outer, inner)
        return build_preset(tpl.bytes, outer, tpl.positions), expected, self._signature(inner, outer)

    def build_pass3(self, spec, device_param_ids):
        block = spec['rig_ids']['block']
        aux = spec['aux']['calibration']
        knob_pid, step = aux['knob_pid'], float(aux['step'])
        tpl = self.template('clean_blackface')
        outer = copy.deepcopy(tpl.outer)
        inner = get_inner(outer)
        gate = _find_module(inner['sigPath'], config.ANALYTICAL['gate_noise'])
        gate['active'] = False
        self._apply_amp_slots(inner, spec['slots'], amp_active=False)
        sigpath = inner['sigPath']
        if block == 'gate_noise':
            gate['active'] = True
            set_param(gate['param'], config.GATE_PARAM_ID, step)
        elif block == 'eq_param':
            values = [0.5, 0.5, 0.5, 0.5]
            if 0 <= knob_pid < 4:
                values[knob_pid] = step
            self._apply_global_eq(outer, True, values)
        elif block == 'comp_studio':
            dsp_id = config.ANALYTICAL[block]
            mod = self.catalog.module(dsp_id, {knob_pid: step}, active=True)
            sigpath.insert(1, mod)
        else:
            dsp_id = config.ANALYTICAL[block]
            mod = self.catalog.module(dsp_id, {knob_pid: step}, active=True)
            self._force_bpm_sync_off(mod)
            sigpath.append(mod)
        expected = {'modules': [(m['dspId'], bool(m['active']), {q['id']: q['value'] for q in m['param']}) for m in sigpath],
                    'embedded': {}, 'eq': None}
        if block == 'eq_param':
            slot = _global_eq_slot(outer)
            expected['eq'] = {'enabled': True, 'values': [q['value'] for q in slot['eq_params']]}
        else:
            expected['eq'] = self._apply_global_eq(outer, False)
        set_inner(outer, inner)
        return build_preset(tpl.bytes, outer, tpl.positions), expected, self._signature(inner, outer)

    def build_pass4(self, spec):
        rig = spec['rig_ids']
        slots = spec['slots']
        tpl = self.template(rig['amp'])
        outer = copy.deepcopy(tpl.outer)
        inner = get_inner(outer)
        gate = _find_module(inner['sigPath'], config.ANALYTICAL['gate_noise'])
        gate['active'] = bool(rig.get('gate'))
        if rig.get('gate'):
            set_param(gate['param'], config.GATE_PARAM_ID, float(slots[0]))
        amp_exp = self._apply_amp_slots(inner, slots, amp_active=True)

        pre = []  # gate..amp order rebuilt below via insertion positions
        sigpath = inner['sigPath']
        amp_index = next(i for i, m in enumerate(sigpath) if m['dspId'] == 'BiasAmp2')
        insert_at = amp_index
        if rig.get('comp'):
            dsp_id = config.ANALYTICAL['comp_studio']
            mod = self.catalog.module(dsp_id, {config.COMP_PARAM_ID: float(slots[1])}, active=True)
            sigpath.insert(insert_at, mod)
            insert_at += 1
        if rig.get('drive'):
            dsp_id = config.PEDALS[rig['drive']]
            drive_ids = config.DRIVE_PARAM_IDS_BY_PEDAL.get(rig['drive'], config.DRIVE_PARAM_IDS)
            overrides = {pid: float(slots[2 + i]) for i, pid in enumerate(drive_ids)}
            mod = self.catalog.module(dsp_id, overrides, active=True)
            sigpath.insert(insert_at, mod)
            insert_at += 1
        if rig.get('chorus'):
            dsp_id = config.ANALYTICAL['chorus_param'] if 'chorus_param' in config.ANALYTICAL else config.ANALYTICAL['mod_chorus']
            overrides = {pid: float(slots[14 + i]) for i, pid in enumerate(config.CHORUS_PARAM_IDS)}
            sigpath.append(self.catalog.module(dsp_id, overrides, active=True))
        if rig.get('delay'):
            dsp_id = config.ANALYTICAL[rig['delay']]
            overrides = {pid: float(slots[17 + i]) for i, pid in enumerate(config.DELAY_PARAM_IDS)}
            delay_mod = self.catalog.module(dsp_id, overrides, active=True)
            self._force_bpm_sync_off(delay_mod)
            sigpath.append(delay_mod)
        if rig.get('reverb'):
            dsp_id = config.ANALYTICAL[rig['reverb']]
            overrides = {pid: float(slots[20 + i]) for i, pid in enumerate(config.REVERB_PARAM_IDS)}
            sigpath.append(self.catalog.module(dsp_id, overrides, active=True))

        if rig.get('post_eq'):
            amp_exp['eq'] = self._apply_global_eq(outer, True, spec['aux'].get('eq_params'))
        else:
            amp_exp['eq'] = self._apply_global_eq(outer, False)
        expected = self._expected(inner, amp_exp)
        set_inner(outer, inner)
        return build_preset(tpl.bytes, outer, tpl.positions), expected, self._signature(inner, outer)

    def build(self, pass_id, spec, device_param_ids=None):
        if pass_id == 1:
            return self.build_pass1(spec)
        if pass_id == 2:
            return self.build_pass2(spec)
        if pass_id == 3:
            return self.build_pass3(spec, device_param_ids or [])
        if pass_id == 4:
            return self.build_pass4(spec)
        raise ValueError(f"unknown pass {pass_id}")

    def _expected(self, inner, partial):
        expected = {
            'modules': [(m['dspId'], bool(m['active']), {q['id']: q['value'] for q in m['param']}) for m in inner['sigPath']],
            'embedded': partial.get('embedded', {}),
            'eq': partial.get('eq'),
        }
        if 'amp_panel' in partial:
            expected['amp_panel'] = partial['amp_panel']
        if 'cab' in partial:
            expected['cab'] = partial['cab']
        return expected

    # -- readback verification ---------------------------------------------
    def verify_readback(self, plugin, expected, check_amp=True):
        """Re-read ``preset_data`` from the plugin and assert it matches intent.

        Raises ``ValueError`` on any mismatch (loader silently retaining the
        previous preset is the failure this guards against).
        """
        _s, _e, outer = split_preset(bytes(plugin.preset_data))
        inner = get_inner(outer)
        got_modules = [(m['dspId'], bool(m['active']), {q['id']: q['value'] for q in m['param']}) for m in inner['sigPath']]
        want_modules = expected['modules']
        if len(got_modules) != len(want_modules):
            raise ValueError(f"readback module count {len(got_modules)} != {len(want_modules)}: "
                             f"{[m[0] for m in got_modules]} vs {[m[0] for m in want_modules]}")
        for (gdsp, gact, gparams), (wdsp, wact, wparams) in zip(got_modules, want_modules):
            if gdsp != wdsp or gact != wact:
                raise ValueError(f"readback module mismatch {gdsp}:{gact} != {wdsp}:{wact}")
            # Verify only params we intentionally set for non-amp modules; for
            # amp/cab modules every param is checked when check_amp, else the
            # inactive amp/cab params are not asserted (their values are stale
            # template values and irrelevant while inactive).
            is_amp = gdsp == 'BiasAmp2'
            for pid, wval in wparams.items():
                if is_amp and not check_amp:
                    continue
                gval = gparams.get(pid)
                if gval is None or abs(float(gval) - float(wval)) > TOL:
                    raise ValueError(f"readback param {gdsp} p{pid}: {gval} != {wval}")
        for (block_id, pid), wval in expected.get('embedded', {}).items():
            block = embedded_block(inner, block_id)
            gval = get_param(block['params'], pid)
            if gval is None or abs(float(gval) - float(wval)) > TOL:
                raise ValueError(f"readback embedded {block_id} p{pid}: {gval} != {wval}")
        eq = expected.get('eq')
        if eq is not None:
            slot = _global_eq_slot(outer)
            if bool(slot.get('eq_enabled')) != bool(eq['enabled']):
                raise ValueError(f"readback eq_enabled {slot.get('eq_enabled')} != {eq['enabled']}")
            if eq.get('values') is not None:
                for q, wval in zip(slot['eq_params'], eq['values']):
                    if abs(float(q['value']) - float(wval)) > TOL:
                        raise ValueError(f"readback eq value {q['value']} != {wval}")
        return inner


# ---------------------------------------------------------------------------
# GlobalPresets bank exporter (desktop-app preset bank layout)
# ---------------------------------------------------------------------------

def _default_global_presets_dir():
    """Locate BIAS FX 2's GlobalPresets dir on Windows or WSL."""
    candidates = [
        Path("/mnt/c/Users/andre/OneDrive/Documents/PositiveGrid/BIAS_FX2/GlobalPresets"),
        Path(r"C:\Users\andre\OneDrive\Documents\PositiveGrid\BIAS_FX2\GlobalPresets"),
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return candidates[0]


def _now_iso():
    now = datetime.now().astimezone()
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}{now.strftime('%z')[:3]}:{now.strftime('%z')[3:]}"


_THUMBNAIL_PNG_1X1 = bytes.fromhex(
    "89504e470d0a1a0a0000000d494844520000000100000001080600000"
    "01f15c4890000000a49444154789c6360000000020001e221bc330000"
    "000049454e44ae426082")


def _export_meta(name, author):
    return {
        "add_time": _now_iso(),
        "author": author,
        "is_new": False,
        "licenseTierReq": {
            "Fx2LE": False, "Fx2License": 3, "celestion_classic": False,
            "expansion_acoustic": False, "expansion_bass": False,
            "expansion_jhs": False, "expansion_metal": False,
            "expansion_modern_metal": False, "jimi_hendrix": False,
            "modern_vintage": False,
        },
        "modified_time": _now_iso(),
        "name": name,
    }


def export_global_preset_bank(bank_name, presets, global_presets_dir=None,
                              author="Verify Script", prune_stale=True):
    """Write a BIAS FX 2 desktop preset bank under GlobalPresets.

    ``presets`` is an iterable of ``(name, inner_dict)`` pairs (inner =
    the ``presetData`` JSON object, e.g. from :func:`get_inner`).

    Layout written (verified against existing banks on disk):
      - registers/reuses ``bank_name`` in ``bank.json`` ``LiveBanks``
      - ``<BankUUID>/preset.json`` with the ``LivePresets`` array
      - ``<BankUUID>/<PresetUUID>/{data.json,meta.json,thumbnail.png}``

    Returns ``(bank_folder_uuid, [preset_uuid, ...])``.
    """
    root = Path(global_presets_dir) if global_presets_dir else _default_global_presets_dir()
    root.mkdir(parents=True, exist_ok=True)
    bank_json_path = root / "bank.json"
    if bank_json_path.exists():
        bank_data = json.loads(bank_json_path.read_text(encoding="utf-8"))
    else:
        bank_data = {"Favorites": [], "LiveBanks": []}
    bank_data.setdefault("Favorites", [])
    bank_data.setdefault("LiveBanks", [])

    existing = next((b for b in bank_data["LiveBanks"] if b.get("bank_name") == bank_name), None)
    if existing is None:
        bank_folder = str(uuid.uuid4()).upper()
        display_order = max([b.get("display_order", -1) for b in bank_data["LiveBanks"]], default=-1) + 1
        bank_data["LiveBanks"].append({
            "bank_folder": bank_folder, "bank_name": bank_name,
            "display_order": display_order, "is_cloud": False,
            "is_factory": False, "user_id": "",
        })
    else:
        bank_folder = existing["bank_folder"]
    bank_json_path.write_text(json.dumps(bank_data, indent=3), encoding="utf-8")

    bank_dir = root / bank_folder
    bank_dir.mkdir(parents=True, exist_ok=True)

    live_presets = []
    preset_uuids = []
    for i, (name, inner) in enumerate(presets):
        preset_uuid = str(uuid.uuid4()).upper()
        preset_dir = bank_dir / preset_uuid
        preset_dir.mkdir(parents=True, exist_ok=True)
        (preset_dir / "data.json").write_text(pg_dumps(inner), encoding="utf-8")
        (preset_dir / "meta.json").write_text(
            json.dumps(_export_meta(name, author), indent=4), encoding="utf-8")
        (preset_dir / "thumbnail.png").write_bytes(_THUMBNAIL_PNG_1X1)
        live_presets.append({
            "display_order": i, "is_favorite": False,
            "preset_name": preset_uuid, "preset_uuid": preset_uuid,
        })
        preset_uuids.append(preset_uuid)

    (bank_dir / "preset.json").write_text(
        json.dumps({"LivePresets": live_presets}, indent=4), encoding="utf-8")

    if prune_stale:
        # Remove UUID-named preset folders from earlier exports of this bank
        # that are no longer referenced by preset.json.
        keep = set(preset_uuids)
        for child in bank_dir.iterdir():
            if child.is_dir() and child.name not in keep:
                try:
                    uuid.UUID(child.name)
                except ValueError:
                    continue
                for f in child.iterdir():
                    f.unlink()
                child.rmdir()
    return bank_folder, preset_uuids
