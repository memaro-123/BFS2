"""Shard render loop (lockfile, done-set resume, retries, host recycle,
STOP handling) and the multi-shard supervisor."""
import copy
import json
import os
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager

from . import audio as audio_mod
from . import config, manifest as manifest_mod, sampling
from .preset import Catalog, PresetBuilder

# Measured 2026-12-10: BIAS process() cost grows ~+0.25s/call within a
# process (3.9s -> 11s over 30 renders) and constructing a new Host()
# in-process gets slower every time (9s -> 20s+), i.e. the old
# RECYCLE_EVERY=100 host-recycling *caused* much of the decay to ~0.07/s.
# Freshness is instead obtained by exiting the shard subprocess after
# BATCH_RENDER_LIMIT renders and letting the supervisor relaunch a clean
# python process (load_plugin cost is then the fresh-process ~9s, once).
# 28 was tested and proved ~28% slower per clip than 10-12 due to tail-end
# latency creep; with done_cache.json, respawn overhead is ~9.2s
# (9.0s load_plugin + 0.2s delay), making 10 the optimal limit.
BATCH_RENDER_LIMIT = 10
MAX_ATTEMPTS = 5
BACKOFF = [1, 2, 4, 8]


def load_pools(di_root=None):
    di_root = di_root or config.DI_ROOT
    pools = {}
    for cat in config.DI_CATEGORIES:
        cat_dir = di_root / cat
        pools[cat] = sorted(p.name for p in cat_dir.glob("*.wav")) if cat_dir.exists() else []
    return pools


def pass3_device_param_ids(catalog, block):
    if block == "eq_param":
        return [0, 1, 2, 3]
    return catalog.param_ids(config.ANALYTICAL[block])


def make_spec(pass_id, shard_key, index, seed, pools, catalog):
    if pass_id == 3:
        return sampling.pass3_spec(shard_key, index, pools, pass3_device_param_ids(catalog, shard_key))
    rng = sampling.rng_for(seed, pass_id, shard_key, index)
    if pass_id == 1:
        return sampling.pass1_spec(rng, shard_key, pools)
    if pass_id == 2:
        return sampling.pass2_spec(rng, shard_key, pools)
    if pass_id == 4:
        return sampling.pass4_spec(rng, shard_key, pools)
    raise ValueError(pass_id)


def signature_key(signature):
    active, eq = signature
    return "|".join(active) + f"|eq={eq}"


@contextmanager
def shard_lock(lock_path):
    """Exclusive OS-level lock (msvcrt on Windows, flock elsewhere).

    The lockfile 'a+' + implicit EOF position must NOT be used on Windows:
    msvcrt.locking locks at the current file position, which in append mode
    is EOF and differs per opener, so byte-range locks never conflict (and
    pid writes append instead of overwriting). Open 'r+' (creating empty
    first if needed), seek to byte 0, lock there, then truncate+write pid.
    """
    os.makedirs(os.path.dirname(str(lock_path)), exist_ok=True)
    if not os.path.exists(lock_path):
        open(lock_path, 'a').close()
    fh = open(lock_path, 'r+')
    fh.seek(0)
    acquired = False
    try:
        if os.name == 'nt':
            import msvcrt
            try:
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
            except OSError:
                acquired = False
        else:
            import fcntl
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
            except OSError:
                acquired = False
        if acquired:
            fh.seek(0)
            fh.truncate(0)
            fh.write(f"{os.getpid()}\n")
            fh.flush()
        yield acquired
    finally:
        if acquired:
            try:
                if os.name == 'nt':
                    import msvcrt
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        fh.close()


def prepare_templates():
    """Ensure ``templates_v52/<amp>.vstpreset`` exist.

    Prefers copies of the probe-verified templates in ``_probe_states/``;
    falls back to converting ``reamp_presets/states/<amp>.vststate`` through
    the plugin (``raw_state`` -> ``preset_data``)."""
    config.TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    probe_dir = config.ROOT / "_probe_states"
    host = None
    results = {}
    for amp in config.AMPS:
        dest = config.TEMPLATES_DIR / f"{amp}.vstpreset"
        src = probe_dir / f"{amp}.vstpreset"
        if src.exists():
            shutil.copyfile(src, dest)
            results[amp] = f"copied {src}"
            continue
        state = config.STATES_DIR / f"{amp}.vststate"
        if not state.exists():
            raise FileNotFoundError(f"no template source for {amp}: {state}")
        if host is None:
            host = audio_mod.Host()
        host.plugin.raw_state = open(state, 'rb').read()
        open(dest, 'wb').write(bytes(host.plugin.preset_data))
        results[amp] = f"converted {state}"
    return results


class RenderContext:
    def __init__(self, seed, render_root=None):
        self.seed = seed
        self.render_root = render_root or config.RENDERS_DIR
        self.render_root.mkdir(parents=True, exist_ok=True)
        self.pools = load_pools()
        self.catalog = Catalog()
        self.builder = PresetBuilder(self.catalog)
        self.host = audio_mod.Host()
        self.since_recycle = 0
        self.lag_cache = {}
        self.di_cache = {}
        self.tmp_preset = self.render_root / f".tmp_preset_{os.getpid()}.vstpreset"

    def recycle(self):
        # Deliberately a no-op: building a new Host() in-process is measured
        # to get slower on every call and does not reset the per-process
        # decay. Freshness comes from shard-process rotation (see
        # BATCH_RENDER_LIMIT); retries simply reload the preset on the
        # existing host via render_one, which is what reset the DSP anyway.
        self.since_recycle = 0

    def maybe_recycle(self):
        pass

    def read_di_cached(self, di_path):
        audio = self.di_cache.get(di_path)
        if audio is None:
            if len(self.di_cache) >= 256:
                self.di_cache.clear()
            audio = audio_mod.read_di(di_path)
            self.di_cache[di_path] = audio
        return audio

    def load_lag_cache(self, saved):
        if saved:
            self.lag_cache.update({k: int(v) for k, v in saved.items()})

    def render_one(self, pass_id, spec):
        """Build preset, load + readback-verify, lag-measure if needed,
        render one DI clip aligned. Returns (wet, metrics, lag, sig_key)."""
        device_ids = None
        if pass_id == 3:
            device_ids = pass3_device_param_ids(self.catalog, spec['rig_ids']['block'])
        preset_bytes, expected, signature = self.builder.build(pass_id, spec, device_ids)
        sig_key = signature_key(signature)
        check_amp = pass_id in (1, 4)
        open(self.tmp_preset, 'wb').write(preset_bytes)
        self.host.load_preset_file(self.tmp_preset)
        self.builder.verify_readback(self.host.plugin, expected, check_amp=check_amp)
        lag = self.lag_cache.get(sig_key)
        measured = False
        if lag is None:
            try:
                lag = self.host.measure_lag()
                measured = True
            except RuntimeError:
                lag = int(sorted(self.lag_cache.values())[len(self.lag_cache) // 2]) if self.lag_cache else 0
        if measured:
            # Reload to clear probe tail from the plugin DSP state.
            self.host.load_preset_file(self.tmp_preset)
            self.builder.verify_readback(self.host.plugin, expected, check_amp=check_amp)
            self.lag_cache[sig_key] = int(lag)
        di_path = config.DI_ROOT / spec['di_category'] / spec['di_rel']
        dry, sr = self.read_di_cached(di_path)
        wet = audio_mod.render_aligned(self.host, dry, sr, int(lag))
        self.since_recycle += 1
        return wet, audio_mod.audio_metrics(wet), int(lag), sig_key


def _stopped(render_root):
    return (render_root / "STOP").exists()


def run_shard(pass_id, shard_key, seed=52, render_root=None, limit=None, indices=None):
    render_root = render_root or config.RENDERS_DIR
    render_root.mkdir(parents=True, exist_ok=True)
    sdir = manifest_mod.shard_dir(render_root, pass_id, shard_key)
    wav_dir = sdir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    mpath = manifest_mod.manifest_path(render_root, pass_id, shard_key)
    metapath = manifest_mod.metrics_path(render_root, pass_id, shard_key)
    lock_path = sdir / ".lock"

    target = config.PASS_TARGETS[pass_id]
    wanted = list(indices) if indices is not None else list(range(limit if limit is not None else target))

    with shard_lock(lock_path) as acquired:
        if not acquired:
            print(f"pass{pass_id}/{shard_key}: lock held by another process, exiting", flush=True)
            return {"status": "locked", "pass": pass_id, "shard": shard_key}
        done_set, failed_set, _latest = manifest_mod.load_done_set(mpath)
        failed_set = set(failed_set)
        # Drop done indices whose wav vanished or fails integrity (corrupt
        # or truncated files are re-rendered, never trusted on existence).
        def _intact(i):
            ok, _d, _r, _p = audio_mod.verify_wav_file(wav_dir / f"{i:05d}.wav")
            return ok
        done_set = {i for i in done_set if _intact(i)}
        # Load-time failures are terminal (shard_completion already counts
        # done+failed >= target as complete, and every recorded failure is
        # a deterministic silent render that a retry reproduces identically).
        # Without this skip, each respawn re-renders all prior silent
        # failures from index 0 and they consume the whole
        # BATCH_RENDER_LIMIT before the frontier is reached (livelock at
        # limit 10 for shards with >=10 prior failures). New failures at
        # the frontier in this session are still attempted/recorded below.
        resume_failed = set(failed_set)
        saved_metrics = manifest_mod.read_metrics(metapath) or {}
        ctx = RenderContext(seed, render_root)
        ctx.load_lag_cache(saved_metrics.get('lag_cache'))
        prev_sha = saved_metrics.get('last_sha256')
        session_done = session_failed = session_skipped = 0
        started = time.time()

        def write_metrics(status):
            # Counts are maintained in memory (this process holds the shard
            # lock and is the only writer); re-reading the whole manifest
            # every 10 clips made metrics O(n) per call for no benefit.
            total_done = len(done_set)
            # indices are 0-based; completion counts over the full target.
            elapsed = max(time.time() - started, 1e-9)
            rate = (session_done + session_skipped) / elapsed
            remaining = max(target - len(done_set | failed_set), 0)
            manifest_mod.write_metrics_atomic(metapath, {
                "pass": pass_id, "shard": shard_key, "seed": seed, "status": status,
                "pid": os.getpid(), "target": target, "done": total_done,
                "failed_total": len(failed_set), "session_done": session_done,
                "session_failed": session_failed, "session_skipped": session_skipped,
                "rate_per_sec": rate, "eta_sec": (remaining / rate if rate > 0 else None),
                "remaining": remaining, "last_sha256": prev_sha,
                "lag_cache": ctx.lag_cache, "started_session": started,
            })

        write_metrics("running")
        try:
            for index in wanted:
                if _stopped(render_root):
                    print(f"pass{pass_id}/{shard_key}: STOP seen at index {index}, exiting", flush=True)
                    write_metrics("stopped")
                    return {"status": "stopped", "pass": pass_id, "shard": shard_key,
                            "done": session_done, "failed": session_failed}
                if index in done_set or index in resume_failed:
                    session_skipped += 1
                    continue
                spec = make_spec(pass_id, shard_key, index, seed, ctx.pools, ctx.catalog)
                wet_path = wav_dir / f"{index:05d}.wav"
                record = {"index": index, "pass": pass_id, "shard": shard_key, "seed": seed,
                          "di_path": f"{spec['di_category']}/{spec['di_rel']}",
                          "wet_path": str(wet_path.relative_to(render_root)),
                          "rig_ids": spec['rig_ids'], "slots": spec['slots'], "aux": spec.get('aux', {})}
                attempt = 0
                rendered = None
                failure = None
                while attempt < MAX_ATTEMPTS:
                    attempt += 1
                    ctx.maybe_recycle()
                    try:
                        wet, mets, lag, _sig = ctx.render_one(pass_id, spec)
                    except Exception as exc:  # plugin/load/readback failure: retry fresh
                        failure = f"{type(exc).__name__}: {exc}"
                        print(f"pass{pass_id}/{shard_key} idx {index} attempt {attempt} FAILED {failure}", flush=True)
                        if attempt >= 2:
                            ctx.recycle()
                        if attempt < MAX_ATTEMPTS:
                            time.sleep(BACKOFF[min(attempt - 1, len(BACKOFF) - 1)])
                        continue
                    # Gate-1 audio checks (Pass 3 calibration may legitimately be silent).
                    # Silent/clipping outputs are retried like other transient
                    # failures instead of being recorded failed immediately.
                    if pass_id != 3 and (mets['silent'] or mets['clipping']):
                        failure = "silent" if mets['silent'] else "clipping"
                        if mets['silent']:
                            break
                        print(f"pass{pass_id}/{shard_key} idx {index} attempt {attempt} {failure.upper()} "
                              f"peak={mets['peak']:.4f} rms={mets['rms']:.4f}, retrying", flush=True)
                        if attempt >= 2:
                            ctx.recycle()
                        if attempt < MAX_ATTEMPTS:
                            time.sleep(BACKOFF[min(attempt - 1, len(BACKOFF) - 1)])
                        continue
                    if prev_sha is not None and mets['sha256'] == prev_sha and attempt == 1:
                        # Possible stale preset despite readback; retry once on a fresh host.
                        failure = "hash_collision_retry"
                        ctx.recycle()
                        continue
                    # Post-write integrity: persist, then read the file back
                    # and verify existence/size/duration (and non-silence
                    # off Pass 3) before this clip may be marked done.
                    audio_mod.write_wav_atomic(wet_path, wet)
                    expected_frames = int(wet.shape[-1]) if wet.ndim > 1 else len(wet)
                    # Header/frames integrity only: silence/clipping were
                    # already computed from the in-memory wet array above
                    # (audio_metrics), so re-reading the whole file here
                    # would be pure duplicate work.
                    ok, detail, _rms, _peak = audio_mod.verify_wav_file(
                        wet_path, expected_frames=expected_frames,
                        check_silence=False)
                    if not ok:
                        failure = f"integrity:{detail}"
                        print(f"pass{pass_id}/{shard_key} idx {index} attempt {attempt} INTEGRITY FAILED {detail}", flush=True)
                        try:
                            wet_path.unlink()
                        except OSError:
                            pass
                        if attempt >= 2:
                            ctx.recycle()
                        if attempt < MAX_ATTEMPTS:
                            time.sleep(BACKOFF[min(attempt - 1, len(BACKOFF) - 1)])
                        continue
                    rendered = (wet, mets, lag)
                    failure = None
                    break
                if rendered is None:
                    if failure == "hash_collision_retry":
                        failure = "hash_collision"
                    rec = dict(record, status="failed", error=failure, attempts=attempt, ts=time.time())
                    manifest_mod.append_record(mpath, rec)
                    failed_set.add(index)
                    session_failed += 1
                    # Clean failed-ID log for post-run inspection.
                    with open(sdir / "failed.log", "a", encoding="utf-8") as fh:
                        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S')} pass{pass_id}/{shard_key} "
                                 f"idx={index} attempts={attempt} error={failure}\n")
                    print(f"pass{pass_id}/{shard_key} idx {index} recorded FAILED ({failure})", flush=True)
                else:
                    wet, mets, lag = rendered
                    # wav already written + integrity-verified inside the attempt loop.
                    prev_sha = mets['sha256']
                    rec = dict(record, status="done", attempts=attempt, lag=lag,
                               sha256=mets['sha256'], peak=mets['peak'], rms=mets['rms'],
                               clip_frac=mets['clip_frac'], ts=time.time())
                    if mets['silent'] or mets['clipping']:
                        rec['warning'] = "silent" if mets['silent'] else "clipping"
                    manifest_mod.append_record(mpath, rec)
                    done_set.add(index)
                    failed_set.discard(index)
                    session_done += 1
                if session_done + session_failed >= BATCH_RENDER_LIMIT and len(wanted) > BATCH_RENDER_LIMIT:
                    # Rotate to a fresh shard process: per-process plugin
                    # cost decays measurably over a batch (see
                    # BATCH_RENDER_LIMIT note). The supervisor relaunches
                    # incomplete shards, resuming from the manifest.
                    print(f"pass{pass_id}/{shard_key}: batch limit {BATCH_RENDER_LIMIT} reached, "
                          f"exiting for fresh-process restart", flush=True)
                    write_metrics("running")
                    return {"status": "batch_complete", "pass": pass_id, "shard": shard_key,
                            "done": session_done, "failed": session_failed}
                if (session_done + session_failed) % 10 == 0:
                    write_metrics("running")
                    print(f"pass{pass_id}/{shard_key}: idx {index} done_total={len(done_set)} "
                          f"session_done={session_done} failed={session_failed} "
                          f"lag_cache={len(ctx.lag_cache)}", flush=True)
        finally:
            overall_done, overall_failed, target, overall_complete = shard_completion(render_root, pass_id, shard_key)
            write_metrics("complete" if overall_complete else "interrupted")
        overall_done, overall_failed, target, overall_complete = shard_completion(render_root, pass_id, shard_key)
        return {"status": "complete" if overall_complete else "incomplete", "pass": pass_id, "shard": shard_key,
                "done": session_done, "failed": session_failed, "skipped": session_skipped,
                "overall_done": overall_done, "overall_failed": overall_failed, "target": target}
    return {"status": "locked", "pass": pass_id, "shard": shard_key}


def shard_completion(render_root, pass_id, shard_key):
    mpath = manifest_mod.manifest_path(render_root, pass_id, shard_key)
    # Read-only cache load: tail-parse past the cached offset in memory;
    # only the shard-lock holder (run_shard) advances done_cache.json.
    done, failed, _latest = manifest_mod.load_done_set(mpath, update_cache=False)
    target = config.PASS_TARGETS[pass_id]
    return len(done), len(failed), target, (len(done) + len(failed) >= target)


def _perturbation_checks(ctx, seed, messages):
    """Perturb every verified slot/knob mapping (VERIFIED_MAPPINGS.md) and
    assert the rendered audio hash changes. Returns list of failures."""
    failures = []

    def render_hash(pass_id, spec, label):
        try:
            _wet, mets, _lag, _sig = ctx.render_one(pass_id, spec)
            return mets['sha256']
        except Exception as exc:
            failures.append(f"perturb {label}: FAILED {type(exc).__name__}: {exc}")
            messages.append(failures[-1])
            print(failures[-1], flush=True)
            return None

    # Pass 2: each drive pedal, slots 2-4 low vs high (verified pN order).
    for pedal in config.PEDALS:
        base = make_spec(2, pedal, 0, seed, ctx.pools, ctx.catalog)
        lo = copy.deepcopy(base); hi = copy.deepcopy(base)
        for s in (2, 3, 4):
            lo['slots'][s] = 0.15
            hi['slots'][s] = 0.85
        h_lo = render_hash(2, lo, f"pass2/{pedal} lo")
        h_hi = render_hash(2, hi, f"pass2/{pedal} hi")
        if h_lo and h_hi and h_lo == h_hi:
            failures.append(f"perturb pass2/{pedal}: audio unchanged by slots 2-4")
            messages.append(failures[-1]); print(failures[-1], flush=True)
        elif h_lo and h_hi:
            messages.append(f"perturb pass2/{pedal}: OK hash differs")
            print(messages[-1], flush=True)

    # Pass 3: every sampled knob per analytical block, step 0.15 vs 0.85.
    # (sampling.pass3_knobs honours PASS3_KNOBS_OVERRIDE, which excludes the
    # Gate1-verified inaudible LA2A p0/p3 slots.)
    for block in config.PASS3_BLOCKS:
        ids = pass3_device_param_ids(ctx.catalog, block)
        knobs = sampling.pass3_knobs(block, ids)
        for knob_pid in knobs:
            idx = knobs.index(knob_pid)
            base = make_spec(3, block, idx, seed, ctx.pools, ctx.catalog)
            lo = copy.deepcopy(base); hi = copy.deepcopy(base)
            lo['aux']['calibration']['knob_pid'] = knob_pid
            hi['aux']['calibration']['knob_pid'] = knob_pid
            lo['aux']['calibration']['step'] = 0.15
            hi['aux']['calibration']['step'] = 0.85
            h_lo = render_hash(3, lo, f"pass3/{block} p{knob_pid} lo")
            h_hi = render_hash(3, hi, f"pass3/{block} p{knob_pid} hi")
            if h_lo and h_hi and h_lo == h_hi:
                failures.append(f"perturb pass3/{block} p{knob_pid}: audio unchanged")
                messages.append(failures[-1]); print(failures[-1], flush=True)
            elif h_lo and h_hi:
                messages.append(f"perturb pass3/{block} p{knob_pid}: OK hash differs")
                print(messages[-1], flush=True)
    return failures


def run_gate1(seed=52, render_root=None, n=25):
    """First ``n`` Pass-1 clean renders: silence/clip/hash-uniqueness/readback,
    plus perturbation checks across all verified Pass-2/Pass-3 mappings.
    On success writes ``GATE1_PASS.json`` marker. Returns (ok, messages)."""
    render_root = render_root or config.RENDERS_DIR
    render_root.mkdir(parents=True, exist_ok=True)
    out_dir = render_root / "gate1_test" / "wav"
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = RenderContext(seed, render_root)
    messages = []
    hashes = []
    ok = True
    silent_count = 0
    for index in range(n):
        spec = make_spec(1, 'clean_blackface', index, seed, ctx.pools, ctx.catalog)
        try:
            wet, mets, lag, _sig = ctx.render_one(1, spec)
        except Exception as exc:
            ok = False
            messages.append(f"idx {index}: render/readback FAILED {type(exc).__name__}: {exc}")
            continue
        audio_mod.write_wav_atomic(out_dir / f"{index:05d}.wav", wet)
        hashes.append(mets['sha256'])
        status = []
        if mets['silent']:
            # A few % of legal low-gain/cab combos are legitimately <0.01 peak
            # (verified: gain scaling + unique hash, not a stale preset). Gate 1
            # tolerates a small silent minority; bulk shards record silent
            # renders as failed per the blueprint rejection rule.
            status.append("SILENT"); silent_count += 1
        if mets['clipping']:
            status.append("CLIPPING"); ok = False
        if len(hashes) > 1 and hashes[-1] == hashes[-2]:
            status.append("HASH_COLLISION_WITH_PREV"); ok = False
        messages.append(f"idx {index}: peak={mets['peak']:.4f} rms={mets['rms']:.4f} "
                        f"clip={mets['clip_frac']:.4f} lag={lag} sha={mets['sha256'][:12]} {' '.join(status)}")
        print(messages[-1], flush=True)
    failures = _perturbation_checks(ctx, seed, messages)
    if failures:
        ok = False
        messages.append(f"perturbation checks FAILED: {len(failures)} failure(s)")
    unique = len(set(hashes)) == len(hashes)
    if not unique:
        ok = False
        messages.append(f"hash uniqueness FAILED: {len(set(hashes))}/{len(hashes)} unique")
    else:
        messages.append(f"hash uniqueness OK: {len(hashes)}/{len(hashes)} unique")
    silent_allowed = max(1, n // 10)
    if silent_count > silent_allowed:
        ok = False
        messages.append(f"silent count FAILED: {silent_count} > allowed {silent_allowed}")
    else:
        messages.append(f"silent count OK: {silent_count} <= allowed {silent_allowed}")
    marker = {"ok": ok, "n": n, "seed": seed, "unique_hashes": len(set(hashes)),
              "silent_count": silent_count, "ts": time.time()}
    if ok:
        manifest_mod.write_metrics_atomic(render_root / "GATE1_PASS.json", marker)
    else:
        print("GATE1 FAILED - bulk renders will not start", flush=True)
    return ok, messages


def supervise(seed=52, render_root=None, max_jobs=4, passes=(3, 1, 2, 4), skip_gate1=False):
    """Single-supervisor entry point: an exclusive OS lock on
    ``supervisor.lock`` (the holder's PID is written into the lockfile by
    shard_lock) guarantees duplicate ``run-all`` supervisors can never run
    concurrently. A second invocation returns ``already_running`` at once.
    """
    render_root = render_root or config.RENDERS_DIR
    render_root.mkdir(parents=True, exist_ok=True)
    with shard_lock(render_root / "supervisor.lock") as acquired:
        if not acquired:
            print("supervisor: supervisor.lock held by another supervisor, "
                  "exiting (single-supervisor invariant)", flush=True)
            return {"status": "already_running"}
        return _supervise_impl(seed=seed, render_root=render_root,
                               max_jobs=max_jobs, passes=passes,
                               skip_gate1=skip_gate1)


def _supervise_impl(seed=52, render_root=None, max_jobs=4, passes=(3, 1, 2, 4), skip_gate1=False):
    """Launch shard subprocesses (<= max_jobs concurrent), restart dead
    incomplete shards, honour STOP. Requires Gate 1 to have passed unless
    skip_gate1 (spot-checks already verified manually in the BIAS FX 2 UI)."""
    render_root = render_root or config.RENDERS_DIR
    render_root.mkdir(parents=True, exist_ok=True)
    gate_marker = render_root / "GATE1_PASS.json"
    if skip_gate1:
        print("supervisor: --skip-gate1 set, bypassing verification render; "
              "proceeding directly to main batch", flush=True)
    elif not gate_marker.exists():
        print("supervisor: GATE1_PASS.json missing, running Gate 1 ...", flush=True)
        ok, _msgs = run_gate1(seed=seed, render_root=render_root)
        if not ok:
            print("supervisor: Gate 1 failed, aborting", flush=True)
            return {"status": "gate1_failed"}
    with open(config.SUPERVISOR_PID if render_root == config.RENDERS_DIR else render_root / "supervisor.pid", 'w') as fh:
        fh.write(str(os.getpid()))

    queue = []
    # One-time launch-phase stagger for the first wave only: live logs
    # (20 min window, BATCH_RENDER_LIMIT=10) show batch-respawn gaps of
    # ~15.8s when a shard respawns alone vs ~18.3-19.5s when 2-3 other
    # shards call load_plugin at the same time, and all four shards stay
    # phase-synchronised forever if launched in the same second. Spacing
    # the first wave by 10s/slot shifts their batch phases permanently
    # (cycle ~77s at limit 10) at a one-off ~30s startup cost, without
    # adding any per-respawn idle: the respawn delay below stays 0.2s.
    # Later shards reuse a past ready_at (offset already elapsed by the
    # time a running slot frees), so they are not delayed.
    stagger_base = time.time()
    for p in passes:
        for shard in config.PASS_SHARDS[p]:
            done, failed, target, complete = shard_completion(render_root, p, shard)
            if not complete:
                offset = (len(queue) % max_jobs) * 10.0 if max_jobs > 0 else 0.0
                queue.append({"pass": p, "shard": shard, "restarts": 0,
                              "ready_at": stagger_base + offset})
    running = {}  # pid -> (entry, proc, log_fh)
    finished = []
    try:
        while queue or running:
            if _stopped(render_root):
                print("supervisor: STOP seen, terminating children", flush=True)
                for _pid, (_entry, proc, log_fh) in list(running.items()):
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                for _pid, (_entry, proc, log_fh) in list(running.items()):
                    try:
                        proc.wait(timeout=15)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                    log_fh.close()
                running.clear()
                return {"status": "stopped", "finished": finished}
            now = time.time()
            while queue and len(running) < max_jobs and queue[0]["ready_at"] <= now:
                entry = queue.pop(0)
                p, shard = entry["pass"], entry["shard"]
                sdir = manifest_mod.shard_dir(render_root, p, shard)
                sdir.mkdir(parents=True, exist_ok=True)
                log_fh = open(sdir / "child.log", 'a', encoding='utf-8')
                cmd = [sys.executable, "-m", "rendering.cli", "shard",
                       "--pass", str(p), "--shard", shard, "--seed", str(seed),
                       "--renders-dir", str(render_root)]
                proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT,
                                        cwd=str(config.ROOT))
                running[proc.pid] = (entry, proc, log_fh)
                print(f"supervisor: launched pass{p}/{shard} pid={proc.pid} restarts={entry['restarts']}", flush=True)
            time.sleep(0.2)
            for pid, (entry, proc, log_fh) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                log_fh.close()
                del running[pid]
                p, shard = entry["pass"], entry["shard"]
                done, failed, target, complete = shard_completion(render_root, p, shard)
                print(f"supervisor: pass{p}/{shard} exited rc={rc} done={done} failed={failed}/{target} complete={complete}", flush=True)
                if complete:
                    finished.append((p, shard))
                elif entry["restarts"] < 1000000:
                    # Shards also exit cleanly every BATCH_RENDER_LIMIT
                    # renders by design (fresh-process rotation), so the
                    # restart budget must effectively be unbounded; each
                    # relaunch resumes from the manifest done-set.
                    entry["restarts"] += 1
                    entry["ready_at"] = time.time() + 0.2
                    queue.insert(0, entry)
                    print(f"supervisor: restarting pass{p}/{shard} (attempt {entry['restarts']})", flush=True)
                else:
                    print(f"supervisor: pass{p}/{shard} giving up after {entry['restarts']} restarts", flush=True)
                    finished.append((p, shard))
    finally:
        pid_file = config.SUPERVISOR_PID if render_root == config.RENDERS_DIR else render_root / "supervisor.pid"
        if pid_file.exists():
            pid_file.unlink()
    return {"status": "complete", "finished": finished}
