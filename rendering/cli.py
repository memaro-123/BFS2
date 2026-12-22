"""CLI: prepare / gate1 / shard / run-all / status / stop / verify.

Run with the Windows venv python (BIAS FX 2 VST3 + pedalboard are Windows-only):
    .venv_win\\Scripts\\python.exe -m rendering.cli shard --pass 1 --shard clean_blackface
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import config, manifest as manifest_mod
from .runner import prepare_templates, run_gate1, run_shard, shard_completion, supervise


def _render_root(args):
    return Path(args.renders_dir) if args.renders_dir else config.RENDERS_DIR


def cmd_prepare(args):
    results = prepare_templates()
    for amp, how in results.items():
        print(f"{amp}: {how} -> {config.TEMPLATES_DIR / (amp + '.vstpreset')}")
    return 0


def cmd_gate1(args):
    ok, messages = run_gate1(seed=args.seed, render_root=_render_root(args), n=args.n)
    print("\n".join(messages))
    print("GATE1 PASS" if ok else "GATE1 FAIL")
    return 0 if ok else 1


def cmd_shard(args):
    summary = run_shard(args.pass_id, args.shard, seed=args.seed,
                        render_root=_render_root(args), limit=args.limit)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary.get('status') == 'complete' else 2


def cmd_run_all(args):
    passes = tuple(int(x) for x in args.passes.split(',')) if args.passes else (3, 1, 2, 4)
    summary = supervise(seed=args.seed, render_root=_render_root(args),
                        max_jobs=args.jobs, passes=passes, skip_gate1=args.skip_gate1)
    print(json.dumps(summary, sort_keys=True, default=str))
    return 0 if summary.get('status') == 'complete' else 2


def _pid_alive(pid):
    if os.name == 'nt':
        import subprocess
        try:
            out = subprocess.run(['tasklist', '/FI', f'PID eq {pid}'], capture_output=True,
                                 text=True, timeout=10).stdout
            return f' {pid} ' in f' {out} ' or f'\r\n{pid} ' in out or f'\n{pid} ' in out
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _fmt_eta(sec):
    if sec is None:
        return "?"
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def cmd_status(args):
    root = _render_root(args)
    total_done = total_failed = total_target = 0
    rate_sum = 0.0
    remaining = 0
    lines = []
    for pass_id in (1, 2, 3, 4):
        p_done = p_failed = p_target = 0
        rows = []
        for shard in config.PASS_SHARDS[pass_id]:
            done, failed, target, complete = shard_completion(root, pass_id, shard)
            p_done += done; p_failed += failed; p_target += target
            mets = manifest_mod.read_metrics(manifest_mod.metrics_path(root, pass_id, shard))
            rate = (mets or {}).get('rate_per_sec') or 0.0
            if (mets or {}).get('status') == 'running':
                rate_sum += rate
            rows.append(f"  pass{pass_id}/{shard}: done={done}/{target} failed={failed} "
                        f"rate={(mets or {}).get('rate_per_sec', 0) or 0:.3f}/s "
                        f"status={'complete' if complete else 'incomplete'}")
        total_done += p_done; total_failed += p_failed; total_target += p_target
        rem_p = p_target - p_done - p_failed
        remaining += rem_p
        lines.append(f"PASS {pass_id}: {p_done}/{p_target} ({(100.0 * p_done / max(p_target, 1)):.1f}%) "
                     f"failed={p_failed} remaining={rem_p}")
        lines.extend(rows)
    eta = (remaining / rate_sum) if rate_sum > 0 else None
    lines.append(f"TOTAL: {total_done}/{total_target} ({(100.0 * total_done / max(total_target, 1)):.1f}%) "
                 f"failed={total_failed} remaining={remaining} aggregate_rate={rate_sum:.3f}/s ETA={_fmt_eta(eta)}")
    # Supervisor liveness (best effort).
    pid_file = root / "supervisor.pid"
    if pid_file.exists():
        try:
            pid = int(open(pid_file).read().strip())
            alive = _pid_alive(pid)
            if not alive:
                # PID probes are unreliable for processes launched via WSL
                # interop; fall back to recently-updated running metrics.
                latest_update = 0.0
                any_running = False
                for pass_id in (1, 2, 3, 4):
                    for shard in config.PASS_SHARDS[pass_id]:
                        mets = manifest_mod.read_metrics(
                            manifest_mod.metrics_path(root, pass_id, shard)) or {}
                        if mets.get('status') == 'running':
                            any_running = True
                            latest_update = max(latest_update, float(mets.get('updated', 0) or 0))
                alive = any_running and (time.time() - latest_update < 180)
            lines.append(f"supervisor pid={pid} alive={alive}")
        except Exception:
            lines.append("supervisor pid file unreadable")
    else:
        lines.append("supervisor: not running (no supervisor.pid)")
    lines.append(f"STOP file present={ (root / 'STOP').exists() }")
    print("\n".join(lines))
    return 0


def cmd_rigdiff(args):
    from . import rigdiff as rd
    rigs_dir = Path(args.rigs_dir) if args.rigs_dir else (config.ROOT / "rigs_from_user")
    lines = [f"# Rig hypothesis diff report\n", f"rigs_dir: {rigs_dir}\n"]
    checks = {}
    host = builder = None
    if args.render_check:
        from .audio import Host
        from .preset import Catalog, PresetBuilder
        host = Host()
        builder = PresetBuilder(Catalog())
    for pair_id, fa_name, fb_name, _kind in rd.PAIRS:
        pa, pb = rigs_dir / fa_name, rigs_dir / fb_name
        if not pa.exists() or not pb.exists():
            lines.append(f"## {pair_id}: MISSING ({fa_name} / {fb_name})\n")
            print(f"{pair_id}: MISSING")
            continue
        result = rd.analyze_pair(pair_id, pa, pb)
        lines.append(f"## {pair_id}: {result['verdict']}")
        lines.append(f"- files: {fa_name} -> {fb_name}")
        lines.append(f"- {result['detail']}")
        for e in result["entries"]:
            lines.append(f"  - [{e['where']}] {e['label']} (raw {e['raw']}): {e['a']!r} -> {e['b']!r}")
        print(f"{pair_id}: {result['verdict']} - {result['detail']}")
        if _kind == "insert":
            sig_a = [m["dspId"] for m in result["inner_a"]["sigPath"]]
            for m in result["inner_b"]["sigPath"]:
                if m["dspId"] not in sig_a:
                    desc = {p["id"]: p["value"] for p in m["param"]}
                    lines.append(f"  - inserted module {m['dspId']} params={desc} extra_keys="
                                 f"{sorted(set(m) - {'dspId','id','active','ModulePresetName','selected','param'})}")
                    print(f"  inserted {m['dspId']} params={desc}")
        else:
            for e in result["entries"]:
                print(f"  [{e['where']}] {e['label']}: {e['a']!r} -> {e['b']!r}")
        if host is not None:
            for tag, inner in (("a", result["inner_a"]), ("b", result["inner_b"])):
                info = rd.render_check_file(host, builder, inner, f"{pair_id}_{tag}")
                checks[f"{pair_id}_{tag}"] = info
                lines.append(f"- render-check {tag}: peak={info['peak']:.4f} rms={info['rms']:.4f} "
                             f"sha={info['sha256'][:12]} cab_p7={info.get('AmpCab', {}).get(7)} "
                             f"cab_p9={info.get('AmpCab', {}).get(9)} cab2_p7={info.get('cab2_p7')}")
                print(f"  render-check {tag}: peak={info['peak']:.4f} rms={info['rms']:.4f} "
                      f"sha={info['sha256'][:12]} cab_p7={info.get('AmpCab', {}).get(7)} "
                      f"cab2_p7={info.get('cab2_p7')}")
            ha, hb = checks[f"{pair_id}_a"]["sha256"], checks[f"{pair_id}_b"]["sha256"]
            lines.append(f"- pair audio differs: {ha != hb}")
        lines.append("")
    report = rigs_dir / "DIFF_REPORT.md"
    if rigs_dir.exists():
        with open(report, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"report written: {report}")
    return 0


def cmd_stop(args):
    root = _render_root(args)
    root.mkdir(parents=True, exist_ok=True)
    stop = root / "STOP"
    with open(stop, 'w') as fh:
        fh.write(f"stop requested {time.time()} pid={os.getpid()}\n")
    print(f"STOP written to {stop} (supervisor/shards poll every render and exit cleanly)")
    return 0


def cmd_verify(args):
    """Spot-check rendered wavs against manifests: existence, readability,
    duration/rate, silence/clip stats (Pass 3 exempt from silence)."""
    root = _render_root(args)
    import soundfile as sf
    problems = []
    checked = 0
    for pass_id in (1, 2, 3, 4):
        for shard in config.PASS_SHARDS[pass_id]:
            _done, _failed, latest = manifest_mod.load_done_set(
                manifest_mod.manifest_path(root, pass_id, shard), full_latest=True)
            for index, rec in sorted(latest.items()):
                if rec.get('status') != 'done':
                    continue
                checked += 1
                wet = root / rec['wet_path']
                if not wet.exists():
                    problems.append(f"pass{pass_id}/{shard} idx {index}: missing {wet}")
                    continue
                try:
                    info = sf.info(str(wet))
                except Exception as exc:
                    problems.append(f"pass{pass_id}/{shard} idx {index}: unreadable {exc}")
                    continue
                if info.samplerate != config.SAMPLE_RATE:
                    problems.append(f"pass{pass_id}/{shard} idx {index}: rate {info.samplerate}")
                if pass_id != 3 and rec.get('peak', 1) < 0.01:
                    problems.append(f"pass{pass_id}/{shard} idx {index}: silent peak={rec.get('peak')}")
                if pass_id != 3 and rec.get('clip_frac', 0) > 0.05:
                    problems.append(f"pass{pass_id}/{shard} idx {index}: clipping {rec.get('clip_frac')}")
                if args.sample and checked % max(args.sample, 1) != 0:
                    continue
    print(f"checked {checked} done records, {len(problems)} problems")
    for p in problems[:50]:
        print(" ", p)
    return 1 if problems else 0


def build_parser():
    p = argparse.ArgumentParser(prog="rendering.cli", description="Blueprint v5.2 BIAS FX 2 renderer")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("prepare", help="copy/convert amp templates into templates_v52/")
    sp.set_defaults(fn=cmd_prepare)

    sp = sub.add_parser("gate1", help="run first-25 Pass-1 guardrail check")
    sp.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    sp.add_argument("--n", type=int, default=25)
    sp.add_argument("--renders-dir", default=None)
    sp.set_defaults(fn=cmd_gate1)

    sp = sub.add_parser("shard", help="render one shard (one pass, one amp/pedal/block)")
    sp.add_argument("--pass", dest="pass_id", type=int, required=True, choices=[1, 2, 3, 4])
    sp.add_argument("--shard", required=True)
    sp.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    sp.add_argument("--limit", type=int, default=None, help="render only first N indices (debug)")
    sp.add_argument("--renders-dir", default=None)
    sp.set_defaults(fn=cmd_shard)

    sp = sub.add_parser("run-all", help="supervise all shards (auto-runs Gate 1 first)")
    sp.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
    sp.add_argument("--jobs", "--workers", dest="jobs", type=int, default=4)
    sp.add_argument("--passes", default=None, help="comma list e.g. 3,1,2,4 (default that order)")
    sp.add_argument("--skip-gate1", action="store_true",
                    help="bypass the Gate1 verification render and go straight to the main batch")
    sp.add_argument("--renders-dir", default=None)
    sp.set_defaults(fn=cmd_run_all)

    sp = sub.add_parser("status", help="progress per pass/shard, aggregate rate + ETA")
    sp.add_argument("--renders-dir", default=None)
    sp.set_defaults(fn=cmd_status)

    sp = sub.add_parser("rigdiff", help="diff user-exported rig pairs vs slot-map hypotheses")
    sp.add_argument("--rigs-dir", default=None)
    sp.add_argument("--render-check", action="store_true", help="Windows: load+render each exported rig")
    sp.set_defaults(fn=cmd_rigdiff)

    sp = sub.add_parser("stop", help="write STOP file (clean shutdown)")
    sp.add_argument("--renders-dir", default=None)
    sp.set_defaults(fn=cmd_stop)

    sp = sub.add_parser("verify", help="validate rendered wavs against manifests")
    sp.add_argument("--renders-dir", default=None)
    sp.add_argument("--sample", type=int, default=None, help="deep-check every Nth record (default all headers)")
    sp.set_defaults(fn=cmd_verify)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    sys.exit(main())
