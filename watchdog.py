import os
import sys
import pathlib
import subprocess
import time
import json
import shlex

PROJECT_DIR = pathlib.Path("/mnt/c/Users/andre/ai slop")
RENDERS_DIR = PROJECT_DIR / "renders_v52"
LOG_FILE = RENDERS_DIR / "watchdog.log"
KILO_BIN = "/home/memaro123/.nvm/versions/node/v22.21.0/bin/kilo"
TMUX_SESSION = "kilo_agent"

POLL_SEC = 600          # Poll every 10 minutes
MIN_RATE = 0.50         # Trigger immediately on ANY single clean poll below 0.50 files/s
COOLDOWN_SEC = 600      # 10-minute cooldown since baseline resets only AFTER Kilo exits
TARGET_TOTAL = 27700    # Total clips across Passes 1-4
MAX_POLLS_BEFORE_RESET = 7  # Hard kill & reset at 70 minutes (7 x 10m)

KILO_PROMPT = """You are fixing a render throughput drop in /mnt/c/Users/andre/ai slop (Windows path C:\\Users\\andre\\ai slop). Do NOT touch power settings, CPU throttling, or jobs severity.

GOAL:
Diagnose why render throughput dropped below 0.50 files/s (or stalled) and optimize the pipeline (workers, batch limits, respawn/staggering, caching, supervisor locks, etc.) to maximize sustained throughput (target >= 0.50 files/s, ideally ~0.8-1.0+ files/s). Ensure no stray Python rendering processes exist, start a single supervisor cleanly (.venv_win/Scripts/python.exe -m rendering.cli run-all --skip-gate1 ...), verify active workers and sustained throughput, and exit cleanly once verified (an external watchdog handles 10-minute polling).

STRICT INVARIANTS (NEVER VIOLATE):
1. Do NOT modify rendering/config.py (parameter maps, bounds, sample rate, gain, pass targets), rendering/preset.py preset-building semantics, rendering/manifest.py record schema, dataset_ready/, or any existing .wav / manifest.jsonl files. Rendered audio (bit-identical for a given spec) and manifest schema MUST remain unchanged. In particular do NOT switch pedalboard process to reset=False (measured: changes samples up to ~6% RMS) and do NOT change BUFFER_SIZE (measured: changes output hashes).
2. Never delete completed renders. Always use graceful stop (.venv_win/Scripts/python.exe -m rendering.cli stop) and --skip-gate1 when restarting.
"""

def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")

def count_wavs():
    now = time.time()
    total = 0
    have_metrics = False
    for mp in RENDERS_DIR.rglob("metrics.json"):
        have_metrics = True
        try:
            d = json.loads(mp.read_text(encoding="utf-8"))
            total += int(d.get("done") or 0)
        except (OSError, ValueError):
            pass
    if have_metrics:
        return total, None
    total = 0
    recent_5m = 0
    for p in RENDERS_DIR.rglob("*.wav"):
        total += 1
        try:
            if now - p.stat().st_mtime <= 300:
                recent_5m += 1
        except OSError:
            pass
    return total, recent_5m / 300.0

def active_python_count():
    res = subprocess.run(
        ["powershell.exe", "-Command", "(Get-Process python* -ErrorAction SilentlyContinue | Where-Object {$_.WS -gt 50MB}).Count"],
        capture_output=True, text=True
    )
    try:
        return int(res.stdout.strip() or "0")
    except ValueError:
        return 0

def is_kilo_running():
    return subprocess.run(["pgrep", "-f", "kilo run"], capture_output=True).returncode == 0

def wait_for_kilo_and_reset_baseline():
    log("Waiting for active Kilo agent to finish before starting clean 10m timer...")
    deadline = time.time() + 1800
    while time.time() < deadline:
        if not is_kilo_running():
            break
        time.sleep(15)
    time.sleep(30)
    total, _ = count_wavs()
    log(f"Kilo finished & workers warmed up. Clean 10m baseline set at done={total}.")
    return total, time.time()

def launch_kilo(reason):
    log(f"TRIGGERING KILO IN TMUX ({TMUX_SESSION}): {reason}")
    subprocess.run(["tmux", "kill-session", "-t", TMUX_SESSION], capture_output=True)
    subprocess.run(["pkill", "-9", "-f", "kilo run"], capture_output=True)
    cmd = (
        f'export PATH="/home/memaro123/.nvm/versions/node/v22.21.0/bin:$PATH"; '
        f'{shlex.quote(KILO_BIN)} run --auto {shlex.quote(KILO_PROMPT)}; '
        f'echo "=== KILO FINISHED (exit=$?) ==="; sleep 30'
    )
    subprocess.run(
        ["tmux", "new-session", "-d", "-s", TMUX_SESSION, "-c", str(PROJECT_DIR), "bash", "-c", cmd],
        check=False
    )
    log(f"Kilo launched! Attach anytime with: tmux attach -t {TMUX_SESSION}")
    time.sleep(3)

def main():
    last_kilo_ts = 0.0
    poll_count = 0

    log(f"Watchdog started (MIN_RATE={MIN_RATE}; autonomous Kilo prompt; sleep-aware; single-poll trigger; resets every {MAX_POLLS_BEFORE_RESET} polls / 70m).")

    if is_kilo_running():
        last_kilo_ts = time.time()
        log("Detected existing active Kilo agent in tmux; letting it finish without interruption.")
        prev_total, prev_ts = wait_for_kilo_and_reset_baseline()
    else:
        prev_total, _ = count_wavs()
        prev_ts = time.time()
        log(f"Baseline set at done={prev_total}; monitoring every {POLL_SEC}s.")

    while True:
        time.sleep(POLL_SEC)
        total, rate_5m = count_wavs()
        now = time.time()
        elapsed = now - prev_ts if prev_ts else POLL_SEC
        procs = active_python_count()

        if elapsed > POLL_SEC + 90:
            log(f"Laptop sleep/suspend detected (elapsed={elapsed:.0f}s > {POLL_SEC}s). Resetting clean 10m baseline at done={total} (workers={procs}).")
            prev_total, prev_ts = total, now
            if procs > 0:
                continue

        poll_count += 1
        if rate_5m is None:
            rate_5m = max(total - prev_total, 0) / max(elapsed, 1.0)
        prev_total, prev_ts = total, now
        log(f"Poll #{poll_count}/{MAX_POLLS_BEFORE_RESET}: done={total}/{TARGET_TOTAL} ({total/TARGET_TOTAL*100:.1f}%) | clean_interval_rate={rate_5m:.3f} files/s | heavy_win_python_procs={procs}")

        if total >= TARGET_TOTAL:
            log("All target clips complete! Watchdog exiting.")
            break

        stalled = (procs == 0)
        if stalled or rate_5m < MIN_RATE:
            if time.time() - last_kilo_ts < COOLDOWN_SEC:
                log(f"Alert (stalled={stalled}, rate={rate_5m:.3f} < {MIN_RATE}), but in cooldown. Waiting...")
            else:
                reason = "0 active workers" if stalled else f"clean_interval_rate={rate_5m:.3f} < {MIN_RATE} (single-poll trigger)"
                last_kilo_ts = time.time()
                launch_kilo(reason)
                prev_total, prev_ts = wait_for_kilo_and_reset_baseline()

        if poll_count >= MAX_POLLS_BEFORE_RESET:
            log(f"Reached {MAX_POLLS_BEFORE_RESET} clean polls (70m). Force-killing Kilo/tmux and restarting watchdog...")
            subprocess.run(["tmux", "kill-session", "-t", TMUX_SESSION], capture_output=True)
            subprocess.run(["pkill", "-9", "-f", "kilo"], capture_output=True)
            os.execv(sys.executable, [sys.executable] + sys.argv)

if __name__ == "__main__":
    main()
