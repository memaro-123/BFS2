import json
import os
import sys
import pathlib
import shutil
import subprocess
import time
import shlex

PROJECT_DIR = pathlib.Path(__file__).resolve().parent
TRAIN_DIR = PROJECT_DIR / "training"
CHECKPOINT_DIR = TRAIN_DIR / "checkpoints"
FT_CHECKPOINT_DIR = TRAIN_DIR / "checkpoints"
OLD_CHECKPOINT_DIR = TRAIN_DIR / "checkpoints"
LOG_FILE = TRAIN_DIR / "watchdog.log"
TMUX_SESSION = "training_stage1"
PYTHON = str(PROJECT_DIR / ".venv_gpu" / "bin" / "python")
KILO_BIN = shutil.which("kilo") or "kilo"

POLL_SEC = 300          # Poll every 5 minutes
STALL_SEC = 1800        # Flag stall if no checkpoint/progress update for 30 min
FIRST_EPOCH_SEC = 2400  # Allow up to 40 min for first epoch (model load / scan)
COOLDOWN_SEC = 300
MAX_EPOCHS = 20

FT_INIT_WEIGHTS = OLD_CHECKPOINT_DIR / "best.pt"

ROFORMER_DIR = pathlib.Path.home() / "datasets" / "bfs2" / "dataset_ready" / "separated"
RENDERS_DIR = pathlib.Path.home() / "datasets" / "bfs2" / "renders_v52"
BACKING_DIR = pathlib.Path.home() / "datasets" / "bfs2" / "dataset_ready" / "backing_tracks"

TRAIN_CMD = (
    f"{shlex.quote(PYTHON)} -u -m training.train "
    f"--renders-dir {shlex.quote(str(RENDERS_DIR))} "
    f"--backing-dir {shlex.quote(str(BACKING_DIR))} "
    f"--epochs {MAX_EPOCHS} --batch-size 1 --accum-steps 8 --device cuda "
    f"--checkpoint-dir training/checkpoints --num-workers 2 "
    f"--roformer-dir {shlex.quote(str(ROFORMER_DIR))} --roformer-prob 0.5 --roformer-val-prob 1.0"
)

KILO_PROMPT = f"""You are fixing a Stage 1 training stall/crash in {PROJECT_DIR}. Diagnose why training stopped progressing and resume it (use --resume training/checkpoints/latest.pt when a checkpoint exists). Do NOT modify training/config.py hyperparameters or model architecture. Exit cleanly once training is running again.
"""


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def latest_checkpoint_mtime():
    latest = FT_CHECKPOINT_DIR / "latest.pt"
    if latest.exists():
        return latest.stat().st_mtime
    return None


def read_progress():
    path = FT_CHECKPOINT_DIR / "progress.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def is_training_running():
    return subprocess.run(["pgrep", "-f", r"python.*-m training\.train"], capture_output=True).returncode == 0


def build_train_cmd():
    latest = FT_CHECKPOINT_DIR / "latest.pt"
    common = (
        f"--renders-dir {shlex.quote(str(RENDERS_DIR))} "
        f"--backing-dir {shlex.quote(str(BACKING_DIR))} "
        f"--epochs {MAX_EPOCHS} --batch-size 1 --accum-steps 8 --device cuda "
        f"--checkpoint-dir training/checkpoints --num-workers 2 "
        f"--roformer-dir {shlex.quote(str(ROFORMER_DIR))} --roformer-prob 0.5 --roformer-val-prob 1.0"
    )
    if latest.exists():
        return (
            f"{shlex.quote(PYTHON)} -u -m training.train {common} "
            f"--resume {shlex.quote(str(latest))}"
        )
    if FT_INIT_WEIGHTS.exists():
        return (
            f"{shlex.quote(PYTHON)} -u -m training.train {common} "
            f"--init-weights {shlex.quote(str(FT_INIT_WEIGHTS))}"
        )
    return f"{shlex.quote(PYTHON)} -u -m training.train {common}"


def launch_training(reason):
    log(f"LAUNCHING TRAINING: {reason}")
    cmd = build_train_cmd()
    log(f"  cmd: {cmd}")
    subprocess.Popen(
        ["bash", "-c", cmd],
        cwd=str(PROJECT_DIR),
        stdin=subprocess.DEVNULL,
        stdout=open("train_ft.log", "ab"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log("Training launched!")


def is_kilo_running():
    return subprocess.run(["pgrep", "-f", "kilo run"], capture_output=True).returncode == 0


def wait_for_kilo_and_reset_baseline():
    log("Waiting for active Kilo agent to finish before resetting baseline...")
    deadline = time.time() + 1800
    while time.time() < deadline:
        if not is_kilo_running():
            break
        time.sleep(15)
    time.sleep(30)
    mtime = latest_checkpoint_mtime()
    log(f"Kilo finished. Baseline reset at ckpt_mtime={mtime}.")
    return mtime, time.time()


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
        check=False,
    )
    log(f"Kilo launched! Attach anytime with: tmux attach -t {TMUX_SESSION}")
    time.sleep(3)


def gpu_oom_detected():
    try:
        out = subprocess.run(
            ["nvidia-smi"], capture_output=True, text=True, timeout=15
        ).stdout
    except Exception:
        return False
    return "Out of Memory" in out or "oom" in out.lower()


def main():
    FT_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    last_ckpt_mtime = latest_checkpoint_mtime()
    last_progress_ts = time.time()
    prev_step = None
    prev_step_ts = None
    oom_reported = False

    log(f"Watchdog started (monitor+recover); ckpt_mtime={last_ckpt_mtime}, poll={POLL_SEC}s.")

    first = True
    while True:
        if not first:
            time.sleep(POLL_SEC)
        first = False
        now = time.time()
        ckpt_mtime = latest_checkpoint_mtime()
        running = is_training_running()
        oom = gpu_oom_detected()
        progress = read_progress()
        progress_mtime = (FT_CHECKPOINT_DIR / "progress.json").stat().st_mtime if (FT_CHECKPOINT_DIR / "progress.json").exists() else None

        if oom and not oom_reported:
            log("OOM detected on GPU; will not relaunch until memory clears.")
            oom_reported = True
        if not oom:
            oom_reported = False

        if progress_mtime is not None and progress_mtime > last_progress_ts:
            last_progress_ts = progress_mtime
        if ckpt_mtime is not None and (last_ckpt_mtime is None or ckpt_mtime > last_ckpt_mtime):
            last_ckpt_mtime = ckpt_mtime
            last_progress_ts = now

        elapsed = now - last_progress_ts
        stalled = (not running) or oom
        if running and not oom and elapsed > STALL_SEC:
            if progress.get("phase") in ("epoch", "data_loaded") and elapsed < FIRST_EPOCH_SEC:
                stalled = False
            else:
                stalled = True

        if (not running) and not oom and not stalled:
            pass  # training healthy
        elif (not running) and not oom:
            launch_training("no training.train process found")

        phase = progress.get("phase", "none")
        epoch = progress.get("epoch", "-")
        total = progress.get("epochs_total", "?")
        step = progress.get("global_step")
        total_steps = progress.get("total_steps")
        rate_str = ""
        if isinstance(step, (int, float)):
            if prev_step is not None and prev_step_ts is not None and now > prev_step_ts and step >= prev_step:
                rate = (step - prev_step) / (now - prev_step_ts)
                rate_str = f" rate={rate:.2f} steps/s"
            prev_step = step
            prev_step_ts = now

        log(
            f"Poll: running={running} stalled={stalled} oom={oom} phase={phase} "
            f"epoch={epoch}/{total} step={step}/{total_steps}{rate_str} "
            f"progress_age={elapsed:.0f}s ckpt_mtime={ckpt_mtime}"
        )
        if phase == "epoch":
            log(f"  train_loss={progress.get('train_loss')} val_loss={progress.get('val_loss')} "
                f"top3={progress.get('top3_recall')} slot_mae={progress.get('slot_mae')} best={progress.get('best_val_loss')}")


if __name__ == "__main__":
    main()
