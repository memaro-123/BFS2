"""pedalboard ``Host`` wrapper: lazy plugin load, FFT lag measurement,
zero-lag alignment, Gate-1 audio checks, atomic PCM16 WAV writes."""
import hashlib
import os
import tempfile

import numpy as np
import soundfile as sf

from . import config

MAX_LAG = 2047
TAIL_PAD = 8192


class Host:
    """One BIAS FX 2 plugin instance. Recycle by constructing a new Host."""

    def __init__(self, vst3_path=None):
        import pedalboard as pb
        self._pb = pb
        self.plugin = pb.load_plugin(vst3_path or config.VST3_PATH)
        self.renders = 0

    def load_preset_file(self, path):
        self.plugin.load_preset(str(path))

    def readback_preset_data(self):
        return bytes(self.plugin.preset_data)

    def process_stereo(self, stereo, sample_rate):
        # NOTE: pedalboard's process() defaults to reset=True, which fully
        # reinstantiates the BIAS instance (fresh DSP state) before every
        # render. Measured 2026-12-10: reset=False is ~10x faster but
        # produces different samples (up to ~6% RMS on reverb passes) than
        # the reset=True output every existing render was produced with.
        # Keep reset=True semantics for bit-identical output; speed comes
        # from fresh-process rotation + parallelism in runner.py instead.
        y = self.plugin.process(stereo, int(sample_rate), buffer_size=config.BUFFER_SIZE)
        self.renders += 1
        return np.asarray(y, dtype=np.float32)

    # -- latency ------------------------------------------------------------
    def measure_lag(self, sample_rate=config.SAMPLE_RATE):
        """FFT cross-correlation lag of the currently loaded chain, using a
        deterministic white-noise probe. Returns lag in samples (0..MAX_LAG).
        Raises RuntimeError if no correlation peak is measurable (e.g. gate
        fully closed) so the caller can fall back to a cached/base lag."""
        rng = np.random.RandomState(12345)
        n = int(sample_rate * 0.5)
        probe = (rng.randn(n) * 0.45).astype(np.float32)
        stereo = np.vstack([probe, probe]).astype(np.float32)
        padded = np.pad(stereo, ((0, 0), (0, MAX_LAG + 1024)))
        y = self.process_stereo(padded, sample_rate)[0].astype(np.float64)
        wet = y[:n + MAX_LAG + 1024]
        dry = probe.astype(np.float64)
        if np.max(np.abs(wet)) < 1e-6:
            raise RuntimeError("lag probe silent (gate closed?)")
        corr = _fft_correlation(dry, wet)
        segment = corr[:MAX_LAG + 1]
        lag = int(np.argmax(segment))
        peak = segment[lag]
        denom = (np.linalg.norm(dry) * np.linalg.norm(wet[lag:lag + len(dry)]) + 1e-12)
        if peak / denom < 0.05:
            raise RuntimeError(f"lag probe correlation too weak ({peak / denom:.3f})")
        return lag


def _fft_correlation(dry, wet):
    """corr[k] = sum_n dry[n] * wet[n+k] for k in 0..MAX_LAG, direct sum.

    Direct computation is O(MAX_LAG * n) ~ 45M multiply-adds, run once per
    chain signature; unambiguous and fast enough in numpy.
    """
    out = np.empty(MAX_LAG + 1, dtype=np.float64)
    nd = len(dry)
    for k in range(MAX_LAG + 1):
        out[k] = float(np.dot(dry, wet[k:k + nd]))
    return out


def render_aligned(host, dry_mono, sample_rate, lag):
    """Render mono dry (float32) through the loaded chain, aligned to 0 lag.

    Input gain -12 dB, stereo duplicate in, channel 0 out, tail-padded so
    delay/reverb tails entering before the clip end are captured.
    """
    gain = float(10 ** (config.GAIN_DB / 20.0))
    x = np.asarray(dry_mono, dtype=np.float32).reshape(-1)
    stereo = np.vstack([x * gain, x * gain]).astype(np.float32)
    padded = np.pad(stereo, ((0, 0), (0, TAIL_PAD)))
    y = host.process_stereo(padded, sample_rate)
    out = np.zeros(len(x), dtype=np.float32)
    src = y[0] if y.ndim > 1 else y
    seg = src[lag:lag + len(x)]
    out[:len(seg)] = seg[:len(out)]
    return out


def audio_metrics(wet):
    peak = float(np.max(np.abs(wet))) if len(wet) else 0.0
    rms = float(np.sqrt(np.mean(wet.astype(np.float64) ** 2))) if len(wet) else 0.0
    clip_frac = float(np.mean(np.abs(wet) > 0.99)) if len(wet) else 0.0
    sha = hashlib.sha256(np.asarray(wet, dtype=np.float32).tobytes()).hexdigest()
    return {"peak": peak, "rms": rms, "clip_frac": clip_frac, "sha256": sha,
            "silent": peak < 0.01, "clipping": clip_frac > 0.05}


def write_wav_atomic(path, audio, sample_rate=config.SAMPLE_RATE):
    path = str(path)
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp.wav")
    os.close(fd)
    try:
        sf.write(tmp, np.asarray(audio, dtype=np.float32), sample_rate, subtype=config.WAV_SUBTYPE)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return path


def verify_wav_file(path, expected_frames=None, expected_sr=config.SAMPLE_RATE,
                    check_silence=False):
    """Post-write integrity check: exists, non-zero size, expected
    duration/sample-rate (via header), and optionally non-silent audio.
    Returns (ok, detail, rms, peak)."""
    try:
        if not os.path.exists(path):
            return False, "missing", 0.0, 0.0
        if os.path.getsize(path) <= 0:
            return False, "empty", 0.0, 0.0
        info = sf.info(str(path))
        if expected_frames is not None and int(info.frames) != int(expected_frames):
            return False, f"frames {info.frames} != {expected_frames}", 0.0, 0.0
        if expected_sr is not None and int(info.samplerate) != int(expected_sr):
            return False, f"sr {info.samplerate} != {expected_sr}", 0.0, 0.0
        if check_silence:
            data, _sr = sf.read(str(path), dtype='float32', always_2d=False)
            if len(data) == 0:
                return False, "no frames", 0.0, 0.0
            peak = float(np.max(np.abs(data)))
            rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
            if peak < 0.01:
                return False, f"silent peak={peak:.5f}", rms, peak
            return True, "ok", rms, peak
        return True, "ok", 0.0, 0.0
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", 0.0, 0.0


def read_di(path):
    audio, sr = sf.read(str(path), dtype='float32', always_2d=False)
    if audio.ndim > 1:
        audio = audio[:, 0]
    return np.asarray(audio, dtype=np.float32), int(sr)
