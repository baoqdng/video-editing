"""
pipeline/sfx_audio_engine.py
Audio, Original Mouse/Keyboard, Real Pencil, Speech, Background Score & Sound Effects Engine:
- Keeps REAL original camera audio for:
    * Speech (keep_speech)
    * Original Mouse & Keyboard (keep_kbd, with atempo for sped clips)
    * Original Recorded Pencil-on-Paper (keep_pencil)
- Completely silences constant PC/room fan noise via highpass + afftdn + adaptive envelope noise gate.
- Generates Zalo message chime (zalo_chime.wav) + phone vibrate at first scene (C0070).
- Extracts real Foley (door lock & latch from C0138, tape pull from C0144).
- Mixes continuous scene-matched background music slice onto every segment.
"""

import os
import subprocess
import numpy as np
import soundfile as sf
from scipy.signal import butter, lfilter
from .config import CACHE_DIR, FFMPEG_EXE, AUDIO_CONFIG

SFX_DIR = os.path.join(CACHE_DIR, "sfx")
SR = AUDIO_CONFIG["sample_rate"]  # 48000 Hz


def _bandpass(sig, low_hz, high_hz, sr=SR, order=3):
    nyq = 0.5 * sr
    b, a = butter(order, [max(20.0, low_hz) / nyq, min(nyq * 0.95, high_hz) / nyq], btype="band")
    return lfilter(b, a, sig)


def _fade(sig, fade_in_s=0.015, fade_out_s=0.03, sr=SR):
    out = sig.copy()
    n_in = min(len(out) // 2, int(fade_in_s * sr))
    n_out = min(len(out) // 2, int(fade_out_s * sr))
    if n_in > 0:
        env_in = np.linspace(0.0, 1.0, n_in, dtype=np.float32)[:, None] if out.ndim == 2 else np.linspace(0.0, 1.0, n_in, dtype=np.float32)
        out[:n_in] *= env_in
    if n_out > 0:
        env_out = np.linspace(1.0, 0.0, n_out, dtype=np.float32)[:, None] if out.ndim == 2 else np.linspace(1.0, 0.0, n_out, dtype=np.float32)
        out[-n_out:] *= env_out
    return out


def _normalize(sig, peak=0.45):
    m = float(np.max(np.abs(sig)))
    if m > 1e-6:
        return (sig / m) * peak
    return sig


def _gate_fan_noise(audio, thresh_mult=1.75, min_floor=0.006, release_s=0.075, floor_atten=0.0):
    """
    Adaptive envelope noise gate that cleanly silences steady PC/room fan noise
    while letting sharp keystrokes, mouse clicks, pencil scratches, and speech through.
    """
    if len(audio) < int(0.05 * SR):
        return audio
    mono = np.mean(np.abs(audio), axis=-1) if audio.ndim == 2 else np.abs(audio)
    hop = int(0.025 * SR)  # 25ms blocks
    n_blocks = max(1, len(mono) // hop)
    block_rms = np.array([
        float(np.sqrt(np.mean(mono[i * hop:(i + 1) * hop] ** 2)))
        for i in range(n_blocks)
    ], dtype=np.float32)

    # Noise floor = 25th percentile block RMS (captures constant fan drone)
    noise_floor = max(min_floor, float(np.percentile(block_rms, 25)))
    peak_rms = float(np.max(block_rms))

    # If clip has almost no transient above noise floor, silence the fan completely
    if peak_rms < noise_floor * 1.35:
        return audio * floor_atten

    thresh_low = noise_floor * (thresh_mult * 0.85)
    thresh_high = noise_floor * thresh_mult

    # Smooth block-level gain
    gains = np.clip((block_rms - thresh_low) / max(1e-5, thresh_high - thresh_low), floor_atten, 1.0)

    # Hold/release smoothing so words & strokes don't chop prematurely
    rel_blocks = max(1, int(round(release_s / 0.025)))
    held = gains.copy()
    for i in range(1, len(held)):
        if held[i] < held[i - 1]:
            decay_step = 1.0 / rel_blocks
            held[i] = max(held[i], held[i - 1] - decay_step)
    # Slight 1-block lookahead attack
    for i in range(len(held) - 1):
        held[i] = max(held[i], held[i + 1] * 0.7)

    # Upsample smooth gain curve to audio samples
    x_blocks = np.linspace(0, len(audio) - 1, len(held), dtype=np.float32)
    x_samp = np.arange(len(audio), dtype=np.float32)
    env = np.interp(x_samp, x_blocks, held).astype(np.float32)

    if audio.ndim == 2:
        return audio * env[:, None]
    return audio * env


def _build_atempo_filters(speed):
    filters = []
    rem = float(speed)
    while rem > 2.0 + 1e-5:
        filters.append("atempo=2.0")
        rem /= 2.0
    while rem < 0.5 - 1e-5:
        filters.append("atempo=0.5")
        rem /= 0.5
    if abs(rem - 1.0) > 1e-3:
        filters.append(f"atempo={rem:.4f}")
    return filters


def extract_real_sfx(source_dir=r"D:\SOURCE FINAL"):
    """Extract & denoise real Foley sounds from raw footage (door lock, latch, tape)."""
    os.makedirs(SFX_DIR, exist_ok=True)

    extractions = [
        ("door_lock_real.wav", os.path.join(source_dir, "C0138.MP4"), 16.15, 0.85, "highpass=f=120,afftdn=nr=24:nf=-26,dynaudnorm=p=0.7"),
        ("door_latch_real.wav", os.path.join(source_dir, "C0138.MP4"), 14.55, 0.55, "highpass=f=140,afftdn=nr=24:nf=-26,dynaudnorm=p=0.65"),
        ("tape_pull_real.wav", os.path.join(source_dir, "C0144.MP4"), 7.00, 1.80, "highpass=f=220,afftdn=nr=24:nf=-26,equalizer=f=4500:t=q:w=1.4:g=2.5"),
    ]

    for fname, mp4, ss, dur, af in extractions:
        out_wav = os.path.join(SFX_DIR, fname)
        if os.path.exists(mp4):
            cmd = [
                FFMPEG_EXE, "-y",
                "-ss", f"{ss:.2f}", "-t", f"{dur:.2f}",
                "-i", mp4, "-vn",
                "-af", af,
                "-ar", str(SR), "-ac", "2",
                out_wav
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if os.path.exists(out_wav):
                data, _ = sf.read(out_wav, dtype="float32")
                data = _gate_fan_noise(data, thresh_mult=1.5, min_floor=0.004)
                data = _fade(_normalize(data, peak=0.45), 0.015, 0.05)
                sf.write(out_wav, data, SR)


def synthesize_clean_sfx():
    """Synthesize subtle acoustic Foley SFX including Zalo notification chime."""
    os.makedirs(SFX_DIR, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Phone vibration on wooden desk
    t = np.linspace(0, 1.6, int(SR * 1.6), endpoint=False, dtype=np.float32)
    env = np.zeros_like(t)
    for b_start, b_end in [(0.10, 0.48), (0.78, 1.15)]:
        m = (t >= b_start) & (t <= b_end)
        local = (t[m] - b_start) / (b_end - b_start)
        env[m] = np.maximum(0.0, np.sin(np.pi * local)) ** 0.5
    buzz = (
        0.55 * np.sin(2 * np.pi * 158.0 * t)
        + 0.30 * np.sin(2 * np.pi * 316.0 * t)
        + 0.15 * _bandpass(rng.standard_normal(len(t)).astype(np.float32), 180, 650)
    ) * env
    sf.write(os.path.join(SFX_DIR, "phone_vibrate.wav"), _normalize(np.stack([buzz, buzz * 0.96], axis=-1), 0.25), SR)

    # 2. Zalo incoming message notification chime (clean 2-note crystalline bell/marimba)
    dur_z = 0.75
    tz = np.linspace(0, dur_z, int(SR * dur_z), endpoint=False, dtype=np.float32)
    zalo = np.zeros_like(tz)
    # Classic two-note bright upward ping (B5 -> E6) with glassy soft marimba overtone
    for f0, t0, amp in [(987.77, 0.02, 0.85), (1318.51, 0.13, 1.00)]:
        m = tz >= t0
        dt = tz[m] - t0
        att = np.minimum(1.0, dt / 0.004)
        tone = (
            1.00 * np.sin(2 * np.pi * f0 * dt) * np.exp(-dt * 8.5)
            + 0.28 * np.sin(2 * np.pi * (f0 * 2.0) * dt) * np.exp(-dt * 18.0)
            + 0.08 * np.sin(2 * np.pi * (f0 * 3.0) * dt) * np.exp(-dt * 28.0)
        )
        zalo[m] += att * tone * amp
    zalo_st = np.stack([zalo, zalo * 0.98], axis=-1)
    sf.write(os.path.join(SFX_DIR, "zalo_chime.wav"), _normalize(zalo_st, 0.36), SR)

    # 3. Lamp switch click
    t_sw = np.linspace(0, 0.20, int(SR * 0.20), endpoint=False, dtype=np.float32)
    sw = (_bandpass(rng.standard_normal(len(t_sw)).astype(np.float32), 1800, 7500) * np.exp(-t_sw * 160.0)
          + 0.45 * np.sin(2 * np.pi * 3100 * t_sw) * np.exp(-t_sw * 210.0))
    sf.write(os.path.join(SFX_DIR, "switch_click.wav"), _normalize(np.stack([sw, sw], axis=-1), 0.38), SR)

    # 4. Subtle chapter swell
    t_wh = np.linspace(0, 1.6, int(SR * 1.6), endpoint=False, dtype=np.float32)
    env_wh = np.maximum(0.0, np.sin(np.pi * (t_wh / 1.6))) ** 2.0
    air = _bandpass(rng.standard_normal(len(t_wh)).astype(np.float32), 55, 210) * env_wh
    sf.write(os.path.join(SFX_DIR, "chapter_whoosh.wav"), _normalize(np.stack([air, air], axis=-1), 0.14), SR)


def prepare_sfx_bank(source_dir=r"D:\SOURCE FINAL"):
    extract_real_sfx(source_dir)
    synthesize_clean_sfx()
    print(f"[Audio/SFX] Foley bank ready in: {SFX_DIR}")


def _load_sfx(name, gain=1.0):
    p = os.path.join(SFX_DIR, name)
    if not os.path.exists(p):
        return np.zeros((100, 2), dtype=np.float32)
    data, sr = sf.read(p, dtype="float32")
    if data.ndim == 1:
        data = np.stack([data, data], axis=-1)
    return data * gain


def _mix_into(buf, sfx_data, offset_sec):
    start_idx = max(0, int(offset_sec * SR))
    if start_idx >= len(buf):
        return buf
    avail = min(len(sfx_data), len(buf) - start_idx)
    buf[start_idx:start_idx + avail] += sfx_data[:avail]
    return buf


def build_clip_audio_wav(item, out_wav_path, score_data=None, score_start_s=0.0):
    """
    Build mastered 48kHz stereo audio track:
    - keep_speech: real speech (fan noise gated out cleanly)
    - keep_kbd: real keyboard & mouse (fan hum cut + noise-gated out)
    - keep_pencil: real recorded pencil-on-paper sound (fan noise completely gated out)
    - mute_with_sfx: silent raw mic, clean SFX + continuous music
    """
    dur = float(item["out_duration_sec"])
    n_samples = max(1, int(round(dur * SR)))
    mix = np.zeros((n_samples, 2), dtype=np.float32)

    if score_data is not None:
        s_idx = max(0, int(round(score_start_s * SR)))
        avail_m = min(n_samples, max(0, len(score_data) - s_idx))
        if avail_m > 0:
            mix[:avail_m] += score_data[s_idx:s_idx + avail_m]

    audio_mode = item.get("audio_mode", "mute_with_sfx")
    speed = float(item.get("speed", 1.0))

    if audio_mode in ("keep_speech", "keep_kbd", "keep_pencil"):
        raw_tmp = out_wav_path + ".raw.wav"
        atempo_list = _build_atempo_filters(speed) if speed > 1.01 else []

        if audio_mode == "keep_speech":
            af_parts = [
                "highpass=f=110",
                "afftdn=nr=24:nf=-27:tn=1",
                "equalizer=f=220:t=q:w=1.2:g=1.8",
                "equalizer=f=3600:t=q:w=1.4:g=1.5",
                "acompressor=threshold=-20dB:ratio=2.5:attack=12:release=110:makeup=2.2dB",
            ]
            gain = 0.95
            gate_mult, gate_rel = 1.60, 0.14
        elif audio_mode == "keep_pencil":
            # Keep crisp real pencil graphite friction, kill fan hum below 650Hz
            af_parts = atempo_list + [
                "highpass=f=650",
                "afftdn=nr=28:nf=-26:tn=1",
                "equalizer=f=3200:t=q:w=1.2:g=6.5",
            ]
            gain = 2.20
            gate_mult, gate_rel = 1.65, 0.08
        else:  # keep_kbd: kill fan hum below 360Hz, preserve real clicks/keystrokes
            af_parts = atempo_list + [
                "highpass=f=360",
                "afftdn=nr=26:nf=-26:tn=1",
                "equalizer=f=3400:t=q:w=1.4:g=4.0",
                "acompressor=threshold=-24dB:ratio=2.0:attack=8:release=90:makeup=2.0dB",
            ]
            gain = 1.15
            gate_mult, gate_rel = 1.65, 0.06

        af = ",".join(af_parts)
        cmd = [
            FFMPEG_EXE, "-y",
            "-ss", f"{item['in_sec']:.3f}",
            "-t", f"{item['src_duration_sec']:.3f}",
            "-i", item["path"],
            "-vn", "-af", af,
            "-ar", str(SR), "-ac", "2",
            raw_tmp
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(raw_tmp):
            raw_data, _ = sf.read(raw_tmp, dtype="float32")
            if raw_data.ndim == 1:
                raw_data = np.stack([raw_data, raw_data], axis=-1)
            # Gate out residual steady fan noise completely
            raw_data = _gate_fan_noise(raw_data, thresh_mult=gate_mult, min_floor=0.005, release_s=gate_rel, floor_atten=0.0)
            raw_data = _fade(raw_data, 0.03, 0.05) * gain
            _mix_into(mix, raw_data, 0.0)
            try:
                os.remove(raw_tmp)
            except Exception:
                pass

    for sfx_name, offset_sec, sfx_gain in item.get("sfx_events", []):
        sfx_buf = _load_sfx(sfx_name, gain=sfx_gain)
        _mix_into(mix, sfx_buf, offset_sec)

    # Gentle soft limiter above 0.80 to prevent harsh digital clipping when SFX hits a drum peak
    over = np.abs(mix) > 0.80
    if np.any(over):
        mix = np.where(over, np.sign(mix) * (0.80 + 0.15 * np.tanh((np.abs(mix) - 0.80) / 0.15)), mix)
    mix = np.clip(mix, -0.95, 0.95)
    sf.write(out_wav_path, mix, SR)
    return out_wav_path
