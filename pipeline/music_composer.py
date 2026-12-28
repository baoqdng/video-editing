"""
pipeline/music_composer.py
Scene-Matched Cinematic Background Music Composer (48kHz Stereo)
Default style: "afrobeat" (Warm Afro-Chill / Afrobeats / Amapiano-touched groove)
Fallback style: "felt_piano" (Original slow organic felt-piano & ambient pad)

Afrobeat Emotional Arc across Chapters:
  - ch1_night    (94 BPM, Am):  Late-night Afro-R&B / Alté — warm Rhodes, sparse rim, deep log bass, soft shaker
  - ch2_search   (104 BPM, Cm): Driving syncopated Afrobeats — tresillo kick/rim, congas, muted guitar chops, shakers
  - ch2_hope     (106 BPM, F):  Uplifting sunny Afro-pop — bright kalimba hook, bouncy log bass, open hats, Rhodes
  - ch3_farewell (98 BPM, G):   Nostalgic Afro-soul / Highlife — warm swung groove, tender marimba motif, lush Rhodes
  - ch4_home     (105 BPM, C):  Glowing golden-hour Afrobeats finale — full joyful percussion, guitar + kalimba riff

Automatically ducks (-10 dB) smoothly under spoken dialogue windows.
"""

import os
import numpy as np
import soundfile as sf
from scipy.signal import butter as _butter, sosfilt
from .config import CACHE_DIR, AUDIO_CONFIG

SR = AUDIO_CONFIG["sample_rate"]  # 48000 Hz


def _midi_to_hz(midi_note):
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def _lowpass(sig, cutoff_hz, sr=SR, order=2):
    nyq = 0.5 * sr
    sos = _butter(order, min(0.95, cutoff_hz / nyq), btype="low", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _highpass(sig, cutoff_hz, sr=SR, order=2):
    nyq = 0.5 * sr
    sos = _butter(order, max(15.0, cutoff_hz) / nyq, btype="high", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _bandpass(sig, low_hz, high_hz, sr=SR, order=2):
    nyq = 0.5 * sr
    lo = max(20.0, low_hz) / nyq
    hi = min(nyq * 0.95, high_hz) / nyq
    if lo >= hi:
        return sig
    sos = _butter(order, [lo, hi], btype="band", output="sos")
    return sosfilt(sos, sig).astype(np.float32)


def _add_stereo_buf(dest, mono_or_st, start_s, gain=1.0, pan=0.5):
    """Mix a mono (N,) or stereo (N,2) clip into stereo buffer dest at start_s."""
    idx = int(round(start_s * SR))
    if idx >= len(dest):
        return
    if mono_or_st.ndim == 1:
        sig = mono_or_st
        skip = max(0, -idx)
        dst_i = max(0, idx)
        avail = min(len(sig) - skip, len(dest) - dst_i)
        if avail <= 0:
            return
        angle = np.clip(pan, 0.0, 1.0) * (np.pi * 0.5)
        gl = float(np.cos(angle)) * 1.414 * gain * 0.707
        gr = float(np.sin(angle)) * 1.414 * gain * 0.707
        dest[dst_i:dst_i + avail, 0] += sig[skip:skip + avail] * gl
        dest[dst_i:dst_i + avail, 1] += sig[skip:skip + avail] * gr
    else:
        sig = mono_or_st
        skip = max(0, -idx)
        dst_i = max(0, idx)
        avail = min(len(sig) - skip, len(dest) - dst_i)
        if avail <= 0:
            return
        dest[dst_i:dst_i + avail] += sig[skip:skip + avail] * gain


def _add_stereo_reverb(buf, wet=0.28, taps=None):
    """Multi-tap warm stereo room/plate reverb."""
    out = buf.copy()
    if taps is None:
        taps = [
            (int(0.031 * SR), 0.26, 0.17),
            (int(0.059 * SR), 0.16, 0.24),
            (int(0.107 * SR), 0.17, 0.12),
            (int(0.169 * SR), 0.10, 0.13),
            (int(0.241 * SR), 0.07, 0.08),
        ]
    n = len(buf)
    damped = np.stack([_lowpass(buf[:, 0], 4200.0), _lowpass(buf[:, 1], 4200.0)], axis=-1)
    for delay, g_l, g_r in taps:
        if delay < n:
            out[delay:, 0] += damped[:n - delay, 1] * g_l * wet
            out[delay:, 1] += damped[:n - delay, 0] * g_r * wet
    return out


def _add_dotted8th_delay(buf, beat_s, feedback=0.34, wet=0.32):
    """Stereo ping-pong dotted-8th delay (classic Afrobeat guitar/kalimba bounce)."""
    d_l = max(1, int(round(beat_s * 0.75 * SR)))
    d_r = max(1, int(round(beat_s * 0.75 * SR)))
    n = len(buf)
    wet_buf = np.zeros_like(buf)
    src_l = _bandpass(buf[:, 0], 260.0, 3800.0)
    src_r = _bandpass(buf[:, 1], 260.0, 3800.0)

    tap_l, tap_r = src_l, src_r
    g = 1.0
    for k in range(1, 4):
        g *= feedback
        off = k * d_l
        if off >= n:
            break
        if k % 2 == 1:
            wet_buf[off:, 0] += tap_r[:n - off] * g
            wet_buf[off:, 1] += tap_l[:n - off] * g * 0.85
        else:
            wet_buf[off:, 0] += tap_l[:n - off] * g * 0.85
            wet_buf[off:, 1] += tap_r[:n - off] * g

    return buf + wet_buf * wet


# ==============================================================================
# AFROBEAT INSTRUMENT SYNTHESIS
# ==============================================================================

def _afro_kick(vel=1.0):
    """Tight, warm, punchy Afrobeats kick drum."""
    dur = 0.28
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    # Curved pitch sweep 148 Hz -> 47 Hz
    f_env = 47.0 + 101.0 * np.exp(-t * 34.0)
    phase = 2.0 * np.pi * np.cumsum(f_env) / SR
    body = np.sin(phase) * np.exp(-t * 11.5)
    # Slight warm 2nd harmonic
    warm = 0.18 * np.sin(2.0 * phase) * np.exp(-t * 22.0)
    # Subtle soft beater click
    click = np.exp(-t * 380.0) * _bandpass(np.random.default_rng(11).standard_normal(n).astype(np.float32), 700, 3200) * 0.22
    out = np.tanh((body + warm + click) * 1.45) * 0.72 * vel
    return out.astype(np.float32)


def _afro_rim(rng, vel=1.0, woody_freq=760.0):
    """Crisp woody Afrobeat rimshot / clave knock."""
    dur = 0.12
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    f_body = woody_freq * (1.0 + 0.018 * rng.standard_normal())
    tone = (
        0.75 * np.sin(2 * np.pi * (f_body * 0.48) * t) * np.exp(-t * 58.0)
        + 0.65 * np.sin(2 * np.pi * f_body * t) * np.exp(-t * 72.0)
        + 0.28 * np.sin(2 * np.pi * (f_body * 2.18) * t) * np.exp(-t * 130.0)
    )
    snap = _bandpass(rng.standard_normal(n).astype(np.float32), 1800.0, 6500.0) * np.exp(-t * 135.0) * 0.72
    out = np.tanh((tone + snap) * 1.40) * 0.56 * vel
    return out.astype(np.float32)


def _afro_shaker(rng, vel=1.0, bright=1.0):
    """Organic shekere / cabasa 16th-note shaker hit."""
    dur = 0.085
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    noise = rng.standard_normal(n).astype(np.float32)
    lo = 4800.0 + 400.0 * rng.standard_normal()
    hi = min(14500.0, 12800.0 * bright)
    sh = _bandpass(noise, max(3500.0, lo), hi)
    # Soft rounded attack (feels like beaded shekere swing)
    att = np.minimum(1.0, t / 0.009) ** 1.25
    env = att * np.exp(-t * 46.0)
    return (sh * env * 0.42 * vel).astype(np.float32)


def _afro_hat_open(rng, vel=1.0):
    """Airy subtle open hi-hat accent."""
    dur = 0.19
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    noise = _bandpass(rng.standard_normal(n).astype(np.float32), 6800.0, 14800.0)
    env = np.minimum(1.0, t / 0.004) * np.exp(-t * 18.0)
    return (noise * env * 0.24 * vel).astype(np.float32)


def _afro_conga(rng, pitch_hz=185.0, vel=1.0, is_slap=False):
    """West African conga / djembe / talking-drum accent."""
    dur = 0.24 if not is_slap else 0.14
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    # Subtle warm pitch bend down from tension knock
    bend = 1.0 + (0.38 if is_slap else 0.22) * np.exp(-t * 42.0)
    phase = 2.0 * np.pi * np.cumsum(pitch_hz * bend) / SR
    decay = 28.0 if is_slap else 15.5
    body = (
        0.90 * np.sin(phase) * np.exp(-t * decay)
        + 0.26 * np.sin(2.0 * phase * 1.02) * np.exp(-t * (decay * 1.8))
    )
    if is_slap:
        slap = _bandpass(rng.standard_normal(n).astype(np.float32), 900.0, 4200.0) * np.exp(-t * 95.0) * 0.42
    else:
        slap = _bandpass(rng.standard_normal(n).astype(np.float32), 500.0, 2200.0) * np.exp(-t * 120.0) * 0.18
    out = np.tanh((body + slap) * 1.2) * 0.36 * vel
    return out.astype(np.float32)


def _log_bass_note(midi_note, dur_s, vel=1.0, knock=0.65):
    """Warm Afrobeats/Amapiano-inspired log-drum & sub bass."""
    n = max(16, int(round(dur_s * SR)))
    t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
    f0 = _midi_to_hz(midi_note)
    # Characteristic soft woody pitch knock at transient
    f_env = f0 * (1.0 + knock * 0.72 * np.exp(-t * 46.0))
    phase = 2.0 * np.pi * np.cumsum(f_env) / SR
    sub = 0.88 * np.sin(phase) * np.exp(-t * (2.6 + 1.2 / max(0.2, dur_s)))
    # Punchy woody overtone on log attack
    mid = 0.28 * np.sin(2.0 * phase) * np.exp(-t * 14.0)
    top = 0.10 * np.sin(3.0 * phase) * np.exp(-t * 28.0)
    att = np.minimum(1.0, t / 0.005)
    rel_n = min(n // 3, int(0.04 * SR))
    out = (sub + mid + top) * att
    if rel_n > 0:
        out[-rel_n:] *= np.linspace(1.0, 0.0, rel_n, dtype=np.float32)
    out = np.tanh(out * 1.25) * 0.50 * vel
    return _lowpass(out, 420.0)


def _rhodes_chord(midi_notes, dur_s, vel=0.7, trem_hz=3.2):
    """Warm Fender Rhodes electric piano chord with subtle tine bell & stereo tremolo."""
    n = max(16, int(round(dur_s * SR)))
    t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
    mono = np.zeros(n, dtype=np.float32)
    for idx, m in enumerate(midi_notes):
        f = _midi_to_hz(m)
        # Tiny strum spread (~12ms per note) so chords feel played by hands
        delay = int(idx * 0.011 * SR)
        if delay >= n:
            continue
        dt = t[:n - delay]
        att = np.minimum(1.0, dt / 0.014) ** 1.15
        fund = np.sin(2 * np.pi * f * dt) * np.exp(-dt * 1.05)
        h2 = 0.22 * np.sin(2 * np.pi * (f * 2.0008) * dt) * np.exp(-dt * 2.2)
        # Classic Rhodes metallic-bell tine attack
        tine = 0.16 * np.sin(2 * np.pi * (f * 4.0) * dt) * np.exp(-dt * 14.0)
        mono[delay:] += (fund + h2 + tine) * att

    mono = _lowpass(mono, 3400.0) * (vel * 0.165)
    rel_n = min(n // 3, int(0.08 * SR))
    if rel_n > 0:
        mono[-rel_n:] *= np.linspace(1.0, 0.0, rel_n, dtype=np.float32)

    # Subtle stereo auto-pan tremolo
    pan_lfo = 0.18 * np.sin(2 * np.pi * trem_hz * t)
    left = mono * (0.82 - pan_lfo)
    right = mono * (0.82 + pan_lfo)
    return np.stack([left, right], axis=-1).astype(np.float32)


def _muted_guitar_pluck(midi_note, dur_s=0.22, vel=0.7):
    """Palm-muted warm Afrobeat rhythm guitar chop/pluck."""
    n = max(16, int(round(dur_s * SR)))
    t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
    f = _midi_to_hz(midi_note)
    sig = np.zeros(n, dtype=np.float32)
    for k, w in [(1, 1.0), (2, 0.55), (3, 0.30), (4, 0.18), (5, 0.09)]:
        if f * k < SR * 0.42:
            sig += w * np.sin(2 * np.pi * (f * k) * t) * np.exp(-t * (13.0 + k * 7.5))
    # Short plectrum pick transient
    pick = _bandpass(np.random.default_rng(midi_note + 77).standard_normal(n).astype(np.float32), 1200, 4200) * np.exp(-t * 150.0) * 0.25
    sig = _bandpass(sig + pick, 360.0, 4400.0)
    att = np.minimum(1.0, t / 0.004)
    return (sig * att * 0.36 * vel).astype(np.float32)


def _kalimba_note(midi_note, dur_s=0.65, vel=0.7):
    """Warm wooden kalimba / marimba mallet note for melodic hooks."""
    n = max(16, int(round(dur_s * SR)))
    t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
    f = _midi_to_hz(midi_note)
    # Kalimba/marimba harmonic character (fundamental + soft woody ~3.98x overtone)
    body = (
        1.00 * np.sin(2 * np.pi * f * t) * np.exp(-t * 5.2)
        + 0.20 * np.sin(2 * np.pi * (f * 3.98) * t) * np.exp(-t * 19.0)
        + 0.09 * np.sin(2 * np.pi * (f * 2.001) * t) * np.exp(-t * 11.0)
    )
    tap = _bandpass(np.random.default_rng(midi_note + 13).standard_normal(n).astype(np.float32), 900, 3800) * np.exp(-t * 180.0) * 0.14
    att = np.minimum(1.0, t / 0.0045)
    rel_n = min(n // 4, int(0.05 * SR))
    out = (body + tap) * att * 0.26 * vel
    if rel_n > 0:
        out[-rel_n:] *= np.linspace(1.0, 0.0, rel_n, dtype=np.float32)
    return out.astype(np.float32)


def _warm_pad_chord(midi_notes, duration_s, gain=0.10):
    """Warm slow-swelling analog pad bed."""
    n = int(round(duration_s * SR))
    if n <= 1:
        return np.zeros((1, 2), dtype=np.float32)
    t = np.linspace(0, duration_s, n, endpoint=False, dtype=np.float32)
    fade_s = min(duration_s * 0.30, 0.85)
    att = np.minimum(1.0, t / max(0.05, fade_s))
    rel = np.minimum(1.0, (duration_s - t) / max(0.05, fade_s))
    env = (att * rel) ** 1.1

    left = np.zeros(n, dtype=np.float32)
    right = np.zeros(n, dtype=np.float32)
    for idx, m in enumerate(midi_notes):
        f = _midi_to_hz(m)
        l_sig = 0.72 * np.sin(2 * np.pi * (f * 0.9985) * t) + 0.22 * np.sin(2 * np.pi * (f * 2.0) * t)
        r_sig = 0.72 * np.sin(2 * np.pi * (f * 1.0015) * t) + 0.22 * np.sin(2 * np.pi * (f * 2.0) * t)
        pan = 0.38 + 0.24 * (idx % 2)
        left += l_sig * pan
        right += r_sig * (1.0 - pan)

    left = _lowpass(left, 640.0) * env * gain
    right = _lowpass(right, 640.0) * env * gain
    return np.stack([left, right], axis=-1).astype(np.float32)


def _shaker_riser(rng, dur_s=1.4, vel=0.5):
    """Smooth rising shaker/air swell for musical chapter transitions."""
    n = int(round(dur_s * SR))
    t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
    u = t / max(0.05, dur_s)
    env = (u ** 2.4) * np.minimum(1.0, (1.0 - u) / 0.04)
    noise = _bandpass(rng.standard_normal(n).astype(np.float32), 2600.0, 11000.0) * env
    # Subtle stereo width sweep
    l = noise * (0.75 + 0.25 * np.sin(2 * np.pi * 4.5 * t))
    r = noise * (0.75 - 0.25 * np.sin(2 * np.pi * 4.5 * t))
    return (np.stack([l, r], axis=-1) * 0.16 * vel).astype(np.float32)


# ==============================================================================
# AFROBEAT MOOD BLUEPRINTS (per vlog chapter)
# ==============================================================================

AFRO_MOODS = {
    "ch1_night": {
        "bpm": 94.0,
        "swing": 0.10,
        "intro_bars": 2,  # Soft Rhodes + shaker intro before drums enter
        "kick_steps": [0, 10],
        "kick_gain": 0.72,
        "rim_steps": [3, 6, 12],
        "rim_gain": 0.55,
        "rim_freq": 690.0,
        "shaker_gain": 0.42,
        "shaker_bright": 0.85,
        "hat_steps": [6, 14],
        "hat_gain": 0.22,
        "conga_pattern": [(8, 175.0, False, 0.35), (14, 225.0, False, 0.28)],
        "bass_pattern": [(0, 6, 0, 0.80), (6, 4, 0, 0.45), (10, 5, 12, 0.52)],
        "rhodes_steps": [(0, 10, 0.65), (10, 6, 0.50)],
        "guitar_steps": [(3, 0.26), (11, 0.28)],
        "kalimba_prob": 0.55,
        "pad_gain": 0.085,
        "chords": [
            (45, [57, 60, 64, 67, 71], [72, 71, 67, 64, 67]),  # Am9
            (41, [53, 57, 60, 64, 67], [69, 67, 64, 60, 64]),  # Fmaj9
            (38, [50, 53, 57, 60, 64], [67, 64, 60, 57, 60]),  # Dm9
            (40, [52, 55, 59, 62, 67], [67, 64, 62, 59, 64]),  # Em7
        ],
        "kalimba_steps": [0, 3, 6, 10, 13],
    },
    "ch2_search": {
        "bpm": 104.0,
        "swing": 0.12,
        "intro_bars": 0,
        "kick_steps": [0, 6, 10],
        "kick_gain": 0.90,
        "rim_steps": [3, 6, 11, 14],
        "rim_gain": 0.78,
        "rim_freq": 780.0,
        "shaker_gain": 0.70,
        "shaker_bright": 1.0,
        "hat_steps": [2, 6, 10, 14],
        "hat_gain": 0.34,
        "conga_pattern": [
            (2, 165.0, False, 0.42),
            (7, 225.0, False, 0.48),
            (9, 345.0, True, 0.42),
            (13, 195.0, False, 0.40),
            (15, 240.0, False, 0.32),
        ],
        "bass_pattern": [(0, 3, 0, 0.92), (3, 3, 0, 0.40), (6, 4, 7, 0.72), (10, 4, 0, 0.85), (14, 2, 12, 0.55)],
        "rhodes_steps": [(0, 4, 0.62), (6, 4, 0.56), (12, 4, 0.52)],
        "guitar_steps": [(2, 0.52), (5, 0.38), (9, 0.55), (13, 0.42)],
        "kalimba_prob": 0.75,
        "pad_gain": 0.068,
        "chords": [
            (36, [48, 55, 58, 63, 67], [70, 67, 63, 60, 67]),  # Cm9
            (44, [56, 60, 63, 67], [72, 70, 67, 63, 67]),      # Abmaj7
            (41, [53, 56, 60, 63, 67], [68, 67, 63, 60, 63]),  # Fm9
            (43, [55, 60, 62, 65], [67, 65, 62, 60, 62]),      # G7sus4
        ],
        "kalimba_steps": [0, 3, 7, 10, 14],
    },
    "ch2_hope": {
        "bpm": 106.0,
        "swing": 0.12,
        "intro_bars": 0,
        "kick_steps": [0, 4, 10, 12],
        "kick_gain": 0.92,
        "rim_steps": [3, 6, 11, 14],
        "rim_gain": 0.76,
        "rim_freq": 820.0,
        "shaker_gain": 0.74,
        "shaker_bright": 1.08,
        "hat_steps": [2, 6, 10, 14],
        "hat_gain": 0.42,
        "conga_pattern": [
            (2, 180.0, False, 0.46),
            (5, 240.0, False, 0.36),
            (9, 360.0, True, 0.44),
            (14, 215.0, False, 0.48),
        ],
        "bass_pattern": [(0, 4, 0, 0.94), (6, 4, 0, 0.68), (10, 3, 7, 0.80), (13, 3, 12, 0.64)],
        "rhodes_steps": [(0, 5, 0.72), (6, 5, 0.64), (11, 5, 0.58)],
        "guitar_steps": [(2, 0.56), (6, 0.42), (10, 0.54), (14, 0.46)],
        "kalimba_prob": 0.95,
        "pad_gain": 0.088,
        "chords": [
            (41, [53, 57, 60, 64, 67], [69, 72, 74, 72, 69]),  # Fmaj9
            (36, [48, 52, 55, 59, 62], [67, 72, 71, 67, 72]),  # Cmaj9
            (38, [50, 53, 57, 60, 64], [69, 65, 64, 60, 65]),  # Dm9
            (46, [53, 58, 62, 65, 69], [70, 69, 65, 62, 65]),  # Bbmaj7
        ],
        "kalimba_steps": [0, 3, 6, 9, 12],
    },
    "ch3_farewell": {
        "bpm": 98.0,
        "swing": 0.14,
        "intro_bars": 0,
        "kick_steps": [0, 10],
        "kick_gain": 0.78,
        "rim_steps": [3, 6, 12, 14],
        "rim_gain": 0.64,
        "rim_freq": 720.0,
        "shaker_gain": 0.56,
        "shaker_bright": 0.92,
        "hat_steps": [6, 14],
        "hat_gain": 0.28,
        "conga_pattern": [
            (5, 165.0, False, 0.34),
            (11, 220.0, False, 0.36),
            (15, 195.0, False, 0.28),
        ],
        "bass_pattern": [(0, 6, 0, 0.85), (6, 4, 7, 0.52), (10, 6, 0, 0.74)],
        "rhodes_steps": [(0, 8, 0.72), (8, 8, 0.62)],
        "guitar_steps": [(3, 0.40), (11, 0.42), (14, 0.30)],
        "kalimba_prob": 0.85,
        "pad_gain": 0.088,
        "chords": [
            (43, [55, 59, 62, 66, 69], [71, 69, 67, 62, 67]),  # Gmaj9
            (42, [50, 54, 57, 62], [69, 66, 62, 66, 69]),      # D/F#
            (40, [52, 55, 59, 62, 66], [67, 66, 62, 59, 64]),  # Em9
            (36, [48, 52, 55, 60, 62], [67, 64, 60, 62, 64]),  # Cadd9
        ],
        "kalimba_steps": [0, 4, 7, 11, 14],
    },
    "ch4_home": {
        "bpm": 105.0,
        "swing": 0.12,
        "intro_bars": 0,
        "kick_steps": [0, 4, 8, 10, 12],
        "kick_gain": 0.88,
        "rim_steps": [3, 6, 11, 14],
        "rim_gain": 0.78,
        "rim_freq": 810.0,
        "shaker_gain": 0.72,
        "shaker_bright": 1.06,
        "hat_steps": [2, 6, 10, 14],
        "hat_gain": 0.40,
        "conga_pattern": [
            (2, 175.0, False, 0.44),
            (7, 235.0, False, 0.42),
            (9, 350.0, True, 0.42),
            (13, 210.0, False, 0.44),
        ],
        "bass_pattern": [(0, 4, 0, 0.90), (4, 3, 0, 0.46), (7, 3, 7, 0.76), (10, 4, 0, 0.86), (14, 2, 12, 0.58)],
        "rhodes_steps": [(0, 5, 0.72), (6, 5, 0.66), (12, 4, 0.58)],
        "guitar_steps": [(2, 0.54), (5, 0.40), (10, 0.56), (14, 0.44)],
        "kalimba_prob": 0.95,
        "pad_gain": 0.092,
        "chords": [
            (36, [48, 52, 55, 59, 62], [72, 67, 64, 67, 72]),  # Cmaj9
            (35, [47, 50, 55, 59], [71, 67, 62, 67, 71]),      # G/B
            (33, [45, 52, 55, 60, 64], [69, 67, 64, 60, 67]),  # Am9
            (41, [53, 57, 60, 64, 67], [69, 72, 67, 64, 69]),  # Fmaj9
        ],
        "kalimba_steps": [0, 3, 6, 10, 13],
    },
}

SHAKER_ACCENTS = [
    0.32, 0.72, 0.42, 0.96,
    0.30, 0.68, 0.44, 0.94,
    0.34, 0.74, 0.42, 0.98,
    0.28, 0.66, 0.46, 0.90,
]


def _render_afrobeat_block(mood_name, duration_s, seed=2026):
    """Render one contiguous Afrobeat chapter block (with tail padding for crossfade)."""
    cfg = AFRO_MOODS.get(mood_name, AFRO_MOODS["ch2_search"])
    rng = np.random.default_rng(seed)

    bpm = cfg["bpm"]
    beat_s = 60.0 / bpm
    step_s = beat_s * 0.25  # 16th note
    bar_s = step_s * 16.0
    swing = cfg["swing"]

    tail_s = 2.0
    n_tot = int(round((duration_s + tail_s) * SR))

    drum_bus = np.zeros((n_tot, 2), dtype=np.float32)
    bass_bus = np.zeros((n_tot, 2), dtype=np.float32)
    keys_bus = np.zeros((n_tot, 2), dtype=np.float32)
    pluck_bus = np.zeros((n_tot, 2), dtype=np.float32)
    pad_bus = np.zeros((n_tot, 2), dtype=np.float32)
    kick_times = []

    kick_sample = _afro_kick(1.0)
    n_bars = int(np.ceil(duration_s / bar_s)) + 1
    chords = cfg["chords"]
    intro_bars = cfg.get("intro_bars", 0)

    def step_time(bar_start_s, step_idx):
        sw = (step_s * swing) if (step_idx % 2 == 1) else 0.0
        jitter = float(rng.uniform(-0.0025, 0.0025))
        return max(0.0, bar_start_s + step_idx * step_s + sw + jitter)

    for b in range(n_bars):
        bar_t = b * bar_s
        if bar_t >= duration_s + 0.1:
            break
        in_intro = b < intro_bars
        is_fill_bar = ((b + 1) % 4 == 0) and not in_intro
        root_midi, chord_notes, mel_notes = chords[b % len(chords)]

        # 1. Warm ambient pad (one full bar chord)
        _add_stereo_buf(pad_bus, _warm_pad_chord(chord_notes[:4], bar_s + 0.25, gain=cfg["pad_gain"]), bar_t)

        # 2. Warm Rhodes electric piano comping
        for st_idx, st_len, vel in cfg["rhodes_steps"]:
            t0 = step_time(bar_t, st_idx)
            if t0 >= duration_s:
                continue
            v = vel * float(rng.uniform(0.92, 1.06))
            # Slightly softer during intro
            if in_intro:
                v *= 0.85
            _add_stereo_buf(keys_bus, _rhodes_chord(chord_notes, st_len * step_s + 0.45, vel=v, trem_hz=2.8), t0)

        # 3. 16th-note organic shaker pocket (always gently present!)
        sh_scale = 0.58 if in_intro else 1.0
        for s_idx in range(16):
            t0 = step_time(bar_t, s_idx)
            if t0 >= duration_s:
                continue
            vel = SHAKER_ACCENTS[s_idx] * cfg["shaker_gain"] * sh_scale * float(rng.uniform(0.88, 1.12))
            pan = 0.34 if (s_idx % 2 == 0) else 0.66
            sh = _afro_shaker(rng, vel=vel, bright=cfg["shaker_bright"])
            _add_stereo_buf(drum_bus, sh, t0, pan=pan)

        # 4. Full groove after intro bars
        if not in_intro:
            # Kick drum
            for s_idx in cfg["kick_steps"]:
                t0 = bar_t + s_idx * step_s
                if t0 >= duration_s:
                    continue
                kv = cfg["kick_gain"] * (1.0 if s_idx == 0 else float(rng.uniform(0.82, 0.96)))
                _add_stereo_buf(drum_bus, kick_sample, t0, gain=kv, pan=0.5)
                kick_times.append(t0)

            # Syncopated rimshot / clave
            for s_idx in cfg["rim_steps"]:
                t0 = step_time(bar_t, s_idx)
                if t0 >= duration_s:
                    continue
                rv = cfg["rim_gain"] * float(rng.uniform(0.88, 1.08))
                _add_stereo_buf(drum_bus, _afro_rim(rng, vel=rv, woody_freq=cfg["rim_freq"]), t0, pan=0.56)

            # Subtle open hat accents
            for s_idx in cfg["hat_steps"]:
                t0 = step_time(bar_t, s_idx)
                if t0 >= duration_s:
                    continue
                hv = cfg["hat_gain"] * float(rng.uniform(0.85, 1.10))
                _add_stereo_buf(drum_bus, _afro_hat_open(rng, vel=hv), t0, pan=0.38)

            # Congas / djembe pocket
            for s_idx, pitch, is_slap, cvel in cfg["conga_pattern"]:
                t0 = step_time(bar_t, s_idx)
                if t0 >= duration_s:
                    continue
                pan = 0.28 if pitch < 200 else (0.72 if is_slap else 0.62)
                _add_stereo_buf(
                    drum_bus,
                    _afro_conga(rng, pitch_hz=pitch * float(rng.uniform(0.97, 1.03)), vel=cvel, is_slap=is_slap),
                    t0,
                    pan=pan,
                )

            # Subtle tom/conga turnaround fill on every 4th bar
            if is_fill_bar:
                for f_step, f_pitch, f_slap, f_vel, f_pan in [
                    (12, 235.0, False, 0.45, 0.35),
                    (13, 210.0, False, 0.48, 0.50),
                    (14, 175.0, False, 0.55, 0.65),
                    (15, 345.0, True, 0.52, 0.58),
                ]:
                    ft = step_time(bar_t, f_step)
                    if ft < duration_s:
                        _add_stereo_buf(drum_bus, _afro_conga(rng, pitch_hz=f_pitch, vel=f_vel, is_slap=f_slap), ft, pan=f_pan)

            # Bouncy log-drum / sub bass
            for s_idx, st_len, semitone_off, bvel in cfg["bass_pattern"]:
                t0 = step_time(bar_t, s_idx)
                if t0 >= duration_s:
                    continue
                b_note = root_midi + semitone_off
                # Keep bass deep & musical
                if b_note > 52:
                    b_note -= 12
                _add_stereo_buf(
                    bass_bus,
                    _log_bass_note(b_note, st_len * step_s + 0.08, vel=bvel * float(rng.uniform(0.92, 1.05))),
                    t0,
                    pan=0.5,
                )

            # Muted Afrobeat rhythm guitar chops
            for g_idx, (s_idx, gvel) in enumerate(cfg["guitar_steps"]):
                t0 = step_time(bar_t, s_idx)
                if t0 >= duration_s:
                    continue
                g_note = chord_notes[(g_idx + b) % len(chord_notes)]
                if g_note < 55:
                    g_note += 12
                _add_stereo_buf(
                    pluck_bus,
                    _muted_guitar_pluck(g_note, dur_s=0.22, vel=gvel * float(rng.uniform(0.88, 1.10))),
                    t0,
                    pan=0.30 if (g_idx % 2 == 0) else 0.70,
                )
        else:
            # Gentle root bass anchor in intro bar 2
            if b == intro_bars - 1:
                _add_stereo_buf(bass_bus, _log_bass_note(root_midi, bar_s * 0.85, vel=0.55, knock=0.2), bar_t, pan=0.5)

        # 5. Melodic kalimba / marimba hook (adds Afrobeats warmth & identity)
        if b >= intro_bars or b == intro_bars - 1:
            k_steps = cfg["kalimba_steps"]
            for k_i, s_idx in enumerate(k_steps):
                if rng.random() > cfg["kalimba_prob"]:
                    continue
                t0 = step_time(bar_t, s_idx)
                if t0 >= duration_s:
                    continue
                k_note = mel_notes[(k_i + (b // 2)) % len(mel_notes)]
                kv = float(rng.uniform(0.42, 0.68)) * (0.78 if in_intro else 1.0)
                k_pan = 0.36 + 0.28 * ((k_i % 3) / 2.0)
                _add_stereo_buf(pluck_bus, _kalimba_note(k_note, dur_s=0.58, vel=kv), t0, pan=k_pan)

    # Gentle kick sidechain pump on pad & bass bus (super clean Afrobeat bounce)
    if kick_times:
        sc = np.ones(n_tot, dtype=np.float32)
        duck_len = int(0.19 * SR)
        t_duck = np.linspace(0, 0.19, duck_len, endpoint=False, dtype=np.float32)
        # Smooth dip to 0.72 (~-2.8 dB) recovering smoothly
        curve = 1.0 - 0.28 * np.exp(-t_duck * 16.0) * np.minimum(1.0, t_duck / 0.008)
        for kt in kick_times:
            ki = int(round(kt * SR))
            avail = min(duck_len, n_tot - ki)
            if avail > 0:
                sc[ki:ki + avail] = np.minimum(sc[ki:ki + avail], curve[:avail])
        pad_bus *= sc[:, None]
        bass_bus *= (0.82 + 0.18 * sc)[:, None]

    # Spatial FX: dotted-8th ping-pong delay on guitar/kalimba, warm plate reverb on keys/pluck/drums
    pluck_bus = _add_dotted8th_delay(pluck_bus, beat_s=beat_s, feedback=0.33, wet=0.32)
    pluck_bus = _add_stereo_reverb(pluck_bus, wet=0.30)
    keys_bus = _add_stereo_reverb(keys_bus, wet=0.28)
    drum_bus = _add_stereo_reverb(drum_bus, wet=0.14)

    mix = drum_bus * 0.96 + bass_bus * 0.62 + keys_bus * 0.94 + pluck_bus * 1.08 + pad_bus * 0.58
    # Keep sub mud clean
    mix[:, 0] = _highpass(mix[:, 0], 38.0)
    mix[:, 1] = _highpass(mix[:, 1], 38.0)
    return mix


def _chapter_splash(rng, vel=0.5):
    """Soft airy cymbal/shaker splash to accent chapter downbeats."""
    dur = 1.6
    n = int(SR * dur)
    t = np.linspace(0, dur, n, endpoint=False, dtype=np.float32)
    env = np.minimum(1.0, t / 0.012) * np.exp(-t * 2.6)
    l = _bandpass(rng.standard_normal(n).astype(np.float32), 4500.0, 14500.0) * env
    r = _bandpass(rng.standard_normal(n).astype(np.float32), 4500.0, 14500.0) * env
    return (np.stack([l, r], axis=-1) * 0.13 * vel).astype(np.float32)


def _compose_afrobeat_score(segments_meta, out_wav_path):
    """Compose a full multi-chapter Afrobeat score matched to exact timeline segments."""
    total_dur = max(s["end_s"] for s in segments_meta) if segments_meta else 10.0
    n_samples = int(round(total_dur * SR))
    score = np.zeros((n_samples, 2), dtype=np.float32)

    mood_blocks = []
    for seg in segments_meta:
        m = seg["mood"]
        if not mood_blocks or mood_blocks[-1]["mood"] != m:
            mood_blocks.append({"mood": m, "start": seg["start_s"], "end": seg["end_s"]})
        else:
            mood_blocks[-1]["end"] = seg["end_s"]

    rng = np.random.default_rng(2026)
    xfade_s = 0.45

    for idx, blk in enumerate(mood_blocks):
        blk_dur = max(0.5, blk["end"] - blk["start"])
        block_audio = _render_afrobeat_block(blk["mood"], blk_dur, seed=2026 + idx * 31)

        s_i = int(round(blk["start"] * SR))
        # Apply smooth fade-in on transitions after chapter 1
        if idx > 0:
            fi_n = min(len(block_audio) // 3, int(xfade_s * SR))
            if fi_n > 0:
                block_audio[:fi_n] *= np.sin(np.linspace(0.0, np.pi * 0.5, fi_n, dtype=np.float32))[:, None]
            # Add a subtle rising shaker swell leading into this chapter
            riser_dur = min(1.3, blk["start"])
            if riser_dur > 0.35:
                riser = _shaker_riser(rng, dur_s=riser_dur, vel=0.72)
                _add_stereo_buf(score, riser, blk["start"] - riser_dur)
            # Soft airy splash on new chapter downbeat
            _add_stereo_buf(score, _chapter_splash(rng, vel=0.65), blk["start"])

        # Fade out tail smoothly at end of block
        trim_len = min(len(block_audio), int(round((blk_dur + xfade_s) * SR)))
        block_audio = block_audio[:trim_len]
        fo_n = min(len(block_audio) // 3, int(xfade_s * SR))
        if fo_n > 0 and idx < len(mood_blocks) - 1:
            block_audio[-fo_n:] *= np.cos(np.linspace(0.0, np.pi * 0.5, fo_n, dtype=np.float32))[:, None]

        avail = min(len(block_audio), n_samples - s_i)
        if avail > 0 and s_i >= 0:
            score[s_i:s_i + avail] += block_audio[:avail]

    # Analog warmth glue saturation
    score = np.tanh(score * 1.15) * 0.92

    # Smooth speech ducking envelope (-10 dB under dialogue!)
    duck_env = np.ones(n_samples, dtype=np.float32)
    for seg in segments_meta:
        if seg.get("is_speech", False):
            s_i = max(0, int((seg["start_s"] - 0.28) * SR))
            e_i = min(n_samples, int((seg["end_s"] + 0.38) * SR))
            duck_env[s_i:e_i] = 0.30  # -10.5 dB under speech

    win = int(0.30 * SR)
    if win > 10:
        kernel = np.ones(win, dtype=np.float32) / win
        duck_env = np.convolve(duck_env, kernel, mode="same")

    score *= duck_env[:, None]

    # Gentle intro fade-in (0.8s) and warm outro fade-out (3.0s)
    in_n = min(n_samples // 4, int(0.8 * SR))
    out_n = min(n_samples // 4, int(3.0 * SR))
    if in_n > 0:
        score[:in_n] *= np.linspace(0.0, 1.0, in_n, dtype=np.float32)[:, None]
    if out_n > 0:
        score[-out_n:] *= (np.linspace(1.0, 0.0, out_n, dtype=np.float32) ** 1.25)[:, None]

    # Calibrate level: groovy & warm supportive bed (peak ~0.34, ~ -9.4 dBFS peak / ~ -21 dBFS RMS)
    peak = float(np.max(np.abs(score)))
    if peak > 1e-6:
        score = (score / peak) * 0.34

    sf.write(out_wav_path, np.clip(score, -0.95, 0.95), SR)
    rms_db = 20.0 * np.log10(max(1e-9, float(np.sqrt(np.mean(score ** 2)))))
    print(f"[Music/Afrobeat] Composed score: {out_wav_path} ({total_dur:.2f}s | RMS={rms_db:.1f} dBFS | peak=0.34)")
    return out_wav_path


# ==============================================================================
# LEGACY FELT-PIANO COMPOSER (available via style="felt_piano")
# ==============================================================================

def _felt_piano_note(freq_hz, duration_s, vel=0.7):
    n = int(round(duration_s * SR))
    if n <= 1:
        return np.zeros(1, dtype=np.float32)
    t = np.linspace(0, duration_s, n, endpoint=False, dtype=np.float32)
    att = np.minimum(1.0, t / 0.022) ** 1.4
    out = np.zeros(n, dtype=np.float32)
    for mult, amp, decay in [
        (1.0, 1.00, 0.75),
        (2.0005, 0.42, 1.25),
        (3.0018, 0.16, 1.90),
        (4.0040, 0.06, 2.80),
        (5.0075, 0.02, 3.80),
    ]:
        f = freq_hz * mult
        if f < SR * 0.42:
            out += amp * np.exp(-t * decay) * np.sin(2.0 * np.pi * f * t)
    rel_n = min(n // 3, int(0.12 * SR))
    if rel_n > 0:
        out[-rel_n:] *= np.linspace(1.0, 0.0, rel_n, dtype=np.float32)
    return out * att * (vel * 0.28)


def _compose_felt_piano_score(segments_meta, out_wav_path):
    total_dur = max(s["end_s"] for s in segments_meta) if segments_meta else 10.0
    n_samples = int(round(total_dur * SR))
    score = np.zeros((n_samples, 2), dtype=np.float32)

    mood_blocks = []
    for seg in segments_meta:
        m = seg["mood"]
        if not mood_blocks or mood_blocks[-1]["mood"] != m:
            mood_blocks.append({"mood": m, "start": seg["start_s"], "end": seg["end_s"]})
        else:
            mood_blocks[-1]["end"] = seg["end_s"]

    MOOD_PATTERNS = {
        "ch1_night": {"tempo_step": 1.6, "pad_gain": 0.11, "chords": [([45, 52, 57, 60], [64, 67, 64, 60]), ([41, 48, 53, 57], [64, 60, 57, 60]), ([38, 45, 50, 53], [60, 57, 55, 53]), ([40, 47, 52, 57], [59, 64, 59, 57])]},
        "ch2_search": {"tempo_step": 0.65, "pad_gain": 0.09, "chords": [([48, 55, 60], [60, 63, 67, 63, 60, 67]), ([44, 51, 56], [56, 60, 63, 60, 56, 63]), ([41, 48, 53], [53, 56, 60, 56, 53, 60]), ([43, 50, 55], [55, 60, 62, 60, 55, 59])]},
        "ch2_hope": {"tempo_step": 0.78, "pad_gain": 0.12, "chords": [([41, 48, 53, 57], [60, 64, 67, 64, 69, 67]), ([48, 55, 60, 64], [67, 64, 60, 64, 67, 72]), ([50, 57, 62, 65], [64, 60, 57, 60, 64, 65]), ([46, 53, 58, 62], [65, 62, 57, 60, 62, 65])]},
        "ch3_farewell": {"tempo_step": 1.15, "pad_gain": 0.11, "chords": [([43, 50, 55, 59], [62, 67, 66, 62]), ([42, 49, 54, 57], [62, 66, 69, 66]), ([40, 47, 52, 55], [59, 62, 64, 62]), ([36, 43, 48, 52], [55, 60, 62, 60])]},
        "ch4_home": {"tempo_step": 0.95, "pad_gain": 0.13, "chords": [([36, 43, 48, 52], [60, 64, 67, 72, 67, 64]), ([35, 43, 47, 50], [59, 62, 67, 71, 67, 62]), ([33, 40, 45, 48], [60, 64, 67, 69, 67, 64]), ([41, 48, 53, 57], [60, 64, 67, 69, 67, 60])]},
    }

    for blk in mood_blocks:
        cfg = MOOD_PATTERNS.get(blk["mood"], MOOD_PATTERNS["ch1_night"])
        t_cur = blk["start"] + 0.15
        end_t = blk["end"]
        step = cfg["tempo_step"]
        chords = cfg["chords"]
        chord_idx = 0
        while t_cur < end_t - 0.3:
            pad_notes, arp = chords[chord_idx % len(chords)]
            chord_dur = min(end_t - t_cur, step * len(arp))
            if chord_dur > 0.6:
                _add_stereo_buf(score, _warm_pad_chord(pad_notes, chord_dur, gain=cfg["pad_gain"]), t_cur)
            _add_stereo_buf(score, _felt_piano_note(_midi_to_hz(pad_notes[0]), min(3.2, chord_dur + 0.8), vel=0.58), t_cur, pan=0.42)
            for j, note in enumerate(arp):
                nt = t_cur + j * step
                if nt >= end_t - 0.25:
                    break
                p = float(np.clip(0.5 + (note - 60) * 0.008, 0.25, 0.75))
                _add_stereo_buf(score, _felt_piano_note(_midi_to_hz(note), min(2.8, step * 2.4), vel=0.50 if j % 2 == 0 else 0.42), nt, pan=p)
            t_cur += step * len(arp)
            chord_idx += 1

    score = _add_stereo_reverb(score, wet=0.30)
    duck_env = np.ones(n_samples, dtype=np.float32)
    for seg in segments_meta:
        if seg.get("is_speech", False):
            duck_env[max(0, int((seg["start_s"] - 0.25) * SR)):min(n_samples, int((seg["end_s"] + 0.35) * SR))] = 0.32
    win = int(0.30 * SR)
    if win > 10:
        duck_env = np.convolve(duck_env, np.ones(win, dtype=np.float32) / win, mode="same")
    score *= duck_env[:, None]

    in_n = min(n_samples // 4, int(1.2 * SR))
    out_n = min(n_samples // 4, int(3.0 * SR))
    if in_n > 0:
        score[:in_n] *= np.linspace(0.0, 1.0, in_n, dtype=np.float32)[:, None]
    if out_n > 0:
        score[-out_n:] *= np.linspace(1.0, 0.0, out_n, dtype=np.float32)[:, None]

    peak = float(np.max(np.abs(score)))
    if peak > 1e-6:
        score = (score / peak) * 0.22
    sf.write(out_wav_path, np.clip(score, -0.95, 0.95), SR)
    print(f"[Music/FeltPiano] Composed score: {out_wav_path} ({total_dur:.2f}s)")
    return out_wav_path


def compose_timeline_score(segments_meta, out_wav_path=None, style=None):
    """
    Compose a continuous score matching the exact timeline segments.
    style: "afrobeat" (default via AUDIO_CONFIG["music_style"]) or "felt_piano".
    """
    if out_wav_path is None:
        out_wav_path = os.path.join(CACHE_DIR, "sfx", "cinematic_score.wav")
    os.makedirs(os.path.dirname(out_wav_path), exist_ok=True)

    chosen_style = (style or AUDIO_CONFIG.get("music_style", "afrobeat")).lower()
    if chosen_style == "felt_piano":
        return _compose_felt_piano_score(segments_meta, out_wav_path)
    return _compose_afrobeat_score(segments_meta, out_wav_path)
