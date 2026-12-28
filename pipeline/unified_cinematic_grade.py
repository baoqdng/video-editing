"""
pipeline/unified_cinematic_grade.py
Unified Cinematic Color Engine v3:
- Matches user's skin-tone reference (clean natural ivory-peach, reduced yellow & red, ZERO pink/grey)
- Punches cinematic contrast slightly (1.18) with clean lifted black toe (0.016)
- Uses CHAPTER-CONSISTENT White Balance (passed explicitly per chapter/lighting group so adjacent cuts share identical color temperature)
- Closed-loop EV alignment using p75 for writing scenes (C0114..C0119) and blended p50+p75 for daylight scenes
"""

import os
import sys
import subprocess
import numpy as np
from .config import FFMPEG_EXE

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from create_sony_hlg2_lut import (
    hlg_to_linear,
    convert_bt2020_to_rec709_soft,
    tone_map_soft_rolloff,
    rgb_to_hsl_vec,
)


def sample_clip_frames(video_path, start_sec, end_sec):
    dur = max(0.4, end_sec - start_sec)
    times = [start_sec + dur * f for f in (0.2, 0.5, 0.8)]
    frames = []
    w, h = 320, 180
    for t in times:
        cmd = [
            FFMPEG_EXE, "-ss", f"{t:.2f}", "-i", video_path,
            "-frames:v", "1", "-s", f"{w}x{h}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        if len(proc.stdout) >= w * h * 3:
            arr = np.frombuffer(proc.stdout[:w * h * 3], dtype=np.uint8).reshape((h, w, 3)).astype(np.float32) / 255.0
            frames.append(arr)
    if not frames:
        return np.full((1, 16, 16, 3), 0.35, dtype=np.float32)
    return np.stack(frames, axis=0)


def apply_grade_v3(rgb_hlg, color_mode="BT.2020", ev=0.0, wb_mult=None, contrast=1.18):
    """Exact calibrated v3 pipeline matching user's skin reference & cinematic contrast."""
    lin = hlg_to_linear(rgb_hlg)
    if wb_mult is not None:
        lin = lin * np.array(wb_mult, dtype=np.float32)
    lin = lin * (2.0 ** ev)

    if color_mode.upper() == "BT.2020":
        lin = convert_bt2020_to_rec709_soft(lin)

    lin_tm = tone_map_soft_rolloff(lin, rolloff=0.68)
    g24 = np.power(np.clip(lin_tm, 0.0, 1.0) + 1e-7, 1.0 / 2.4)

    img = np.clip(g24, 0.0, 1.0)
    hue, sat, lum = rgb_to_hsl_vec(img)
    lum3 = lum[..., None]

    # Skin protection mask (Hue 10..34 deg)
    skin_dist = np.abs(((hue - 0.062 + 0.5) % 1.0) - 0.5)
    skin_mask = (
        np.clip(1.0 - skin_dist / 0.055, 0.0, 1.0) ** 1.3
        * np.clip((sat - 0.08) * 4.0, 0.0, 1.0)
        * np.clip((lum - 0.14) * 4.0, 0.0, 1.0)
        * np.clip((0.86 - lum) * 4.0, 0.0, 1.0)
    )

    # Restrain excess red/pink (Hue 345..20 deg)
    red_dist = np.abs(((hue - 0.005 + 0.5) % 1.0) - 0.5)
    red_mask = (np.clip(1.0 - red_dist / 0.065, 0.0, 1.0) ** 1.2) * np.clip(sat * 3.0, 0.0, 1.0)
    img_b = img + red_mask[..., None] * (0.28 * (lum3 - img))
    img_b[..., 0] -= 0.018 * red_mask

    # Restrain yellow/orange on walls/lamps/excess yellow skin (Hue 36..80 deg)
    y_dist = np.abs(((hue - 0.145 + 0.5) % 1.0) - 0.5)
    y_mask = (np.clip(1.0 - y_dist / 0.095, 0.0, 1.0) ** 1.2) * np.clip(sat * 3.0, 0.0, 1.0)
    look = img_b + y_mask[..., None] * (0.38 * (lum3 - img_b) - 0.04 * img_b)
    look[..., 1] -= 0.010 * y_mask

    # Slightly higher cinematic contrast S-curve (1.18)
    pivot = 0.43
    look = np.clip(look, 0.0, 1.0)
    look = pivot + (look - pivot) * contrast - 0.045 * (contrast - 1.0) * np.sin(2.0 * np.pi * look)
    look = np.clip(look, 0.0, 1.0)

    # Subtle neutral-cool shadow & crisp neutral highlights (skin protected 85%)
    _, _, lc = rgb_to_hsl_vec(look)
    lc3 = lc[..., None]
    prot = 1.0 - 0.85 * skin_mask[..., None]
    sh_w = (np.clip((0.35 - lc3) / 0.35, 0.0, 1.0) ** 1.45) * prot
    mid_w = (np.clip(lc3 / 0.25, 0.0, 1.0) * np.clip((0.70 - lc3) / 0.35, 0.0, 1.0)) * prot

    look[..., 0] -= 0.018 * sh_w[..., 0] + 0.010 * mid_w[..., 0]
    look[..., 1] += 0.004 * sh_w[..., 0]
    look[..., 2] += 0.020 * sh_w[..., 0] + 0.012 * mid_w[..., 0]

    # Restrained cinematic saturation (0.87, skin preserved 0.94)
    lf = (0.2126 * look[..., 0] + 0.7152 * look[..., 1] + 0.0722 * look[..., 2])[..., None]
    eff_sat = 0.87 + 0.07 * skin_mask[..., None]
    look = lf + eff_sat * (look - lf)
    look = 0.016 + 0.984 * np.clip(look, 0.0, 1.0)
    return np.clip(look, 0.0, 1.0)


def solve_exposure_with_locked_wb(frames, color_mode="BT.2020", wb_mult=None, scene_type="daylight"):
    """
    Solve ONLY Exposure EV in closed loop while keeping chapter WB locked,
    ensuring consistent color temperature and matched brightness across scenes.
    """
    if wb_mult is None:
        wb_mult = [1.0, 1.0, 1.0]

    if scene_type == "night_mood":
        target_val = 0.32
        lo, hi = -0.35, 0.85
        def metric(g_out):
            l = 0.2126 * g_out[..., 0] + 0.7152 * g_out[..., 1] + 0.0722 * g_out[..., 2]
            return float(np.percentile(l, 85))
    elif scene_type == "writing":
        # Align all 6 writing clips strictly by white paper brightness (p75)
        target_val = 0.56
        lo, hi = -0.90, 0.60
        def metric(g_out):
            l = 0.2126 * g_out[..., 0] + 0.7152 * g_out[..., 1] + 0.0722 * g_out[..., 2]
            return float(np.percentile(l, 75))
    elif scene_type == "screen":
        target_val = 0.45
        lo, hi = -0.90, 0.80
        def metric(g_out):
            l = 0.2126 * g_out[..., 0] + 0.7152 * g_out[..., 1] + 0.0722 * g_out[..., 2]
            return 0.5 * float(np.percentile(l, 50)) + 0.5 * float(np.percentile(l, 75))
    else:
        # Daylight / Calls / Packing: match smoothly to writing paper & indoor rooms
        target_val = 0.49
        lo, hi = -0.95, 0.85
        def metric(g_out):
            l = 0.2126 * g_out[..., 0] + 0.7152 * g_out[..., 1] + 0.0722 * g_out[..., 2]
            return 0.5 * float(np.percentile(l, 50)) + 0.5 * float(np.percentile(l, 75))

    best_ev = 0.0
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        out_test = apply_grade_v3(frames, color_mode=color_mode, ev=mid, wb_mult=wb_mult)
        val = metric(out_test)
        best_ev = mid
        if val < target_val:
            lo = mid
        else:
            hi = mid

    return float(best_ev)


def generate_per_clip_lut(video_path, start_sec, end_sec, out_lut_path, scene_type="daylight", color_mode="BT.2020", wb_mult=None, fixed_ev=None, lut_size=33):
    if fixed_ev is not None:
        ev = float(fixed_ev)
    else:
        frames = sample_clip_frames(video_path, start_sec, end_sec)
        ev = solve_exposure_with_locked_wb(frames, color_mode=color_mode, wb_mult=wb_mult, scene_type=scene_type)

    vals = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
    gr, gg, gb = np.meshgrid(vals, vals, vals, indexing="ij")
    grid = np.stack([gr, gg, gb], axis=-1)

    graded = apply_grade_v3(grid, color_mode=color_mode, ev=ev, wb_mult=wb_mult)

    os.makedirs(os.path.dirname(out_lut_path), exist_ok=True)
    with open(out_lut_path, "w", encoding="utf-8") as f:
        f.write(f'TITLE "Sony HLG2 Cool Cinematic v3 ({color_mode})"\n')
        f.write(f"# ev={ev:.3f}, wb_mult={wb_mult}\n")
        f.write(f"LUT_3D_SIZE {lut_size}\n\n")
        for b in range(lut_size):
            for g in range(lut_size):
                for r in range(lut_size):
                    v = graded[r, g, b]
                    f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

    return out_lut_path, ev, wb_mult
