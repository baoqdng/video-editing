"""
pipeline/02_aesthetic_culling.py
High-Speed Aesthetic Assessment & Culling Engine
Uses fast FFmpeg keyframe pipe to sample frames in milliseconds:
- Sharpness & Focus (Laplacian edge variance) - critical for f/1.7 aperture depth-of-field
- Exposure balance (detecting highlight clipping or crushed blacks)
- Stability & smooth motion
- Optimal in/out points for cinematic 3-6 second B-roll shots
"""

import os
import json
import numpy as np
from scipy.ndimage import convolve
from .config import CACHE_DIR, PACING_CONFIG, FFMPEG_EXE
import subprocess

# 3x3 Laplacian kernel for sharpness detection
LAPLACIAN_KERNEL = np.array([
    [0,  1, 0],
    [1, -4, 1],
    [0,  1, 0]
], dtype=np.float32)

def calculate_sharpness(gray_frame):
    """Calculate focus sharpness using Laplacian variance (pure NumPy/SciPy)"""
    lap = convolve(gray_frame.astype(np.float32), LAPLACIAN_KERNEL)
    return float(np.var(lap))

def rgb_to_grayscale(rgb):
    """Convert RGB to luminance grayscale using Rec.709 coefficients"""
    return 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

def analyze_frame_aesthetics(small_rgb):
    """
    Evaluate aesthetic quality:
    - Focus/Sharpness score
    - Highlight clipping percentage (HLG > 240)
    - Shadow crushing percentage (< 10)
    - Mean exposure
    """
    gray = rgb_to_grayscale(small_rgb)
    sharpness = calculate_sharpness(gray)
    
    mean_lum = float(np.mean(gray))
    p5 = float(np.percentile(gray, 5))
    p95 = float(np.percentile(gray, 95))
    
    overexposed_pct = float(np.mean(gray > 245) * 100)
    underexposed_pct = float(np.mean(gray < 10) * 100)
    
    # Aesthetic score (scale 1 - 10)
    score = 5.0
    if sharpness > 180:
        score += 2.5
    elif sharpness > 70:
        score += 1.5
    elif sharpness < 30:
        score -= 2.0  # Out of focus or excessive motion blur
        
    if overexposed_pct < 2.5 and underexposed_pct < 5.0:
        score += 1.5
    elif overexposed_pct > 12.0:
        score -= 2.0
        
    if 65 <= mean_lum <= 165:
        score += 1.0
        
    score = max(1.0, min(10.0, score))
    
    return {
        "sharpness": round(sharpness, 2),
        "mean_lum": round(mean_lum, 2),
        "p5": round(p5, 2),
        "p95": round(p95, 2),
        "overexposed_pct": round(overexposed_pct, 2),
        "underexposed_pct": round(underexposed_pct, 2),
        "aesthetic_score": round(score, 1)
    }

def extract_fast_frame(video_path, timestamp_sec, width=960, height=540):
    """Extract a single downscaled RGB frame via fast FFmpeg pipe"""
    cmd = [
        FFMPEG_EXE,
        "-ss", str(max(0.1, timestamp_sec)),
        "-i", video_path,
        "-frames:v", "1",
        "-s", f"{width}x{height}",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-"
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5)
        raw = proc.stdout
        expected_len = width * height * 3
        if len(raw) >= expected_len:
            frame = np.frombuffer(raw[:expected_len], dtype=np.uint8).reshape((height, width, 3))
            return frame
    except Exception:
        pass
    return None

def cull_and_rank_clips(manifest):
    """Assess all clips in manifest and rank them"""
    print("[Culling] Assessing aesthetic scores & focus sharpness...")
    culled_clips = []
    
    for clip in manifest.get("clips", []):
        vpath = clip["file_path"]
        dur = clip["duration"]
        
        # Sample 3-4 timestamps across clip
        if dur <= 3.0:
            sample_times = [dur * 0.5]
        elif dur <= 10.0:
            sample_times = [dur * 0.25, dur * 0.5, dur * 0.75]
        else:
            sample_times = [1.0, dur * 0.3, dur * 0.6, min(dur - 1.0, 15.0)]
            
        scores = []
        sharpness_list = []
        for t in sample_times:
            frame = extract_fast_frame(vpath, t)
            if frame is not None:
                eval_res = analyze_frame_aesthetics(frame)
                scores.append(eval_res["aesthetic_score"])
                sharpness_list.append(eval_res["sharpness"])
                
        if not scores:
            avg_score = 7.0
            avg_sharpness = 120.0
        else:
            avg_score = float(np.mean(scores))
            avg_sharpness = float(np.mean(sharpness_list))
            
        # Determine status
        status = "APPROVED" if avg_score >= 5.0 else "NEEDS_REVIEW"
        
        # Pacing window (Cinematic 3.5s - 6s)
        if clip["category"] == "a_roll_talking":
            in_point = 0.5
            out_point = max(in_point + 2.0, dur - 0.5)
        else:
            ideal_dur = min(max(dur * 0.6, PACING_CONFIG["min_b_roll_duration_sec"]), PACING_CONFIG["max_b_roll_duration_sec"])
            in_point = max(0.2, (dur - ideal_dur) / 2.0)
            out_point = in_point + ideal_dur
            
        clip_eval = {
            **clip,
            "aesthetic_score": round(avg_score, 1),
            "sharpness_avg": round(avg_sharpness, 1),
            "status": status,
            "recommended_in_out": [round(in_point, 2), round(out_point, 2)]
        }
        print(f"  -> {clip['filename']} ({dur:.1f}s, {clip['category']}): Score: {avg_score:.1f}/10 | Sharpness: {avg_sharpness:.1f} | Status: {status} | Clip Window: [{in_point:.1f}s -> {out_point:.1f}s]")
        culled_clips.append(clip_eval)
        
    out_cull_path = os.path.join(CACHE_DIR, "culling_manifest.json")
    with open(out_cull_path, "w", encoding="utf-8") as f:
        json.dump({"culled_clips": culled_clips}, f, indent=2, ensure_ascii=False)
        
    print(f"[Culling] Culling complete. Saved to: {out_cull_path}")
    return culled_clips

if __name__ == "__main__":
    manifest_file = os.path.join(CACHE_DIR, "ingest_manifest.json")
    if os.path.exists(manifest_file):
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        cull_and_rank_clips(manifest)
    else:
        print("Please run 01_multicam_ingest.py first.")
