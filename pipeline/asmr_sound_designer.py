"""
pipeline/05_asmr_sound_designer.py
Cinematic ASMR & Vocal Audio Processing Engine
Features:
- Sub-bass rumble removal (High-pass filter @ 75Hz)
- Proximity Voice Warmth (Peaking filter @ 220Hz, +2.0dB)
- ASMR Foley Texture Clarity (Peaking filter @ 5200Hz, +2.5dB - cups, water pouring, book pages)
- Air shelf (@ 12000Hz, +1.2dB)
- Cinematic dynamic range compression (keeps quiet ASMR audible without clipping)
- Builds FFmpeg audio filter chains for timeline segments
"""

import os
import json
import subprocess
from .config import CACHE_DIR, OUTPUT_DIR, FFMPEG_EXE, AUDIO_CONFIG

def build_asmr_audio_filter_chain():
    """
    Constructs an FFmpeg audio filter graph for the 'Life of Liza' warm ASMR profile:
    - highpass=f=75: removes tripod handling noise and sub rumble
    - equalizer=f=220:t=q:w=1.2:g=2.0: intimate vocal warmth
    - equalizer=f=5200:t=q:w=1.4:g=2.5: ASMR texture clarity (pouring, clinking)
    - treble=g=1.2:f=12000: silky air
    - acompressor=threshold=-21dB:ratio=2.5:attack=15:release=120:makeup=2.0dB: smooth dynamics
    """
    filters = [
        f"highpass=f={AUDIO_CONFIG['highpass_freq']}",
        f"equalizer=f={AUDIO_CONFIG['proximity_warmth_freq']}:t=q:w=1.2:g={AUDIO_CONFIG['proximity_warmth_gain_db']}",
        f"equalizer=f={AUDIO_CONFIG['asmr_clarity_freq']}:t=q:w=1.4:g={AUDIO_CONFIG['asmr_clarity_gain_db']}",
        f"treble=g={AUDIO_CONFIG['air_shelf_gain_db']}:f={AUDIO_CONFIG['air_shelf_freq']}",
        "acompressor=threshold=-21dB:ratio=2.5:attack=15:release=120:makeup=2.0dB"
    ]
    return ",".join(filters)

def process_audio_track(input_video_path, output_audio_wav, in_sec=0.0, duration_sec=None):
    """Extract and enhance audio with ASMR curve"""
    cmd = [
        FFMPEG_EXE,
        "-y",
        "-ss", str(in_sec)
    ]
    if duration_sec is not None:
        cmd.extend(["-t", str(duration_sec)])
    cmd.extend([
        "-i", input_video_path,
        "-vn",
        "-af", build_asmr_audio_filter_chain(),
        "-ar", str(AUDIO_CONFIG["sample_rate"]),
        "-ac", "2",
        output_audio_wav
    ])
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return output_audio_wav

def run_audio_mastering():
    """Prepare audio filter configuration for the pipeline"""
    filter_chain = build_asmr_audio_filter_chain()
    print(f"[Sound Design] ASMR & Vocal EQ Filter Graph built:")
    print(f"  {filter_chain}")
    
    out_cfg = os.path.join(CACHE_DIR, "audio_master_config.json")
    with open(out_cfg, "w", encoding="utf-8") as f:
        json.dump({
            "filter_chain": filter_chain,
            "sample_rate": AUDIO_CONFIG["sample_rate"],
            "channels": AUDIO_CONFIG["channels"]
        }, f, indent=2)
    return filter_chain

if __name__ == "__main__":
    run_audio_mastering()
