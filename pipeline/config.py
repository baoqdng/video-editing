"""
pipeline/config.py
Configuration for Antigravity Cinematic Video Editing Pipeline
Tailored for:
- Sony A6400 (15mm f/1.7, 56mm f/1.7)
- Oppo Find X9 (Tripod Q999H overhead, Magic Arm, Octopus tripod)
- HLG / BT.2020 -> Rec.709 Cinematic "Life of Liza" Film Look
- Output: 4K (3840x2160) 16:9 @ 25fps
"""

import os
import imageio_ffmpeg

# Base directories
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_DIR = os.path.join(BASE_DIR, "pipeline")
LUTS_DIR = os.path.join(BASE_DIR, "luts")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CACHE_DIR = os.path.join(BASE_DIR, "cache")
CLONED_SKILLS_DIR = os.path.join(BASE_DIR, "cloned_skills")

for d in [LUTS_DIR, OUTPUT_DIR, CACHE_DIR]:
    os.makedirs(d, exist_ok=True)

# FFmpeg binary
FFMPEG_EXE = imageio_ffmpeg.get_ffmpeg_exe()

# Video specifications
VIDEO_CONFIG = {
    "target_width": 3840,
    "target_height": 2160,
    "target_aspect_ratio": "16:9",
    "target_fps": 25.0,
    "target_timebase": 25,
    "shutter_speed": "1/50",
    "target_color_space": "bt709",
    "target_pix_fmt": "yuv420p",
    "output_crf": 17,       # Visually lossless 4K
    "output_preset": "slow"
}

# Gear Profiles & Lens characteristics
GEAR_PROFILES = {
    "sony_a6400": {
        "manufacturer": "Sony",
        "model": "ILCE-6400",
        "sensor": "APS-C (1.5x crop)",
        "recording_codec": "XAVC S 4K (h264)",
        "bit_depth": 8,
        "gamma_input": "HLG3",
        "color_gamut_input": "bt2020",
        "lenses": {
            "15mm": {
                "focal_length": 15,
                "equivalent_ff": 22.5,
                "max_aperture": 1.7,
                "primary_use": ["a_roll_talking", "room_environment", "wide_establishing"],
                "pacing_duration": (4.0, 6.5)
            },
            "56mm": {
                "focal_length": 56,
                "equivalent_ff": 84.0,
                "max_aperture": 1.7,
                "primary_use": ["b_roll_macro", "hands_detail", "coffee_tea_pouring", "texture_closeup"],
                "pacing_duration": (3.0, 5.0)
            }
        }
    },
    "oppo_find_x9": {
        "manufacturer": "Oppo",
        "model": "Find X9",
        "recording_codec": "HEVC (h265)",
        "bit_depth": 10,
        "gamma_input": "HLG",
        "color_gamut_input": "bt2020",
        "mount_presets": {
            "tripod_q999h_overhead": {
                "angle": "90deg_top_down",
                "use_case": ["cooking_overhead", "desk_journaling", "flatlay_prep"],
                "pacing_duration": (3.5, 5.5)
            },
            "magic_arm": {
                "angle": "side_profile",
                "use_case": ["secondary_desk_angle", "shelf_perspective"],
                "pacing_duration": (3.0, 5.0)
            },
            "octopus_tripod": {
                "angle": "low_floor_angle",
                "use_case": ["walking_feet_ground_level", "low_door_step", "pole_wrap"],
                "pacing_duration": (2.5, 4.5)
            }
        }
    }
}

# Cinematic "Life of Liza" Pacing & Editorial Style
PACING_CONFIG = {
    "style": "Slow-Living Cinematic",
    "talking_head_breathing_margin_sec": 1.0,  # Natural pauses between sentences
    "min_b_roll_duration_sec": 3.0,            # Avoid fast jumpy cuts
    "max_b_roll_duration_sec": 6.0,            # Hold shot long enough to breathe
    "j_cut_audio_lead_sec": 0.6,               # Audio of incoming shot begins slightly early
    "l_cut_audio_tail_sec": 0.8,               # Room tone/sound lingers after cut
    "transition_type": "straight_cut_with_audio_overlap"
}

# Color Grading Parameters ("Life of Liza" Film Aesthetics)
COLOR_CONFIG = {
    "lut_filename": "auxout_10_gaomei_hlg.cube",
    "lut_size": 33,
    "highlight_knee": 0.75,            # Soft highlight compression
    "lift_blacks_val": 0.04,           # Filmic lifted blacks (~10/255)
    "shadow_tint": [0.03, 0.02, 0.0],  # Warm organic shadow (amber-brown)
    "highlight_tint": [0.04, 0.02, -0.02], # Soft golden hour warmth
    "saturation_scale": 0.88,          # Subtle desaturation for analog warmth
    "skin_tone_protection": True,      # Prevent red/magenta blotchiness
    "film_grain_opacity": 0.12         # Subtle organic 35mm grain feel
}

# ASMR & Sound Design Profile
AUDIO_CONFIG = {
    "sample_rate": 48000,
    "channels": 2,
    "music_style": "afrobeat",         # "afrobeat" or "felt_piano"
    "highpass_freq": 75,               # Remove tripod rumble and wind draft
    "proximity_warmth_freq": 220,      # Warm voice presence
    "proximity_warmth_gain_db": 1.8,
    "asmr_clarity_freq": 5200,         # Water pouring, paper, foley crispness
    "asmr_clarity_gain_db": 2.2,
    "air_shelf_freq": 12000,           # Silky high-end
    "air_shelf_gain_db": 1.0
}
