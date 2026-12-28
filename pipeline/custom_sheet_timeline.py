r"""
pipeline/custom_sheet_timeline.py
Builds and renders the 2-source 38-row edit sheet:
- Sources:
    * source2      -> D:\source2\M4ROOT\CLIP  (Color Mode: 709)
    * SOURCE FINAL -> D:\SOURCE FINAL        (Color Mode: BT.2020)
- Chapter-locked White Balance & Temperature consistency + calibrated v3 skin/contrast
- Includes C0095 (0:15->0:22) and 4K upscaling enhancement on C0023, C0095, C0097
- Exact cut points, speed ramps (C0023 x2, C0128 x2), vertical leveling (C0128, C0138)
- Real speech, real mouse/keyboard, real pencil-on-paper, fan noise gated out, Zalo chime on C0070, real Door Lock SFX
- Continuous scene-matched background music (Afrobeat default / felt-piano option) with speech ducking
"""

import os
import subprocess
import soundfile as sf
from .config import BASE_DIR, CACHE_DIR, OUTPUT_DIR, VIDEO_CONFIG, FFMPEG_EXE, AUDIO_CONFIG
from .scripted_timeline import create_chapter_transition_card, generate_fcp7_xml
from .unified_cinematic_grade import generate_per_clip_lut
from .sfx_audio_engine import prepare_sfx_bank, build_clip_audio_wav
from .music_composer import compose_timeline_score

SOURCE_DIRS = {
    "SOURCE FINAL": r"D:\SOURCE FINAL",
    "source2": r"D:\source2\M4ROOT\CLIP",
}

COLOR_MODES = {
    "SOURCE FINAL": "BT.2020",
    "source2": "709",
}

# Shared Chapter-Consistent Linear White Balance Gains
WB_CH1_DUSK = [1.00, 1.00, 1.02]       # C0023 dusk skyline
WB_CH1_DESK = [0.88, 1.00, 1.12]       # C0070, C0081, C0089 (exact user ref skin match)
WB_CH2_C0029 = [0.79, 1.00, 1.26]      # C0029 closely matched to Chapter 1 & screen temps
WB_CH2_SCR_S2 = [1.14, 1.00, 1.00]     # C0031, C0032, C0033 monitor
WB_CH2_SCR_SF = [0.95, 1.00, 1.04]     # C0097, C0128 monitor
WB_CH2_NIGHT = [0.96, 1.00, 1.02]      # C0095 cool night desk
WB_CH2_BLINDS = [0.88, 1.00, 1.14]     # C0100 blinds
WB_CH2_WRITE = [0.94, 1.00, 1.06]      # C0114..C0119 identical notebook paper WB
WB_CH2_CALLS = [0.89, 1.00, 1.22]      # C0123, C0125, C0126 identical indoor wall/skin WB
WB_CH2_END = [0.91, 1.00, 1.10]        # C0131, C0134, C0138, C0140 unified daylight WB
WB_CH3_SUN = [0.78, 1.00, 1.32]        # C0107, C0108 golden sun cooled to match Ch3
WB_CH3_DAY = [0.90, 1.00, 1.12]        # C0111..C0151 unified Chapter 3 daylight WB
WB_CH4_DAY = [0.92, 1.00, 1.04]        # C0155
WB_CH4_LED = [1.05, 1.00, 0.78]        # C0158, C0159, C0163 neutralized to match C0155 wall WB

CUSTOM_CHAPTERS = [
    {
        "chapter_num": 1,
        "title": "CHƯƠNG 1: THÔNG BÁO",
        "subtitle": "THE INCITING INCIDENT",
        "transition_duration": 2.2,
        "mood": "ch1_night",
        "chapter_sfx": [("chapter_whoosh.wav", 0.2, 0.45)],
        "items": [
            {
                "type": "clip", "id": "C0023", "source": "source2", "in_sec": 0.0, "out_sec": 20.0,
                "speed": 2.0, "enhance_4k": True, "scene_type": "night_mood", "wb": WB_CH1_DUSK,
                "mood": "ch1_night", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0070", "source": "SOURCE FINAL", "in_sec": 40.0, "out_sec": 49.0,
                "scene_type": "night_mood", "wb": WB_CH1_DESK, "fixed_ev": 0.45,
                "mood": "ch1_night", "audio_mode": "keep_kbd",
                "sfx_events": [("phone_vibrate.wav", 4.3, 0.70), ("zalo_chime.wav", 4.45, 0.85)],
            },
            {
                "type": "clip", "id": "C0081", "source": "SOURCE FINAL", "in_sec": 7.0, "out_sec": 16.0,
                "scene_type": "night_mood", "wb": WB_CH1_DESK, "fixed_ev": 0.05,
                "mood": "ch1_night", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0089", "source": "SOURCE FINAL", "in_sec": 2.0, "out_sec": 11.0,
                "scene_type": "daylight", "wb": WB_CH1_DESK, "fixed_ev": -0.25,
                "mood": "ch1_night", "audio_mode": "keep_kbd", "sfx_events": [],
            },
        ],
    },
    {
        "chapter_num": 2,
        "title": "CHƯƠNG 2: TÌM KIẾM",
        "subtitle": "THE SEARCH",
        "transition_duration": 2.0,
        "mood": "ch2_search",
        "chapter_sfx": [("chapter_whoosh.wav", 0.2, 0.45)],
        "items": [
            {
                "type": "clip", "id": "C0029", "source": "source2", "in_sec": 2.0, "out_sec": 5.0,
                "scene_type": "daylight", "wb": WB_CH2_C0029, "fixed_ev": -0.58,
                "mood": "ch2_search", "audio_mode": "keep_kbd", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0031", "source": "source2", "in_sec": 2.0, "out_sec": 4.0,
                "scene_type": "screen", "wb": WB_CH2_SCR_S2,
                "mood": "ch2_search", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0032", "source": "source2", "in_sec": 4.0, "out_sec": 5.0,
                "scene_type": "screen", "wb": WB_CH2_SCR_S2,
                "mood": "ch2_search", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0033", "source": "source2", "in_sec": 2.0, "out_sec": 4.0,
                "scene_type": "screen", "wb": WB_CH2_SCR_S2,
                "mood": "ch2_search", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0095", "source": "SOURCE FINAL", "in_sec": 15.0, "out_sec": 22.0,
                "enhance_4k": True, "scene_type": "night_mood", "wb": WB_CH2_NIGHT, "fixed_ev": 0.20,
                "mood": "ch2_search", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0097", "source": "SOURCE FINAL", "in_sec": 4.0, "out_sec": 14.0,
                "enhance_4k": True, "scene_type": "screen", "wb": WB_CH2_SCR_SF,
                "mood": "ch2_search", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0100", "source": "SOURCE FINAL", "in_sec": 42.0, "out_sec": 48.0,
                "scene_type": "night_mood", "wb": WB_CH2_BLINDS, "fixed_ev": -0.15,
                "mood": "ch2_search", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0114", "source": "SOURCE FINAL", "in_sec": 0.0, "out_sec": 3.0,
                "scene_type": "writing", "wb": WB_CH2_WRITE,
                "mood": "ch2_search", "audio_mode": "keep_pencil", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0123", "source": "SOURCE FINAL", "in_sec": 3.0, "out_sec": 5.75,
                "scene_type": "daylight", "wb": WB_CH2_CALLS,
                "mood": "ch2_search", "audio_mode": "keep_speech", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0115", "source": "SOURCE FINAL", "in_sec": 0.0, "out_sec": 3.0,
                "scene_type": "writing", "wb": WB_CH2_WRITE,
                "mood": "ch2_search", "audio_mode": "keep_pencil", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0116", "source": "SOURCE FINAL", "in_sec": 0.0, "out_sec": 3.0,
                "scene_type": "writing", "wb": WB_CH2_WRITE,
                "mood": "ch2_search", "audio_mode": "keep_pencil", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0125", "source": "SOURCE FINAL", "in_sec": 1.0, "out_sec": 4.15,
                "scene_type": "daylight", "wb": WB_CH2_CALLS,
                "mood": "ch2_search", "audio_mode": "keep_speech", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0117", "source": "SOURCE FINAL", "in_sec": 0.0, "out_sec": 4.0,
                "scene_type": "writing", "wb": WB_CH2_WRITE,
                "mood": "ch2_search", "audio_mode": "keep_pencil", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0118", "source": "SOURCE FINAL", "in_sec": 0.0, "out_sec": 3.0,
                "scene_type": "writing", "wb": WB_CH2_WRITE,
                "mood": "ch2_search", "audio_mode": "keep_pencil", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0126", "source": "SOURCE FINAL", "in_sec": 3.0, "out_sec": 6.10,
                "scene_type": "daylight", "wb": WB_CH2_CALLS,
                "mood": "ch2_search", "audio_mode": "keep_speech", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0119", "source": "SOURCE FINAL", "in_sec": 0.0, "out_sec": 3.0,
                "scene_type": "writing", "wb": WB_CH2_WRITE,
                "mood": "ch2_search", "audio_mode": "keep_pencil", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0128", "source": "SOURCE FINAL", "in_sec": 1.0, "out_sec": 12.0,
                "speed": 2.0, "straighten_deg": 0.80,
                "scene_type": "screen", "wb": WB_CH2_SCR_SF, "fixed_ev": -0.75,
                "mood": "ch2_hope", "audio_mode": "keep_kbd", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0128", "source": "SOURCE FINAL", "in_sec": 22.0, "out_sec": 23.0,
                "straighten_deg": 0.80,
                "scene_type": "screen", "wb": WB_CH2_SCR_SF, "fixed_ev": -0.85,
                "mood": "ch2_hope", "audio_mode": "keep_kbd", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0131", "source": "SOURCE FINAL", "in_sec": 2.0, "out_sec": 4.0,
                "scene_type": "daylight", "wb": WB_CH2_END,
                "mood": "ch2_hope", "audio_mode": "keep_speech", "sfx_events": [],
            },
            {
                "type": "clip", "id": "C0134", "source": "SOURCE FINAL", "in_sec": 18.0, "out_sec": 26.0,
                "scene_type": "daylight", "wb": WB_CH2_END,
                "mood": "ch2_hope", "audio_mode": "mute_with_sfx",
                "sfx_events": [("door_latch_real.wav", 5.8, 0.50)],
            },
            {
                "type": "clip", "id": "C0138", "source": "SOURCE FINAL", "in_sec": 21.0, "out_sec": 29.0,
                "straighten_deg": -0.25,
                "scene_type": "daylight", "wb": WB_CH2_END,
                "mood": "ch2_hope", "audio_mode": "keep_speech",
                "sfx_events": [("door_latch_real.wav", 0.3, 0.50), ("door_lock_real.wav", 1.2, 0.75)],
            },
            {
                "type": "clip", "id": "C0140", "source": "SOURCE FINAL", "in_sec": 3.0, "out_sec": 5.0,
                "scene_type": "daylight", "wb": WB_CH2_END,
                "mood": "ch2_hope", "audio_mode": "mute_with_sfx", "sfx_events": [],
            },
        ],
    },
    {
        "chapter_num": 3,
        "title": "CHƯƠNG 3: CHUYỂN ĐI",
        "subtitle": "MOVING OUT",
        "transition_duration": 2.0,
        "mood": "ch3_farewell",
        "chapter_sfx": [("chapter_whoosh.wav", 0.2, 0.45)],
        "items": [
            {"type": "clip", "id": "C0107", "source": "SOURCE FINAL", "in_sec": 11.0, "out_sec": 17.0, "scene_type": "daylight", "wb": WB_CH3_SUN, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": []},
            {"type": "clip", "id": "C0108", "source": "SOURCE FINAL", "in_sec": 3.0,  "out_sec": 6.0,  "scene_type": "daylight", "wb": WB_CH3_SUN, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": []},
            {"type": "clip", "id": "C0111", "source": "SOURCE FINAL", "in_sec": 5.0,  "out_sec": 10.0, "scene_type": "daylight", "wb": WB_CH3_DAY, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": [("tape_pull_real.wav", 3.1, 0.50)]},
            {"type": "clip", "id": "C0146", "source": "SOURCE FINAL", "in_sec": 2.0,  "out_sec": 6.0,  "scene_type": "daylight", "wb": WB_CH3_DAY, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": [("switch_click.wav", 1.8, 0.45)]},
            {"type": "clip", "id": "C0142", "source": "SOURCE FINAL", "in_sec": 11.0, "out_sec": 15.0, "scene_type": "daylight", "wb": WB_CH3_DAY, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": []},
            {"type": "clip", "id": "C0149", "source": "SOURCE FINAL", "in_sec": 3.0,  "out_sec": 5.0,  "scene_type": "daylight", "wb": WB_CH3_DAY, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": [("switch_click.wav", 0.8, 0.35)]},
            {"type": "clip", "id": "C0144", "source": "SOURCE FINAL", "in_sec": 7.0,  "out_sec": 10.0, "scene_type": "daylight", "wb": WB_CH3_DAY, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": [("tape_pull_real.wav", 0.2, 0.75)]},
            {"type": "clip", "id": "C0151", "source": "SOURCE FINAL", "in_sec": 3.0,  "out_sec": 6.0,  "scene_type": "daylight", "wb": WB_CH3_DAY, "mood": "ch3_farewell", "audio_mode": "mute_with_sfx", "sfx_events": [("door_lock_real.wav", 2.0, 0.75)]},
        ],
    },
    {
        "chapter_num": 4,
        "title": "CHƯƠNG 4: CHUYỂN VÀO",
        "subtitle": "MOVING IN",
        "transition_duration": 2.0,
        "mood": "ch4_home",
        "chapter_sfx": [("chapter_whoosh.wav", 0.2, 0.45), ("door_latch_real.wav", 0.9, 0.65)],
        "items": [
            {"type": "clip", "id": "C0155", "source": "SOURCE FINAL", "in_sec": 6.0, "out_sec": 9.0,  "scene_type": "daylight",   "wb": WB_CH4_DAY, "mood": "ch4_home", "audio_mode": "mute_with_sfx", "sfx_events": [("door_lock_real.wav", 1.8, 0.70)]},
            {"type": "clip", "id": "C0158", "source": "SOURCE FINAL", "in_sec": 4.0, "out_sec": 8.0,  "scene_type": "daylight",   "wb": WB_CH4_LED, "mood": "ch4_home", "audio_mode": "mute_with_sfx", "sfx_events": [("switch_click.wav", 2.8, 0.50)]},
            {"type": "clip", "id": "C0159", "source": "SOURCE FINAL", "in_sec": 1.0, "out_sec": 3.0,  "scene_type": "daylight",   "wb": WB_CH4_LED, "mood": "ch4_home", "audio_mode": "mute_with_sfx", "sfx_events": [("switch_click.wav", 0.7, 0.75)]},
            {"type": "clip", "id": "C0163", "source": "SOURCE FINAL", "in_sec": 1.0, "out_sec": 15.0, "scene_type": "night_mood", "wb": WB_CH4_LED, "fixed_ev": 0.65, "mood": "ch4_home", "audio_mode": "keep_kbd", "sfx_events": []},
        ],
    },
]


def _resolve_mp4(source_key, cid):
    sdir = SOURCE_DIRS[source_key]
    for ext in (".MP4", ".mp4", ".MOV", ".mov"):
        p = os.path.join(sdir, cid + ext)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"Clip not found in {sdir}: {cid}")


def _build_timeline_timing_metadata():
    segments_meta = []
    t_cursor = 0.0
    for ch in CUSTOM_CHAPTERS:
        tdur = float(ch["transition_duration"])
        segments_meta.append({
            "start_s": t_cursor,
            "end_s": t_cursor + tdur,
            "mood": ch["mood"],
            "is_speech": False,
        })
        t_cursor += tdur

        for item in ch["items"]:
            dur = (item["out_sec"] - item["in_sec"]) / float(item.get("speed", 1.0))
            segments_meta.append({
                "start_s": t_cursor,
                "end_s": t_cursor + dur,
                "mood": item.get("mood", ch["mood"]),
                "is_speech": (item.get("audio_mode") == "keep_speech"),
            })
            t_cursor += dur
    return segments_meta


def render_custom_master(preview_mode=False, keep_cache=False):
    """Build chapter-consistent LUTs, compose scene-matched music, mix real audio/SFX, and export 4K."""
    w = 1920 if preview_mode else VIDEO_CONFIG["target_width"]
    h = 1080 if preview_mode else VIDEO_CONFIG["target_height"]
    crf = 22 if preview_mode else VIDEO_CONFIG["output_crf"]
    preset = "veryfast" if preview_mode else "fast"

    out_name = "chuyen_nha_custom_preview_1080p.mp4" if preview_mode else "chuyen_nha_final_4k.mp4"
    output_video_path = os.path.join(OUTPUT_DIR, out_name)

    prepare_sfx_bank(SOURCE_DIRS["SOURCE FINAL"])
    segments_meta = _build_timeline_timing_metadata()
    score_wav_path = compose_timeline_score(segments_meta)
    score_data, _ = sf.read(score_wav_path, dtype="float32")

    luts_dir = os.path.join(CACHE_DIR, "unified_luts")
    chunks_dir = os.path.join(CACHE_DIR, "custom_4k_chunks" if not preview_mode else "custom_preview_chunks")
    os.makedirs(luts_dir, exist_ok=True)
    os.makedirs(chunks_dir, exist_ok=True)

    prev_cwd = os.getcwd()
    os.chdir(BASE_DIR)
    try:
        rendered_chunks = []
        plan_records = []
        chunk_idx = 0
        t_cursor = 0.0

        for ch in CUSTOM_CHAPTERS:
            ch_num = ch["chapter_num"]
            ch_title = ch["title"]
            ch_sub = ch["subtitle"]
            t_dur = ch["transition_duration"]

            print(f"\n=== {ch_title} (mood={ch['mood']}) ===")
            card_mp4 = create_chapter_transition_card(ch_title, ch_sub, ch_num, duration_sec=t_dur, width=w, height=h, hlg_mode=False)
            card_wav = os.path.join(chunks_dir, f"chunk_{chunk_idx:03d}.wav")
            card_out = os.path.join(chunks_dir, f"chunk_{chunk_idx:03d}.mp4")

            build_clip_audio_wav({
                "name": f"CH_{ch_num}_CARD",
                "in_sec": 0.0,
                "src_duration_sec": t_dur,
                "out_duration_sec": t_dur,
                "path": card_mp4,
                "audio_mode": "mute_with_sfx",
                "sfx_events": ch.get("chapter_sfx", []),
            }, card_wav, score_data=score_data, score_start_s=t_cursor)

            subprocess.run([
                FFMPEG_EXE, "-y",
                "-i", card_mp4, "-i", card_wav,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "320k",
                "-ar", str(AUDIO_CONFIG["sample_rate"]), "-ac", "2",
                "-shortest", card_out
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
            rendered_chunks.append(card_out)
            plan_records.append({"name": f"CHAPTER_{ch_num}", "path": card_mp4, "in_sec": 0.0, "out_sec": t_dur})
            print(f"  -> [Chapter {ch_num} Card] {ch_title} ({t_dur:.1f}s)")
            t_cursor += t_dur
            chunk_idx += 1

            for item in ch["items"]:
                chunk_mp4 = os.path.join(chunks_dir, f"chunk_{chunk_idx:03d}.mp4")
                chunk_wav = os.path.join(chunks_dir, f"chunk_{chunk_idx:03d}.wav")

                cid = item["id"]
                src_key = item["source"]
                color_mode = COLOR_MODES[src_key]
                mp4_path = _resolve_mp4(src_key, cid)
                in_s = float(item["in_sec"])
                out_s = float(item["out_sec"])
                src_dur = out_s - in_s
                spd = float(item.get("speed", 1.0))
                out_dur = src_dur / spd

                lut_path = os.path.join(luts_dir, f"cut_{chunk_idx:03d}_{cid}.cube")
                _, ev_g, _ = generate_per_clip_lut(
                    mp4_path, in_s, out_s, lut_path,
                    scene_type=item.get("scene_type", "daylight"),
                    color_mode=color_mode,
                    wb_mult=item.get("wb"),
                    fixed_ev=item.get("fixed_ev"),
                )
                lut_rel = os.path.relpath(lut_path, BASE_DIR).replace(os.sep, "/")

                build_clip_audio_wav({
                    "name": cid,
                    "in_sec": in_s,
                    "src_duration_sec": src_dur,
                    "out_duration_sec": out_dur,
                    "speed": spd,
                    "path": mp4_path,
                    "audio_mode": item.get("audio_mode", "mute_with_sfx"),
                    "sfx_events": item.get("sfx_events", []),
                }, chunk_wav, score_data=score_data, score_start_s=t_cursor)

                scale_flags = ":flags=lanczos" if item.get("enhance_4k", False) else ""
                vf_parts = [
                    f"scale={w}:{h}:force_original_aspect_ratio=decrease{scale_flags}",
                    f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                ]
                if item.get("enhance_4k", False):
                    vf_parts.append("unsharp=5:5:0.55:3:3:0.0")

                deg = float(item.get("straighten_deg", 0.0))
                if abs(deg) > 0.01:
                    cw = int(w * 0.968)
                    ch_crop = int(h * 0.968)
                    cx = (w - cw) // 2
                    cy = (h - ch_crop) // 2
                    vf_parts.append(f"rotate={deg}*PI/180:fillcolor=black")
                    vf_parts.append(f"crop={cw}:{ch_crop}:{cx}:{cy}")
                    vf_parts.append(f"scale={w}:{h}")

                if spd > 1.01:
                    vf_parts.append(f"setpts=(PTS-STARTPTS)/{spd}")
                vf_parts.append("fps=25")
                vf_parts.append(f"lut3d={lut_rel}:interp=tetrahedral")
                # Force strict Rec.709 RGB->YUV matrix AND overwrite source HLG/BT.2020 frame metadata
                # so players like Windows Media Player do not double-tone-map SDR pixels.
                vf_parts.append("scale=out_color_matrix=bt709:out_range=tv")
                vf_parts.append("format=yuv420p")
                vf_parts.append("setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv")
                vf = ",".join(vf_parts)

                cmd = [
                    FFMPEG_EXE, "-y",
                    "-ss", f"{in_s:.3f}", "-t", f"{src_dur:.3f}", "-i", mp4_path,
                    "-i", chunk_wav,
                    "-vf", vf,
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-t", f"{out_dur:.3f}",
                    "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
                    "-pix_fmt", "yuv420p",
                    "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                    "-c:a", "aac", "-b:a", "320k", "-ar", str(AUDIO_CONFIG["sample_rate"]), "-ac", "2",
                    "-avoid_negative_ts", "make_zero",
                    chunk_mp4
                ]
                print(f"  -> [{chunk_idx:02d}] {cid} ({src_key}/{color_mode}) [{in_s:.1f}->{out_s:.1f}s] {spd}x->{out_dur:.2f}s | ev={ev_g:+.2f} | wb={item.get('wb')} | aud={item.get('audio_mode')}")
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
                rendered_chunks.append(chunk_mp4)
                plan_records.append({"name": cid, "path": mp4_path, "in_sec": in_s, "out_sec": out_s, "speed": spd})

                t_cursor += out_dur
                chunk_idx += 1

        total_dur_sec = t_cursor
        xml_path = os.path.join(OUTPUT_DIR, "cinematic_timeline.xml")
        generate_fcp7_xml(plan_records, int(round(total_dur_sec * 25)), 25, xml_path)

        concat_list = os.path.join(CACHE_DIR, "custom_concat_list.txt")
        with open(concat_list, "w", encoding="utf-8") as f:
            for chk in rendered_chunks:
                if os.path.exists(chk) and os.path.getsize(chk) > 1000:
                    f.write(f"file '{chk.replace(os.sep, '/')}'\n")

        subprocess.run([
            FFMPEG_EXE, "-y",
            "-f", "concat", "-safe", "0", "-i", concat_list,
            "-c", "copy",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
            "-movflags", "+faststart+write_colr",
            output_video_path
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

        if not keep_cache:
            import shutil
            for d in (chunks_dir, luts_dir):
                if os.path.isdir(d):
                    shutil.rmtree(d, ignore_errors=True)
            if os.path.exists(concat_list):
                os.remove(concat_list)

        size_mb = os.path.getsize(output_video_path) / (1024 * 1024)
        print(f"\n[Custom Master] Export complete: {output_video_path} ({size_mb:.2f} MB)")
        return output_video_path
    finally:
        os.chdir(prev_cwd)


if __name__ == "__main__":
    import sys
    preview = "--preview" in sys.argv
    keep_cache = "--keep-cache" in sys.argv
    render_custom_master(preview_mode=preview, keep_cache=keep_cache)
