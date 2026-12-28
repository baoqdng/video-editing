"""
pipeline/video_exporter.py
Master 4K 16:9 25fps Video Rendering & Export Engine
Supports:
- Color-graded mode: 3D LUT (HLG2 / BT.2020 -> Rec.709)
- Ungraded/Raw mode (skip_color_grade=True): Preserves original HLG2 / BT.2020 without LUT
- Exact 4K 16:9 scaling (3840x2160, 25fps)
- ASMR audio filter chain (48kHz stereo)
- Zero 2D/3D effects on footage (only pre-built Chapter Transition cards)
"""

import os
import json
import shutil
import subprocess
from .config import (
    BASE_DIR, FFMPEG_EXE, CACHE_DIR, OUTPUT_DIR, LUTS_DIR,
    VIDEO_CONFIG, COLOR_CONFIG, AUDIO_CONFIG
)
from .asmr_sound_designer import build_asmr_audio_filter_chain
from .scripted_timeline import SCRIPTED_CHAPTERS, create_chapter_transition_card


def render_timeline_sequence(preview_mode=False, max_clips=None, preset_override=None, skip_color_grade=False):
    """
    Renders the assembled sequence from cache/assembly_plan.json
    - preview_mode: renders 1080p for fast verification
    - skip_color_grade: skips 3D LUT and preserves original HLG BT.2020 color tags
    """
    plan_file = os.path.join(CACHE_DIR, "assembly_plan.json")
    if not os.path.exists(plan_file):
        raise FileNotFoundError(f"Assembly plan not found: {plan_file}. Run scripted_timeline.py first.")

    with open(plan_file, "r", encoding="utf-8") as f:
        plan = json.load(f)

    clips = plan.get("clips", [])
    if max_clips:
        clips = clips[:max_clips]

    w = 1920 if preview_mode else VIDEO_CONFIG["target_width"]
    h = 1080 if preview_mode else VIDEO_CONFIG["target_height"]
    crf = 22 if preview_mode else VIDEO_CONFIG["output_crf"]
    preset = preset_override or ("veryfast" if preview_mode else "fast")

    out_name = "chuyen_nha_preview_1080p.mp4" if preview_mode else "chuyen_nha_final_4k.mp4"
    output_video_path = os.path.join(OUTPUT_DIR, out_name)

    lut_file = None
    if not skip_color_grade:
        lut_file = os.path.join(LUTS_DIR, COLOR_CONFIG["lut_filename"])
        if not os.path.exists(lut_file):
            from .hlg_color_engine import generate_3d_lut
            generate_3d_lut()

    print(
        f"[Exporter] Rendering {'Preview (1080p)' if preview_mode else 'Master 4K (3840x2160)'} | "
        f"{len(clips)} items | preset={preset}, crf={crf} | "
        f"color_grading={'OFF (Original HLG)' if skip_color_grade else 'ON (3D LUT -> Rec.709)'}"
    )
    print(f"  Target   : {output_video_path}")
    if lut_file:
        print(f"  Color LUT: {lut_file}")

    chapter_meta = {ch["chapter_num"]: ch for ch in SCRIPTED_CHAPTERS}

    prev_cwd = os.getcwd()
    os.chdir(BASE_DIR)
    try:
        lut_rel = os.path.relpath(lut_file, BASE_DIR).replace(os.sep, "/") if lut_file else None
        audio_filters = build_asmr_audio_filter_chain()
        sub_dir = "preview_chunks" if preview_mode else ("final_4k_ungraded_chunks" if skip_color_grade else "final_4k_chunks")
        chunks_dir = os.path.join(CACHE_DIR, sub_dir)
        os.makedirs(chunks_dir, exist_ok=True)
        temp_chunks = []

        color_args = (
            ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-color_range", "tv"]
            if skip_color_grade
            else ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
        )

        for idx, c in enumerate(clips):
            chunk_path = os.path.join(chunks_dir, f"chunk_{idx:03d}.mp4")
            temp_chunks.append(chunk_path)

            item_type = c.get("type", "clip")
            if item_type == "chapter_transition":
                ch_num = int(c.get("chapter", 1))
                ch_info = chapter_meta.get(ch_num)
                if skip_color_grade and ch_info:
                    src_card = create_chapter_transition_card(
                        ch_info["title"], ch_info["subtitle"], ch_num,
                        duration_sec=ch_info["transition_duration"],
                        width=w, height=h, hlg_mode=True
                    )
                else:
                    src_card = c["path"]
                if os.path.exists(src_card):
                    shutil.copy2(src_card, chunk_path)
                    print(f"  -> [Chapter Card {idx+1}/{len(clips)}] {c['name']} ({c['out_sec'] - c['in_sec']:.1f}s)")
                    continue

            in_t = float(c["in_sec"])
            out_t = float(c["out_sec"])
            dur = max(0.2, out_t - in_t)

            # Pure scaling + 25fps (+ optional 3D LUT if color grading is enabled)
            vf_parts = [
                f"scale={w}:{h}:force_original_aspect_ratio=decrease",
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2",
                "fps=25",
            ]
            if lut_rel:
                vf_parts.append(f"lut3d={lut_rel}:interp=tetrahedral")
            vf = ",".join(vf_parts)

            cmd = [
                FFMPEG_EXE, "-y",
                "-ss", f"{in_t:.3f}",
                "-t", f"{dur:.3f}",
                "-i", c["path"],
                "-vf", vf,
                "-af", audio_filters,
                "-c:v", "libx264",
                "-preset", preset,
                "-crf", str(crf),
                "-pix_fmt", "yuv420p",
                *color_args,
                "-c:a", "aac",
                "-b:a", "320k",
                "-ar", str(AUDIO_CONFIG["sample_rate"]),
                "-ac", str(AUDIO_CONFIG["channels"]),
                "-avoid_negative_ts", "make_zero",
                chunk_path,
            ]

            label = "Raw Cut" if skip_color_grade else "Graded"
            print(f"  -> {label} [{idx+1}/{len(clips)}] {c['name']} [{in_t:.1f}s->{out_t:.1f}s] ({dur:.1f}s, {c.get('role', '')})...")
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0:
                print(f"    [Warning] Chunk render error on {c['name']}: {proc.stderr[-300:]}")

        # Concatenate all rendered chunks
        concat_list_file = os.path.join(CACHE_DIR, "concat_list.txt")
        with open(concat_list_file, "w", encoding="utf-8") as f:
            for chk in temp_chunks:
                if os.path.exists(chk) and os.path.getsize(chk) > 1000:
                    p_escaped = chk.replace("\\", "/")
                    f.write(f"file '{p_escaped}'\n")

        concat_cmd = [
            FFMPEG_EXE, "-y",
            "-f", "concat",
            "-safe", "0",
            "-i", concat_list_file,
            "-c", "copy",
            "-movflags", "+faststart",
            output_video_path,
        ]
        print(f"[Exporter] Concatenating {len(temp_chunks)} segments into: {output_video_path}")
        proc_cat = subprocess.run(concat_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if proc_cat.returncode != 0:
            print(f"[Exporter] Concat stderr: {proc_cat.stderr[-300:]}")

        if os.path.exists(output_video_path):
            size_mb = os.path.getsize(output_video_path) / (1024 * 1024)
            print(f"[Exporter] Success! Final export size: {size_mb:.2f} MB")
            return output_video_path
        else:
            print("[Exporter] Render failed to produce output file.")
            return None
    finally:
        os.chdir(prev_cwd)


if __name__ == "__main__":
    import sys
    preview = "--preview" in sys.argv
    no_color = "--no-color" in sys.argv
    render_timeline_sequence(preview_mode=preview, skip_color_grade=no_color)
