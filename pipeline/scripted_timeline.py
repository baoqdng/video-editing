"""
pipeline/scripted_timeline.py
Scripted 4-Chapter Timeline Builder for "Self-Filming Cinematic Vlog: Chuyển Nhà"
- Reads exact user-specified clip order from D:\\SOURCE FINAL
- Aligns clips to the 4 Chapters in the production script:
    Chapter 1: CHƯƠNG 1: THÔNG BÁO
    Chapter 2: CHƯƠNG 2: TÌM KIẾM
    Chapter 3: CHƯƠNG 3: CHUYỂN ĐI
    Chapter 4: CHƯƠNG 4: CHUYỂN VÀO
- Generates minimalist Chapter Transition Title Cards (4K 16:9 @ 25fps, Rec.709)
- NO 2D/3D effects are added to any footage clips (only Chapter Transitions)
- Exports:
    output/cinematic_timeline.otio
    output/cinematic_timeline.xml
    cache/assembly_plan.json
"""

import os
import json
import subprocess
from PIL import Image, ImageDraw, ImageFont
import opentimelineio as otio
from .config import CACHE_DIR, OUTPUT_DIR, VIDEO_CONFIG, FFMPEG_EXE, AUDIO_CONFIG
from .multicam_ingest import probe_video_stream

# Exact 31-clip sequence ordered by user, grouped into the 4 scripted chapters
SCRIPTED_CHAPTERS = [
    {
        "chapter_num": 1,
        "title": "CHƯƠNG 1: THÔNG BÁO",
        "subtitle": "THE INCITING INCIDENT",
        "transition_duration": 2.5,
        "clips": [
            {"id": "C0070", "in_sec": 39.5, "out_sec": 48.5, "shot": "1.1 Establishing Shot"},
            {"id": "C0081", "in_sec": 4.5,  "out_sec": 17.5, "shot": "1.2 The Reaction"},
            {"id": "C0089", "in_sec": 3.0,  "out_sec": 11.5, "shot": "1.3 The Message"},
        ],
    },
    {
        "chapter_num": 2,
        "title": "CHƯƠNG 2: TÌM KIẾM",
        "subtitle": "THE SEARCH",
        "transition_duration": 2.5,
        "clips": [
            {"id": "C0095", "in_sec": 14.0, "out_sec": 40.0, "shot": "2.2 Late Night Loop"},
            {"id": "C0097", "in_sec": 1.0,  "out_sec": 9.0,  "shot": "2.1 Screen Matrix (S&Q)"},
            {"id": "C0100", "in_sec": 10.0, "out_sec": 22.0, "shot": "2.2 Overwhelmed / Blinds"},
            {"id": "C0114", "in_sec": 0.5,  "out_sec": 4.8,  "shot": "2.3 Checklist Strike 1"},
            {"id": "C0123", "in_sec": 2.0,  "out_sec": 13.5, "shot": "2.3 Rejection Call 1"},
            {"id": "C0115", "in_sec": 0.5,  "out_sec": 5.5,  "shot": "2.3 Checklist Strike 2"},
            {"id": "C0116", "in_sec": 0.5,  "out_sec": 4.8,  "shot": "2.3 Checklist Strike 3"},
            {"id": "C0124", "in_sec": 1.8,  "out_sec": 16.0, "shot": "2.3 Rejection Call 2"},
            {"id": "C0117", "in_sec": 0.3,  "out_sec": 7.2,  "shot": "2.3 Checklist Strike 4"},
            {"id": "C0118", "in_sec": 0.3,  "out_sec": 4.5,  "shot": "2.3 Checklist Final Strike"},
            {"id": "C0126", "in_sec": 2.2,  "out_sec": 19.8, "shot": "2.4 Hopeful Call"},
            {"id": "C0127", "in_sec": 3.0,  "out_sec": 13.5, "shot": "2.4 Bright Room Tour"},
            {"id": "C0128", "in_sec": 15.0, "out_sec": 24.5, "shot": "2.4 Zalo Room Photos & Deposit"},
            {"id": "C0130", "in_sec": 2.0,  "out_sec": 11.2, "shot": "2.4 Confirming Call"},
            {"id": "C0138", "in_sec": 21.5, "out_sec": 29.5, "shot": "2.5 Stepping Out w/ Contract"},
            {"id": "C0140", "in_sec": 1.5,  "out_sec": 8.0,  "shot": "2.5 New Contract on Desk"},
        ],
    },
    {
        "chapter_num": 3,
        "title": "CHƯƠNG 3: CHUYỂN ĐI",
        "subtitle": "MOVING OUT",
        "transition_duration": 2.5,
        "clips": [
            {"id": "C0107", "in_sec": 1.5,  "out_sec": 16.5, "shot": "3.2 Packing Bookshelf"},
            {"id": "C0108", "in_sec": 5.0,  "out_sec": 15.5, "shot": "3.2 Golden Light Book Stack"},
            {"id": "C0111", "in_sec": 2.0,  "out_sec": 16.0, "shot": "3.3 Inside-the-Box Closing"},
            {"id": "C0142", "in_sec": 24.0, "out_sec": 39.0, "shot": "3.2 Wide Packing Box"},
            {"id": "C0144", "in_sec": 1.5,  "out_sec": 12.5, "shot": "3.2 Taping Carton ASMR"},
            {"id": "C0146", "in_sec": 1.5,  "out_sec": 12.5, "shot": "3.2 Unmounting Monitor Arm"},
            {"id": "C0149", "in_sec": 50.0, "out_sec": 67.0, "shot": "3.2 Unscrewing VESA Mount"},
            {"id": "C0151", "in_sec": 2.5,  "out_sec": 10.5, "shot": "3.1 Empty Desk w/ Boxes"},
            {"id": "C0155", "in_sec": 7.5,  "out_sec": 14.5, "shot": "3.4 Goodbye / Carrying Box Out"},
        ],
    },
    {
        "chapter_num": 4,
        "title": "CHƯƠNG 4: CHUYỂN VÀO",
        "subtitle": "MOVING IN",
        "transition_duration": 2.5,
        "clips": [
            {"id": "C0158", "in_sec": 1.0,  "out_sec": 11.5, "shot": "4.2 Mounting Mijia Light"},
            {"id": "C0159", "in_sec": 1.5,  "out_sec": 7.2,  "shot": "4.2 Turning On Mijia Light"},
            {"id": "C0163", "in_sec": 3.0,  "out_sec": 20.5, "shot": "4.3 Full Circle at New Desk"},
        ],
    },
]


def create_chapter_transition_card(title, subtitle, chapter_num, duration_sec=2.5, width=3840, height=2160, hlg_mode=False):
    """
    Create a minimalist cinematic Chapter Transition title card on pure black background.
    This is the ONLY transition effect permitted by the user.
    """
    cards_dir = os.path.join(CACHE_DIR, "chapter_cards")
    os.makedirs(cards_dir, exist_ok=True)

    suffix = "_hlg" if hlg_mode else ""
    png_path = os.path.join(cards_dir, f"chapter_{chapter_num}_{width}x{height}{suffix}.png")
    mp4_path = os.path.join(cards_dir, f"chapter_{chapter_num}_{width}x{height}{suffix}.mp4")

    # Render typography PNG with Pillow
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path_light = r"C:\Windows\Fonts\segoeuil.ttf"
    font_path_reg = r"C:\Windows\Fonts\segoeui.ttf"
    scale = width / 3840.0

    title_size = max(24, int(92 * scale))
    sub_size = max(14, int(34 * scale))
    try:
        title_font = ImageFont.truetype(font_path_light, title_size)
        sub_font = ImageFont.truetype(font_path_reg, sub_size)
    except Exception:
        title_font = ImageFont.load_default()
        sub_font = ImageFont.load_default()

    # In HLG, diffuse white sits around ~75% signal (~190/255)
    title_fill = (192, 189, 184) if hlg_mode else (242, 239, 233)
    sub_fill = (130, 125, 118) if hlg_mode else (155, 148, 138)

    # Center main Vietnamese chapter title
    bbox = draw.textbbox((0, 0), title, font=title_font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    tx = (width - tw) // 2
    ty = (height - th) // 2 - int(24 * scale)
    draw.text((tx, ty), title, font=title_font, fill=title_fill)

    # Subtle spaced subtitle underneath
    spaced_sub = "  ".join(list(subtitle.upper()))
    sbbox = draw.textbbox((0, 0), spaced_sub, font=sub_font)
    sw = sbbox[2] - sbbox[0]
    sx = (width - sw) // 2
    sy = ty + th + int(42 * scale)
    draw.text((sx, sy), spaced_sub, font=sub_font, fill=sub_fill)

    img.save(png_path)

    # Encode as 25fps H.264 video with clean fade-in/out on the card + silent 48kHz stereo AAC
    fade_d = 0.45
    fade_out_start = max(0.5, duration_sec - fade_d)
    if hlg_mode:
        vf = f"fps=25,fade=t=in:st=0:d={fade_d},fade=t=out:st={fade_out_start:.2f}:d={fade_d}"
    else:
        vf = (
            f"fps=25,fade=t=in:st=0:d={fade_d},fade=t=out:st={fade_out_start:.2f}:d={fade_d},"
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
            "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
        )

    color_args = (
        ["-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc", "-color_range", "tv"]
        if hlg_mode
        else ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
    )

    cmd = [
        FFMPEG_EXE, "-y",
        "-loop", "1",
        "-t", f"{duration_sec:.2f}",
        "-i", png_path,
        "-f", "lavfi",
        "-t", f"{duration_sec:.2f}",
        "-i", f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_CONFIG['sample_rate']}",
        "-vf", vf,
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        *color_args,
        "-c:a", "aac",
        "-b:a", "320k",
        "-ar", str(AUDIO_CONFIG["sample_rate"]),
        "-ac", "2",
        "-shortest",
        mp4_path,
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return mp4_path


def generate_fcp7_xml(sequence_items, total_frames, fps, output_path):
    """Generate clean FCP 7 XML natively compatible with DaVinci Resolve & Premiere Pro"""
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="5">
  <sequence>
    <name>Chuyen_Nha_Cinematic_Vlog_4K</name>
    <duration>{total_frames}</duration>
    <rate>
      <timebase>{int(fps)}</timebase>
      <ntsc>FALSE</ntsc>
    </rate>
    <media>
      <video>
        <format>
          <samplecharacteristics>
            <width>{VIDEO_CONFIG['target_width']}</width>
            <height>{VIDEO_CONFIG['target_height']}</height>
            <pixelaspectratio>square</pixelaspectratio>
            <rate>
              <timebase>{int(fps)}</timebase>
            </rate>
          </samplecharacteristics>
        </format>
        <track>
"""
    curr_frame = 0
    for idx, c in enumerate(sequence_items):
        in_f = int(round(c["in_sec"] * fps))
        out_f = int(round(c["out_sec"] * fps))
        dur_f = max(1, out_f - in_f)
        start_f = curr_frame
        end_f = curr_frame + dur_f
        curr_frame = end_f

        path_url = "file://localhost/" + c["path"].replace("\\", "/").lstrip("/")
        xml_content += f"""          <clipitem id="clipitem-{idx+1}">
            <name>{c['name']}</name>
            <duration>{dur_f}</duration>
            <rate>
              <timebase>{int(fps)}</timebase>
            </rate>
            <start>{start_f}</start>
            <end>{end_f}</end>
            <in>{in_f}</in>
            <out>{out_f}</out>
            <file id="file-{idx+1}">
              <name>{c['name']}</name>
              <pathurl>{path_url}</pathurl>
              <rate>
                <timebase>{int(fps)}</timebase>
              </rate>
              <media>
                <video>
                  <samplecharacteristics>
                    <width>{VIDEO_CONFIG['target_width']}</width>
                    <height>{VIDEO_CONFIG['target_height']}</height>
                  </samplecharacteristics>
                </video>
              </media>
            </file>
          </clipitem>
"""
    xml_content += """        </track>
      </video>
    </media>
  </sequence>
</xmeml>
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_content)
    return output_path


def build_scripted_timeline(source_dir=r"D:\SOURCE FINAL", preview_mode=False):
    """
    Build the exact 31-clip, 4-chapter timeline according to the script.
    """
    fps = VIDEO_CONFIG["target_fps"]
    card_w = 1920 if preview_mode else VIDEO_CONFIG["target_width"]
    card_h = 1080 if preview_mode else VIDEO_CONFIG["target_height"]

    timeline = otio.schema.Timeline(name="Chuyen_Nha_Cinematic_Vlog")
    v1_track = otio.schema.Track(name="V1_MAIN_STORY", kind=otio.schema.TrackKind.Video)
    a1_track = otio.schema.Track(name="A1_MAIN_AUDIO", kind=otio.schema.TrackKind.Audio)
    timeline.tracks.extend([v1_track, a1_track])

    sequence_items = []
    total_dur_sec = 0.0

    print(f"[Scripted Timeline] Building 4-Chapter timeline from: {source_dir}")

    for ch in SCRIPTED_CHAPTERS:
        ch_num = ch["chapter_num"]
        ch_title = ch["title"]
        ch_sub = ch["subtitle"]
        t_dur = ch["transition_duration"]

        print(f"\n  === {ch_title} ({ch_sub}) ===")
        card_mp4 = create_chapter_transition_card(
            ch_title, ch_sub, ch_num, duration_sec=t_dur, width=card_w, height=card_h
        )
        print(f"  -> [Chapter Transition] {ch_title} ({t_dur:.1f}s)")

        # Add Chapter Transition Card to OTIO & Sequence
        card_ref = otio.schema.ExternalReference(
            target_url=card_mp4,
            available_range=otio.opentime.TimeRange(
                start_time=otio.opentime.RationalTime(0, fps),
                duration=otio.opentime.RationalTime(int(round(t_dur * fps)), fps),
            ),
        )
        card_range = otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(0, fps),
            duration=otio.opentime.RationalTime(int(round(t_dur * fps)), fps),
        )
        v1_track.append(otio.schema.Clip(name=f"CHAPTER_{ch_num}_TRANSITION", media_reference=card_ref, source_range=card_range))
        a1_track.append(otio.schema.Clip(name=f"CHAPTER_{ch_num}_SILENCE", media_reference=card_ref, source_range=card_range))

        sequence_items.append({
            "type": "chapter_transition",
            "name": f"CHAPTER_{ch_num}_{ch_title}",
            "path": card_mp4,
            "in_sec": 0.0,
            "out_sec": t_dur,
            "role": f"chapter_{ch_num}_transition",
            "chapter": ch_num,
        })
        total_dur_sec += t_dur

        for item in ch["clips"]:
            cid = item["id"]
            mp4_path = os.path.join(source_dir, f"{cid}.MP4")
            if not os.path.exists(mp4_path):
                mp4_path_lower = os.path.join(source_dir, f"{cid}.mp4")
                if os.path.exists(mp4_path_lower):
                    mp4_path = mp4_path_lower
                else:
                    raise FileNotFoundError(f"Missing required clip in {source_dir}: {cid}.MP4")

            stream_meta = probe_video_stream(mp4_path)
            raw_dur = stream_meta["duration"]
            in_sec = max(0.0, float(item["in_sec"]))
            out_sec = min(raw_dur, float(item["out_sec"])) if raw_dur > 0 else float(item["out_sec"])
            if out_sec <= in_sec:
                in_sec = 0.0
                out_sec = raw_dur

            seg_dur = out_sec - in_sec
            media_ref = otio.schema.ExternalReference(
                target_url=mp4_path,
                available_range=otio.opentime.TimeRange(
                    start_time=otio.opentime.RationalTime(0, fps),
                    duration=otio.opentime.RationalTime(int(round(raw_dur * fps)), fps),
                ),
            )
            src_range = otio.opentime.TimeRange(
                start_time=otio.opentime.RationalTime(int(round(in_sec * fps)), fps),
                duration=otio.opentime.RationalTime(int(round(seg_dur * fps)), fps),
            )
            v1_track.append(otio.schema.Clip(name=f"{cid}.MP4", media_reference=media_ref, source_range=src_range))
            a1_track.append(otio.schema.Clip(name=f"{cid}.MP4_AUDIO", media_reference=media_ref, source_range=src_range))

            sequence_items.append({
                "type": "clip",
                "name": f"{cid}.MP4",
                "path": mp4_path,
                "in_sec": round(in_sec, 2),
                "out_sec": round(out_sec, 2),
                "role": item["shot"],
                "chapter": ch_num,
            })
            total_dur_sec += seg_dur
            print(f"     + {cid}.MP4 [{in_sec:.1f}s -> {out_sec:.1f}s] ({seg_dur:.1f}s) | {item['shot']}")

    # Save OTIO
    otio_path = os.path.join(OUTPUT_DIR, "cinematic_timeline.otio")
    otio.adapters.write_to_file(timeline, otio_path)

    # Save XML for DaVinci Resolve / Premiere Pro
    xml_path = os.path.join(OUTPUT_DIR, "cinematic_timeline.xml")
    total_frames = int(round(total_dur_sec * fps))
    generate_fcp7_xml(sequence_items, total_frames, fps, xml_path)

    # Save Assembly Plan JSON for exporter
    plan_path = os.path.join(CACHE_DIR, "assembly_plan.json")
    with open(plan_path, "w", encoding="utf-8") as f:
        json.dump({
            "project": "Chuyen_Nha_Cinematic_Vlog",
            "source_dir": source_dir,
            "total_duration_sec": round(total_dur_sec, 2),
            "total_items": len(sequence_items),
            "clips": sequence_items,
        }, f, indent=2, ensure_ascii=False)

    print(f"\n[Scripted Timeline] Complete! Total runtime: {total_dur_sec:.1f}s ({total_dur_sec/60:.2f} min)")
    print(f"  OTIO: {otio_path}")
    print(f"  XML : {xml_path}")
    print(f"  Plan: {plan_path}")
    return timeline, otio_path, xml_path


if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else r"D:\SOURCE FINAL"
    preview = "--preview" in sys.argv
    build_scripted_timeline(source_dir=src, preview_mode=preview)
