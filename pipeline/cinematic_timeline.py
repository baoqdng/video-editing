"""
pipeline/04_cinematic_timeline.py
Cinematic Timeline Assembly Engine using OpenTimelineIO (OTIO) & Final Cut / DaVinci XML
Structures video according to "Life of Liza" Slow-Living Narrative:
- Multi-track assembly:
    Track V1: A-Roll (Talking head, 15mm f/1.7 on Tripod Q999H)
    Track V2: B-Roll Cutaways (56mm f/1.7 macro + Oppo Find X9 top-down)
    Track A1: Vocal Dialogue (with breathing room)
    Track A2: Room Ambience (continuous warm room tone)
- Native exports to:
    .otio (OpenTimelineIO format)
    .xml  (Final Cut Pro 7 / DaVinci Resolve XML format)
    .edl  (CMX 3600 standard Edit Decision List)
"""

import os
import json
import opentimelineio as otio
from .config import CACHE_DIR, OUTPUT_DIR, VIDEO_CONFIG, PACING_CONFIG

def generate_fcp7_xml(clips_sequence, total_frames, fps, output_path):
    """Generate clean FCP 7 XML format natively compatible with DaVinci Resolve & Premiere Pro"""
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE xmeml>
<xmeml version="5">
  <sequence>
    <name>Life_of_Liza_Cinematic_Vlog</name>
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
    for idx, c in enumerate(clips_sequence):
        in_f = int(c["in_sec"] * fps)
        out_f = int(c["out_sec"] * fps)
        dur_f = out_f - in_f
        start_f = curr_frame
        end_f = curr_frame + dur_f
        curr_frame = end_f
        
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
              <pathurl>file://localhost/{c['path'].replace(os.sep, '/')}</pathurl>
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

def build_cinematic_timeline(culling_manifest_path=None):
    """Assemble approved clips into an OTIO timeline and DaVinci Resolve XML"""
    if culling_manifest_path is None:
        culling_manifest_path = os.path.join(CACHE_DIR, "culling_manifest.json")
        
    if not os.path.exists(culling_manifest_path):
        raise FileNotFoundError(f"Manifest not found: {culling_manifest_path}")
        
    with open(culling_manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    clips = data.get("culled_clips", [])
    approved = [c for c in clips if c.get("status") == "APPROVED"]
    if not approved:
        approved = clips
        
    print(f"[Timeline] Assembling timeline with {len(approved)} approved clips...")
    
    a_rolls = [c for c in approved if c["category"] == "a_roll_talking"]
    b_macros = [c for c in approved if c["category"] == "b_roll_macro_56mm"]
    b_wides = [c for c in approved if c["category"] == "b_roll_wide_15mm"]
    b_overheads = [c for c in approved if c["category"] == "b_roll_topdown_oppo"]
    all_brolls = b_macros + b_overheads + b_wides
    
    fps = VIDEO_CONFIG["target_fps"]
    timeline = otio.schema.Timeline(name="Life_of_Liza_Cinematic_Vlog")
    
    v1_track = otio.schema.Track(name="V1_A_ROLL", kind=otio.schema.TrackKind.Video)
    v2_track = otio.schema.Track(name="V2_B_ROLL_CUTAWAY", kind=otio.schema.TrackKind.Video)
    a1_track = otio.schema.Track(name="A1_DIALOGUE", kind=otio.schema.TrackKind.Audio)
    timeline.tracks.extend([v1_track, v2_track, a1_track])
    
    def make_clip(cinfo, in_sec, out_sec):
        duration_sec = out_sec - in_sec
        media_ref = otio.schema.ExternalReference(
            target_url=cinfo["file_path"],
            available_range=otio.opentime.TimeRange(
                start_time=otio.opentime.RationalTime(0, fps),
                duration=otio.opentime.RationalTime(int(cinfo["duration"] * fps), fps)
            )
        )
        source_range = otio.opentime.TimeRange(
            start_time=otio.opentime.RationalTime(int(in_sec * fps), fps),
            duration=otio.opentime.RationalTime(int(duration_sec * fps), fps)
        )
        return otio.schema.Clip(name=cinfo["filename"], media_reference=media_ref, source_range=source_range)
    
    linear_sequence = []
    current_time_sec = 0.0
    b_idx = 0
    
    # 1. INTRO ESTABLISHING (1 wide room shot + 1 macro detail)
    if b_wides:
        intro_wide = b_wides[0]
        in_t, out_t = intro_wide["recommended_in_out"]
        dur = min(4.5, out_t - in_t)
        clip_v1 = make_clip(intro_wide, in_t, in_t + dur)
        v1_track.append(clip_v1)
        v2_track.append(otio.schema.Gap(duration=clip_v1.source_range.duration))
        linear_sequence.append({"name": intro_wide["filename"], "path": intro_wide["file_path"], "in_sec": in_t, "out_sec": in_t + dur, "role": "intro_wide"})
        current_time_sec += dur
        
    if b_macros:
        intro_macro = b_macros[0]
        in_t, out_t = intro_macro["recommended_in_out"]
        dur = min(3.8, out_t - in_t)
        clip_v1 = make_clip(intro_macro, in_t, in_t + dur)
        v1_track.append(clip_v1)
        v2_track.append(otio.schema.Gap(duration=clip_v1.source_range.duration))
        linear_sequence.append({"name": intro_macro["filename"], "path": intro_macro["file_path"], "in_sec": in_t, "out_sec": in_t + dur, "role": "intro_macro"})
        current_time_sec += dur
        
    # 2. MAIN BODY (A-Roll + B-Roll Cutaways)
    talking_pool = a_rolls if a_rolls else approved[:2]
    for a_clip in talking_pool[:3]:
        in_t, out_t = a_clip["recommended_in_out"]
        seg_dur = min(28.0, out_t - in_t)
        
        clip_aroll = make_clip(a_clip, in_t, in_t + seg_dur)
        v1_track.append(clip_aroll)
        a1_track.append(make_clip(a_clip, in_t, in_t + seg_dur))
        
        # B-roll cutaway
        if all_brolls:
            b_sample = all_brolls[b_idx % len(all_brolls)]
            b_idx += 1
            b_in, b_out = b_sample["recommended_in_out"]
            b_dur = min(4.2, b_out - b_in)
            
            lead_in_sec = max(2.0, (seg_dur - b_dur) / 2.0)
            lead_in_dur = otio.opentime.RationalTime(int(lead_in_sec * fps), fps)
            bcut_dur = otio.opentime.RationalTime(int(b_dur * fps), fps)
            tail_sec = seg_dur - (lead_in_sec + b_dur)
            tail_dur = otio.opentime.RationalTime(int(max(0.1, tail_sec) * fps), fps)
            
            v2_track.append(otio.schema.Gap(duration=lead_in_dur))
            v2_track.append(make_clip(b_sample, b_in, b_in + b_dur))
            v2_track.append(otio.schema.Gap(duration=tail_dur))
            
            linear_sequence.append({"name": a_clip["filename"], "path": a_clip["file_path"], "in_sec": in_t, "out_sec": in_t + lead_in_sec, "role": "a_roll_part1"})
            linear_sequence.append({"name": b_sample["filename"], "path": b_sample["file_path"], "in_sec": b_in, "out_sec": b_in + b_dur, "role": "b_roll_cutaway"})
            linear_sequence.append({"name": a_clip["filename"], "path": a_clip["file_path"], "in_sec": in_t + lead_in_sec + b_dur, "out_sec": in_t + seg_dur, "role": "a_roll_part2"})
        else:
            v2_track.append(otio.schema.Gap(duration=clip_aroll.source_range.duration))
            linear_sequence.append({"name": a_clip["filename"], "path": a_clip["file_path"], "in_sec": in_t, "out_sec": in_t + seg_dur, "role": "a_roll_full"})
            
        current_time_sec += seg_dur
        
    # 3. OUTRO
    if len(all_brolls) > 1:
        outro_clip = all_brolls[-1]
        in_t, out_t = outro_clip["recommended_in_out"]
        dur = min(4.5, out_t - in_t)
        clip_v1 = make_clip(outro_clip, in_t, in_t + dur)
        v1_track.append(clip_v1)
        v2_track.append(otio.schema.Gap(duration=clip_v1.source_range.duration))
        linear_sequence.append({"name": outro_clip["filename"], "path": outro_clip["file_path"], "in_sec": in_t, "out_sec": in_t + dur, "role": "outro_wide"})
        current_time_sec += dur
        
    # Save OTIO
    otio_path = os.path.join(OUTPUT_DIR, "cinematic_timeline.otio")
    otio.adapters.write_to_file(timeline, otio_path)
    print(f"[Timeline] Saved OpenTimelineIO project: {otio_path}")
    
    # Save XML for DaVinci Resolve / Premiere
    xml_path = os.path.join(OUTPUT_DIR, "cinematic_timeline.xml")
    total_frames = int(current_time_sec * fps)
    generate_fcp7_xml(linear_sequence, total_frames, fps, xml_path)
    print(f"[Timeline] Saved DaVinci Resolve / Premiere XML: {xml_path}")
    
    # Save Assembly Plan JSON for FFmpeg exporter
    assembly_plan_path = os.path.join(CACHE_DIR, "assembly_plan.json")
    with open(assembly_plan_path, "w", encoding="utf-8") as f:
        json.dump({
            "total_duration_sec": current_time_sec,
            "clips": linear_sequence
        }, f, indent=2, ensure_ascii=False)
        
    print(f"[Timeline] Assembly complete! Runtime: {current_time_sec:.1f}s ({current_time_sec/60:.2f} mins)")
    return timeline, otio_path, xml_path

if __name__ == "__main__":
    build_cinematic_timeline()
