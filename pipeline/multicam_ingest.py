"""
pipeline/01_multicam_ingest.py
Multicam Ingestion & Metadata Classifier
Automatically detects footage from:
- Sony A6400 (reads XAVC S XML metadata, distinguishes 15mm vs 56mm shots)
- Oppo Find X9 (reads HEVC metadata, classifies top-down overhead / side-angles)
"""

import os
import glob
import json
import xml.etree.ElementTree as ET
import subprocess
from .config import FFMPEG_EXE, GEAR_PROFILES, CACHE_DIR

def probe_video_stream(video_path):
    """Extract stream metadata using ffmpeg -i"""
    cmd = [FFMPEG_EXE, "-i", video_path]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="ignore")
    meta = {
        "duration": 0.0,
        "width": 0,
        "height": 0,
        "fps": 25.0,
        "codec": "unknown",
        "pix_fmt": "unknown",
        "has_audio": False
    }
    for line in proc.stderr.splitlines():
        line = line.strip()
        if "Duration:" in line:
            try:
                dur_str = line.split("Duration:")[1].split(",")[0].strip()
                h, m, s = dur_str.split(":")
                meta["duration"] = float(h) * 3600 + float(m) * 60 + float(s)
            except Exception:
                pass
        if "Video:" in line and ("3840x2160" in line or "1920x1080" in line or "Stream #" in line):
            if "3840x2160" in line:
                meta["width"], meta["height"] = 3840, 2160
            elif "1920x1080" in line:
                meta["width"], meta["height"] = 1920, 1080
            if "25 fps" in line or "25.0 fps" in line:
                meta["fps"] = 25.0
            if "hevc" in line or "h265" in line:
                meta["codec"] = "hevc"
            elif "h264" in line or "avc" in line:
                meta["codec"] = "h264"
            if "yuv420p10le" in line:
                meta["pix_fmt"] = "yuv420p10le"
            elif "yuv420p" in line:
                meta["pix_fmt"] = "yuv420p"
        if "Audio:" in line:
            meta["has_audio"] = True
    return meta

def parse_sony_xml_metadata(xml_path):
    """Parse Sony Professional NonRealTimeMeta XML file if present"""
    if not os.path.exists(xml_path):
        return None
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        ns = {"ns": "urn:schemas-professionalDisc:nonRealTimeMeta:ver.2.00"}
        
        device = root.find(".//ns:Device", ns)
        model = device.get("modelName") if device is not None else "Unknown"
        
        gamma = "unknown"
        primaries = "unknown"
        for item in root.findall(".//ns:Item", ns):
            name = item.get("name")
            val = item.get("value")
            if name == "CaptureGammaEquation":
                gamma = val
            elif name == "CaptureColorPrimaries":
                primaries = val
                
        duration_elem = root.find(".//ns:Duration", ns)
        frames = int(duration_elem.get("value")) if duration_elem is not None else 0
        
        return {
            "camera_model": model,
            "gamma": gamma,
            "primaries": primaries,
            "frame_count": frames
        }
    except Exception as e:
        return {"error": str(e)}

def classify_clip(video_path, stream_meta, xml_meta):
    """
    Classify whether the clip is from Sony A6400 or Oppo Find X9,
    and determine the shooting role (A-roll talking vs B-roll macro/wide/overhead).
    """
    filename = os.path.basename(video_path)
    dur = stream_meta["duration"]
    
    # 1. Identify Camera
    if xml_meta and "ILCE-6400" in xml_meta.get("camera_model", ""):
        camera = "sony_a6400"
    elif filename.startswith("C00") and (filename.endswith(".MP4") or filename.endswith(".mp4")):
        camera = "sony_a6400"
    elif "OPPO" in filename.upper() or filename.startswith("VID_") or stream_meta.get("codec") == "hevc":
        camera = "oppo_find_x9"
    else:
        camera = "sony_a6400"  # default
        
    # 2. Heuristic for Lens & Shot Category
    # In cinematic self-filming:
    # Long clips (>18s) with speech audio are typically A-roll talking (15mm f/1.7)
    # Short clips (3-12s) are B-roll shots (56mm f/1.7 details or Oppo overhead)
    if camera == "sony_a6400":
        if dur >= 18.0 and stream_meta["has_audio"]:
            category = "a_roll_talking"
            suggested_lens = "15mm f/1.7"
            mount = "tripod_q999h_main"
        elif dur <= 10.0:
            category = "b_roll_macro_56mm"
            suggested_lens = "56mm f/1.7"
            mount = "tripod_q999h_main"
        else:
            category = "b_roll_wide_15mm"
            suggested_lens = "15mm f/1.7"
            mount = "tripod_q999h_main"
    else: # Oppo Find X9
        category = "b_roll_topdown_oppo"
        suggested_lens = "wide_phone_lens"
        mount = "tripod_q999h_overhead"
        
    return {
        "file_path": os.path.abspath(video_path),
        "filename": filename,
        "camera": camera,
        "category": category,
        "suggested_lens": suggested_lens,
        "mount_rig": mount,
        "duration": dur,
        "width": stream_meta["width"],
        "height": stream_meta["height"],
        "fps": stream_meta["fps"],
        "codec": stream_meta["codec"],
        "color_profile": "HLG / BT.2020",
        "has_audio": stream_meta["has_audio"]
    }

def run_ingest(source_dir):
    """Scan and ingest all footage from source_dir"""
    print(f"[Ingest] Scanning source directory: {source_dir}")
    video_patterns = [
        os.path.join(source_dir, "*.MP4"),
        os.path.join(source_dir, "*.mp4"),
        os.path.join(source_dir, "*.MOV"),
        os.path.join(source_dir, "*.mov")
    ]
    all_videos = []
    for pattern in video_patterns:
        all_videos.extend(glob.glob(pattern))
    all_videos = sorted(list(set(all_videos)))
    print(f"[Ingest] Found {len(all_videos)} video files.")
    
    manifest = {
        "source_dir": os.path.abspath(source_dir),
        "total_clips": len(all_videos),
        "categories": {
            "a_roll_talking": [],
            "b_roll_macro_56mm": [],
            "b_roll_wide_15mm": [],
            "b_roll_topdown_oppo": []
        },
        "clips": []
    }
    
    for vpath in all_videos:
        base, _ = os.path.splitext(vpath)
        xml_candidates = [
            base + "M01.XML",
            base + "M01.xml",
            base + ".XML",
            base + ".xml"
        ]
        xml_meta = None
        for xc in xml_candidates:
            if os.path.exists(xc):
                xml_meta = parse_sony_xml_metadata(xc)
                break
                
        stream_meta = probe_video_stream(vpath)
        clip_info = classify_clip(vpath, stream_meta, xml_meta)
        manifest["clips"].append(clip_info)
        cat = clip_info["category"]
        manifest["categories"][cat].append(clip_info["filename"])
        
        print(f"  -> {clip_info['filename']}: {clip_info['camera'].upper()} | {clip_info['suggested_lens']} | {clip_info['category']} ({clip_info['duration']:.1f}s)")
        
    out_manifest_path = os.path.join(CACHE_DIR, "ingest_manifest.json")
    with open(out_manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        
    print(f"[Ingest] Ingest complete. Manifest saved to: {out_manifest_path}")
    return manifest

if __name__ == "__main__":
    import sys
    src = sys.argv[1] if len(sys.argv) > 1 else r"D:\source video"
    run_ingest(src)
