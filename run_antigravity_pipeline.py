"""
run_antigravity_pipeline.py
================================================================================
ANTIGRAVITY CINEMATIC VIDEO EDITING PIPELINE
Designed for:
  - Camera 1: Sony A6400 (15mm f/1.7 Wide & 56mm f/1.7 Macro Bokeh)
  - Camera 2: Oppo Find X9 (Tripod Q999H Overhead 90deg, Magic Arm, Octopus Tripod)
  - Color Profile: HLG2 (PP9/PP10 BT.2020) -> Rec.709 Organic Film Look
  - Style: "Life of Liza" Slow-Living Cinematic Vlog
  - Output: 4K 16:9 @ 25fps (3840x2160, 1/50s shutter standard)
================================================================================
"""

import os
import sys
import argparse
import time
import json

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from pipeline.config import BASE_DIR, OUTPUT_DIR, LUTS_DIR, CACHE_DIR
from pipeline.multicam_ingest import run_ingest
from pipeline.aesthetic_culling import cull_and_rank_clips
from pipeline.hlg_color_engine import generate_3d_lut
from pipeline.cinematic_timeline import build_cinematic_timeline
from pipeline.scripted_timeline import build_scripted_timeline
from pipeline.custom_sheet_timeline import render_custom_master
from pipeline.asmr_sound_designer import run_audio_mastering
from pipeline.video_exporter import render_timeline_sequence
from create_sony_hlg2_lut import generate_cube_file, OUTPUT_CUBE_PATH, OUTPUT_CUBE_709_PATH


def print_banner():
    banner = r"""
================================================================================
       ___    _   _____________  __________  ___ _    ___________  __
      /   |  / | / /_  __/  _/ |/ / ____/ / / / | |  / / ____/   |/ /
     / /| | /  |/ / / /  / / |   / /_  / / / /| | | / / __/ / /| / / 
    / ___ |/ /|  / / / _/ /  /   / __/ / /_/ / | | |/ / /___/ ___ / /___
   /_/  |_/_/ |_/ /_/ /___/ /_/|/_/    \____/  |___/_/_____/_/  |_/_____/
               CINEMATIC SELF-FILMING WORKFLOW (Life of Liza)
================================================================================
 [Gear Setup]
   * Cam A: Sony A6400 (15mm f/1.7 Wide Vlog + 56mm f/1.7 Macro Detail)
   * Cam B: Oppo Find X9 (Tripod Q999H Overhead + Magic Arm + Octopus)
   * Specs: 4K 25fps | 1/50s Shutter | HLG / BT.2020 Input -> 4K 16:9 Rec.709
================================================================================
"""
    print(banner)


def main():
    parser = argparse.ArgumentParser(description="Antigravity Cinematic Video Editing Pipeline")
    parser.add_argument("--source", type=str, default=r"D:\SOURCE FINAL", help="Source folder containing raw HLG video files")
    parser.add_argument("--mode", type=str, default="custom", choices=["custom", "scripted", "auto"], help="Pipeline mode: custom (final 2-source production), scripted, or auto")
    parser.add_argument("--step", type=str, default="all", choices=["all", "ingest", "cull", "color", "timeline", "audio", "export"], help="Pipeline stage to execute")
    parser.add_argument("--preview", action="store_true", help="Render fast 1080p preview instead of full 4K")
    parser.add_argument("--keep-cache", action="store_true", help="Retain intermediate chunks and scratch LUTs in cache/")
    parser.add_argument("--lut-only", action="store_true", help="Generate Sony HLG2 Rec.709 3D LUTs (.cube) only")
    parser.add_argument("--no-color", action="store_true", help="Skip 3D LUT color grading (preserve raw HLG color)")
    args = parser.parse_args()

    print_banner()
    t0 = time.time()

    if args.lut_only:
        print("[Step] Generating Sony HLG2 -> Rec.709 Cool Cinematic 3D LUTs...")
        generate_cube_file(OUTPUT_CUBE_PATH, color_mode="BT.2020")
        generate_cube_file(OUTPUT_CUBE_709_PATH, color_mode="709")
        print(f"\n[DONE] 3D LUTs ready:\n  {OUTPUT_CUBE_PATH}\n  {OUTPUT_CUBE_709_PATH}")
        return

    if args.mode == "custom":
        print("\n--- FINAL 2-SOURCE PRODUCTION PIPELINE (CUSTOM SHEET + V3 COLOR + AUDIO) ---")
        output_file = render_custom_master(preview_mode=args.preview, keep_cache=args.keep_cache)
        print(f"\n[SUCCESS] Render finished in {time.time() - t0:.1f}s!\nExported: {output_file}")
        return

    if args.mode == "scripted":
        if args.step in ["all", "color"] and not args.no_color:
            print("\n--- STEP 1: HLG TO REC.709 'LIFE OF LIZA' COLOR GRADING ---")
            generate_3d_lut()

        if args.step in ["all", "timeline"]:
            print("\n--- STEP 2: SCRIPTED 4-CHAPTER TIMELINE & CHAPTER TRANSITIONS ---")
            build_scripted_timeline(source_dir=args.source, preview_mode=args.preview)

        if args.step in ["all", "audio"]:
            print("\n--- STEP 3: ASMR & VOCAL PROXIMITY AUDIO MASTERING ---")
            run_audio_mastering()

        if args.step in ["all", "export"]:
            print("\n--- STEP 4: 4K 16:9 25FPS MASTER VIDEO EXPORT ---")
            output_file = render_timeline_sequence(preview_mode=args.preview, skip_color_grade=args.no_color)
            if output_file:
                print(f"\n[SUCCESS] Render finished in {time.time() - t0:.1f}s!\nExported: {output_file}")
    else:
        if args.step in ["all", "ingest"]:
            print("\n--- STEP 1: MULTICAM INGESTION & METADATA DETECTION ---")
            manifest = run_ingest(args.source)
        else:
            manifest_path = os.path.join(CACHE_DIR, "ingest_manifest.json")
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)

        if args.step in ["all", "cull"]:
            print("\n--- STEP 2: AESTHETIC SCORING & FOCUS CULLING ---")
            cull_and_rank_clips(manifest)

        if args.step in ["all", "color"] and not args.no_color:
            print("\n--- STEP 3: HLG TO REC.709 'LIFE OF LIZA' COLOR GRADING ---")
            generate_3d_lut()

        if args.step in ["all", "timeline"]:
            print("\n--- STEP 4: CINEMATIC TIMELINE ASSEMBLY (OTIO & XML) ---")
            build_cinematic_timeline()

        if args.step in ["all", "audio"]:
            print("\n--- STEP 5: ASMR & VOCAL PROXIMITY AUDIO MASTERING ---")
            run_audio_mastering()

        if args.step in ["all", "export"]:
            print("\n--- STEP 6: 4K 16:9 25FPS MASTER VIDEO EXPORT ---")
            output_file = render_timeline_sequence(preview_mode=args.preview, max_clips=4 if args.preview else None, skip_color_grade=args.no_color)
            if output_file:
                print(f"\n[SUCCESS] Render finished in {time.time() - t0:.1f}s!\nExported: {output_file}")

    print("\n" + "=" * 80)
    print(f" PIPELINE COMPLETED IN {time.time() - t0:.2f} SECONDS")
    print(f" Outputs created in: {OUTPUT_DIR}")
    print("   1. cinematic_timeline.xml   -> Open directly in DaVinci Resolve or Premiere")
    print("   2. cinematic_timeline.otio  -> OpenTimelineIO Interchange File")
    print("   3. life_of_liza_hlg_to_rec709.cube -> 3D LUT for DaVinci Resolve Color Grade")
    print("=" * 80)


if __name__ == "__main__":
    main()
