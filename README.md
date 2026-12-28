# ANTIGRAVITY CINEMATIC VIDEO EDITING PIPELINE
> **Phong cách:** Cinematic Self-Filming Vlog (*Chuyển Nhà* — nhịp sống chậm, ASMR Foley thật, màu Sony HLG2 điện ảnh tiết chế chuẩn Rec.709)  
> **Định dạng xuất:** 4K UHD (`3840x2160`) | Tỷ lệ `16:9` | `25fps` (`1/50s`) | `yuv420p (bt709, tv)`  
> **Thư mục dự án:** `D:\video_editing`

---

## 1. Cấu Trúc Dự Án Sau Tối Ưu

```text
D:\video_editing\
├── create_sony_hlg2_lut.py            # Script sinh LUT 3D (.cube 33x33x33) Sony HLG2 -> Rec.709
├── run_antigravity_pipeline.py        # CLI tổng hợp (mặc định --mode custom)
├── .gitignore
├── pipeline\
│   ├── config.py                      # Cấu hình chung (4K 25fps Rec.709, 48kHz audio, gear)
│   ├── custom_sheet_timeline.py       # Pipeline chính 2 nguồn (38 cảnh / 4 chương, auto-clean cache)
│   ├── unified_cinematic_grade.py     # Engine chỉnh màu v3 (khóa WB theo chương, giải EV đồng bộ)
│   ├── sfx_audio_engine.py            # Mix thoại, chuột/phím, bút chì, gate quạt, Zalo, khóa cửa
│   ├── music_composer.py              # Soạn nhạc nền felt-piano theo mood từng cảnh + auto-ducking
│   ├── scripted_timeline.py           # Card chuyển chương Rec.709 & xuất FCP7 XML
│   ├── multicam_ingest.py             # Đọc stream metadata (Sony/Oppo)
│   ├── aesthetic_culling.py           # Module legacy chấm điểm độ nét / thẩm mỹ (--mode auto)
│   ├── asmr_sound_designer.py         # Module legacy audio (--mode scripted/auto)
│   ├── cinematic_timeline.py          # Module legacy OTIO/XML (--mode auto)
│   ├── hlg_color_engine.py            # Module legacy LUT (--mode scripted/auto)
│   └── video_exporter.py              # Module legacy exporter (--mode scripted/auto)
├── luts\
│   ├── sony_hlg2_cool_cinematic.cube      # 3D LUT chuẩn Sony HLG2 [BT.2020] -> Rec.709
│   ├── sony_hlg2_709_cool_cinematic.cube  # 3D LUT chuẩn Sony HLG2 [709] -> Rec.709
│   └── life_of_liza_hlg_to_rec709.cube    # 3D LUT mặc định cho legacy mode
├── output\
│   ├── chuyen_nha_final_4k.mp4        # Video master 4K Rec.709 hoàn chỉnh (3m04s)
│   └── cinematic_timeline.xml         # Timeline FCP7 XML import DaVinci Resolve / Premiere
└── cache\
    ├── sony_hlg2_lut_before_after.jpg # Ảnh đối chiếu Before/After từ frame gốc HLG2
    └── verify_c0081_bt709.jpg         # Ảnh nghiệm thu khung hình Rec.709 sau sửa metadata
```

*(Thư mục cũng lưu sẵn 6 AI skill repos: `PySceneDetect`, `auto-editor`, `OpenTimelineIO`, `Image-Adaptive-3DLUT`, `aesthetic-predictor`, `DeepFilterNet`.)*

---

## 2. Lệnh Chạy Nhanh (PowerShell)

```powershell
# Xuất lại bộ LUT 3D (.cube 33x33x33) Sony HLG2 -> Rec.709 + ảnh Before/After
python create_sony_hlg2_lut.py

# Render bản preview 1080p nhanh (tự dọn chunk tạm sau khi xong)
python run_antigravity_pipeline.py --preview

# Render bản master 4K 16:9 25fps Rec.709 hoàn chỉnh
python run_antigravity_pipeline.py
```
