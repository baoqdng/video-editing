"""
create_sony_hlg2_lut.py
================================================================================
Sony HLG2 [BT.2020 / 709] -> Rec.709 SDR Cool Cinematic 3D LUT Generator (33x33x33)

Technical Pipeline Order:
  1. Decode HLG (ITU-R BT.2100 inverse OETF) to linear light
     + Measure & correct White Balance (WB_TEMPERATURE, WB_TINT) in linear space
     + Apply Exposure (EXPOSURE_EV) in linear space
  2. Convert Gamut BT.2020 -> Rec.709 (skipped automatically if COLOR_MODE == "709")
  3. Soft-knee highlight roll-off tone mapping (preserves 18% gray & skin brightness)
  4. Encode Gamma 2.4 (ITU-R BT.1886), THEN apply the Cool Cinematic Look:
       - Subtle teal/blue shadow tint + slightly lifted blacks
       - Slightly cool midtones, near-neutral highlights (NO green/cyan tint)
       - Moderate contrast, ~15% muted saturation, muted greens shifted toward teal
       - Targeted desaturation & luminance pull on yellow/orange walls, lamps, highlights
       - Skin-tone preservation (natural warmth, neither grey/pale nor pink/red)
================================================================================
"""

import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw
import imageio_ffmpeg

# ==============================================================================
# 1. CÁC THÔNG SỐ DỄ CHỈNH SỬA (CONFIGURABLE PARAMETERS)
# ==============================================================================
COLOR_MODE = "BT.2020"         # Chọn "BT.2020" hoặc "709" (khớp Color Mode trên Sony a6400)
LUT_SIZE = 33                  # Chuẩn 33x33x33 (.cube)

# --- Phần sửa White Balance riêng (đặt = 0.0 nếu clip gốc đã chuẩn WB không ám vàng) ---
WB_TEMPERATURE = -0.24         # Âm = khử ám vàng/ấm về trung tính lạnh (-1.0 .. +1.0)
WB_TINT = -0.04                # Âm nhẹ = giữ đủ Green, tránh da bị ngả hồng/tím (-1.0 .. +1.0)

# --- Thông số phơi sáng & Tone Mapping (Linear) ---
EXPOSURE_EV = 0.00             # Bù sáng (EV), giữ chuẩn 18% gray (~0.42 HLG -> 0.18 linear)
HIGHLIGHT_ROLLOFF = 0.68       # Độ mềm vùng sáng (càng nhỏ nén highlight càng sớm)

# --- Thông số Look (áp dụng SAU khi mã hóa Gamma 2.4) ---
LOOK_INTENSITY = 1.00          # Cường độ Look (0.0 = Rec.709 thuần, 1.0 = Full Look)
CONTRAST = 1.10                # Độ tương phản vừa phải (1.0 = trung tính)
SATURATION = 0.86              # Giảm ~14% độ bão hòa tổng thể (0.80 - 0.90)
BLACK_LIFT = 0.016             # Nâng nhẹ điểm đen (~4 / 255, không bết, không mờ đục)

SHADOW_TEAL_TINT = 0.026       # Độ ngả xanh teal/blue ở vùng tối (Shadow)
MIDTONE_COOL = 0.015           # Độ lạnh nhẹ ở vùng trung tính (Midtone)
GREEN_TO_TEAL = 0.32           # Kéo xanh lá trầm và lệch nhẹ về teal
YELLOW_WALL_DESAT = 0.44       # Giảm độ bão hòa vàng/cam ở tường, đèn, highlight
YELLOW_WALL_LUM = -0.060       # Giảm nhẹ độ sáng vùng vàng/cam gắt
SKIN_PROTECTION = 0.85         # Mức bảo vệ màu da tự nhiên (không xám tái, không hồng)

# Đường dẫn xuất file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_CUBE_PATH = os.path.join(BASE_DIR, "luts", "sony_hlg2_cool_cinematic.cube")
OUTPUT_CUBE_709_PATH = os.path.join(BASE_DIR, "luts", "sony_hlg2_709_cool_cinematic.cube")
OUTPUT_PREVIEW_JPG = os.path.join(BASE_DIR, "cache", "sony_hlg2_lut_before_after.jpg")
# ==============================================================================

# ITU-R BT.2100 HLG Constants
A_HLG = 0.17883277
B_HLG = 1.0 - 4.0 * A_HLG
C_HLG = 0.5 - A_HLG * np.log(4.0 * A_HLG)

# ITU-R BT.2020 -> Rec.709 Chromatic Matrix
M_BT2020_TO_REC709 = np.array([
    [ 1.660491, -0.587641, -0.072850],
    [-0.124550,  1.132899, -0.008349],
    [-0.018151, -0.100579,  1.118730]
], dtype=np.float32)


def hlg_to_linear(v):
    """Bước 1a: Giải mã HLG (BT.2100 inverse OETF) về không gian linear."""
    v = np.clip(v.astype(np.float32), 0.0, 1.0)
    lin = np.zeros_like(v, dtype=np.float32)
    mask_low = v <= 0.5
    lin[mask_low] = (v[mask_low] ** 2) / 3.0
    lin[~mask_low] = (np.exp((v[~mask_low] - C_HLG) / A_HLG) + B_HLG) / 12.0
    # Chuẩn hóa để 18% middle gray (~0.41 HLG2) nằm đúng 0.18 linear SDR
    return lin * 3.18


def apply_linear_white_balance(lin, temperature=0.0, tint=0.0):
    """Bước 1b: Cân bằng trắng trong không gian linear (tách riêng, đặt 0 để tắt)."""
    if abs(temperature) < 1e-6 and abs(tint) < 1e-6:
        return lin
    r_gain = 1.0 + 0.42 * temperature + 0.10 * tint
    g_gain = 1.0 - 0.22 * tint
    b_gain = 1.0 - 0.72 * temperature + 0.10 * tint
    gains = np.array([max(0.4, r_gain), max(0.4, g_gain), max(0.4, b_gain)], dtype=np.float32)
    return lin * gains


def convert_bt2020_to_rec709_soft(lin):
    """
    Bước 2: Chuyển gamut BT.2020 sang Rec.709.
    Có bảo vệ gamut mềm để tránh clip hoặc banding khi áp trên footage 8-bit.
    """
    orig_shape = lin.shape
    flat = lin.reshape(-1, 3)
    rec709 = np.dot(flat, M_BT2020_TO_REC709.T).reshape(orig_shape)
    # Soft-gamut clamp: tránh kẹt âm gây gãy chuyển sắc 8-bit
    min_ch = np.min(rec709, axis=-1, keepdims=True)
    lum = (0.2126 * rec709[..., 0] + 0.7152 * rec709[..., 1] + 0.0722 * rec709[..., 2])[..., None]
    neg_mask = min_ch < 0.0
    if np.any(neg_mask):
        # Kéo mượt các giá trị ngoài gamut về biên Rec.709 theo trục luminance
        denom = np.maximum(lum - min_ch, 1e-5)
        scale = np.where(neg_mask, np.clip(lum / denom, 0.0, 1.0), 1.0)
        rec709 = lum + scale * (rec709 - lum)
    return np.maximum(rec709, 0.0)


def tone_map_soft_rolloff(lin, rolloff=0.65):
    """
    Bước 3: Tone map giữ 18% gray (~0.18 linear -> ~0.46 gamma 2.4) & da tự nhiên,
    nén highlight mượt mà về 1.0 không gắt.
    """
    # Anchor dưới 0.25 giữ tỷ lệ gần tuyến tính (bảo toàn 18% gray)
    knee = 0.26
    head = max(0.25, rolloff)
    mapped = np.where(
        lin <= knee,
        lin,
        knee + (1.0 - knee) * np.tanh((lin - knee) / (head + 0.45))
    )
    return np.clip(mapped, 0.0, 1.0)


def rgb_to_hsl_vec(rgb):
    """Chuyển RGB [0..1] sang Hue [0..1], Sat [0..1], Lum [0..1] để chỉnh chọn lọc."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    deltac = maxc - minc
    mask = deltac > 1e-5

    rc = np.zeros_like(r)
    gc = np.zeros_like(g)
    bc = np.zeros_like(b)
    rc[mask] = (maxc[mask] - r[mask]) / (deltac[mask] + 1e-7)
    gc[mask] = (maxc[mask] - g[mask]) / (deltac[mask] + 1e-7)
    bc[mask] = (maxc[mask] - b[mask]) / (deltac[mask] + 1e-7)

    hue = np.zeros_like(r)
    m1 = (r == maxc) & mask
    m2 = (g == maxc) & mask
    m3 = (b == maxc) & mask
    hue[m1] = bc[m1] - gc[m1]
    hue[m2] = 2.0 + rc[m2] - bc[m2]
    hue[m3] = 4.0 + gc[m3] - rc[m3]
    hue = (hue / 6.0) % 1.0
    sat = np.where(maxc > 1e-5, deltac / (maxc + 1e-7), 0.0)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return hue, sat, lum


def apply_cinematic_cool_look(gamma24_rgb):
    """
    Bước 4b: Áp Look điện ảnh lạnh tiết chế SAU KHI đã mã hóa Gamma 2.4.
    """
    img = np.clip(gamma24_rgb.astype(np.float32), 0.0, 1.0)
    hue, sat, lum = rgb_to_hsl_vec(img)
    lum3 = lum[..., None]

    # --- A. Mặt nạ bảo vệ màu da (Hue ~ 10 deg .. 34 deg -> 0.028 .. 0.095) ---
    # Giúp da giữ sắc độ ấm tự nhiên, không bị tái xám bởi tone lạnh, không bị hồng
    skin_dist = np.abs(((hue - 0.062 + 0.5) % 1.0) - 0.5)
    skin_mask = (
        np.clip(1.0 - skin_dist / 0.055, 0.0, 1.0) ** 1.3
        * np.clip((sat - 0.08) * 4.0, 0.0, 1.0)
        * np.clip((lum - 0.16) * 4.0, 0.0, 1.0)
        * np.clip((0.86 - lum) * 4.0, 0.0, 1.0)
    )
    prot = 1.0 - SKIN_PROTECTION * skin_mask  # vùng da chỉ nhận ~15% hiệu ứng làm lạnh

    # Tiết chế nhẹ đỏ/hồng dư (từ ma trận BT.2020 -> Rec.709) để da không ngả hồng
    pink_dist = np.abs(((hue - 0.005 + 0.5) % 1.0) - 0.5)
    pink_mask = (np.clip(1.0 - pink_dist / 0.06, 0.0, 1.0) ** 1.2) * np.clip(sat * 3.0, 0.0, 1.0)
    img_balanced = img + pink_mask[..., None] * (0.28 * (lum3 - img))
    img_balanced[..., 0] -= 0.016 * pink_mask

    # --- B. Xử lý vàng/cam ở tường, đèn, highlight (Hue ~ 36 deg .. 78 deg -> 0.10 .. 0.215) ---
    yellow_dist = np.abs(((hue - 0.145 + 0.5) % 1.0) - 0.5)
    yellow_mask = (
        np.clip(1.0 - yellow_dist / 0.085, 0.0, 1.0) ** 1.25
        * np.clip(sat * 3.0, 0.0, 1.0)
        * (1.0 - 0.80 * skin_mask)  # tách bạch khỏi tông da
    )
    yellow_w3 = yellow_mask[..., None]

    # Giảm bão hòa & độ sáng vùng vàng/cam tường & đèn
    look = img_balanced + yellow_w3 * (YELLOW_WALL_DESAT * (lum3 - img_balanced) + YELLOW_WALL_LUM * img_balanced)

    # --- C. Xanh lá trầm & lệch nhẹ về Teal (Hue ~ 85 deg .. 155 deg -> 0.235 .. 0.43) ---
    green_dist = np.abs(((hue - 0.33 + 0.5) % 1.0) - 0.5)
    green_mask = (np.clip(1.0 - green_dist / 0.11, 0.0, 1.0) ** 1.2) * np.clip(sat * 3.0, 0.0, 1.0)
    look[..., 0] -= 0.015 * GREEN_TO_TEAL * green_mask
    look[..., 1] -= 0.025 * GREEN_TO_TEAL * green_mask  # trầm xanh lá xuống
    look[..., 2] += 0.045 * GREEN_TO_TEAL * green_mask  # dịch nhẹ về teal

    # --- D. Contrast S-curve vừa phải quanh pivot 0.43 ---
    pivot = 0.43
    look = np.clip(look, 0.0, 1.0)
    look = pivot + (look - pivot) * CONTRAST - 0.035 * (CONTRAST - 1.0) * np.sin(2.0 * np.pi * look)
    look = np.clip(look, 0.0, 1.0)

    # --- E. Split-Tone: Shadow teal/blue nhẹ, Midtone hơi lạnh, Highlight gần trung tính ---
    _, _, lum_cur = rgb_to_hsl_vec(look)
    lum_c3 = lum_cur[..., None]

    # Trọng số shadow (< 0.35), midtone (0.18..0.68), highlight (> 0.70 giảm dần về 0!)
    sh_w = (np.clip((0.36 - lum_c3) / 0.36, 0.0, 1.0) ** 1.45) * prot[..., None]
    mid_w = (
        np.clip(lum_c3 / 0.25, 0.0, 1.0)
        * np.clip((0.72 - lum_c3) / 0.35, 0.0, 1.0)
    ) * prot[..., None]

    # Shadow: Teal/Blue nhẹ (-R, +0.35*G, +B)
    look[..., 0] -= SHADOW_TEAL_TINT * 0.90 * sh_w[..., 0]
    look[..., 1] += SHADOW_TEAL_TINT * 0.28 * sh_w[..., 0]
    look[..., 2] += SHADOW_TEAL_TINT * 1.00 * sh_w[..., 0]

    # Midtone: Lạnh nhẹ tiết chế, tuyệt đối không cộng lên highlight (>0.72 = 0)
    look[..., 0] -= MIDTONE_COOL * 0.80 * mid_w[..., 0]
    look[..., 2] += MIDTONE_COOL * 0.90 * mid_w[..., 0]

    # --- F. Giảm bão hòa 10-20% (nhưng bảo vệ da khỏi tái) ---
    lum_sat = (0.2126 * look[..., 0] + 0.7152 * look[..., 1] + 0.0722 * look[..., 2])[..., None]
    eff_sat = SATURATION + (1.0 - SATURATION) * 0.45 * skin_mask[..., None]
    look = lum_sat + eff_sat * (look - lum_sat)

    # --- G. Nâng nhẹ điểm đen (Black Lift) mượt mà ---
    look = BLACK_LIFT + (1.0 - BLACK_LIFT) * np.clip(look, 0.0, 1.0)

    # Pha trộn theo LOOK_INTENSITY so với bản Rec.709 chuẩn Gamma 2.4
    final = (1.0 - LOOK_INTENSITY) * gamma24_rgb + LOOK_INTENSITY * look
    return np.clip(final, 0.0, 1.0)


def process_hlg2_to_rec709(rgb_hlg2, color_mode=COLOR_MODE, apply_wb=True):
    """Chạy toàn bộ 4 bước xử lý màu chuẩn trên mảng ảnh hoặc lưới 3D LUT."""
    # Bước 1: HLG (BT.2100 inverse OETF) -> Linear + WB + Exposure
    lin = hlg_to_linear(rgb_hlg2)
    if apply_wb:
        lin = apply_linear_white_balance(lin, WB_TEMPERATURE, WB_TINT)
    lin = lin * (2.0 ** EXPOSURE_EV)

    # Bước 2: Chuyển Gamut BT.2020 -> Rec.709 (bỏ qua nếu color_mode == "709")
    if color_mode.upper() == "BT.2020":
        lin = convert_bt2020_to_rec709_soft(lin)

    # Bước 3: Tone map highlight roll-off mềm (giữ 18% gray & da)
    lin_tm = tone_map_soft_rolloff(lin, rolloff=HIGHLIGHT_ROLLOFF)

    # Bước 4a: Mã hóa Gamma 2.4
    gamma24 = np.power(np.clip(lin_tm, 0.0, 1.0) + 1e-7, 1.0 / 2.4)

    # Bước 4b: Áp Look sau Gamma 2.4
    return apply_cinematic_cool_look(gamma24)


def generate_cube_file(output_path, color_mode="BT.2020", lut_size=33):
    """Sinh file .cube đúng chuẩn thứ tự R nhanh nhất, rồi G, rồi B."""
    vals = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
    # meshgrid indexing='ij' -> trục 0 là R, trục 1 là G, trục 2 là B
    gr, gg, gb = np.meshgrid(vals, vals, vals, indexing="ij")
    grid = np.stack([gr, gg, gb], axis=-1)

    graded = process_hlg2_to_rec709(grid, color_mode=color_mode, apply_wb=True)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f'TITLE "Sony HLG2 ({color_mode}) Cool Cinematic LUT"\n')
        f.write(f"# WB_TEMP={WB_TEMPERATURE}, WB_TINT={WB_TINT}, EV={EXPOSURE_EV}, LOOK={LOOK_INTENSITY}\n")
        f.write(f"LUT_3D_SIZE {lut_size}\n\n")
        # Thứ tự chuẩn .cube: R thay đổi nhanh nhất (vòng lặp trong cùng)
        for b in range(lut_size):
            for g in range(lut_size):
                for r in range(lut_size):
                    v = graded[r, g, b]
                    f.write(f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")

    print(f"[LUT] Da tao file .cube ({color_mode}): {output_path} ({os.path.getsize(output_path)} bytes)")
    return output_path


def measure_frame_white_cast(frame_hlg):
    """Đo độ ám vàng trên các vùng trắng/xám của frame HLG2 trong không gian linear."""
    lin = hlg_to_linear(frame_hlg)
    maxc = np.max(frame_hlg, axis=-1)
    minc = np.min(frame_hlg, axis=-1)
    chroma = (maxc - minc) / np.maximum(maxc, 1e-4)
    lum = 0.2126 * frame_hlg[..., 0] + 0.7152 * frame_hlg[..., 1] + 0.0722 * frame_hlg[..., 2]
    mask = (chroma < 0.24) & (lum > 0.22) & (lum < 0.85)
    if np.any(mask):
        m_lin = lin[mask].mean(axis=0)
        wb_suggest = m_lin[1] / np.maximum(m_lin, 1e-5)
        return m_lin, wb_suggest
    return lin.mean(axis=(0, 1)), np.ones(3, dtype=np.float32)


def export_before_after_from_source(cube_path_bt2020, cube_path_709):
    """Xuất ảnh Before / After trực tiếp từ các frame gốc của user bằng FFmpeg lut3d."""
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    samples = [
        ("C0123 (Indoor Yellow Cast)", r"D:\SOURCE FINAL\C0123.MP4", 4.0, cube_path_bt2020),
        ("C0081 (Night Portrait)",     r"D:\SOURCE FINAL\C0081.MP4", 10.0, cube_path_bt2020),
        ("C0138 (Daylight Door)",      r"D:\SOURCE FINAL\C0138.MP4", 25.0, cube_path_bt2020),
        ("C0029 (source2 709 Mode)",   r"D:\source2\M4ROOT\CLIP\C0029.MP4", 3.5, cube_path_709),
    ]

    tw, th = 640, 360
    canvas = Image.new("RGB", (tw * 2, th * len(samples)), (15, 15, 15))
    draw = ImageDraw.Draw(canvas)
    os.makedirs(os.path.dirname(OUTPUT_PREVIEW_JPG), exist_ok=True)

    for row, (label, mp4, t, cube_p) in enumerate(samples):
        if not os.path.exists(mp4):
            continue
        # Before (Raw HLG2)
        p_bef = subprocess.run([
            ffmpeg_bin, "-ss", str(t), "-i", mp4, "-frames:v", "1",
            "-s", f"{tw}x{th}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
        ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        arr_bef = np.frombuffer(p_bef.stdout[:tw * th * 3], dtype=np.uint8).reshape((th, tw, 3))

        # Đo độ ám trắng/xám trong không gian linear
        m_lin, wb_sug = measure_frame_white_cast(arr_bef.astype(np.float32) / 255.0)
        print(f"  [Measure] {label}: neutral_lin_rgb={m_lin.round(4)} -> inv_wb={wb_sug.round(3)}")

        # After (Áp trực tiếp file .cube vừa sinh qua FFmpeg lut3d)
        cube_rel = os.path.relpath(cube_p, BASE_DIR).replace(os.sep, "/")
        p_aft = subprocess.run([
            ffmpeg_bin, "-ss", str(t), "-i", mp4, "-frames:v", "1",
            "-vf", f"scale={tw}:{th},lut3d={cube_rel}:interp=tetrahedral",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
        ], cwd=BASE_DIR, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        arr_aft = np.frombuffer(p_aft.stdout[:tw * th * 3], dtype=np.uint8).reshape((th, tw, 3))

        canvas.paste(Image.fromarray(arr_bef), (0, row * th))
        canvas.paste(Image.fromarray(arr_aft), (tw, row * th))

        draw.rectangle([0, row * th, 320, row * th + 20], fill=(0, 0, 0))
        draw.text((6, row * th + 3), f"BEFORE (HLG2): {label}", fill=(255, 220, 120))
        draw.rectangle([tw, row * th, tw + 350, row * th + 20], fill=(0, 0, 0))
        draw.text((tw + 6, row * th + 3), f"AFTER (.CUBE LUT): {os.path.basename(cube_p)}", fill=(130, 230, 255))

    canvas.save(OUTPUT_PREVIEW_JPG, quality=92)
    print(f"[Preview] Da xuat anh Before/After: {OUTPUT_PREVIEW_JPG}")
    return OUTPUT_PREVIEW_JPG


if __name__ == "__main__":
    cube_bt2020 = generate_cube_file(OUTPUT_CUBE_PATH, color_mode="BT.2020", lut_size=LUT_SIZE)
    cube_709 = generate_cube_file(OUTPUT_CUBE_709_PATH, color_mode="709", lut_size=LUT_SIZE)
    export_before_after_from_source(cube_bt2020, cube_709)
