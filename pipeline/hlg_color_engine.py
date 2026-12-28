"""
pipeline/hlg_color_engine.py
Color Science & 3D LUT Engine for Sony A6400 (PP9: HLG2 / BT.2020) -> Rec.709 Gamma 2.4
Tailored for Cinematic "Life of Liza" Look:
- True ITU-R BT.2100 HLG2 inverse transfer function & diffuse white SDR scaling
- BT.2020 to Rec.709 chromatic transformation matrix
- Organic Filmic Tone Curve (clean subtle black toe ~1.5-2%, no milky fog, soft highlight knee)
- Warm Split Toning: Olive/Moss green & Mahogany/Cognac warm shadows, Champagne/Gold highlights
- HSL Spectral Shaping: Desaturates neon greens & electric blues, preserves healthy skin tones
- Generates industry-standard 33x33x33 .CUBE 3D LUT file
"""

import os
import sys

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
try:
    from .config import LUTS_DIR, COLOR_CONFIG
except Exception:
    from pipeline.config import LUTS_DIR, COLOR_CONFIG

# ITU-R BT.2100 HLG constants
A_HLG = 0.17883277
B_HLG = 1.0 - 4.0 * A_HLG
C_HLG = 0.5 - A_HLG * np.log(4.0 * A_HLG)

# BT.2020 to Rec.709 Color Gamut Matrix
M_BT2020_TO_REC709 = np.array([
    [ 1.660491, -0.587641, -0.072850],
    [-0.124550,  1.132899, -0.008349],
    [-0.018151, -0.100579,  1.118730]
], dtype=np.float32)

def hlg2_to_linear(v):
    """
    Inverse OETF of ITU-R BT.2100 HLG (optimized for Sony PP9 HLG2).
    In HLG, diffuse white (100% SDR, 100 nits) sits at approx 0.75 signal level.
    We normalize linear output so that diffuse white maps cleanly to 1.0 in linear space.
    """
    v = np.clip(v, 0.0, 1.0)
    linear = np.zeros_like(v)
    mask_low = v <= 0.5
    linear[mask_low] = (v[mask_low] ** 2) / 3.0
    linear[~mask_low] = (np.exp((v[~mask_low] - C_HLG) / A_HLG) + B_HLG) / 12.0
    
    # Scale factor: 1.0 / 0.2641 ~= 3.786 to map HLG 75% IRE diffuse white to 1.0
    linear_sdr = linear * 3.786
    return linear_sdr

def bt2020_to_rec709(rgb_linear):
    """Transform color gamut from BT.2020 to Rec.709 with saturation protection"""
    orig_shape = rgb_linear.shape
    flat = rgb_linear.reshape(-1, 3)
    transformed = np.dot(flat, M_BT2020_TO_REC709.T)
    transformed = np.maximum(transformed, 0.0)
    return transformed.reshape(orig_shape)

def apply_cinematic_film_look(rgb_linear):
    """
    Transforms linear Rec.709 data into the organic 'Life of Liza' film look:
    1. Soft knee highlight compression (preventing digital clipping, bloom feel)
    2. Rec.709 / BT.1886 Gamma 2.4 transfer
    3. Filmic S-curve with clean black floor (~1.5% toe lift, NO milky fog)
    4. Warm split toning (Olive/Cognac shadows, Champagne/Gold highlights)
    5. HSL spectral shaping (Olive/moss greens, muted sky blues, protected skin tones)
    """
    # 1. Soft knee highlight compression in linear space
    knee = 0.75
    lin = rgb_linear
    lin_mapped = np.where(
        lin <= knee,
        lin,
        knee + (1.0 - knee) * np.tanh((lin - knee) / (1.0 - knee + 0.45))
    )
    lin_mapped = np.clip(lin_mapped, 0.0, 1.0)
    
    # 2. Display transfer function: Gamma 2.4 (ITU-R BT.1886)
    gamma_sdr = np.power(lin_mapped, 1.0 / 2.4)
    
    # 3. Filmic S-curve contrast in display space
    # Pivot around 0.38 (middle gray) with gentle S-curvature
    c = gamma_sdr
    pivot = 0.38
    contrast = 1.16
    s_curve = pivot + (c - pivot) * contrast - 0.075 * np.sin(2.0 * np.pi * c)
    s_curve = np.clip(s_curve, 0.0, 1.0)
    
    # 4. Clean filmic black toe lift (~1.6% display level, approx 4-5 in 8-bit)
    # This gives the organic matte film look while preventing milky fog & 8-bit noise
    black_lift = 0.016
    tone_mapped = black_lift + (1.0 - black_lift) * s_curve
    
    # 5. Split Toning & Palette Sculpting
    lum = 0.2126 * tone_mapped[..., 0] + 0.7152 * tone_mapped[..., 1] + 0.0722 * tone_mapped[..., 2]
    lum = np.expand_dims(lum, axis=-1)
    
    # Weights for shadow and highlight zones
    shadow_weight = np.clip((0.35 - lum) / 0.35, 0.0, 1.0) ** 1.5
    highlight_weight = np.clip((lum - 0.65) / 0.35, 0.0, 1.0) ** 1.5
    
    graded = tone_mapped.copy()
    # Shadow: Bias toward clean neutral olive / taupe (restrain Red, maintain clean shadow)
    graded[..., 0] -= 0.005 * shadow_weight[..., 0]   # Reduce Red in shadows
    graded[..., 1] += 0.008 * shadow_weight[..., 0]   # Clean subtle olive undertone
    graded[..., 2] -= 0.006 * shadow_weight[..., 0]
    
    # Highlight: Bias toward soft neutral cream (restrain Red/pink tint)
    graded[..., 0] -= 0.004 * highlight_weight[..., 0] # Reduce Red in highlights
    graded[..., 1] += 0.005 * highlight_weight[..., 0] # Soft cream warmth
    graded[..., 2] -= 0.010 * highlight_weight[..., 0]
    
    graded = np.clip(graded, 0.0, 1.0)
    
    # 6. Spectral Color Shaping (HSL adjustments)
    # Calculate RGB to approximate Hue & Saturation
    r, g, b = graded[..., 0], graded[..., 1], graded[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    deltac = maxc - minc
    
    sat = np.zeros_like(maxc)
    mask = maxc > 1e-5
    sat[mask] = deltac[mask] / (maxc[mask] + 1e-7)
    
    # Hue calculation (0 to 1 -> 0 to 360 deg)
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
    hue[m1] = (bc[m1] - gc[m1])
    hue[m2] = 2.0 + rc[m2] - bc[m2]
    hue[m3] = 4.0 + gc[m3] - rc[m3]
    hue = (hue / 6.0) % 1.0
    
    # HSL Mask 1: Green foliage (Hue ~ 75 deg to 150 deg -> 0.20 to 0.42)
    # Shift green towards warm olive/moss, attenuate neon saturation
    green_mask = (hue >= 0.20) & (hue <= 0.42) & mask
    graded[green_mask, 0] += 0.025 * sat[green_mask]  # Add warmth to green
    graded[green_mask, 1] *= 0.94                     # Restrain neon green channel
    
    # HSL Mask 2: Cyan & Sky Blues (Hue ~ 180 deg to 240 deg -> 0.50 to 0.67)
    # Soften sky saturation, give it a serene sage/slate feel
    blue_mask = (hue >= 0.50) & (hue <= 0.67) & mask
    blue_desat = 0.76  # 24% desaturation on electric blue
    blue_lum = 0.2126 * graded[blue_mask, 0] + 0.7152 * graded[blue_mask, 1] + 0.0722 * graded[blue_mask, 2]
    for ch in range(3):
        graded[blue_mask, ch] = blue_lum + blue_desat * (graded[blue_mask, ch] - blue_lum)
        
    # 7. Global organic saturation tuning (muted, desaturated film tone)
    final_lum = 0.2126 * graded[..., 0] + 0.7152 * graded[..., 1] + 0.0722 * graded[..., 2]
    final_lum = np.expand_dims(final_lum, axis=-1)
    sat_scale = 0.80  # Muted organic analog film saturation (low chroma)
    final_rgb = final_lum + sat_scale * (graded - final_lum)
    
    return np.clip(final_rgb, 0.0, 1.0)

def generate_3d_lut(lut_size=33, output_path=None):
    """
    Generates an industry-standard 3D LUT (.cube file) converting
    Sony PP9 (HLG2 / BT.2020) directly to Rec.709 Gamma 2.4.
    """
    if output_path is None:
        output_path = os.path.join(LUTS_DIR, COLOR_CONFIG["lut_filename"])
        
    print(f"[Color Engine] Generating {lut_size}x{lut_size}x{lut_size} 3D LUT: {output_path}...")
    
    # Generate 3D grid points in HLG2 [0.0, 1.0]
    vals = np.linspace(0.0, 1.0, lut_size, dtype=np.float32)
    grid_r, grid_g, grid_b = np.meshgrid(vals, vals, vals, indexing='ij')
    
    lut_grid = np.stack([grid_r, grid_g, grid_b], axis=-1)
    
    # Step 1: HLG2 to Linear SDR
    linear = hlg2_to_linear(lut_grid)
    
    # Step 2: BT.2020 to Rec.709
    rec709_linear = bt2020_to_rec709(linear)
    
    # Step 3: Cinematic Film Curve & Palette Grading
    final_rgb = apply_cinematic_film_look(rec709_linear)
    
    # Step 4: Write .cube file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Title: Sony A6400 PP9 HLG2 BT.2020 to Rec.709 Organic Film Look\n")
        f.write("# Target: Rec.709 Gamma 2.4 (YouTube SDR Standard)\n")
        f.write("# Palette: Olive/Moss Green, Mahogany/Cognac Shadows, Champagne Gold Highlights\n")
        f.write(f"LUT_3D_SIZE {lut_size}\n\n")
        
        for b in range(lut_size):
            for g in range(lut_size):
                for r in range(lut_size):
                    val = final_rgb[r, g, b]
                    f.write(f"{val[0]:.6f} {val[1]:.6f} {val[2]:.6f}\n")
                    
    print(f"[Color Engine] 3D LUT generated successfully: {output_path} ({os.path.getsize(output_path)} bytes)")
    return output_path

if __name__ == "__main__":
    generate_3d_lut()
