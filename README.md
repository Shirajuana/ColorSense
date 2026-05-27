# Peek-A-Hue
### Real-time Image Enhancement for Protanopia & Deuteranopia
**Digital Image Processing Final Project**

---

## Quick Start

### 1. Install Python 3.8–3.11 (64-bit)
Download from https://python.org

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the application
```bash
python colorsense.py
```

---

## How to Use

1. Click **Load Image** to open any JPG/PNG/BMP/TIFF file
2. Select CVD type: **Protanopia** or **Deuteranopia**
3. Adjust parameters (optional):
   - **Confusion threshold** — how strong the R-G difference must be to trigger recoloring (higher = less aggressive)
   - **Edge overlay strength** — how much Sobel/Canny edges are blended back in
   - **DCT quality** — fraction of frequency coefficients kept during compression analysis
4. Click **▶ Run Pipeline**
5. Use the **View Mode** buttons to compare Original / CVD Simulation / Enhanced
6. Explore tabs: **Histograms**, **FFT Spectrum**, **Edge Maps**, **Bit Planes**, **Compression**, **Statistics**
7. Click **💾 Save Enhanced Image** to export the result

---

## Pipeline Stages

| Stage | Technique | DIP Exercise |
|-------|-----------|--------------|
| Image I/O | BGR ↔ RGB ↔ LAB ↔ HSV conversion | Exer 2 |
| Noise removal | Median filter (3×3 kernel) | Exer 4 |
| Restoration | Wiener filter (frequency deconvolution) | Exer 8 |
| CVD simulation | Brettel (1997) confusion-line matrices | Exer 9 |
| Confusion mask | \|R−G\| thresholding + morphological ops | Exer 6, 13 |
| Selective recolor | LUT hue-shift (red→blue, green→yellow) | Exer 9 |
| Edge detection | Sobel + Canny combined | Exer 5 |
| Edge overlay | Weighted blend back onto recolored image | Exer 5 |
| CLAHE | Adaptive histogram eq. in LAB space | Exer 3 |
| Sharpening | Laplacian unsharp mask kernel | Exer 4 |
| FFT analysis | 2D FFT magnitude spectrum | Exer 7 |
| Compression | DCT block coding + quantization | Exer 11 |
| Bit planes | 8-plane decomposition from grayscale | Exer 10 |
| Statistics | Mean, Std Dev, MSE, PSNR, SSIM | Exer 12 |

---

## System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | Dual-core 2.0 GHz | Quad-core 3.0 GHz+ |
| RAM | 4 GB | 8 GB |
| OS | Windows 10 / Ubuntu 20.04 / macOS 11 | Windows 11 / Ubuntu 22.04 |
| Python | 3.8 (64-bit) | 3.10 or 3.11 |
| Display | 1024×768, 24-bit color | 1920×1080, sRGB-calibrated |

---

## Key Innovations

### 1. Smart Selective Enhancement
Only pixels where |R−G| exceeds the threshold are recolored.
Natural areas (sky, skin, gray tones) are never touched.

### 2. Edge-Aware Recoloring
Edges detected by Sobel and Canny are overlaid after recoloring,
preserving structural sharpness that simple hue shifts would destroy.

### 3. LUT-Based Speed
A 256-entry hue-rotation LUT is precomputed at startup.
Applying it to every pixel is an O(1) table lookup — no per-pixel loops.

### 4. Multi-Layer Pipeline
Restoration → CVD Simulation → Masking → Recoloring → Edge Overlay
→ CLAHE → Sharpening ensures each concern is handled separately.

---

## References

- Brettel, H., Viénot, F., & Mollon, J. D. (1997). Computerized simulation of color appearance for dichromats. *Journal of the Optical Society of America A*, 14(10), 2647–2655.
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. *Graphics Gems IV*, 474–485.
- Canny, J. (1986). A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 8(6), 679–698.
- Ahmed, N., Natarajan, T., & Rao, K. R. (1974). Discrete cosine transform. *IEEE Transactions on Computers*, 23(1), 90–93.
