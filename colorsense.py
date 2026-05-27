"""
Peek-A-Hue — Real-time Image Enhancement and Edge Preservation
for People with Protanopia & Deuteranopia

Digital Image Processing Final Project
========================================
A desktop GUI application that simulates color vision deficiency (CVD)
and applies intelligent, edge-aware selective recoloring to assist users
with red-green color blindness.

Pipeline:
  Input → Restoration → CVD Simulation → Confusion Masking
  → Selective Recoloring → Edge Preservation → CLAHE → Output

Author : [Your Name]
Course : Digital Image Processing
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from scipy.signal import wiener
from scipy.fftpack import dct, idct
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from PIL import Image, ImageTk
import os
import time
import threading
import traceback


# ─────────────────────────────────────────────────
#  CONSTANTS & COLOR MATRICES
# ─────────────────────────────────────────────────

# Brettel (1997) confusion-line matrices for CVD simulation
# Converted to linearized sRGB space
PROTANOPIA_MATRIX = np.array([
    [0.56667,  0.43333,  0.00000],
    [0.55833,  0.44167,  0.00000],
    [0.00000,  0.24167,  0.75833]
], dtype=np.float32)

DEUTERANOPIA_MATRIX = np.array([
    [0.62500,  0.37500,  0.00000],
    [0.70000,  0.30000,  0.00000],
    [0.00000,  0.30000,  0.70000]
], dtype=np.float32)

APP_TITLE  = "Peek-A-Hue  —  CVD Image Enhancement"
THUMB_SIZE = (480, 360)
HIST_SIZE  = (640, 400)


# ─────────────────────────────────────────────────
#  IMAGE PROCESSING ENGINE
# ─────────────────────────────────────────────────

class CVDSimulator:
    """
    Simulates color vision deficiency using the Brettel (1997) model.
    Operates in linearized sRGB space for perceptual accuracy.
    """

    @staticmethod
    def _linearize(img_f32: np.ndarray) -> np.ndarray:
        """Apply inverse gamma (sRGB → linear light)."""
        mask = img_f32 <= 0.04045
        lin = np.where(mask, img_f32 / 12.92,
                       ((img_f32 + 0.055) / 1.055) ** 2.4)
        return lin.astype(np.float32)

    @staticmethod
    def _gamma_correct(img_f32: np.ndarray) -> np.ndarray:
        """Apply sRGB gamma (linear light → display)."""
        mask = img_f32 <= 0.0031308
        gc = np.where(mask, img_f32 * 12.92,
                      1.055 * (img_f32 ** (1.0 / 2.4)) - 0.055)
        return np.clip(gc, 0.0, 1.0).astype(np.float32)

    def simulate(self, bgr_img: np.ndarray, cvd_type: str) -> np.ndarray:
        """
        Simulate protanopia or deuteranopia on a BGR uint8 image.

        Args:
            bgr_img  : Input image in BGR format (uint8 0-255)
            cvd_type : 'protanopia' or 'deuteranopia'

        Returns:
            Simulated image in BGR uint8
        """
        matrix = (PROTANOPIA_MATRIX if cvd_type == "protanopia"
                  else DEUTERANOPIA_MATRIX)

        # Convert BGR → RGB, normalize to [0,1]
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        # Linearize
        lin = self._linearize(rgb)

        # Apply confusion matrix (matrix multiply per pixel)
        h, w, _ = lin.shape
        flat = lin.reshape(-1, 3)
        sim_flat = flat @ matrix.T
        sim_lin = sim_flat.reshape(h, w, 3)

        # Gamma-correct back
        sim_rgb = self._gamma_correct(np.clip(sim_lin, 0, 1))
        sim_uint8 = (sim_rgb * 255).astype(np.uint8)

        return cv2.cvtColor(sim_uint8, cv2.COLOR_RGB2BGR)


class ConfusionMaskGenerator:
    """
    Generates a binary mask identifying pixels where red-green
    confusion is most likely (|R - G| > threshold).

    Exer 13 — segmentation and thresholding
    """

    def generate(self, bgr_img: np.ndarray,
                 threshold: int = 30) -> np.ndarray:
        """
        Args:
            bgr_img   : Input BGR uint8 image
            threshold : |R-G| value above which a pixel is 'confusing'

        Returns:
            Binary mask (uint8, 0 or 255), same H×W as input
        """
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB).astype(np.int16)
        r, g = rgb[:, :, 0], rgb[:, :, 1]
        diff = np.abs(r.astype(np.int16) - g.astype(np.int16))
        raw_mask = (diff > threshold).astype(np.uint8) * 255

        # Morphological clean-up: remove tiny blobs, fill holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        return closed


class EdgePreserver:
    """
    Detects image edges and overlays them after recoloring
    so structural detail is never lost.

    Exer 5 — Sobel + Canny edge detection
    """

    def detect_sobel(self, gray: np.ndarray) -> np.ndarray:
        """Compute Sobel edge magnitude (normalized to 0-255)."""
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(sobelx**2 + sobely**2)
        mag = np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8)
        return mag

    def detect_canny(self, gray: np.ndarray,
                     low: int = 50, high: int = 150) -> np.ndarray:
        """Canny multi-stage edge detector."""
        return cv2.Canny(gray, low, high)

    def overlay_edges(self, bgr_img: np.ndarray,
                      edges: np.ndarray,
                      strength: float = 0.4) -> np.ndarray:
        """
        Blend detected edges back onto a recolored image
        to restore structural sharpness.
        """
        edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        blended = cv2.addWeighted(bgr_img, 1.0, edge_bgr, strength, 0)
        return blended


class ImageRestorer:
    """
    Applies restoration filters to clean up noise before enhancement.

    Exer 8 — Wiener filter (frequency-domain deconvolution)
    Exer 4 — Median filter (spatial noise suppression)
    """

    def wiener_restore(self, gray: np.ndarray,
                       noise_power: float = 0.01) -> np.ndarray:
        """
        Apply Wiener filter channel-by-channel.
        Works best on images with Gaussian-like noise.
        """
        f32 = gray.astype(np.float32) / 255.0
        restored = wiener(f32, (5, 5), noise_power)
        return np.clip(restored * 255, 0, 255).astype(np.uint8)

    def median_filter(self, bgr_img: np.ndarray,
                      ksize: int = 3) -> np.ndarray:
        """Remove salt-and-pepper noise (Exer 4)."""
        return cv2.medianBlur(bgr_img, ksize)

    def sharpen(self, bgr_img: np.ndarray) -> np.ndarray:
        """Unsharp masking via Laplacian kernel."""
        kernel = np.array([[ 0, -1,  0],
                           [-1,  5, -1],
                           [ 0, -1,  0]], dtype=np.float32)
        return cv2.filter2D(bgr_img, -1, kernel)

    def mean_filter(self, bgr_img: np.ndarray,
                    ksize: int = 3) -> np.ndarray:
        """Mean/averaging smoothing filter."""
        return cv2.blur(bgr_img, (ksize, ksize))


class SelectiveRecolorer:
    """
    The core innovation: recolors ONLY the masked confusion regions,
    shifting hue from problematic red-green into blue-yellow space,
    then blends with the original outside the mask.

    Uses LUT (lookup table) for fast per-pixel transformation.

    Exer 9  — color manipulation, LUT, channel operations
    Exer 13 — mask-based selective application
    """

    def __init__(self):
        self._lut = self._build_lut()

    def _build_lut(self) -> np.ndarray:
        """
        Precompute a 256-entry HSV hue rotation LUT that:
        - Shifts red hues  (0-30°, 330-360°) toward cyan/blue
        - Shifts green hues (60-150°)        toward yellow
        - Leaves other hues unchanged

        This is done once at startup; applying it to every pixel
        is an O(1) table lookup instead of a per-pixel if-else chain.
        """
        lut = np.arange(256, dtype=np.uint8)  # identity by default

        # OpenCV hue range is 0-179 (half of 360°)
        for h in range(180):
            deg = h * 2.0
            if deg <= 30 or deg >= 330:        # red zone → shift to ~200° (blue)
                lut[h] = int(100)              # 200°/2
            elif 60 <= deg <= 150:             # green zone → shift to ~55° (yellow)
                lut[h] = int(27)               # 55°/2
            # else: unchanged
        return lut

    def recolor(self, bgr_img: np.ndarray,
                mask: np.ndarray) -> np.ndarray:
        """
        Apply selective hue-shift recoloring inside the confusion mask.

        Args:
            bgr_img : Original BGR uint8 image
            mask    : Binary mask (255 = confusing region)

        Returns:
            Recolored BGR uint8 image
        """
        # Convert to HSV for hue manipulation
        hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)

        # Apply LUT to hue channel
        recolored_h = cv2.LUT(h, self._lut)

        # Boost saturation slightly in the recolored zone for visibility
        s_boosted = np.where(mask > 0,
                             np.clip(s.astype(np.int16) + 40, 0, 255).astype(np.uint8),
                             s)

        recolored_hsv = cv2.merge([recolored_h, s_boosted, v])
        recolored_bgr = cv2.cvtColor(recolored_hsv, cv2.COLOR_HSV2BGR)

        # Blend: use recolored inside mask, original outside
        mask3 = cv2.merge([mask, mask, mask])
        mask_f = mask3.astype(np.float32) / 255.0
        orig_f = bgr_img.astype(np.float32)
        rcol_f = recolored_bgr.astype(np.float32)

        result = (rcol_f * mask_f + orig_f * (1.0 - mask_f)).astype(np.uint8)
        return result


class ContrastEnhancer:
    """
    CLAHE (Contrast Limited Adaptive Histogram Equalization),
    global histogram equalization, and contrast stretching.

    Exer 3 — histogram equalization / CLAHE
    Exer 4 — contrast stretching & global equalization
    """

    def __init__(self, clip_limit: float = 2.0,
                 tile_grid: tuple = (8, 8)):
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                     tileGridSize=tile_grid)

    def enhance(self, bgr_img: np.ndarray,
                method: str = "clahe") -> np.ndarray:
        """
        Apply contrast enhancement using the selected method.

        Args:
            bgr_img : Input BGR uint8 image
            method  : 'clahe' (default), 'equalize', or 'stretch'

        Returns:
            Enhanced BGR uint8 image
        """
        if method == "equalize":
            return self.equalize(bgr_img)
        if method == "stretch":
            return self.stretch(bgr_img)
        # Default: CLAHE on L channel in LAB space
        lab = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_eq = self.clahe.apply(l)
        enhanced_lab = cv2.merge([l_eq, a, b])
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    def equalize(self, bgr_img: np.ndarray) -> np.ndarray:
        """Global histogram equalization on Y channel of YUV."""
        yuv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2YUV)
        yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    def stretch(self, bgr_img: np.ndarray) -> np.ndarray:
        """Min-max contrast stretching per channel."""
        out = np.zeros_like(bgr_img, dtype=np.float32)
        for i in range(3):
            ch = bgr_img[:, :, i].astype(np.float32)
            lo, hi = float(ch.min()), float(ch.max())
            if hi - lo > 0:
                out[:, :, i] = (ch - lo) / (hi - lo) * 255
        return np.clip(out, 0, 255).astype(np.uint8)


class FFTAnalyzer:
    """
    Computes the 2D FFT magnitude spectrum and
    returns a displayable log-scaled image.

    Exer 7 — frequency domain analysis
    """

    def compute_spectrum(self, bgr_img: np.ndarray) -> np.ndarray:
        """
        Args:
            bgr_img : Input BGR uint8 image

        Returns:
            Frequency magnitude spectrum as a uint8 displayable image
        """
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        f = np.fft.fft2(gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        magnitude = 20 * np.log(np.abs(fshift) + 1)
        magnitude = cv2.normalize(magnitude, None, 0, 255,
                                  cv2.NORM_MINMAX).astype(np.uint8)
        return cv2.applyColorMap(magnitude, cv2.COLORMAP_MAGMA)

    def compute_1d_spectrum(self, bgr_img: np.ndarray) -> np.ndarray:
        """
        Compute 1D FFT by averaging row spectra.
        Returns a BGR image (Matplotlib line plot) suitable for display.
        """
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        row_avg = gray.mean(axis=0)
        f = np.fft.fft(row_avg)
        fshift = np.fft.fftshift(f)
        magnitude = 20 * np.log(np.abs(fshift) + 1)

        fig, ax = plt.subplots(figsize=(8, 2.5), facecolor='#080818')
        ax.plot(magnitude, color='#00ff88', linewidth=0.8)
        ax.set_facecolor('#080818')
        ax.tick_params(colors='#5566aa', labelsize=7)
        ax.set_xlabel('Frequency bin', color='#5566aa', fontsize=8)
        ax.set_ylabel('Magnitude (dB)', color='#5566aa', fontsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor('#333366')
        fig.tight_layout(pad=1.0)
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(h, w, 4)
        plt.close(fig)
        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


class DCTCompressor:
    """
    DCT-based image compression by zeroing high-frequency coefficients.

    Exer 11 — image compression via DCT
    """

    def compress(self, bgr_img: np.ndarray,
                 quality: float = 0.1) -> tuple:
        """
        Args:
            bgr_img : Input image
            quality : Fraction of DCT coefficients to KEEP (0.0-1.0).
                      Lower = more compression = more loss.

        Returns:
            (compressed_image, compression_ratio)
        """
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        h, w = gray.shape

        # Pad to multiple of 8 (standard block size)
        ph = ((h + 7) // 8) * 8
        pw = ((w + 7) // 8) * 8
        padded = np.zeros((ph, pw), dtype=np.float32)
        padded[:h, :w] = gray

        output = np.zeros_like(padded)

        for i in range(0, ph, 8):
            for j in range(0, pw, 8):
                block = padded[i:i+8, j:j+8]
                coeffs = dct(dct(block, axis=0, norm='ortho'),
                             axis=1, norm='ortho')

                # Zero small coefficients (quantization)
                flat = coeffs.flatten()
                thresh = np.percentile(np.abs(flat),
                                       (1.0 - quality) * 100)
                coeffs[np.abs(coeffs) < thresh] = 0

                recon = idct(idct(coeffs, axis=0, norm='ortho'),
                             axis=1, norm='ortho')
                output[i:i+8, j:j+8] = recon

        output_crop = np.clip(output[:h, :w], 0, 255).astype(np.uint8)

        # Estimate ratio by counting non-zero coefficients
        total_coeffs = ph * pw
        kept = np.count_nonzero(output)
        ratio = total_coeffs / max(kept, 1)

        compressed_bgr = cv2.cvtColor(output_crop, cv2.COLOR_GRAY2BGR)
        return compressed_bgr, round(ratio, 2)


class BitPlaneSlicer:
    """
    Decomposes a grayscale image into its 8 bit planes.

    Exer 10 — bit-plane slicing
    """

    def slice_planes(self, bgr_img: np.ndarray) -> list:
        """
        Returns a list of 8 uint8 images, one per bit plane
        (plane 0 = LSB, plane 7 = MSB).
        """
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        planes = []
        for bit in range(8):
            plane = ((gray >> bit) & 1) * 255
            planes.append(plane.astype(np.uint8))
        return planes


class ImageStatistics:
    """
    Computes quality metrics comparing original vs. enhanced images.

    Exer 12 — statistical analysis (mean, std, PSNR, SSIM proxy)
    """

    def compute(self, original: np.ndarray,
                enhanced: np.ndarray) -> dict:
        """
        Args:
            original : BGR uint8 original image
            enhanced : BGR uint8 enhanced image

        Returns:
            Dictionary of metric names → values
        """
        orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY).astype(np.float64)
        enh_gray  = cv2.cvtColor(enhanced,  cv2.COLOR_BGR2GRAY).astype(np.float64)

        mse = np.mean((orig_gray - enh_gray) ** 2)
        psnr = (10 * np.log10(255**2 / mse)) if mse > 0 else float('inf')

        # Simplified SSIM (luminance + structure component)
        mu1, mu2 = orig_gray.mean(), enh_gray.mean()
        sigma1 = orig_gray.std()
        sigma2 = enh_gray.std()
        sigma12 = np.mean((orig_gray - mu1) * (enh_gray - mu2))
        c1, c2 = 6.5025, 58.5225
        ssim = ((2*mu1*mu2 + c1) * (2*sigma12 + c2)) / \
               ((mu1**2 + mu2**2 + c1) * (sigma1**2 + sigma2**2 + c2))

        return {
            "Original Mean":    round(float(orig_gray.mean()), 2),
            "Enhanced Mean":    round(float(enh_gray.mean()),  2),
            "Original Std Dev": round(float(orig_gray.std()),  2),
            "Enhanced Std Dev": round(float(enh_gray.std()),   2),
            "MSE":              round(float(mse),               4),
            "PSNR (dB)":        round(float(psnr),              2),
            "SSIM":             round(float(ssim),              4),
        }

    def compute_roi(self, original: np.ndarray,
                    enhanced: np.ndarray,
                    x1: int, y1: int,
                    x2: int, y2: int) -> dict:
        """
        Compute quality metrics on a selected region of interest.

        Args:
            original, enhanced : BGR uint8 images
            x1, y1, x2, y2     : ROI bounding box (pixel coords)

        Returns:
            Dictionary of metric names → values
        """
        x1, x2 = min(x1, x2), max(x1, x2)
        y1, y2 = min(y1, y2), max(y1, y2)
        h, w = original.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return {}
        orig_roi = original[y1:y2, x1:x2]
        enh_roi  = enhanced[y1:y2, x1:x2]
        stats = self.compute(orig_roi, enh_roi)
        stats["ROI"] = f"({x1},{y1})–({x2},{y2})"
        stats["ROI Size"] = f"{x2-x1}×{y2-y1} px"
        return stats


class IntensitySlicer:
    """
    Highlights a specific grayscale intensity range
    with a user-defined color (Exercise 12).
    """

    def slice(self, bgr_img: np.ndarray,
              lower: int = 100,
              upper: int = 200,
              color: tuple = (0, 0, 255)) -> np.ndarray:
        """
        Args:
            bgr_img : Input BGR uint8 image
            lower   : Lower intensity bound (0-255)
            upper   : Upper intensity bound (0-255)
            color   : BGR color tuple for highlighting

        Returns:
            BGR uint8 image with highlighted intensity range
        """
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        mask = cv2.inRange(gray, lower, upper)
        result = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        result[mask > 0] = color
        return result


# ─────────────────────────────────────────────────
#  MAIN PIPELINE ORCHESTRATOR
# ─────────────────────────────────────────────────

class ColorSensePipeline:
    """
    Orchestrates all processing stages in sequence.

    Stage order:
      1. Median filter     (noise removal)
      2. Wiener restore    (deconvolution)
      3. CVD simulation    (Brettel model)
      4. Confusion mask    (|R-G| thresholding + morphology)
      5. Selective recolor (LUT hue-shift inside mask)
      6. Edge detection    (Sobel + Canny)
      7. Edge overlay      (structural preservation)
      8. CLAHE             (contrast enhancement)
      9. Sharpening        (Laplacian kernel)
    """

    def __init__(self):
        self.simulator   = CVDSimulator()
        self.masker      = ConfusionMaskGenerator()
        self.recolorer   = SelectiveRecolorer()
        self.edge_keeper = EdgePreserver()
        self.restorer    = ImageRestorer()
        self.enhancer    = ContrastEnhancer()
        self.fft         = FFTAnalyzer()
        self.compressor  = DCTCompressor()
        self.slicer      = BitPlaneSlicer()
        self.slicer_i    = IntensitySlicer()
        self.stats_calc  = ImageStatistics()

    def run(self, bgr_img: np.ndarray,
            cvd_type: str = "protanopia",
            mask_threshold: int = 30,
            edge_strength: float = 0.35,
            quality: float = 0.15,
            contrast_method: str = "clahe") -> dict:
        """
        Run the complete pipeline on an input image.

        Returns:
            Dictionary with all intermediate and final results.
        """
        t0 = time.perf_counter()

        # Stage 1-2: Restoration
        denoised = self.restorer.median_filter(bgr_img, ksize=3)
        denoised = self.restorer.mean_filter(denoised, ksize=3)
        gray_for_wiener = cv2.cvtColor(denoised, cv2.COLOR_BGR2GRAY)
        wiener_gray = self.restorer.wiener_restore(gray_for_wiener)
        wiener_bgr  = cv2.cvtColor(wiener_gray, cv2.COLOR_GRAY2BGR)
        # Blend wiener output subtly (don't fully remove color)
        restored = cv2.addWeighted(denoised, 0.8, wiener_bgr, 0.2, 0)

        # Stage 3: CVD simulation
        simulated = self.simulator.simulate(bgr_img, cvd_type)

        # Stage 4: Confusion mask
        mask = self.masker.generate(bgr_img, threshold=mask_threshold)

        # Stage 5: Selective recoloring
        recolored = self.recolorer.recolor(restored, mask)

        # Stage 6-7: Edge detection & overlay
        gray_orig = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        sobel_map  = self.edge_keeper.detect_sobel(gray_orig)
        canny_map  = self.edge_keeper.detect_canny(gray_orig)
        edge_combined = cv2.addWeighted(sobel_map, 0.5, canny_map, 0.5, 0)
        with_edges = self.edge_keeper.overlay_edges(recolored,
                                                    edge_combined,
                                                    strength=edge_strength)

        # Stage 8-9: Contrast enhancement + sharpen
        clahe_result = self.enhancer.enhance(with_edges,
                                             method=contrast_method)
        final_output = self.restorer.sharpen(clahe_result)

        # Analysis modules
        fft_spectrum           = self.fft.compute_spectrum(bgr_img)
        fft_1d_spectrum        = self.fft.compute_1d_spectrum(bgr_img)
        compressed, comp_ratio = self.compressor.compress(bgr_img, quality)
        bit_planes             = self.slicer.slice_planes(bgr_img)
        stats                  = self.stats_calc.compute(bgr_img, final_output)

        elapsed = round((time.perf_counter() - t0) * 1000, 1)

        return {
            "original":        bgr_img,
            "simulated":       simulated,
            "confusion_mask":  mask,
            "sobel_map":       sobel_map,
            "canny_map":       canny_map,
            "enhanced":        final_output,
            "fft_spectrum":    fft_spectrum,
            "fft_1d_spectrum": fft_1d_spectrum,
            "compressed":      compressed,
            "comp_ratio":      comp_ratio,
            "bit_planes":      bit_planes,
            "stats":           stats,
            "elapsed_ms":      elapsed,
        }

    def process_frame(self, bgr_img: np.ndarray,
                      cvd_type: str = "protanopia",
                      mask_threshold: int = 30,
                      edge_strength: float = 0.35,
                      contrast_method: str = "clahe") -> tuple:
        """
        Simplified pipeline for real-time camera use.
        Skips Wiener filter and all analysis stages (FFT, DCT, stats).
        Returns (enhanced_frame, simulated_frame).
        """
        denoised = self.restorer.median_filter(bgr_img, ksize=3)
        denoised = self.restorer.mean_filter(denoised, ksize=3)
        simulated = self.simulator.simulate(bgr_img, cvd_type)
        mask = self.masker.generate(bgr_img, threshold=mask_threshold)
        recolored = self.recolorer.recolor(denoised, mask)
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        sobel = self.edge_keeper.detect_sobel(gray)
        canny = self.edge_keeper.detect_canny(gray)
        edges = cv2.addWeighted(sobel, 0.5, canny, 0.5, 0)
        with_edges = self.edge_keeper.overlay_edges(recolored, edges,
                                                     strength=edge_strength)
        clahe = self.enhancer.enhance(with_edges,
                                       method=contrast_method)
        final = self.restorer.sharpen(clahe)
        return final, simulated


# ─────────────────────────────────────────────────
#  HISTOGRAM GENERATOR
# ─────────────────────────────────────────────────

class HistogramGenerator:
    """
    Generates a side-by-side RGB histogram comparison.

    Exer 3 — histogram analysis
    """

    def generate(self, original: np.ndarray,
                 enhanced: np.ndarray) -> np.ndarray:
        """
        Creates a Matplotlib figure with histograms for R, G, B channels
        of both original and enhanced images.

        Returns:
            BGR uint8 image of the histogram figure
        """
        fig = plt.figure(figsize=(10, 5), facecolor='#1a1a2e')
        gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.35)

        channels   = ['Red', 'Green', 'Blue']
        colors     = ['#e74c3c', '#2ecc71', '#3498db']
        cv_channels= [2, 1, 0]  # BGR order

        for col, (name, color, ch) in enumerate(
                zip(channels, colors, cv_channels)):
            # Original
            ax1 = fig.add_subplot(gs[0, col])
            hist_orig = cv2.calcHist([original], [ch], None, [256], [0, 256])
            ax1.fill_between(range(256), hist_orig.flatten(),
                             color=color, alpha=0.7)
            ax1.set_title(f"Orig {name}", color='white', fontsize=8)
            ax1.set_facecolor('#0f0f23')
            ax1.tick_params(colors='gray', labelsize=6)
            for spine in ax1.spines.values():
                spine.set_edgecolor('#444')

            # Enhanced
            ax2 = fig.add_subplot(gs[1, col])
            hist_enh = cv2.calcHist([enhanced], [ch], None, [256], [0, 256])
            ax2.fill_between(range(256), hist_enh.flatten(),
                             color=color, alpha=0.7)
            ax2.set_title(f"Enh. {name}", color='white', fontsize=8)
            ax2.set_facecolor('#0f0f23')
            ax2.tick_params(colors='gray', labelsize=6)
            for spine in ax2.spines.values():
                spine.set_edgecolor('#444')

        fig.suptitle("Histogram Comparison — Original vs Enhanced",
                     color='white', fontsize=10, y=0.98)

        # Render to numpy array
        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(h_px, w_px, 4)
        plt.close(fig)

        return cv2.cvtColor(buf, cv2.COLOR_RGBA2BGR)


# ─────────────────────────────────────────────────
#  GUI APPLICATION
# ─────────────────────────────────────────────────

class ColorSenseApp:
    """
    Main Tkinter GUI application.

    Layout:
    ┌────────────────────────────────────────────────┐
    │  Header bar                                    │
    ├──────────────┬─────────────────────────────────┤
    │  Left Panel  │  Right Panel (tabbed outputs)   │
    │  Controls    │  Preview / Analysis tabs         │
    ├──────────────┴─────────────────────────────────┤
    │  Status bar                                    │
    └────────────────────────────────────────────────┘
    """

    def __init__(self, root: tk.Tk):
        self.root    = root
        self.pipeline = ColorSensePipeline()
        self.hist_gen = HistogramGenerator()

        # State
        self.original_bgr: np.ndarray | None = None
        self.results: dict | None = None
        self.current_view = tk.StringVar(value="enhanced")

        # ROI selection state
        self.roi_active = False
        self.roi_coords: tuple | None = None
        self.roi_start: tuple | None = None
        self.roi_rect_id: int | None = None

        # Intensity slicing state
        self.slice_result: np.ndarray | None = None

        # Camera state
        self.camera_active = False
        self.camera_buffer: np.ndarray | None = None
        self.camera_raw_buffer: np.ndarray | None = None
        self.camera_sim_buffer: np.ndarray | None = None
        self.current_fps = 0
        self.camera_index = 0
        self.camera_capture: cv2.VideoCapture | None = None

        self._setup_window()
        self._build_ui()

    # ── Window setup ─────────────────────────────

    def _setup_window(self):
        self.root.title(APP_TITLE)
        self.root.configure(bg="#0d0d1a")
        self.root.geometry("1400x900")
        self.root.minsize(1100, 750)

        # Custom ttk styles
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure("TNotebook",
                        background="#0d0d1a", borderwidth=0)
        style.configure("TNotebook.Tab",
                        background="#1a1a2e", foreground="#8888aa",
                        padding=[16, 8], font=("Consolas", 12))
        style.map("TNotebook.Tab",
                  background=[("selected", "#252545")],
                  foreground=[("selected", "#c8c8ff")])
        style.configure("TFrame", background="#0d0d1a")
        style.configure("TSeparator", background="#2a2a4a")

    # ── UI Builder ───────────────────────────────

    def _build_ui(self):
        # ── Header ──
        header = tk.Frame(self.root, bg="#12122a", height=64)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        tk.Label(header, text="🎨  Peek-A-Hue",
                 bg="#12122a", fg="#c8c8ff",
                 font=("Consolas", 18, "bold")).pack(side="left", padx=20, pady=10)
        tk.Label(header,
                 text="Real-time CVD Image Enhancement — Protanopia & Deuteranopia",
                 bg="#12122a", fg="#666688",
                 font=("Consolas", 12)).pack(side="left", padx=6, pady=10)

        # ── Commands strip (always-visible, shows all commands) ──
        cmds_frame = tk.Frame(self.root, bg="#0a0a18", height=44)
        cmds_frame.pack(fill="x", side="top")
        cmds_frame.pack_propagate(False)
        cmds_text = tk.Text(cmds_frame, height=2, bg="#0a0a18", fg="#5566aa",
                            font=("Consolas", 8), wrap="word", relief="flat",
                            highlightthickness=0, bd=0)
        cmds_text.pack(fill="both", expand=True, padx=12, pady=3)
        cmds_text.insert("1.0",
            "📂 Load — Import file  ·  📷 Camera — Live capture  ·  "
            "👁 CVD — Simulate blindness  ·  ✨ Enhance — Adaptive recolor  ·  "
            "🤖 AI Assist — AI enhancement  ·  📐 Edges — Preserve edges  ·  "
            "📊 Histogram — Contrast graph  ·  🌊 FFT — Frequency analysis  ·  "
            "🔢 BitPlane — Binary layers  ·  🎯 Slice — Detect confusion  ·  "
            "📏 Sobel — Gradient edges  ·  ✂ Edge — Sharp edges  ·  "
            "🗜 Compress — Compress output  ·  📈 Stats — Image metrics  ·  "
            "🔄 Toggle — Compare results  ·  💾 Save — Export output  ·  "
            "⚙ Settings — System options  ·  ❓ Help — Usage guide  ·  "
            "🚪 Exit — Close app"
        )
        cmds_text.config(state="disabled")

        # ── Main body ──
        body = tk.Frame(self.root, bg="#0d0d1a")
        body.pack(fill="both", expand=True, padx=8, pady=6)
        body.grid_columnconfigure(0, weight=0, minsize=260)
        body.grid_columnconfigure(1, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # Left panel — scrollable
        left_container = tk.Frame(body, bg="#12122a")
        left_container.grid(row=0, column=0, sticky="nsew")
        left_container.grid_rowconfigure(0, weight=1)
        left_container.grid_columnconfigure(0, weight=1)

        left_canvas = tk.Canvas(left_container, bg="#12122a",
                                highlightthickness=0)
        left_scroll = tk.Scrollbar(left_container, orient="vertical",
                                   command=left_canvas.yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)

        left_canvas.grid(row=0, column=0, sticky="nsew")
        left_scroll.grid(row=0, column=1, sticky="ns")

        left_inner = tk.Frame(left_canvas, bg="#12122a")

        def _conf_inner(event):
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))
            left_canvas.itemconfig("inner", width=left_canvas.winfo_width())

        left_inner.bind("<Configure>", _conf_inner)
        left_canvas.create_window((0, 0), window=left_inner,
                                  anchor="nw", tags="inner")

        self._build_controls(left_inner)

        def _on_mwheel(event):
            left_canvas.yview_scroll(int(-1 * event.delta / 120), "units")

        for widget in (left_canvas, left_inner):
            widget.bind("<Enter>", lambda e: left_canvas.bind_all("<MouseWheel>", _on_mwheel))
            widget.bind("<Leave>", lambda e: left_canvas.unbind_all("<MouseWheel>"))

        # Right panel (tabbed outputs)
        right = tk.Frame(body, bg="#0d0d1a")
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self._build_output_tabs(right)

        # ── Status bar ──
        self.status_var = tk.StringVar(value="Ready — load an image to begin.")
        status = tk.Frame(self.root, bg="#0a0a18", height=32)
        status.pack(fill="x", side="bottom")
        status.pack_propagate(False)
        tk.Label(status, textvariable=self.status_var,
                 bg="#0a0a18", fg="#5566aa",
                 font=("Consolas", 11), anchor="w").pack(
                     side="left", padx=12, pady=4)

    def _build_controls(self, parent):
        """Build the left-side control panel."""
        pad = {"padx": 14, "pady": 4}

        def section_label(text):
            tk.Label(parent, text=text, bg="#12122a", fg="#6677cc",
                     font=("Consolas", 11, "bold"), anchor="w").pack(
                         fill="x", padx=14, pady=(14, 2))
            tk.Frame(parent, bg="#2a2a4a", height=1).pack(
                fill="x", padx=14, pady=(0, 6))

        # ── Load image ──
        section_label("INPUT")
        tk.Button(parent, text="📂  Load Image",
                  bg="#1e1e40", fg="#aaaaee",
                  font=("Consolas", 12), relief="flat",
                  activebackground="#2a2a55", activeforeground="#ffffff",
                  cursor="hand2", command=self._load_image).pack(
                      fill="x", **pad)

        self.filename_label = tk.Label(
            parent, text="No file loaded",
            bg="#12122a", fg="#444466",
            font=("Consolas", 10), anchor="w", wraplength=260)
        self.filename_label.pack(fill="x", padx=14, pady=(0, 4))

        # ── CVD type ──
        section_label("CVD TYPE")
        self.cvd_type = tk.StringVar(value="protanopia")
        for val, label in [("protanopia", "Protanopia (no red cones)"),
                            ("deuteranopia", "Deuteranopia (no green cones)")]:
            tk.Radiobutton(
                parent, text=label, variable=self.cvd_type,
                value=val, bg="#12122a", fg="#9999cc",
                selectcolor="#1e1e40", activebackground="#12122a",
                font=("Consolas", 11), anchor="w").pack(fill="x", padx=14)

        # ── Sliders ──
        section_label("PARAMETERS")

        self.threshold_var = tk.IntVar(value=30)
        self._slider(parent, "Confusion threshold",
                     self.threshold_var, 10, 80)

        self.edge_strength_var = tk.DoubleVar(value=0.35)
        self._slider(parent, "Edge overlay strength",
                     self.edge_strength_var, 0.0, 1.0, resolution=0.05)

        self.quality_var = tk.DoubleVar(value=0.15)
        self._slider(parent, "DCT quality (compression)",
                     self.quality_var, 0.05, 0.5, resolution=0.05)

        # ── Contrast Method ──
        section_label("CONTRAST METHOD")
        self.contrast_method = tk.StringVar(value="clahe")
        for val, label in [("clahe", "CLAHE (Adaptive)"),
                            ("equalize", "Histogram Equalization"),
                            ("stretch", "Contrast Stretching")]:
            tk.Radiobutton(
                parent, text=label, variable=self.contrast_method,
                value=val, bg="#12122a", fg="#9999cc",
                selectcolor="#1e1e40", activebackground="#12122a",
                font=("Consolas", 11), anchor="w").pack(fill="x", padx=14)

        # ── View toggle ──
        section_label("VIEW MODE")
        for val, label in [("original",  "Original"),
                            ("simulated", "CVD Simulation"),
                            ("enhanced",  "Enhanced Result")]:
            tk.Radiobutton(
                parent, text=label, variable=self.current_view,
                value=val, bg="#12122a", fg="#9999cc",
                selectcolor="#1e1e40", activebackground="#12122a",
                font=("Consolas", 11), anchor="w",
                command=self._refresh_preview).pack(fill="x", padx=14)

        # ── Process button ──
        tk.Frame(parent, bg="#12122a", height=10).pack()
        self.run_btn = tk.Button(
            parent, text="▶  Run Pipeline",
            bg="#2233aa", fg="#ffffff",
            font=("Consolas", 13, "bold"), relief="flat",
            activebackground="#3344cc", activeforeground="#ffffff",
            cursor="hand2", state="disabled",
            command=self._run_pipeline)
        self.run_btn.pack(fill="x", padx=14, pady=8)

        # ── Save button ──
        self.save_btn = tk.Button(
            parent, text="💾  Save Enhanced Image",
            bg="#1a2a1a", fg="#88cc88",
            font=("Consolas", 12), relief="flat",
            activebackground="#2a3a2a", activeforeground="#aaffaa",
            cursor="hand2", state="disabled",
            command=self._save_output)
        self.save_btn.pack(fill="x", padx=14, pady=4)

        # ── Camera ──
        section_label("CAMERA")
        self.camera_btn = tk.Button(
            parent, text="📷  Start Camera",
            bg="#1e3a1e", fg="#88ee88",
            font=("Consolas", 12), relief="flat",
            activebackground="#2a5a2a", activeforeground="#ccffcc",
            cursor="hand2",
            command=self._toggle_camera)
        self.camera_btn.pack(fill="x", padx=14, pady=4)

        self.snapshot_btn = tk.Button(
            parent, text="📸  Take Snapshot",
            bg="#3a3a1e", fg="#eeee88",
            font=("Consolas", 12), relief="flat",
            activebackground="#5a5a2a", activeforeground="#ffffcc",
            cursor="hand2", state="disabled",
            command=self._take_snapshot)
        self.snapshot_btn.pack(fill="x", padx=14, pady=4)

        self.fps_var = tk.StringVar(value="")
        tk.Label(parent, textvariable=self.fps_var,
                 bg="#12122a", fg="#55aa55",
                 font=("Consolas", 11)).pack(fill="x", padx=14, pady=(0, 6))

        self.cam_switch_btn = tk.Button(
            parent, text="🔄  Switch to Back Camera",
            bg="#2a2a3e", fg="#9999bb",
            font=("Consolas", 10), relief="flat",
            activebackground="#3a3a55", activeforeground="#ccccff",
            cursor="hand2", state="disabled",
            command=self._switch_camera)
        self.cam_switch_btn.pack(fill="x", padx=14, pady=(0, 6))

        # ── Voice Control ──
        section_label("VOICE CONTROL")
        self.voice_enabled_var = tk.BooleanVar(value=False)
        self.voice_btn = tk.Button(
            parent, text="🎙️  Start Voice Control",
            bg="#1e1e40", fg="#aaaaee",
            font=("Consolas", 12), relief="flat",
            activebackground="#2a2a55", activeforeground="#ffffff",
            cursor="hand2",
            command=self._toggle_voice_control)
        self.voice_btn.pack(fill="x", padx=14, pady=4)

        # ── Timing display ──
        self.timing_var = tk.StringVar(value="")
        tk.Label(parent, textvariable=self.timing_var,
                 bg="#12122a", fg="#555577",
                 font=("Consolas", 11)).pack(fill="x", padx=14, pady=6)

    def _slider(self, parent, label, variable, from_, to_,
                resolution=1):
        tk.Label(parent, text=label, bg="#12122a", fg="#777799",
                 font=("Consolas", 10), anchor="w").pack(
                     fill="x", padx=14)
        tk.Scale(parent, variable=variable, from_=from_, to=to_,
                 orient="horizontal", resolution=resolution,
                 bg="#12122a", fg="#9999cc", troughcolor="#1a1a30",
                 highlightthickness=0, sliderlength=14,
                 font=("Consolas", 10)).pack(fill="x", padx=14, pady=(0, 4))

    def _build_output_tabs(self, parent):
        """Build the tabbed output panel on the right."""
        nb = ttk.Notebook(parent)
        nb.pack(fill="both", expand=True)
        self.notebook = nb
        nb.bind("<<NotebookTabChanged>>", self._on_tab_changed)

        # Tab 1: Image preview
        tab_preview = ttk.Frame(nb)
        nb.add(tab_preview, text="  Preview  ")
        self._build_preview_tab(tab_preview)

        # Tab 2: Histogram
        tab_hist = ttk.Frame(nb)
        nb.add(tab_hist, text="  Histograms  ")
        self._build_image_tab(tab_hist, "hist_canvas")

        # Tab 3: FFT spectrum
        tab_fft = ttk.Frame(nb)
        nb.add(tab_fft, text="  FFT Spectrum  ")
        self._build_fft_tab(tab_fft)

        # Tab 4: Edge maps
        tab_edges = ttk.Frame(nb)
        nb.add(tab_edges, text="  Edge Maps  ")
        self._build_edge_tab(tab_edges)

        # Tab 5: Bit planes
        tab_bits = ttk.Frame(nb)
        nb.add(tab_bits, text="  Bit Planes  ")
        self._build_image_tab(tab_bits, "bits_canvas")

        # Tab 6: Compression
        tab_comp = ttk.Frame(nb)
        nb.add(tab_comp, text="  Compression  ")
        self._build_image_tab(tab_comp, "comp_canvas")

        # Tab 7: Confusion Mask
        tab_mask = ttk.Frame(nb)
        nb.add(tab_mask, text="  Confusion Mask  ")
        self._build_image_tab(tab_mask, "mask_canvas")

        # Tab 8: Intensity Slicing
        tab_slice = ttk.Frame(nb)
        nb.add(tab_slice, text="  Intensity Slicing  ")
        self._build_intensity_slicing_tab(tab_slice)

        # Tab 9: Statistics
        tab_stats = ttk.Frame(nb)
        nb.add(tab_stats, text="  Statistics  ")
        self._build_stats_tab(tab_stats)

    def _build_preview_tab(self, parent):
        """Main preview canvas with the toggle view."""
        self.preview_canvas = tk.Canvas(
            parent, bg="#080818", highlightthickness=0)
        self.preview_canvas.pack(fill="both", expand=True, padx=6, pady=6)

        # ROI mouse bindings
        self.preview_canvas.bind("<ButtonPress-1>", self._roi_press)
        self.preview_canvas.bind("<B1-Motion>", self._roi_drag)
        self.preview_canvas.bind("<ButtonRelease-1>", self._roi_release)

    def _build_image_tab(self, parent, attr_name):
        """Generic single-canvas tab for analysis images."""
        canvas = tk.Canvas(parent, bg="#080818", highlightthickness=0)
        canvas.pack(fill="both", expand=True, padx=6, pady=6)
        setattr(self, attr_name, canvas)

    def _build_edge_tab(self, parent):
        """Two-up display: Sobel (left) + Canny (right)."""
        frame = tk.Frame(parent, bg="#080818")
        frame.pack(fill="both", expand=True, padx=6, pady=6)
        frame.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(0, weight=1)

        self.sobel_canvas = tk.Canvas(frame, bg="#080818",
                                      highlightthickness=0)
        self.sobel_canvas.grid(row=0, column=0, sticky="nsew", padx=(0, 3))

        self.canny_canvas = tk.Canvas(frame, bg="#080818",
                                      highlightthickness=0)
        self.canny_canvas.grid(row=0, column=1, sticky="nsew", padx=(3, 0))

        self.sobel_img_ref = None
        self.canny_img_ref = None

    def _build_fft_tab(self, parent):
        """Two-row layout: 2D spectrum (top) + 1D line plot (bottom)."""
        frame = tk.Frame(parent, bg="#080818")
        frame.pack(fill="both", expand=True, padx=6, pady=6)
        frame.rowconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)
        frame.columnconfigure(0, weight=1)

        # 2D FFT
        top = tk.Frame(frame, bg="#080818")
        top.grid(row=0, column=0, sticky="nsew", pady=(0, 3))
        top.columnconfigure(0, weight=1)
        top.rowconfigure(1, weight=1)
        tk.Label(top, text="2D FFT Spectrum", bg="#080818", fg="#8888aa",
                 font=("Consolas", 10)).grid(row=0, column=0, sticky="w")
        self.fft_2d_canvas = tk.Canvas(top, bg="#080818",
                                       highlightthickness=0)
        self.fft_2d_canvas.grid(row=1, column=0, sticky="nsew")

        # 1D FFT
        bot = tk.Frame(frame, bg="#080818")
        bot.grid(row=1, column=0, sticky="nsew", pady=(3, 0))
        bot.columnconfigure(0, weight=1)
        bot.rowconfigure(1, weight=1)
        tk.Label(bot, text="1D FFT (Row Average)", bg="#080818", fg="#8888aa",
                 font=("Consolas", 10)).grid(row=0, column=0, sticky="w")
        self.fft_1d_canvas = tk.Canvas(bot, bg="#080818",
                                       highlightthickness=0)
        self.fft_1d_canvas.grid(row=1, column=0, sticky="nsew")

    def _build_intensity_slicing_tab(self, parent):
        """Controls + canvas for Exercise 12 intensity slicing."""
        frame = tk.Frame(parent, bg="#0d0d1a")
        frame.pack(fill="both", expand=True, padx=10, pady=10)
        frame.columnconfigure(0, weight=0, minsize=220)
        frame.columnconfigure(1, weight=1)
        frame.rowconfigure(0, weight=1)

        # Left controls
        ctrl = tk.Frame(frame, bg="#12122a")
        ctrl.grid(row=0, column=0, sticky="ns", padx=(0, 8))
        tk.Label(ctrl, text="Intensity Slicing",
                 bg="#12122a", fg="#aaaaee",
                 font=("Consolas", 13, "bold")).pack(
                     anchor="w", padx=12, pady=(12, 8))

        self.slice_lower = tk.IntVar(value=100)
        self.slice_upper = tk.IntVar(value=200)
        self.slice_color = tk.StringVar(value="#ff0000")

        tk.Label(ctrl, text="Lower Threshold",
                 bg="#12122a", fg="#777799",
                 font=("Consolas", 10), anchor="w").pack(
                     fill="x", padx=12)
        tk.Scale(ctrl, variable=self.slice_lower, from_=0, to=255,
                 orient="horizontal", bg="#12122a", fg="#9999cc",
                 troughcolor="#1a1a30", highlightthickness=0,
                 sliderlength=14, font=("Consolas", 10)).pack(
                     fill="x", padx=12, pady=(0, 6))

        tk.Label(ctrl, text="Upper Threshold",
                 bg="#12122a", fg="#777799",
                 font=("Consolas", 10), anchor="w").pack(
                     fill="x", padx=12)
        tk.Scale(ctrl, variable=self.slice_upper, from_=0, to=255,
                 orient="horizontal", bg="#12122a", fg="#9999cc",
                 troughcolor="#1a1a30", highlightthickness=0,
                 sliderlength=14, font=("Consolas", 10)).pack(
                     fill="x", padx=12, pady=(0, 6))

        self.slice_swatch = tk.Canvas(ctrl, width=60, height=30,
                                       bg="#ff0000", highlightthickness=1,
                                       highlightbackground="#444")
        self.slice_swatch.pack(anchor="w", padx=12, pady=6)
        self.slice_swatch.bind("<Button-1>",
                                lambda e: self._pick_slice_color())

        tk.Button(ctrl, text="Apply Slicing",
                  bg="#1e1e40", fg="#aaaaee",
                  font=("Consolas", 12), relief="flat",
                  activebackground="#2a2a55", activeforeground="#ffffff",
                  command=self._apply_intensity_slice).pack(
                      fill="x", padx=12, pady=6)

        tk.Button(ctrl, text="Reset",
                  bg="#2a2a1e", fg="#aaaa88",
                  font=("Consolas", 12), relief="flat",
                  activebackground="#3a3a2a", activeforeground="#ffffcc",
                  command=self._reset_intensity_slice).pack(
                      fill="x", padx=12, pady=(0, 12))

        # Right canvas
        self.slice_canvas = tk.Canvas(frame, bg="#080818",
                                      highlightthickness=0)
        self.slice_canvas.grid(row=0, column=1, sticky="nsew")

    def _build_stats_tab(self, parent):
        """Statistics display as a styled table."""
        frame = tk.Frame(parent, bg="#0d0d1a")
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        # Header row with ROI button
        hdr = tk.Frame(frame, bg="#0d0d1a")
        hdr.pack(fill="x", pady=(0, 12))
        tk.Label(hdr, text="Image Quality Statistics",
                 bg="#0d0d1a", fg="#aaaaee",
                 font=("Consolas", 14, "bold")).pack(side="left")
        self.roi_clear_btn = tk.Button(
            hdr, text="Clear ROI", bg="#2a2a1e", fg="#aaaa88",
            font=("Consolas", 10), relief="flat",
            activebackground="#3a3a2a", activeforeground="#ffffcc",
            state="disabled", command=self._clear_roi)
        self.roi_clear_btn.pack(side="right", padx=(10, 0))

        self.stats_frame = tk.Frame(frame, bg="#0d0d1a")
        self.stats_frame.pack(fill="x")
        self._render_stats_placeholder()

    def _render_stats_placeholder(self):
        for w in self.stats_frame.winfo_children():
            w.destroy()
        tk.Label(self.stats_frame,
                 text="Run the pipeline to see statistics.",
                 bg="#0d0d1a", fg="#333355",
                 font=("Consolas", 12)).pack(anchor="w")

    # ── Actions ──────────────────────────────────

    def _load_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
                       ("All files", "*.*")])
        if not path:
            return

        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Error", f"Could not read image:\n{path}")
            return

        # Resize if very large (keep aspect ratio, max 2000px wide)
        h, w = img.shape[:2]
        if w > 2000:
            scale = 2000 / w
            img = cv2.resize(img, (2000, int(h * scale)),
                             interpolation=cv2.INTER_AREA)

        self.original_bgr = img
        self.results = None
        fname = os.path.basename(path)
        self.filename_label.config(text=fname)
        self.run_btn.config(state="normal")
        self.save_btn.config(state="disabled")
        self.timing_var.set("")

        self._show_on_canvas(self.preview_canvas, img)
        self._set_status(f"Loaded: {fname}  ({img.shape[1]}×{img.shape[0]} px)")

    def _run_pipeline(self):
        if self.original_bgr is None:
            return
        if getattr(self, '_pipeline_running', False):
            return
        self._pipeline_running = True

        self.run_btn.config(state="disabled", text="⏳  Processing…")
        self._set_status("Running Peek-A-Hue pipeline…")

        def worker():
            try:
                results = self.pipeline.run(
                    self.original_bgr,
                    cvd_type=self.cvd_type.get(),
                    mask_threshold=self.threshold_var.get(),
                    edge_strength=self.edge_strength_var.get(),
                    quality=self.quality_var.get(),
                    contrast_method=self.contrast_method.get()
                )
                hist_img = self.hist_gen.generate(
                    results["original"], results["enhanced"])
                results["histogram"] = hist_img

                # Bit-plane montage
                planes = results["bit_planes"]
                bits_montage = self._make_bit_montage(planes)
                results["bits_montage"] = bits_montage

                # Confusion mask overlay
                results["confusion_overlay"] = self._make_confusion_overlay(
                    results["original"], results["confusion_mask"])

                self.root.after(0, lambda: self._on_pipeline_done(results))
            except Exception as e:
                tb = traceback.format_exc()
                self.root.after(0, lambda err=str(e), tb=tb: self._on_pipeline_error(err, tb))

        threading.Thread(target=worker, daemon=True).start()

    def _on_pipeline_done(self, results: dict):
        self.results = results
        ms = results["elapsed_ms"]
        self._pipeline_running = False
        self.run_btn.config(state="normal", text="▶  Run Pipeline")
        self.save_btn.config(state="normal")
        self.timing_var.set(f"⏱  {ms} ms")

        # Update all canvases
        self._refresh_preview()
        self._show_on_canvas(self.hist_canvas,   results["histogram"])
        self._show_on_canvas(self.fft_2d_canvas, results["fft_spectrum"])
        self._show_on_canvas(self.fft_1d_canvas, results["fft_1d_spectrum"])
        self._show_on_canvas(self.comp_canvas,   results["compressed"])
        self._show_on_canvas(self.bits_canvas,   results["bits_montage"])
        self._show_on_canvas(self.sobel_canvas,  results["sobel_map"],
                             is_gray=True)
        self._show_on_canvas(self.canny_canvas,  results["canny_map"],
                             is_gray=True)
        self._show_on_canvas(self.mask_canvas,   results["confusion_overlay"])

        # Reset ROI on new pipeline run
        if self.roi_active:
            self._clear_roi()
        self._update_stats_table(results["stats"])

        speed = "✅ FAST" if ms < 500 else "⚠️  SLOW"
        self._set_status(
            f"Pipeline complete — {ms} ms  {speed}  |  "
            f"CVD: {self.cvd_type.get()}  |  "
            f"Compression ratio: {results['comp_ratio']}×"
        )

    def _on_pipeline_error(self, error_msg: str, traceback_str: str):
        self._pipeline_running = False
        self.run_btn.config(state="normal", text="▶  Run Pipeline")
        self._set_status(f"Pipeline error: {error_msg}")
        messagebox.showerror(
            "Pipeline Error",
            f"An error occurred during processing:\n\n{error_msg}"
        )

    def _on_tab_changed(self, event=None):
        if self.results is None:
            return
        tab_idx = self.notebook.index(self.notebook.select())
        if tab_idx == 0:
            self._refresh_preview()
        elif tab_idx == 1 and "histogram" in self.results:
            self._show_on_canvas(self.hist_canvas, self.results["histogram"])
        elif tab_idx == 2:
            if "fft_spectrum" in self.results:
                self._show_on_canvas(self.fft_2d_canvas,
                                     self.results["fft_spectrum"])
            if "fft_1d_spectrum" in self.results:
                self._show_on_canvas(self.fft_1d_canvas,
                                     self.results["fft_1d_spectrum"])
        elif tab_idx == 3:
            if "sobel_map" in self.results:
                self._show_on_canvas(self.sobel_canvas,
                                     self.results["sobel_map"], is_gray=True)
            if "canny_map" in self.results:
                self._show_on_canvas(self.canny_canvas,
                                     self.results["canny_map"], is_gray=True)
        elif tab_idx == 4 and "bits_montage" in self.results:
            self._show_on_canvas(self.bits_canvas, self.results["bits_montage"])
        elif tab_idx == 5 and "compressed" in self.results:
            self._show_on_canvas(self.comp_canvas, self.results["compressed"])
        elif tab_idx == 6 and "confusion_overlay" in self.results:
            self._show_on_canvas(self.mask_canvas, self.results["confusion_overlay"])
        elif tab_idx == 7:
            if self.slice_result is not None:
                self._show_on_canvas(self.slice_canvas, self.slice_result)
            elif self.original_bgr is not None:
                self._reset_intensity_slice()
        elif tab_idx == 8:
            if self.roi_active and self.roi_coords:
                self._update_roi_stats()
            elif self.results:
                self._update_stats_table(self.results["stats"])

    def _refresh_preview(self):
        if self.original_bgr is None:
            return
        view = self.current_view.get()
        if view == "original":
            self._show_on_canvas(self.preview_canvas, self.original_bgr)
        elif view == "simulated":
            if self.results:
                self._show_on_canvas(self.preview_canvas, self.results["simulated"])
            else:
                self._show_on_canvas(self.preview_canvas, self.original_bgr)
                self._set_status("Run the pipeline first to see CVD simulation view.")
        elif view == "enhanced":
            if self.results:
                self._show_on_canvas(self.preview_canvas, self.results["enhanced"])
            else:
                self._show_on_canvas(self.preview_canvas, self.original_bgr)
                self._set_status("Run the pipeline first to see enhanced result.")

    def _save_output(self):
        if self.results is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save Enhanced Image",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if not path:
            return
        cv2.imwrite(path, self.results["enhanced"])
        self._set_status(f"Saved: {os.path.basename(path)}")
        messagebox.showinfo("Saved", f"Enhanced image saved to:\n{path}")

    # ── Rendering helpers ─────────────────────────

    def _show_on_canvas(self, canvas: tk.Canvas,
                        bgr_img: np.ndarray,
                        is_gray: bool = False):
        """Resize and display a BGR/gray image on a Tkinter canvas."""
        cw = canvas.winfo_width()
        ch = canvas.winfo_height()
        if cw <= 1:
            cw = 600
        if ch <= 1:
            ch = 400

        if is_gray:
            if len(bgr_img.shape) == 2:
                rgb = cv2.cvtColor(bgr_img, cv2.COLOR_GRAY2RGB)
            else:
                rgb = bgr_img
        else:
            rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        h, w = rgb.shape[:2]
        scale = min(cw / w, ch / h, 1.0)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)

        pil_img = Image.fromarray(resized)
        tk_img  = ImageTk.PhotoImage(pil_img)

        canvas.delete("all")
        x0 = (cw - nw) // 2
        y0 = (ch - nh) // 2
        canvas.create_image(x0, y0, anchor="nw", image=tk_img)
        canvas._img_ref = tk_img  # prevent garbage collection

    def _make_bit_montage(self, planes: list) -> np.ndarray:
        """Arrange 8 bit planes in a 2×4 grid montage."""
        rows = []
        for r in range(2):
            row_imgs = []
            for c in range(4):
                idx = r * 4 + c
                p = planes[idx]
                labeled = cv2.copyMakeBorder(p, 20, 4, 4, 4,
                                             cv2.BORDER_CONSTANT, value=0)
                cv2.putText(labeled, f"Bit {idx} (2^{idx})",
                            (6, 14), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, 200, 1)
                row_imgs.append(labeled)
            rows.append(np.hstack(row_imgs))
        montage = np.vstack(rows)
        return cv2.cvtColor(montage, cv2.COLOR_GRAY2BGR)

    def _make_confusion_overlay(self, original: np.ndarray,
                                mask: np.ndarray) -> np.ndarray:
        overlay = original.copy()
        mask_bool = mask > 0
        overlay[mask_bool] = [0, 0, 255]  # Red (BGR)
        blended = cv2.addWeighted(original, 0.5, overlay, 0.5, 0)
        return blended

    # ── ROI handlers ──────────────────────────────

    def _roi_press(self, event):
        if self.original_bgr is None:
            return
        self.roi_start = (event.x, event.y)
        self.roi_coords = None
        if self.roi_rect_id is not None:
            self.preview_canvas.delete(self.roi_rect_id)
            self.roi_rect_id = None

    def _roi_drag(self, event):
        if self.roi_start is None:
            return
        if self.roi_rect_id is not None:
            self.preview_canvas.delete(self.roi_rect_id)
        x1, y1 = self.roi_start
        x2, y2 = event.x, event.y
        self.roi_rect_id = self.preview_canvas.create_rectangle(
            x1, y1, x2, y2, outline="#00ff88",
            width=2, dash=(4, 2))

    def _roi_release(self, event):
        if self.roi_start is None or self.original_bgr is None:
            return
        x1, y1 = self.roi_start
        x2, y2 = event.x, event.y
        # Map canvas coords to image coords
        cw = self.preview_canvas.winfo_width()
        ch = self.preview_canvas.winfo_height()
        if cw <= 1:
            cw = 600
        if ch <= 1:
            ch = 400
        h, w = self.original_bgr.shape[:2]
        scale = min(cw / w, ch / h, 1.0)
        img_w, img_h = int(w * scale), int(h * scale)
        x_off = (cw - img_w) // 2
        y_off = (ch - img_h) // 2
        # Convert to image coords
        ix1 = max(0, int((x1 - x_off) / scale))
        iy1 = max(0, int((y1 - y_off) / scale))
        ix2 = min(w, int((x2 - x_off) / scale))
        iy2 = min(h, int((y2 - y_off) / scale))
        if abs(ix2 - ix1) < 2 or abs(iy2 - iy1) < 2:
            self.roi_start = None
            return
        self.roi_coords = (ix1, iy1, ix2, iy2)
        self.roi_active = True
        self.roi_clear_btn.config(state="normal")
        if self.results is not None:
            self._update_roi_stats()
        self._set_status(
            f"ROI selected: ({ix1},{iy1})–({ix2},{iy2})  "
            f"({ix2-ix1}×{iy2-iy1} px)")
        self.roi_start = None

    def _update_roi_stats(self):
        if not self.roi_active or self.roi_coords is None \
           or self.results is None:
            return
        x1, y1, x2, y2 = self.roi_coords
        roi_stats = self.pipeline.stats_calc.compute_roi(
            self.original_bgr, self.results["enhanced"],
            x1, y1, x2, y2)
        if roi_stats:
            self._update_stats_table(roi_stats)

    def _clear_roi(self):
        self.roi_active = False
        self.roi_coords = None
        self.roi_rect_id = None
        self.roi_clear_btn.config(state="disabled")
        if self.results is not None:
            self._update_stats_table(self.results["stats"])
        self._set_status("ROI cleared — showing global statistics.")

    # ── Intensity Slicing handlers ────────────────

    def _pick_slice_color(self):
        from tkinter import colorchooser
        result = colorchooser.askcolor(
            title="Choose Highlight Color",
            initialcolor=self.slice_color.get())
        if result and result[1]:
            self.slice_color.set(result[1])
            hex_color = result[1]
            r, g, b = int(hex_color[1:3], 16), \
                      int(hex_color[3:5], 16), \
                      int(hex_color[5:7], 16)
            tk_color = f"#{r:02x}{g:02x}{b:02x}"
            self.slice_swatch.config(bg=tk_color)

    def _apply_intensity_slice(self):
        if self.original_bgr is None:
            return
        lower = self.slice_lower.get()
        upper = self.slice_upper.get()
        if lower > upper:
            lower, upper = upper, lower
            self.slice_lower.set(lower)
            self.slice_upper.set(upper)
        hex_color = self.slice_color.get()
        r = int(hex_color[1:3], 16)
        g = int(hex_color[3:5], 16)
        b = int(hex_color[5:7], 16)
        color_bgr = (b, g, r)
        slicer = IntensitySlicer()
        self.slice_result = slicer.slice(
            self.original_bgr, lower, upper, color_bgr)
        self._show_on_canvas(self.slice_canvas, self.slice_result)
        self._set_status(
            f"Intensity slice applied: [{lower}–{upper}] "
            f"highlighted with #{r:02x}{g:02x}{b:02x}")

    def _reset_intensity_slice(self):
        self.slice_result = None
        self.slice_canvas.delete("all")
        self.slice_canvas.create_text(
            self.slice_canvas.winfo_width() // 2 or 200,
            self.slice_canvas.winfo_height() // 2 or 150,
            text="Run the pipeline first, then apply a slice.",
            fill="#333355", font=("Consolas", 12))
        self._set_status("Intensity slice reset.")

    def _update_stats_table(self, stats: dict):
        for w in self.stats_frame.winfo_children():
            w.destroy()

        headers = ["Metric", "Value"]
        col_widths = [32, 16]
        bg_alt = ["#12122a", "#0f0f20"]

        # Header row
        for col, (hdr, cw) in enumerate(zip(headers, col_widths)):
            tk.Label(self.stats_frame, text=hdr, width=cw,
                     bg="#1a1a38", fg="#8888cc",
                     font=("Consolas", 12, "bold"),
                     anchor="w", padx=10, pady=6).grid(
                         row=0, column=col, sticky="ew",
                         padx=(0, 1), pady=(0, 1))

        for row_idx, (metric, value) in enumerate(stats.items(), start=1):
            bg = bg_alt[row_idx % 2]
            tk.Label(self.stats_frame, text=metric, width=col_widths[0],
                     bg=bg, fg="#9999bb",
                     font=("Consolas", 12), anchor="w",
                     padx=10, pady=6).grid(
                         row=row_idx, column=0, sticky="ew", padx=(0, 1))
            tk.Label(self.stats_frame, text=str(value), width=col_widths[1],
                     bg=bg, fg="#ccccff",
                     font=("Consolas", 12, "bold"), anchor="w",
                     padx=10, pady=6).grid(
                         row=row_idx, column=1, sticky="ew")

    def _set_status(self, msg: str):
        self.status_var.set(msg)

    def _toggle_voice_control(self):
        if not self.voice_enabled_var.get():
            # Try starting
            self.voice_btn.config(text="⏳  Initializing voice...", state="disabled")
            self._set_status("Initializing Voice Controller...")
            
            def init_voice():
                try:
                    if not hasattr(self, 'voice_controller') or self.voice_controller is None:
                        from voice_controller import VoiceController
                        self.voice_controller = VoiceController()
                    
                    # Verify microphone works
                    if not self.voice_controller.get_microphone_status():
                        self.root.after(0, lambda: self._on_voice_init_failed("Microphone is not available or not detected."))
                        return
                    
                    self.root.after(0, self._start_voice_listening)
                except Exception as e:
                    self.root.after(0, lambda: self._on_voice_init_failed(str(e)))
            
            threading.Thread(target=init_voice, daemon=True).start()
        else:
            # Stop voice control
            self._stop_voice_listening()

    def _start_voice_listening(self):
        try:
            self.voice_controller.start_listening(self._on_voice_command)
            self.voice_enabled_var.set(True)
            self.voice_btn.config(
                text="🛑  Stop Voice Control",
                bg="#401e1e", fg="#eeaaaa",
                state="normal"
            )
            self._set_status("Voice Control Active — Listening for commands...")
        except Exception as e:
            self._on_voice_init_failed(str(e))

    def _stop_voice_listening(self):
        if hasattr(self, 'voice_controller') and self.voice_controller:
            try:
                self.voice_controller.stop_listening()
            except Exception as e:
                print(f"Error stopping voice controller: {e}")
        self.voice_enabled_var.set(False)
        self.voice_btn.config(
            text="🎙️  Start Voice Control",
            bg="#1e1e40", fg="#aaaaee",
            state="normal"
        )
        self._set_status("Voice control deactivated.")

    def _on_voice_init_failed(self, error_msg):
        self.voice_enabled_var.set(False)
        self.voice_btn.config(
            text="🎙️  Start Voice Control",
            bg="#1e1e40", fg="#aaaaee",
            state="normal"
        )
        self._set_status(f"Voice Init Failed: {error_msg}")
        messagebox.showerror("Voice Control Error", f"Could not start voice control:\n\n{error_msg}")

    def _on_voice_command(self, command, raw_text):
        # Dispatch command thread-safely to GUI mainloop
        self.root.after(0, lambda: self._handle_voice_command(command, raw_text))

    def _handle_voice_command(self, command, raw_text):
        self._set_status(f"Voice Command: '{raw_text}' matched to '{command}'")
        
        if command == 'enhance':
            if self.original_bgr is not None:
                self.voice_controller.speak("Applying enhancement.")
                self._run_pipeline()
            else:
                self.voice_controller.speak("No image loaded to enhance.")
                
        elif command == 'toggle':
            current = self.current_view.get()
            if current == "enhanced":
                next_view = "simulated"
            elif current == "simulated":
                next_view = "original"
            else:
                next_view = "enhanced"
            
            self.current_view.set(next_view)
            self._refresh_preview()
            self.voice_controller.speak(f"Showing {next_view} view.")
            
        elif command == 'stats':
            self.notebook.select(8)
            self.voice_controller.speak("Showing image quality statistics.")
            
        elif command == 'reset':
            self.current_view.set("original")
            self._refresh_preview()
            self.voice_controller.speak("Reset to original image.")
            
        elif command == 'save':
            if self.results is not None:
                self.voice_controller.speak("Please choose a location to save.")
                self._save_output()
            else:
                self.voice_controller.speak("No enhanced image to save.")
                
        elif command == 'load':
            self.voice_controller.speak("Opening file browser.")
            self._load_image()

        elif command == 'preview':
            self.notebook.select(0)
            self.voice_controller.speak("Showing preview.")
            self._set_status("Switched to Preview tab.")

        elif command == 'histogram':
            self.notebook.select(1)
            self.voice_controller.speak("Showing histograms.")
            self._set_status("Switched to Histograms tab.")

        elif command == 'fft':
            self.notebook.select(2)
            self.voice_controller.speak("Showing FFT spectrum.")
            self._set_status("Switched to FFT Spectrum tab.")

        elif command == 'edgemaps':
            self.notebook.select(3)
            self.voice_controller.speak("Showing edge maps.")
            self._set_status("Switched to Edge Maps tab.")

        elif command == 'bitplane':
            self.notebook.select(4)
            self.voice_controller.speak("Showing bit planes.")
            self._set_status("Switched to Bit Planes tab.")

        elif command == 'compress':
            self.notebook.select(5)
            self.voice_controller.speak("Showing compression.")
            self._set_status("Switched to Compression tab.")

        elif command == 'confusion':
            self.notebook.select(6)
            self.voice_controller.speak("Showing confusion mask.")
            self._set_status("Switched to Confusion Mask tab.")

        elif command == 'cvd':
            raw_lower = raw_text.lower()
            if 'deuteranopia' in raw_lower or 'deuteran' in raw_lower:
                self.cvd_type.set("deuteranopia")
                self.voice_controller.speak("Switched to deuteranopia.")
            else:
                self.cvd_type.set("protanopia")
                self.voice_controller.speak("Switched to protanopia.")
            self._set_status(f"CVD type set to {self.cvd_type.get()}.")

        elif command == 'camera':
            if self.camera_active:
                self.voice_controller.speak("Camera stopped.")
                self._stop_camera()
            else:
                self.voice_controller.speak("Camera started.")
                self._start_camera()

        elif command == 'snapshot':
            if self.camera_active:
                self._take_snapshot()
                self.voice_controller.speak("Snapshot taken.")
            else:
                self.voice_controller.speak("Camera is not active.")

        elif command == 'switchcam':
            if self.camera_active:
                label = "back" if self.camera_index == 0 else "front"
                self.voice_controller.speak(f"Switching to {label} camera.")
                self._switch_camera()
            else:
                self.voice_controller.speak("Camera is not active.")

        elif command == 'color':
            text = self._get_center_color_name()
            self.voice_controller.speak(text)
            self._set_status(text)

        elif command == 'contrast':
            raw_lower = raw_text.lower()
            if 'equalize' in raw_lower or 'equal' in raw_lower:
                self.contrast_method.set("equalize")
                self.voice_controller.speak("Switched to histogram equalization.")
            elif 'stretch' in raw_lower:
                self.contrast_method.set("stretch")
                self.voice_controller.speak("Switched to contrast stretching.")
            else:
                self.contrast_method.set("clahe")
                self.voice_controller.speak("Switched to CLAHE adaptive equalization.")
            self._set_status(f"Contrast method set to {self.contrast_method.get()}.")

        elif command == 'intensity':
            self.notebook.select(7)
            self.voice_controller.speak("Showing intensity slicing tab.")

        elif command == 'help':
            cmds = (
                "Available commands: "
                "Load — opens file browser to select an image. "
                "Preview — switches to the preview tab. "
                "Camera — starts or stops the live camera view. "
                "Switch camera — flips between front and back camera. "
                "Snapshot — captures the current camera frame. "
                "Enhance — runs the image enhancement pipeline. "
                "Toggle — cycles between original, simulation, and enhanced views. "
                "Statistics — shows image quality metrics. "
                "Reset — shows the original image. "
                "Histogram — switches to histograms tab. "
                "FFT — switches to frequency spectrum tab. "
                "Edge maps — switches to Sobel and Canny edge maps. "
                "Bit plane — switches to bit planes tab. "
                "Compression — shows DCT compressed image. "
                "Confusion mask — shows recoloring region overlay. "
                "Contrast — cycles between CLAHE, equalization, and stretching. "
                "Intensity — switches to intensity slicing tab. "
                "CVD type — switches between protanopia and deuteranopia. "
                "Save — exports the enhanced image. "
                "Identify color — tells the color at the image center. "
                "Help — repeats this list. "
                "Exit — stops voice control."
            )
            threading.Thread(target=lambda: self.voice_controller.speak(cmds), daemon=True).start()
            
        elif command == 'exit':
            self._stop_voice_listening()

    def _get_center_color_name(self):
        if self.original_bgr is None:
            return "No image is loaded."
        
        h, w = self.original_bgr.shape[:2]
        cy, cx = h // 2, w // 2
        b, g, r = self.original_bgr[cy, cx]
        
        color_names = {
            "black": (0, 0, 0),
            "white": (255, 255, 255),
            "gray": (128, 128, 128),
            "red": (255, 0, 0),
            "green": (0, 255, 0),
            "blue": (0, 0, 255),
            "yellow": (255, 255, 0),
            "cyan": (0, 255, 255),
            "magenta": (255, 0, 255),
            "orange": (255, 165, 0),
            "purple": (128, 0, 128),
            "pink": (255, 192, 203),
            "brown": (165, 42, 42)
        }
        
        closest_name = "unknown"
        min_dist = float('inf')
        for name, rgb in color_names.items():
            dist = (r - rgb[0])**2 + (g - rgb[1])**2 + (b - rgb[2])**2
            if dist < min_dist:
                min_dist = dist
                closest_name = name
                
        return f"The color at the center of the image is {closest_name}. Red is {r}, green is {g}, blue is {b}."

    # ── Camera methods ────────────────────────────

    def _toggle_camera(self):
        if self.camera_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self.camera_btn.config(text="⏳  Starting camera...", state="disabled")
        self._set_status("Starting camera...")

        def init():
            try:
                cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
                if not cap.isOpened():
                    self.root.after(0, lambda: self._on_camera_error(
                        "Could not open camera. Check if it is connected."))
                    return
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.camera_capture = cap
                self.camera_active = True
                self.root.after(0, self._on_camera_started)
            except Exception as e:
                self.root.after(0, lambda: self._on_camera_error(str(e)))

        threading.Thread(target=init, daemon=True).start()

    def _on_camera_started(self):
        label = "Back" if self.camera_index == 0 else "Front"
        self.camera_btn.config(
            text="🛑  Stop Camera",
            bg="#4a1e1e", fg="#ee8888",
            state="normal")
        self.snapshot_btn.config(state="normal")
        self.cam_switch_btn.config(
            text=f"🔄  Switch to {label} Camera",
            state="normal")
        self.run_btn.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.fps_var.set("FPS: 0")
        self._set_status("Camera active — show enhanced view in real time.")
        threading.Thread(target=self._camera_loop, daemon=True).start()
        self.root.after(50, self._update_camera_display)

    def _on_camera_error(self, msg):
        self.camera_active = False
        self.camera_btn.config(
            text="📷  Start Camera",
            bg="#1e3a1e", fg="#88ee88",
            state="normal")
        self._set_status(f"Camera error: {msg}")
        messagebox.showerror("Camera Error", msg)

    def _switch_camera(self):
        self.camera_index = 1 if self.camera_index == 0 else 0
        was_active = self.camera_active
        if was_active:
            self.camera_active = False
            if self.camera_capture is not None:
                self.camera_capture.release()
                self.camera_capture = None
            time.sleep(0.2)
            self._start_camera()

    def _stop_camera(self):
        self.camera_active = False
        self.camera_buffer = None
        self.camera_raw_buffer = None
        self.camera_sim_buffer = None
        if self.camera_capture is not None:
            self.camera_capture.release()
            self.camera_capture = None
        self.camera_btn.config(
            text="📷  Start Camera",
            bg="#1e3a1e", fg="#88ee88",
            state="normal")
        self.snapshot_btn.config(state="disabled")
        self.cam_switch_btn.config(state="disabled")
        self.fps_var.set("")
        if self.original_bgr is not None:
            self.run_btn.config(state="normal")
            self.save_btn.config(state="disabled")
            self._refresh_preview()
        self._set_status("Camera stopped.")

    def _camera_loop(self):
        fps_counter = 0
        fps_timer = time.perf_counter()
        while self.camera_active and self.camera_capture is not None:
            ret, frame = self.camera_capture.read()
            if not ret:
                time.sleep(0.01)
                continue
            enhanced, simulated = self.pipeline.process_frame(
                frame,
                cvd_type=self.cvd_type.get(),
                mask_threshold=self.threshold_var.get(),
                edge_strength=self.edge_strength_var.get(),
                contrast_method=self.contrast_method.get())
            self.camera_raw_buffer = frame
            self.camera_sim_buffer = simulated
            self.camera_buffer = enhanced
            fps_counter += 1
            if time.perf_counter() - fps_timer >= 1.0:
                self.current_fps = fps_counter
                fps_counter = 0
                fps_timer = time.perf_counter()
            time.sleep(0.01)

    def _update_camera_display(self):
        if not self.camera_active:
            return
        if self.camera_buffer is not None:
            view = self.current_view.get()
            if view == "original" and self.camera_raw_buffer is not None:
                img = self.camera_raw_buffer
            elif view == "simulated" and self.camera_sim_buffer is not None:
                img = self.camera_sim_buffer
            else:
                img = self.camera_buffer
            self._show_on_canvas(self.preview_canvas, img)
            self.fps_var.set(f"FPS: {self.current_fps}")
        self.root.after(50, self._update_camera_display)

    def _take_snapshot(self):
        if self.camera_buffer is None:
            return
        frame = self.camera_buffer.copy()
        self._stop_camera()
        self.original_bgr = frame
        self.filename_label.config(text="[Camera Snapshot]")
        self.run_btn.config(state="normal")
        self.save_btn.config(state="disabled")
        self._set_status("Snapshot captured — run the pipeline for full analysis.")
        self._show_on_canvas(self.preview_canvas, frame)


# ─────────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────────

def main():
    root = tk.Tk()
    app  = ColorSenseApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
