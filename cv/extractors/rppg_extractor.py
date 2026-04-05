"""
rppg_extractor.py

Remote Photoplethysmography (rPPG) signal extraction from facial video.
Detects subtle color changes in skin caused by blood flow — 
a signal that deepfakes cannot reliably replicate.

References:
  - CHROM method (de Haan & Jeanne, 2013)
  - POS method (Wang et al., 2017)
"""

import numpy as np
from typing import List


class RPPGExtractor:
    """
    Extracts rPPG signal from a sequence of facial frames using
    the CHROM (Chrominance-based) method.
    """

    def __init__(self, fps: int = 30, window_seconds: int = 10):
        self.fps = fps
        self.window_size = fps * window_seconds

    def extract(self, frames: List[np.ndarray]) -> np.ndarray:
        """
        Args:
            frames: List of BGR numpy arrays (cropped face region).

        Returns:
            rppg_vector: 1D signal embedding (mean + FFT features).
        """
        rgb_means = self._extract_rgb_means(frames)
        chrom_signal = self._chrom(rgb_means)
        return self._embed(chrom_signal)

    def _extract_rgb_means(self, frames: List[np.ndarray]) -> np.ndarray:
        """Mean R, G, B values from the forehead ROI per frame."""
        means = []
        for frame in frames:
            roi = self._crop_forehead(frame)
            b, g, r = roi[:, :, 0].mean(), roi[:, :, 1].mean(), roi[:, :, 2].mean()
            means.append([r, g, b])
        return np.array(means)  # shape: (N, 3)

    def _chrom(self, rgb: np.ndarray) -> np.ndarray:
        """CHROM rPPG method."""
        # Normalize channels
        rgb_norm = rgb / (rgb.mean(axis=0) + 1e-6)
        Xs = 3 * rgb_norm[:, 0] - 2 * rgb_norm[:, 1]
        Ys = 1.5 * rgb_norm[:, 0] + rgb_norm[:, 1] - 1.5 * rgb_norm[:, 2]
        alpha = Xs.std() / (Ys.std() + 1e-6)
        return Xs - alpha * Ys

    def _embed(self, signal: np.ndarray) -> np.ndarray:
        """
        Compact embedding: statistical features + dominant FFT frequencies.
        Keeps the vector small enough for cosine similarity comparison.
        """
        stats = np.array([
            signal.mean(),
            signal.std(),
            np.percentile(signal, 25),
            np.percentile(signal, 75),
        ])
        fft_mag = np.abs(np.fft.rfft(signal))[:16]  # first 16 frequency bins
        return np.concatenate([stats, fft_mag])

    def _crop_forehead(self, frame: np.ndarray) -> np.ndarray:
        """
        Rough forehead ROI: top 20% of the frame's height, center 60% width.
        TODO: Replace with MediaPipe landmark-guided crop.
        """
        h, w = frame.shape[:2]
        y1, y2 = 0, int(h * 0.2)
        x1, x2 = int(w * 0.2), int(w * 0.8)
        return frame[y1:y2, x1:x2]
