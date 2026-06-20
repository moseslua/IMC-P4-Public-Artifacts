"""Spectral analysis module for Tier 2 products (Phase 3A).

Stationarity-gated spectral analysis:
1. Pre-check: subsampled ADF on log returns (gates FFT usage)
2. Welch PSD — robust estimator, valid on non-stationary data
3. STFT — regime-shift detection (exempt from per-window stationarity)
4. Wavelet (Daubechies-4) — time-localized frequency content
5. Spectral entropy — signal complexity ranking
6. Cross-spectral coherence — FDR-corrected within families
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import signal as sp_signal
from scipy.stats import false_discovery_control

from .families import FAMILIES, families_in_tier
from .structural import subsampled_adf


# ── Data classes ────────────────────────────────────────────────────────────

@dataclass
class SpectralResult:
    """Spectral analysis result for a single product."""
    product: str
    family: str
    stationarity_class: str = ""  # "stationary", "non-stationary", "mixed"
    fft_allowed: bool = False
    welch_psd: dict[str, Any] = field(default_factory=dict)
    stft_result: dict[str, Any] = field(default_factory=dict)
    wavelet_result: dict[str, Any] = field(default_factory=dict)
    spectral_entropy: float = float("nan")
    dominant_freq: float = float("nan")


@dataclass
class CoherenceResult:
    """Cross-spectral coherence result for a product pair."""
    product_y: str
    product_x: str
    coherence: np.ndarray = field(default_factory=lambda: np.array([]))
    frequencies: np.ndarray = field(default_factory=lambda: np.array([]))
    fdr_significant: bool = False
    peak_coherence: float = 0.0
    peak_freq: float = 0.0


# ── Welch PSD ───────────────────────────────────────────────────────────────

def welch_psd(
    series: np.ndarray,
    fs: float = 1.0,
    segments: tuple[int, ...] = (256, 512, 1024),
) -> dict[int, dict[str, np.ndarray]]:
    """Compute Welch PSD at multiple segment sizes.

    Returns dict mapping nperseg → {frequencies, psd, confidence_95}.
    """
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]
    results = {}

    for nseg in segments:
        if len(s) < nseg:
            continue
        freqs, psd = sp_signal.welch(
            s, fs=fs, window="hamming", nperseg=nseg,
            noverlap=nseg // 2, scaling="density",
        )
        # 95% confidence interval for Welch (chi-squared with 2*K DOF)
        # K ≈ len(s) / (nseg - noverlap) * 2
        n_segments_approx = 2 * len(s) // nseg
        dof = max(2 * n_segments_approx, 2)
        chi2_low = dof / (1 + 1.96 * np.sqrt(2 / dof))
        chi2_high = dof / (1 - 1.96 * np.sqrt(2 / dof))
        ci_low = psd * dof / chi2_high
        ci_high = psd * dof / chi2_low

        results[nseg] = {
            "frequencies": freqs,
            "psd": psd,
            "ci_low": ci_low,
            "ci_high": ci_high,
        }

    return results


# ── STFT (regime detection) ────────────────────────────────────────────────

def compute_stft(
    series: np.ndarray,
    window_size: int = 256,
    hop_size: int = 64,
    fs: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute Short-Time Fourier Transform for regime-shift detection.

    STFT windows spanning regime boundaries are expected to show spectral
    transitions — this is the signal, not a violation. Exempt from per-window
    stationarity requirement.
    """
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]

    f, t, Zxx = sp_signal.stft(
        s, fs=fs, window="hamming", nperseg=window_size,
        noverlap=window_size - hop_size,
    )

    magnitude = np.abs(Zxx)

    # Regime shift detection: compute spectral centroid over time
    spectral_centroid = np.zeros(t.shape)
    for i in range(len(t)):
        power = magnitude[:, i] ** 2
        total_power = power.sum()
        if total_power > 0:
            spectral_centroid[i] = np.sum(f * power) / total_power

    return {
        "frequencies": f,
        "times": t,
        "magnitude": magnitude,
        "spectral_centroid": spectral_centroid,
    }


# ── Wavelet decomposition ──────────────────────────────────────────────────

def wavelet_decompose(
    series: np.ndarray,
    wavelet: str = "db4",
    level: int = 8,
) -> dict[str, Any]:
    """Compute wavelet decomposition (Daubechies-4, 8-level).

    Returns approximation + detail coefficients at each level.
    Captures time-localized frequency content.
    """
    import pywt

    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]

    coeffs = pywt.wavedec(s, wavelet, level=level)

    return {
        "approximation": coeffs[0],
        "details": {f"d{i+1}": coeffs[i+1] for i in range(len(coeffs) - 1)},
        "levels": len(coeffs) - 1,
        "energy_per_level": {
            f"d{i+1}": float(np.sum(coeffs[i+1] ** 2))
            for i in range(len(coeffs) - 1)
        },
    }


# ── Spectral entropy ───────────────────────────────────────────────────────

def compute_spectral_entropy(
    series: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 512,
) -> float:
    """Compute spectral entropy (normalized).

    Low entropy = dominant frequency (structured signal).
    High entropy ≈ 1.0 = noise-like (flat spectrum).
    """
    s = np.asarray(series, dtype=float)
    s = s[~np.isnan(s)]

    if len(s) < nperseg:
        return float("nan")

    freqs, psd = sp_signal.welch(s, fs=fs, nperseg=nperseg, window="hamming")

    # Normalize PSD to probability distribution
    psd_norm = psd / psd.sum()
    psd_norm = psd_norm[psd_norm > 0]

    # Shannon entropy
    entropy = -np.sum(psd_norm * np.log2(psd_norm))

    # Normalize by max entropy (log2 of number of frequency bins)
    max_entropy = np.log2(len(psd))

    return float(entropy / max_entropy) if max_entropy > 0 else float("nan")


# ── Cross-spectral coherence ───────────────────────────────────────────────

def compute_coherence(
    y: np.ndarray,
    x: np.ndarray,
    fs: float = 1.0,
    nperseg: int = 256,
) -> CoherenceResult:
    """Compute cross-spectral coherence between two series.

    Returns CoherenceResult with FDR correction across frequency bins.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    # Align
    mask = np.isfinite(y) & np.isfinite(x)
    y_clean = y[mask]
    x_clean = x[mask]

    if len(y_clean) < nperseg:
        return CoherenceResult(product_y="", product_x="")

    freqs, coh = sp_signal.coherence(
        y_clean, x_clean, fs=fs, nperseg=nperseg,
        window="hamming", noverlap=nperseg // 2,
    )

    # FDR correction: test coherence at each frequency
    # Under H0 (no coherence), coherence² ~ Beta(1, K-1)
    # Use raw coherence > 0.7 as uncorrected threshold, then FDR
    raw_significant = coh > 0.7
    if raw_significant.any():
        # Simple FDR: apply to p-values approximated from coherence
        # For coherence: p ≈ (1 - coh²)^(K-1) where K is number of segments
        n_segments = max(2 * len(y_clean) // nperseg, 2)
        p_vals = np.where(
            coh > 0,
            (1 - coh ** 2) ** (n_segments - 1),
            1.0,
        )
        p_vals = np.clip(p_vals, 1e-20, 1.0)
        try:
            fdr_p = false_discovery_control(p_vals, method="bh")
            fdr_significant = float(np.min(fdr_p)) < 0.05
        except Exception:
            fdr_significant = False
    else:
        fdr_significant = False

    peak_idx = np.argmax(coh)

    return CoherenceResult(
        product_y="",
        product_x="",
        coherence=coh,
        frequencies=freqs,
        fdr_significant=fdr_significant,
        peak_coherence=float(coh[peak_idx]),
        peak_freq=float(freqs[peak_idx]),
    )


# ── Full spectral pipeline for a product ───────────────────────────────────

def analyze_product_spectral(
    product: str,
    log_returns: pd.DataFrame,
    family: str = "",
) -> SpectralResult:
    """Run stationarity-gated spectral analysis for a single product."""
    col = f"{product}_logret"
    if col not in log_returns.columns:
        return SpectralResult(product=product, family=family)

    series = log_returns[col].dropna().values
    result = SpectralResult(product=product, family=family)

    # Stationarity pre-check
    adf = subsampled_adf(series)
    adf.product = product
    if adf.passes_ac_bar:
        result.stationarity_class = "stationary"
        result.fft_allowed = True
    elif adf.classification == "large-N-only":
        result.stationarity_class = "non-stationary"
        result.fft_allowed = False
    else:
        result.stationarity_class = "mixed"
        result.fft_allowed = False

    # Welch PSD (always valid)
    result.welch_psd = welch_psd(series)

    # Find dominant frequency from Welch (512-segment)
    if 512 in result.welch_psd:
        freqs = result.welch_psd[512]["frequencies"]
        psd = result.welch_psd[512]["psd"]
        peak_idx = np.argmax(psd[1:]) + 1  # skip DC
        result.dominant_freq = float(freqs[peak_idx])

    # STFT (regime detection)
    result.stft_result = compute_stft(series)

    # Wavelet
    try:
        result.wavelet_result = wavelet_decompose(series)
    except ImportError:
        result.wavelet_result = {"error": "pywt not installed"}

    # Spectral entropy
    result.spectral_entropy = compute_spectral_entropy(series)

    return result


# ── Full Tier 2 spectral pipeline ──────────────────────────────────────────

def run_tier2_spectral(
    log_returns: pd.DataFrame,
) -> dict[str, SpectralResult]:
    """Run spectral analysis for all Tier 2 products."""
    tier2_families = families_in_tier(2)
    results = {}

    for fam_name in tier2_families:
        fam = FAMILIES[fam_name]
        for prod in fam.products:
            results[prod] = analyze_product_spectral(
                prod, log_returns, fam_name,
            )

    return results


def run_tier2_coherence(
    log_returns: pd.DataFrame,
) -> dict[str, dict[str, CoherenceResult]]:
    """Compute cross-spectral coherence within each Tier 2 family.

    Returns dict: family_name → {pair_key → CoherenceResult}
    """
    tier2_families = families_in_tier(2)
    all_results = {}

    for fam_name in tier2_families:
        fam = FAMILIES[fam_name]
        fam_results = {}

        for i, prod_y in enumerate(fam.products):
            for j, prod_x in enumerate(fam.products):
                if j <= i:
                    continue
                y_col = f"{prod_y}_logret"
                x_col = f"{prod_x}_logret"
                if y_col not in log_returns.columns or x_col not in log_returns.columns:
                    continue
                y = log_returns[y_col].dropna().values
                x = log_returns[x_col].dropna().values

                # Align lengths
                min_len = min(len(y), len(x))
                coh = compute_coherence(y[:min_len], x[:min_len])
                coh.product_y = prod_y
                coh.product_x = prod_x

                pair_key = f"{prod_y}/{prod_x}"
                fam_results[pair_key] = coh

        all_results[fam_name] = fam_results

    return all_results
