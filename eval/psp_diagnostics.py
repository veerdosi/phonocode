"""Phonological & acoustic diagnostics (PSP) for PhonoCode.

Works locally with pure ``numpy``/``scipy`` and optionally enriches formant
extraction with ``praat-parselmouth`` / ``librosa`` when installed on ASPIRE 2A.

Diagnostics provided:
1. Audio sanity checks (clipping rate, RMS dBFS, duration bounds)
2. Retroflexion proxy (coronal burst spectral centroid & F3-F2 lowering)
3. Aspiration proxy (post-release high-frequency burst / VOT energy ratio)
4. Vowel-length & monophthong proxy (voiced duration ratio & spectral steadiness)
5. Syllable-timing rhythm ``nPVI`` (normalized Pairwise Variability Index)
6. M4 reciprocal homograph disambiguation accuracy (Dual-ASR + LM-free CTC)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.signal import butter, filtfilt, find_peaks, peak_widths, stft

from eval.asr_metrics import (
    normalize_devanagari,
    normalize_english,
    normalize_ipa,
    semi_global_edit_distance,
)
from phonocode.interfaces import PromptItem

try:  # Optional Praat enrichment on ASPIRE 2A
    import parselmouth as _parselmouth
except ImportError:  # pragma: no cover - scipy LPC fallback tested locally
    _parselmouth = None


def _to_mono_float64(audio: np.ndarray) -> np.ndarray:
    wav = np.asarray(audio, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if wav.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.nan_to_num(wav, nan=0.0, posinf=1.0, neginf=-1.0)


def _bandpass(
    wav: np.ndarray,
    sample_rate: int,
    low_hz: float,
    high_hz: float,
    order: int = 4,
) -> np.ndarray:
    nyq = 0.5 * sample_rate
    lo = max(1e-4, min(low_hz / nyq, 0.95))
    hi = max(lo + 1e-3, min(high_hz / nyq, 0.99))
    if wav.size < max(32, order * 6):
        return wav.copy()
    b, a = butter(order, [lo, hi], btype="band")
    return filtfilt(b, a, wav)


def _lpc_formants_hz(frame: np.ndarray, sample_rate: int, order: int = 12) -> list[float]:
    """Estimate formant frequencies (Hz) via autocorrelation LPC root extraction."""
    if frame.size <= order + 4 or float(np.sum(frame * frame)) < 1e-12:
        return []
    # Pre-emphasis + Hamming window
    pre = np.append(frame[0], frame[1:] - 0.97 * frame[:-1])
    windowed = pre * np.hamming(pre.size)
    acf = np.correlate(windowed, windowed, mode="full")[windowed.size - 1 :]
    if acf[0] <= 1e-12:
        return []
    r = acf[: order + 1].copy()
    r[0] *= 1.0 + 1e-6  # Ridge stability
    try:
        a_coeffs = solve_toeplitz((r[:-1], r[:-1]), -r[1:])
    except Exception:
        return []
    poly = np.concatenate(([1.0], a_coeffs))
    roots = np.roots(poly)
    roots = roots[np.imag(roots) >= 0.0]
    angles = np.arctan2(np.imag(roots), np.real(roots))
    freqs = angles * (sample_rate / (2.0 * np.pi))
    bandwidths = -0.5 * (sample_rate / (2.0 * np.pi)) * np.log(
        np.maximum(np.abs(roots), 1e-9)
    )
    formants = sorted(
        float(f)
        for f, bw in zip(freqs, bandwidths)
        if 250.0 <= f <= min(4500.0, 0.45 * sample_rate) and 0.0 < bw < 600.0
    )
    return formants


def compute_audio_sanity(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Compute clipping, RMS loudness, and duration sanity metrics."""
    wav = _to_mono_float64(audio)
    duration_sec = float(wav.size / max(sample_rate, 1))
    if wav.size == 0:
        return {
            "duration_sec": 0.0,
            "rms": 0.0,
            "rms_dbfs": -120.0,
            "peak_abs": 0.0,
            "clipping_rate": 0.0,
            "is_clipped": False,
            "is_silent": True,
            "sanity_ok": False,
        }
    rms = float(np.sqrt(np.mean(wav * wav)))
    rms_dbfs = float(20.0 * np.log10(max(rms, 1e-6)))
    peak_abs = float(np.max(np.abs(wav)))
    clipping_rate = float(np.mean(np.abs(wav) >= 0.999))
    is_clipped = bool(clipping_rate > 0.001)
    is_silent = bool(rms < 1e-4)
    sanity_ok = bool((not is_clipped) and (not is_silent) and (0.2 <= duration_sec <= 30.0))
    return {
        "duration_sec": duration_sec,
        "rms": rms,
        "rms_dbfs": rms_dbfs,
        "peak_abs": peak_abs,
        "clipping_rate": clipping_rate,
        "is_clipped": is_clipped,
        "is_silent": is_silent,
        "sanity_ok": sanity_ok,
    }


def compute_retroflexion_proxy(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Acoustic proxy for retroflexion: F3-F2 lowering and coronal burst centroid."""
    wav = _to_mono_float64(audio)
    if wav.size < int(0.05 * sample_rate) or float(np.max(np.abs(wav))) < 1e-6:
        return {
            "retroflex_burst_centroid_hz": 0.0,
            "retroflex_f3_f2_gap_hz": 0.0,
            "retroflex_proxy_score": 0.0,
            "retroflex_burst_count": 0,
            "retroflex_backend": "empty",
        }

    nperseg = max(128, int(0.020 * sample_rate))
    hop = max(64, int(0.010 * sample_rate))
    freqs, times, zxx = stft(
        wav, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop
    )
    mag = np.abs(zxx)
    power = mag * mag

    # Detect transient bursts via positive spectral flux in the coronal band (1.2-5.5 kHz).
    coronal_mask = (freqs >= 1200.0) & (freqs <= min(5500.0, 0.48 * sample_rate))
    coronal_mag = mag[coronal_mask]
    if coronal_mag.shape[0] == 0 or coronal_mag.shape[1] < 3:
        return {
            "retroflex_burst_centroid_hz": 0.0,
            "retroflex_f3_f2_gap_hz": 0.0,
            "retroflex_proxy_score": 0.0,
            "retroflex_burst_count": 0,
            "retroflex_backend": "scipy_lpc",
        }

    flux = np.maximum(0.0, np.diff(coronal_mag, axis=1)).sum(axis=0)
    thresh = float(np.mean(flux) + 1.0 * np.std(flux))
    min_dist = max(1, int(0.06 / max(hop / sample_rate, 1e-6)))
    peaks, _ = find_peaks(flux, height=max(thresh, 1e-6), distance=min_dist)
    burst_frames = (peaks + 1).tolist() if peaks.size > 0 else [int(np.argmax(flux)) + 1]

    # Coronal burst centroid (1.2-5.0 kHz) around detected burst windows.
    c_freqs = freqs[coronal_mask]
    centroids: list[float] = []
    for bf in burst_frames:
        lo_f = max(0, bf - 1)
        hi_f = min(power.shape[1], bf + 2)
        band_p = power[coronal_mask, lo_f:hi_f].mean(axis=1)
        p_sum = float(band_p.sum())
        if p_sum > 1e-12:
            centroids.append(float((c_freqs * band_p).sum() / p_sum))
    mean_centroid = float(np.mean(centroids)) if centroids else 2800.0

    # F3 - F2 gap in vocalic transition right after burst (15-45 ms post-burst).
    f3_f2_gaps: list[float] = []
    backend = "scipy_lpc"
    if _parselmouth is not None:
        backend = "parselmouth"
        try:
            snd = _parselmouth.Sound(wav, sampling_frequency=float(sample_rate))
            formant_obj = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500.0)
            for bf in burst_frames:
                t_sec = float(times[min(bf, times.size - 1)]) + 0.025
                if t_sec < snd.duration:
                    f2 = float(formant_obj.get_value_at_time(2, t_sec))
                    f3 = float(formant_obj.get_value_at_time(3, t_sec))
                    if np.isfinite(f2) and np.isfinite(f3) and f3 > f2 > 700.0:
                        f3_f2_gaps.append(f3 - f2)
        except Exception:
            backend = "scipy_lpc"

    if not f3_f2_gaps:
        win_len = max(128, int(0.030 * sample_rate))
        lpc_order = min(16, max(10, int(sample_rate / 1000) + 2))
        for bf in burst_frames:
            center = int((times[min(bf, times.size - 1)] + 0.025) * sample_rate)
            start = max(0, center - win_len // 2)
            end = min(wav.size, start + win_len)
            if end - start >= win_len // 2:
                fmts = _lpc_formants_hz(wav[start:end], sample_rate, order=lpc_order)
                if len(fmts) >= 3 and fmts[2] > fmts[1]:
                    f3_f2_gaps.append(fmts[2] - fmts[1])

    mean_gap = float(np.mean(f3_f2_gaps)) if f3_f2_gaps else 1100.0

    # Lower burst centroid (toward ~1800-2500 Hz) and tighter F3-F2 gap (toward ~500-800 Hz)
    # indicate stronger retroflexion.
    centroid_score = float(np.clip((3800.0 - mean_centroid) / 2000.0, 0.0, 1.0))
    gap_score = float(np.clip((1500.0 - mean_gap) / 1000.0, 0.0, 1.0))
    proxy_score = float(0.5 * centroid_score + 0.5 * gap_score)

    return {
        "retroflex_burst_centroid_hz": mean_centroid,
        "retroflex_f3_f2_gap_hz": mean_gap,
        "retroflex_proxy_score": proxy_score,
        "retroflex_burst_count": int(len(burst_frames)),
        "retroflex_backend": backend,
    }


def compute_aspiration_proxy(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Acoustic proxy for stop aspiration via post-release HF/LF energy ratio & VOT proxy."""
    wav = _to_mono_float64(audio)
    if wav.size < int(0.06 * sample_rate) or float(np.max(np.abs(wav))) < 1e-6:
        return {
            "aspiration_hf_energy_ratio": 0.0,
            "aspiration_vot_proxy_ms": 0.0,
            "aspiration_proxy_score": 0.0,
        }

    nperseg = max(128, int(0.016 * sample_rate))
    hop = max(32, int(0.005 * sample_rate))
    freqs, _, zxx = stft(wav, fs=sample_rate, nperseg=nperseg, noverlap=nperseg - hop)
    power = np.abs(zxx) ** 2

    lf_mask = (freqs >= 80.0) & (freqs <= 1000.0)
    hf_mask = (freqs >= 2500.0) & (freqs <= min(8000.0, 0.48 * sample_rate))
    lf_e = power[lf_mask].sum(axis=0) + 1e-12
    hf_e = power[hf_mask].sum(axis=0) + 1e-12
    total_e = power.sum(axis=0) + 1e-12

    # Detect abrupt stop-release energy jumps.
    log_e = np.log(total_e)
    d_log_e = np.diff(log_e, prepend=log_e[0])
    min_dist = max(1, int(0.08 / (hop / sample_rate)))
    onset_thresh = float(np.mean(d_log_e) + 1.25 * np.std(d_log_e))
    onsets, _ = find_peaks(d_log_e, height=max(onset_thresh, 0.25), distance=min_dist)
    if onsets.size == 0:
        onsets = np.array([int(np.argmax(d_log_e))], dtype=int)

    vot_frames = max(2, int(0.045 / (hop / sample_rate)))
    hf_ratios: list[float] = []
    vot_durations_ms: list[float] = []
    for idx in onsets:
        end = min(power.shape[1], int(idx) + vot_frames)
        if end <= idx:
            continue
        seg_ratio = hf_e[idx:end] / (lf_e[idx:end] + hf_e[idx:end])
        hf_ratios.append(float(np.mean(seg_ratio)))
        # Count contiguous frames after burst where HF fraction remains elevated (>0.25).
        elevated = int(np.sum(seg_ratio > 0.25))
        vot_durations_ms.append(float(elevated * (hop / sample_rate) * 1000.0))

    mean_hf_ratio = float(np.mean(hf_ratios)) if hf_ratios else 0.0
    mean_vot_ms = float(np.mean(vot_durations_ms)) if vot_durations_ms else 0.0
    # Combine HF aspiration energy ratio and VOT duration proxy into [0, 1].
    score = float(
        np.clip(0.6 * (mean_hf_ratio / 0.5) + 0.4 * (mean_vot_ms / 45.0), 0.0, 1.0)
    )
    return {
        "aspiration_hf_energy_ratio": mean_hf_ratio,
        "aspiration_vot_proxy_ms": mean_vot_ms,
        "aspiration_proxy_score": score,
    }


def compute_vowel_monophthong_proxy(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Measure voiced vowel duration contrast ratio and monophthong spectral steadiness."""
    wav = _to_mono_float64(audio)
    if wav.size < int(0.08 * sample_rate) or float(np.max(np.abs(wav))) < 1e-6:
        return {
            "vowel_duration_ratio": 1.0,
            "monophthong_steadiness": 0.0,
            "voiced_nuclei_count": 0,
        }

    frame_len = max(128, int(0.025 * sample_rate))
    hop = max(64, int(0.010 * sample_rate))
    freqs, _, zxx = stft(wav, fs=sample_rate, nperseg=frame_len, noverlap=frame_len - hop)
    mag = np.abs(zxx)
    power = mag * mag

    vocalic_mask = (freqs >= 200.0) & (freqs <= min(3500.0, 0.45 * sample_rate))
    high_mask = freqs > min(3500.0, 0.45 * sample_rate)
    voc_e = power[vocalic_mask].sum(axis=0)
    hi_e = power[high_mask].sum(axis=0) if np.any(high_mask) else np.zeros_like(voc_e)

    # Voiced vocalic frame criterion: above adaptive energy threshold & vocalic-dominant.
    e_thresh = max(float(np.percentile(voc_e, 45)), float(np.max(voc_e)) * 0.04, 1e-10)
    voiced = (voc_e >= e_thresh) & (voc_e > 1.5 * hi_e)

    # Extract contiguous voiced segments >= 40 ms.
    min_frames = max(3, int(0.040 / (hop / sample_rate)))
    segments: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(voiced):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_frames:
                segments.append((start, i))
            start = None
    if start is not None and len(voiced) - start >= min_frames:
        segments.append((start, len(voiced)))

    if not segments:
        return {
            "vowel_duration_ratio": 1.0,
            "monophthong_steadiness": 0.0,
            "voiced_nuclei_count": 0,
        }

    durations_ms = [(end - st) * (hop / sample_rate) * 1000.0 for st, end in segments]
    if len(durations_ms) >= 2:
        p90 = float(np.percentile(durations_ms, 90))
        p25 = float(np.percentile(durations_ms, 25))
        dur_ratio = float(p90 / max(p25, 1e-6))
    else:
        dur_ratio = 1.0

    # Spectral steadiness across middle 60% of each voiced nucleus.
    # Steady monophthongs have nearly stationary log-spectral envelopes across the nucleus,
    # whereas gliding diphthongs exhibit larger spectral trajectory drift.
    drifts: list[float] = []
    voc_spec = np.log(mag[vocalic_mask] + 1e-6)
    for st, end in segments:
        length = end - st
        m_st = st + max(0, int(0.2 * length))
        m_end = max(m_st + 2, end - int(0.2 * length))
        sub = voc_spec[:, m_st:m_end]
        if sub.shape[1] < 2:
            continue
        # Normalize each frame vector and measure mean step-wise cosine/L2 drift + start-to-end drift.
        norms = np.linalg.norm(sub, axis=0, keepdims=True) + 1e-9
        unit = sub / norms
        end_to_end = float(np.linalg.norm(unit[:, -1] - unit[:, 0]))
        step_drift = float(np.mean(np.linalg.norm(np.diff(unit, axis=1), axis=0)))
        drifts.append(0.6 * end_to_end + 0.4 * step_drift)

    mean_drift = float(np.mean(drifts)) if drifts else 0.0
    steadiness = float(np.exp(-2.5 * mean_drift))

    return {
        "vowel_duration_ratio": dur_ratio,
        "monophthong_steadiness": steadiness,
        "voiced_nuclei_count": int(len(segments)),
    }


def npvi_from_durations(durations: Sequence[float]) -> float:
    """Compute exact normalized Pairwise Variability Index (Grabe & Low, 2002).

    ``nPVI = (100 / (m - 1)) * sum_{k=1}^{m-1} |d_k - d_{k+1}| / ((d_k + d_{k+1}) / 2)``
    Lower values (~30-45) reflect syllable-timed rhythm (Indian English / Hindi);
    higher values (~55-75) reflect stress-timed rhythm (US/British English).
    """
    vals = [float(d) for d in durations if float(d) > 0.0]
    m = len(vals)
    if m < 2:
        return 0.0
    terms = [
        abs(vals[k] - vals[k + 1]) / (0.5 * (vals[k] + vals[k + 1]))
        for k in range(m - 1)
    ]
    return float(100.0 * sum(terms) / (m - 1))


def compute_npvi(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Estimate syllable-timing rhythm ``nPVI`` from syllabic envelope nuclei."""
    wav = _to_mono_float64(audio)
    if wav.size < int(0.15 * sample_rate) or float(np.max(np.abs(wav))) < 1e-6:
        return {
            "npvi": 0.0,
            "syllable_count": 0,
            "mean_syllable_dur_ms": 0.0,
        }

    # Bandpass to syllabic vowel-nucleus energy band (300-3000 Hz).
    band = _bandpass(wav, sample_rate, 300.0, min(3000.0, 0.45 * sample_rate))
    hop = max(32, int(0.005 * sample_rate))  # 5 ms envelope frames (200 Hz)
    win = max(hop, int(0.025 * sample_rate))
    n_frames = max(1, (band.size - win) // hop + 1)
    env = np.empty(n_frames, dtype=np.float64)
    for i in range(n_frames):
        seg = band[i * hop : i * hop + win]
        env[i] = float(np.sqrt(np.mean(seg * seg)))

    # Smooth envelope (~30 ms moving average) to suppress pitch-period ripples.
    smooth_k = max(3, int(0.030 / (hop / sample_rate)))
    kernel = np.ones(smooth_k, dtype=np.float64) / smooth_k
    env_s = np.convolve(env, kernel, mode="same")
    env_max = float(np.max(env_s))
    if env_max < 1e-9:
        return {"npvi": 0.0, "syllable_count": 0, "mean_syllable_dur_ms": 0.0}
    env_norm = env_s / env_max

    min_sep = max(1, int(0.080 / (hop / sample_rate)))  # >=80 ms between syllable peaks
    peaks, _ = find_peaks(env_norm, height=0.18, prominence=0.10, distance=min_sep)
    if peaks.size < 2:
        return {
            "npvi": 0.0,
            "syllable_count": int(peaks.size),
            "mean_syllable_dur_ms": 0.0,
        }

    widths, _, _, _ = peak_widths(env_norm, peaks, rel_height=0.5)
    frame_ms = (hop / sample_rate) * 1000.0
    durations_ms = [float(max(w * frame_ms, 10.0)) for w in widths]
    return {
        "npvi": npvi_from_durations(durations_ms),
        "syllable_count": int(len(durations_ms)),
        "mean_syllable_dur_ms": float(np.mean(durations_ms)),
    }


def compute_ctc_phonological_metrics(
    prompt: PromptItem,
    asr_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute discriminative CTC-IPA-backed phonological metrics directly from CTC output.

    Replaces noisy utterance-wide F3/formant averages with explicit phoneme-level metrics:
    - ``m1_diphthong_rate``: fraction of mid-vowel ``/eɪ, oʊ, əʊ/`` diphthongs retained
      vs. monophthongized ``/eː, oː, e, o/`` (computed on English milestones M1 & R0).
    - ``m1_us_flap_rate``: rate of American alveolar flap ``/ɾ/`` among coronal stops
      (``ɾ / (ɾ + t + d + ʈ + ɖ)``) on English milestones M1 & R0.
    - ``m2_target_ipa_per``: targeted semi-global IPA PER over ``expected_ipa_targets``
      specifically on ``M2_phonetics`` (dental/retroflex, aspiration, vowel length).
    """
    raw_ipa = str(asr_result.get("ctc_ipa_text") or "").strip()
    compact_ipa = normalize_ipa(raw_ipa)
    tokens = [tok for tok in raw_ipa.split() if tok]

    diphthong_count = 0
    monophthong_eo_count = 0
    flap_count = 0
    coronal_stop_count = 0

    if tokens:
        # Handle both multi-char IPA tokens (e.g., "eɪ", "oː", "tʃ") and split chars ("e", "ɪ").
        i = 0
        n = len(tokens)
        while i < n:
            tok = tokens[i]
            nxt = tokens[i + 1] if i + 1 < n else ""

            if tok in {"eɪ", "oʊ", "əʊ", "eɪ̯", "oʊ̯"}:
                diphthong_count += 1
                i += 1
                continue
            if (tok == "e" and nxt in {"ɪ", "ɪ̯", "i"}) or (
                tok in {"o", "ə"} and nxt in {"ʊ", "ʊ̯"}
            ):
                diphthong_count += 1
                i += 2
                continue
            if tok in {"eː", "oː", "e", "o"}:
                monophthong_eo_count += 1
                i += 1
                continue

            if tok == "ɾ":
                flap_count += 1
            elif tok in {"t", "d", "ʈ", "ɖ", "t̪", "d̪", "tʰ", "dʱ", "ʈʰ", "ɖʱ"}:
                coronal_stop_count += 1
            i += 1
    elif compact_ipa:
        # Fallback if IPA string has no whitespace between phones.
        i = 0
        n = len(compact_ipa)
        while i < n:
            pair = compact_ipa[i : i + 2]
            ch = compact_ipa[i]
            if pair in {"eɪ", "oʊ", "əʊ"}:
                diphthong_count += 1
                i += 2
                continue
            if pair in {"eː", "oː"}:
                monophthong_eo_count += 1
                i += 2
                continue
            if pair in {"tʃ", "dʒ"}:
                i += 2
                continue
            if ch in {"e", "o"}:
                monophthong_eo_count += 1
            elif ch == "ɾ":
                flap_count += 1
            elif ch in {"t", "d", "ʈ", "ɖ"}:
                coronal_stop_count += 1
            i += 1

    eo_total = diphthong_count + monophthong_eo_count
    coronal_total = flap_count + coronal_stop_count

    is_english_ms = prompt.milestone in {"M1_accent", "R0_us_english_regression"}
    diphthong_rate = (
        float(diphthong_count / eo_total) if (is_english_ms and eo_total > 0) else None
    )
    us_flap_rate = (
        float(flap_count / coronal_total) if (is_english_ms and coronal_total > 0) else None
    )
    m2_target_ipa_per = (
        asr_result.get("ctc_ipa_per") if prompt.milestone == "M2_phonetics" else None
    )

    return {
        "m1_diphthong_rate": diphthong_rate,
        "m1_diphthong_count": int(diphthong_count),
        "m1_monophthong_eo_count": int(monophthong_eo_count),
        "m1_us_flap_rate": us_flap_rate,
        "m1_us_flap_count": int(flap_count),
        "m1_coronal_stop_count": int(coronal_stop_count),
        "m2_target_ipa_per": m2_target_ipa_per,
    }


def score_homograph_utterance(
    prompt: PromptItem,
    asr_result: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Score disambiguation of a single paired M4 homograph utterance via Dual-ASR + CTC."""
    hp = prompt.homograph_pair
    if not hp:
        return None

    target = hp.get("disambiguation_target") or {}
    exp_dev = normalize_devanagari(str(target.get("devanagari") or ""))
    con_dev = normalize_devanagari(str(target.get("contrast_devanagari") or ""))
    exp_ipa = normalize_ipa(str(target.get("ipa") or ""))
    con_ipa = normalize_ipa(str(target.get("contrast_ipa") or ""))
    en_token = normalize_english(str(target.get("en_token") or ""))
    sense_lang = str(hp.get("sense_lang") or "")

    hi_text_norm = normalize_devanagari(str(asr_result.get("whisper_hi_text") or ""))
    ctc_hi_norm = normalize_devanagari(str(asr_result.get("ctc_hindi_text") or ""))
    v3_hi_norm = normalize_devanagari(str(asr_result.get("whisper_v3_text") or ""))
    v3_en_raw = str(asr_result.get("whisper_v3_en_text") or asr_result.get("whisper_v3_text") or "")
    v3_en_tokens = set(normalize_english(v3_en_raw).split())
    ctc_ipa_norm = normalize_ipa(str(asr_result.get("ctc_ipa_text") or ""))

    dev_tokens = set(hi_text_norm.split()) | set(ctc_hi_norm.split()) | set(v3_hi_norm.split())

    exp_ortho_hit = bool(exp_dev and exp_dev in dev_tokens)
    if sense_lang == "en" and en_token and en_token in v3_en_tokens:
        exp_ortho_hit = True
    con_ortho_hit = bool(con_dev and con_dev in dev_tokens)

    ortho_vote = 0
    if exp_ortho_hit and not con_ortho_hit:
        ortho_vote = 1
    elif con_ortho_hit and not exp_ortho_hit:
        ortho_vote = -1

    ipa_vote = 0
    exp_ipa_dist: float | None = None
    con_ipa_dist: float | None = None
    if ctc_ipa_norm and exp_ipa and con_ipa:
        exp_ipa_dist = float(
            semi_global_edit_distance(list(exp_ipa), list(ctc_ipa_norm))
        ) / float(len(exp_ipa))
        con_ipa_dist = float(
            semi_global_edit_distance(list(con_ipa), list(ctc_ipa_norm))
        ) / float(len(con_ipa))
        if exp_ipa_dist + 1e-9 < con_ipa_dist and exp_ipa_dist <= 0.55:
            ipa_vote = 1
        elif con_ipa_dist + 1e-9 < exp_ipa_dist:
            ipa_vote = -1

    correct = bool((ortho_vote + ipa_vote) > 0)
    return {
        "pair_id": hp.get("pair_id"),
        "surface_form": hp.get("surface_form"),
        "sense_lang": sense_lang,
        "partner_id": hp.get("partner_id"),
        "homograph_correct": correct,
        "ortho_vote": ortho_vote,
        "ipa_vote": ipa_vote,
        "exp_ipa_dist": exp_ipa_dist,
        "con_ipa_dist": con_ipa_dist,
    }


def evaluate_homograph_pairs(
    utterance_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Aggregate individual and strict reciprocal-pair homograph accuracy across M4."""
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    utt_correct_flags: list[bool] = []

    for row in utterance_rows:
        hg = row.get("homograph_result")
        if not isinstance(hg, Mapping):
            continue
        pair_id = str(hg.get("pair_id") or "")
        is_ok = bool(hg.get("homograph_correct", False))
        utt_correct_flags.append(is_ok)
        by_pair[pair_id].append(
            {
                "id": row.get("id"),
                "sense_lang": hg.get("sense_lang"),
                "surface_form": hg.get("surface_form"),
                "correct": is_ok,
                "ortho_vote": hg.get("ortho_vote"),
                "ipa_vote": hg.get("ipa_vote"),
            }
        )

    pairs_summary: dict[str, Any] = {}
    pair_correct_flags: list[bool] = []
    for pair_id, entries in sorted(by_pair.items()):
        senses = {str(e["sense_lang"]) for e in entries}
        both_correct = bool(
            len(entries) >= 2 and {"en", "hi"}.issubset(senses) and all(e["correct"] for e in entries)
        )
        pair_correct_flags.append(both_correct)
        pairs_summary[pair_id] = {
            "surface_form": entries[0]["surface_form"] if entries else "",
            "both_senses_correct": both_correct,
            "utterances": entries,
        }

    return {
        "num_homograph_utterances": len(utt_correct_flags),
        "num_homograph_pairs": len(pair_correct_flags),
        "homograph_utterance_accuracy": (
            float(sum(utt_correct_flags) / len(utt_correct_flags))
            if utt_correct_flags
            else None
        ),
        "homograph_pair_accuracy": (
            float(sum(pair_correct_flags) / len(pair_correct_flags))
            if pair_correct_flags
            else None
        ),
        "pairs": pairs_summary,
    }


def compute_psp_diagnostics(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Run all acoustic PSP diagnostics on one synthesized utterance."""
    result: dict[str, Any] = {}
    result.update(compute_audio_sanity(audio, sample_rate))
    result.update(compute_retroflexion_proxy(audio, sample_rate))
    result.update(compute_aspiration_proxy(audio, sample_rate))
    result.update(compute_vowel_monophthong_proxy(audio, sample_rate))
    result.update(compute_npvi(audio, sample_rate))
    return result
