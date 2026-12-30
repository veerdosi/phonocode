"""Speaker similarity evaluation against frozen base Chatterbox speaker embeddings.

Supports:
- Chatterbox's frozen ``VoiceEncoder`` (``ve``) when loaded on GPU/ASPIRE 2A.
- Clean deterministic spectral timbre embedder fallback (pure ``numpy``/``scipy``)
  for local CPU runs without ``torch`` or model weights.
- Injectable mock embedder protocol for unit testing.
"""

from __future__ import annotations

from math import gcd
from typing import Any, Mapping, Protocol, runtime_checkable

import numpy as np
from scipy.signal import resample_poly, stft


@runtime_checkable
class SpeakerEmbedder(Protocol):
    """Protocol for speaker embedding backends."""

    backend_name: str

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray: ...


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute bounded cosine similarity in ``[-1.0, 1.0]`` with zero-norm safety."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    if a.size == 0 or b.size == 0 or a.size != b.size:
        raise ValueError(
            f"Incompatible embedding shapes for cosine similarity: {a.shape} vs {b.shape}"
        )
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    sim = float(np.dot(a, b) / (norm_a * norm_b))
    return float(np.clip(sim, -1.0, 1.0))


def _to_mono_float(audio: np.ndarray) -> np.ndarray:
    wav = np.asarray(audio, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return wav


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank(
    freqs: np.ndarray,
    n_mels: int = 32,
    fmin: float = 80.0,
    fmax: float = 7600.0,
) -> np.ndarray:
    mel_points = np.linspace(
        _hz_to_mel(np.array([fmin]))[0],
        _hz_to_mel(np.array([fmax]))[0],
        n_mels + 2,
    )
    hz_points = _mel_to_hz(mel_points)
    fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        up = (freqs - left) / max(center - left, 1e-9)
        down = (right - freqs) / max(right - center, 1e-9)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


class SpectralSpeakerEmbedder:
    """Pure numpy/scipy spectral timbre embedder fallback for CPU evaluation & tests."""

    backend_name: str = "spectral_fallback"

    def __init__(self, n_mels: int = 32, target_sr: int = 16000) -> None:
        self.n_mels = n_mels
        self.target_sr = target_sr

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        wav = _to_mono_float(audio)
        if wav.size == 0 or float(np.max(np.abs(wav))) < 1e-12:
            return np.zeros(self.n_mels * 2 + 2, dtype=np.float64)

        if sample_rate != self.target_sr:
            g = gcd(sample_rate, self.target_sr)
            wav = resample_poly(wav, self.target_sr // g, sample_rate // g)

        # Peak-normalize so speaker timbre is invariant to overall gain scaling.
        wav = wav / max(float(np.max(np.abs(wav))), 1e-9)
        nperseg = min(512, max(64, wav.size))
        freqs, _, zxx = stft(wav, fs=self.target_sr, nperseg=nperseg, noverlap=nperseg // 2)
        power = np.abs(zxx) ** 2 + 1e-12

        fb = _mel_filterbank(
            freqs,
            n_mels=self.n_mels,
            fmin=80.0,
            fmax=min(7600.0, self.target_sr / 2.0 - 50.0),
        )
        mel_spec = np.log(np.maximum(fb @ power, 1e-12))
        mel_mean = mel_spec.mean(axis=1)
        mel_std = mel_spec.std(axis=1)

        # Add log spectral centroid & spectral flatness summary features.
        centroid = float(
            np.mean((freqs[:, None] * power).sum(axis=0) / np.maximum(power.sum(axis=0), 1e-12))
        )
        flatness = float(
            np.mean(np.exp(np.mean(np.log(power), axis=0)) / np.maximum(np.mean(power, axis=0), 1e-12))
        )
        emb = np.concatenate(
            [
                mel_mean,
                mel_std,
                np.array([np.log1p(centroid), flatness], dtype=np.float64),
            ]
        )
        norm = float(np.linalg.norm(emb))
        return emb / norm if norm > 0.0 else emb


class ChatterboxVoiceEncoderEmbedder:
    """Wrapper around Chatterbox's frozen ``VoiceEncoder`` (``ve``)."""

    backend_name: str = "chatterbox_ve"

    def __init__(self, voice_encoder: Any, *, target_sr: int = 16000) -> None:
        self._ve = voice_encoder
        self.target_sr = target_sr

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        import torch

        wav = _to_mono_float(audio).astype(np.float32)
        if sample_rate != self.target_sr and wav.size > 0:
            g = gcd(sample_rate, self.target_sr)
            wav = resample_poly(wav, self.target_sr // g, sample_rate // g).astype(np.float32)

        with torch.inference_mode():
            if hasattr(self._ve, "embeds_from_wavs"):
                embeds = self._ve.embeds_from_wavs([wav], sample_rate=self.target_sr)
            elif hasattr(self._ve, "embed_utterance"):
                embeds = self._ve.embed_utterance(wav)
            else:
                embeds = self._ve(torch.from_numpy(wav).unsqueeze(0))

        if hasattr(embeds, "detach"):
            arr = embeds.detach().cpu().numpy()
        else:
            arr = np.asarray(embeds, dtype=np.float64)
        arr = np.asarray(arr, dtype=np.float64)
        if arr.ndim > 1:
            arr = arr[0]
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 0.0 else arr


class SpeakerSimilarityEvaluator:
    """Computes cosine speaker similarity against unedited base speaker embeddings."""

    def __init__(
        self,
        embedder: SpeakerEmbedder | None = None,
        *,
        voice_encoder: Any | None = None,
        reference_embedding: np.ndarray | None = None,
        reference_embeddings_by_id: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        if embedder is not None:
            self.embedder: SpeakerEmbedder = embedder
        elif voice_encoder is not None:
            self.embedder = ChatterboxVoiceEncoderEmbedder(voice_encoder)
        else:
            self.embedder = SpectralSpeakerEmbedder()

        self.reference_embedding = (
            np.asarray(reference_embedding, dtype=np.float64)
            if reference_embedding is not None
            else None
        )
        self.reference_embeddings_by_id: dict[str, np.ndarray] = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in (reference_embeddings_by_id or {}).items()
        }

    def set_reference_from_audios(
        self,
        audios_by_id: Mapping[str, tuple[np.ndarray, int]],
    ) -> np.ndarray:
        """Compute per-utterance base embeddings and their L2-normalized centroid."""
        self.reference_embeddings_by_id = {}
        vecs: list[np.ndarray] = []
        for utt_id, (wav, sr) in sorted(audios_by_id.items()):
            emb = self.embedder.embed(wav, sr)
            self.reference_embeddings_by_id[utt_id] = emb
            vecs.append(emb)
        if not vecs:
            raise ValueError("Cannot compute reference speaker embedding from empty audio map")
        centroid = np.mean(np.stack(vecs, axis=0), axis=0)
        norm = float(np.linalg.norm(centroid))
        self.reference_embedding = centroid / norm if norm > 0.0 else centroid
        return self.reference_embedding

    def evaluate_utterance(
        self,
        utterance_id: str,
        audio: np.ndarray,
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute cosine similarity between synthesized audio and base reference embedding."""
        cand_emb = self.embedder.embed(audio, sample_rate)
        ref_emb = self.reference_embeddings_by_id.get(utterance_id, self.reference_embedding)
        if ref_emb is None:
            return {
                "speaker_cosine_sim": None,
                "speaker_embedder": self.embedder.backend_name,
                "speaker_reference_mode": "none",
            }
        mode = (
            "per_utterance_base"
            if utterance_id in self.reference_embeddings_by_id
            else "centroid_base"
        )
        return {
            "speaker_cosine_sim": cosine_similarity(cand_emb, ref_emb),
            "speaker_embedder": self.embedder.backend_name,
            "speaker_reference_mode": mode,
        }
