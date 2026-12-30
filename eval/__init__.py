"""PhonoCode development suite and evaluation harness."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from eval.asr_metrics import (
    CTC_HINDI_MODEL_ID,
    CTC_IPA_MODEL_ID,
    WHISPER_HINDI_LARGE_V2_ID,
    WHISPER_LARGE_V3_ID,
    DualASREvaluator,
    compute_cer,
    compute_per,
    compute_target_ipa_per,
    compute_wer,
    detect_silent_translation,
)
from eval.bootstrap import (
    DEFAULT_BOOTSTRAP_B,
    DEFAULT_BOOTSTRAP_SEED,
    bootstrap_ci,
    compute_milestone_bootstrap_summary,
    paired_bootstrap_delta,
)
from eval.psp_diagnostics import (
    compute_aspiration_proxy,
    compute_audio_sanity,
    compute_npvi,
    compute_psp_diagnostics,
    compute_retroflexion_proxy,
    compute_vowel_monophthong_proxy,
    evaluate_homograph_pairs,
    npvi_from_durations,
    score_homograph_utterance,
)
from eval.speaker_sim import (
    ChatterboxVoiceEncoderEmbedder,
    SpeakerSimilarityEvaluator,
    SpectralSpeakerEmbedder,
    cosine_similarity,
)

__all__ = [
    "CTC_HINDI_MODEL_ID",
    "CTC_IPA_MODEL_ID",
    "DEFAULT_BOOTSTRAP_B",
    "DEFAULT_BOOTSTRAP_SEED",
    "WHISPER_HINDI_LARGE_V2_ID",
    "WHISPER_LARGE_V3_ID",
    "ChatterboxVoiceEncoderEmbedder",
    "DualASREvaluator",
    "SpeakerSimilarityEvaluator",
    "SpectralSpeakerEmbedder",
    "bootstrap_ci",
    "compute_aspiration_proxy",
    "compute_audio_sanity",
    "compute_cer",
    "compute_milestone_bootstrap_summary",
    "compute_npvi",
    "compute_per",
    "compute_psp_diagnostics",
    "compute_retroflexion_proxy",
    "compute_target_ipa_per",
    "compute_vowel_monophthong_proxy",
    "compute_wer",
    "cosine_similarity",
    "detect_silent_translation",
    "evaluate_homograph_pairs",
    "load_dev_prompts",
    "npvi_from_durations",
    "paired_bootstrap_delta",
    "run_eval_dev",
    "score_homograph_utterance",
]


def __getattr__(name: str):
    if name in {"load_dev_prompts", "run_eval_dev"}:
        from eval import eval_dev

        return getattr(eval_dev, name)
    raise AttributeError(f"module 'eval' has no attribute {name!r}")
