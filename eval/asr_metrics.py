"""Dual-ASR and LM-free CTC evaluation metrics for PhonoCode.

Implements:
- Whisper-compatible English normalization (numbers ``40 == forty``, ``9 == nine``,
  contractions, punctuation)
- Pure Devanagari Unicode NFC normalization (strips CTC special tokens like ``<s>``/``|``,
  keeps strictly ``\\u0900-\\u097F`` + spaces)
- Non-Latin/non-Devanagari script hallucination detector (flags Arabic/Urdu/CJK flips
  without letting them corrupt WER/CER averages)
- Exact WER / CER / PER (using ``jiwer`` when installed, pure-Python Levenshtein fallback)
- Dual-ASR policy:
  - ``M1_accent`` & ``R0_us_english_regression``: ``openai/whisper-large-v3`` forced
    ``language="en"``, ``task="transcribe"`` scored against ASCII ``text`` with English
    number normalization, plus LM-free CTC IPA (``facebook/wav2vec2-xlsr-53-espeak-cv-ft``).
  - ``M2_phonetics`` & ``M3_romanized_hindi``: ``openai/whisper-large-v3`` forced
    ``language="hi"``, ``task="transcribe"`` AND ``vasista22/whisper-hindi-large-v2``
    forced ``language="hi"`` scored against Devanagari ``devanagari_ref``, plus LM-free
    CTC IPA and LM-free Hindi CTC (``Harveenchadha/vakyansh-wav2vec2-hindi-him-4200``).
  - ``M4_codeswitch``: same forced ``language="hi"`` Dual-ASR + LM-free CTC, PLUS an
    explicit ``language="en"`` pass on ``openai/whisper-large-v3`` (``whisper_v3_en_text``)
    for English code-switch spans and homograph disambiguation.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from phonocode.interfaces import PromptItem

try:  # Optional acceleration; pure-Python Levenshtein fallback is always available.
    import jiwer as _jiwer
except ImportError:  # pragma: no cover - tested via fallback locally
    _jiwer = None

WHISPER_LARGE_V3_ID = "openai/whisper-large-v3"
WHISPER_HINDI_LARGE_V2_ID = "vasista22/whisper-hindi-large-v2"
CTC_IPA_MODEL_ID = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
CTC_HINDI_MODEL_ID = "Harveenchadha/vakyansh-wav2vec2-hindi-him-4200"

ENGLISH_MILESTONES = frozenset({"M1_accent", "R0_us_english_regression"})
HINDI_HINGLISH_MILESTONES = frozenset(
    {"M2_phonetics", "M3_romanized_hindi", "M4_codeswitch"}
)

_CTC_SPECIAL_RE = re.compile(r"</?(?:s|pad|unk|bos|eos)>|\[(?:PAD|UNK|BOS|EOS)\]", re.IGNORECASE)
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_EN_PUNCT_RE = re.compile(r"[^\w\s']")
_DEV_ONLY_RE = re.compile(r"[^\u0900-\u097F\s]")
_IPA_STRIP_RE = re.compile(r"[\s/\[\]\(\)\.,;:!?\"'ˈˌ‿-]+")

# Standard cardinal number words for deterministic Whisper-style English normalization
# (ensuring e.g. "40" == "forty" and "9" == "nine" locally and on ASPIRE 2A).
_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = (
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
)

_ORDINAL_DIGIT_MAP = {
    "1st": "first",
    "2nd": "second",
    "3rd": "third",
    "4th": "fourth",
    "5th": "fifth",
    "6th": "sixth",
    "7th": "seventh",
    "8th": "eighth",
    "9th": "ninth",
    "10th": "tenth",
    "11th": "eleventh",
    "12th": "twelfth",
    "20th": "twentieth",
    "30th": "thirtieth",
}

_ENGLISH_TRANSLATION_MARKERS = frozenset(
    {
        "the", "and", "are", "was", "were", "will", "would", "should", "could",
        "have", "has", "had", "been", "being", "there", "their", "they", "them",
        "this", "that", "these", "those", "with", "from", "into", "about", "after",
        "before", "because", "today", "tomorrow", "yesterday", "morning", "evening",
        "water", "cold", "people", "moment", "listen", "going", "coming", "please",
        "very", "much", "many", "every", "always", "never", "outside", "inside",
        "home", "house", "weather", "food", "work", "brother", "mother", "child",
        "road", "roads", "rain", "book", "walk", "eat", "drink", "read", "write",
        "speak", "said", "went", "came", "made", "kept", "bring", "forget",
        "straight", "leave", "leaving", "pleasant", "garden", "fresh", "plate",
        "flour", "clouds", "fog", "drum", "sound", "box", "fruit", "flowers",
        "slowly", "sunlight", "dust", "farmers", "fields", "river", "parrot",
        "guava", "tree", "branch", "wait", "for", "you", "your", "our", "we",
        "she", "his", "her", "its", "not", "but", "all", "can", "just", "only",
    }
)


def _int_to_words(n: int) -> str:
    """Convert non-negative integer ``0 <= n <= 999999`` to English words."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        tens, rem = divmod(n, 10)
        return _TENS[tens] if rem == 0 else f"{_TENS[tens]} {_ONES[rem]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        prefix = f"{_ONES[hundreds]} hundred"
        return prefix if rem == 0 else f"{prefix} {_int_to_words(rem)}"
    if n < 1_000_000:
        thousands, rem = divmod(n, 1000)
        prefix = f"{_int_to_words(thousands)} thousand"
        return prefix if rem == 0 else f"{prefix} {_int_to_words(rem)}"
    return str(n)


def strip_ctc_special_tokens(text: str) -> str:
    """Remove raw CTC blank/special tokens (``<s>``, ``<pad>``, ``|``) cleanly."""
    cleaned = _CTC_SPECIAL_RE.sub("", text or "")
    cleaned = cleaned.replace("|", " ")
    return " ".join(cleaned.split())


def normalize_english(text: str) -> str:
    """Whisper-compatible English normalization (numbers, punctuation, casing).

    Normalizes numeric tokens such as ``40`` -> ``forty``, ``9`` -> ``nine``,
    ``5:00`` / ``5 o'clock`` -> ``five o clock`` so numeric formatting differences
    between Whisper output and orthographic prompts never cause false WER errors.
    """
    normalized = unicodedata.normalize("NFC", text or "").lower()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    normalized = normalized.replace("-", " ").replace("/", " ")
    # Normalize "5:00" -> "5" when followed by nothing or o'clock.
    normalized = re.sub(r"\b(\d{1,2}):00\b", r"\1", normalized)
    # Normalize "o'clock" -> "o clock" consistently.
    normalized = re.sub(r"\bo'clock\b", "o clock", normalized)
    normalized = _EN_PUNCT_RE.sub(" ", normalized)

    out_tokens: list[str] = []
    for raw_tok in normalized.split():
        tok = raw_tok.strip("'")
        if not tok:
            continue
        if tok in _ORDINAL_DIGIT_MAP:
            out_tokens.append(_ORDINAL_DIGIT_MAP[tok])
        elif tok.isdigit() and len(tok) <= 6:
            out_tokens.extend(_int_to_words(int(tok)).split())
        else:
            out_tokens.append(tok)
    return " ".join(out_tokens)


def normalize_devanagari(text: str) -> str:
    """Normalize Devanagari text with Unicode NFC, keeping strictly ``\\u0900-\\u097F`` + spaces.

    Strips CTC special tokens (``<s>``, ``</s>``, ``<pad>``, ``|``), zero-width joiners,
    Devanagari dandas, punctuation, and stray ASCII/non-Devanagari characters so
    Devanagari CER/WER is never inflated by blank tokens or script artifacts.
    """
    cleaned = strip_ctc_special_tokens(text or "")
    normalized = unicodedata.normalize("NFC", cleaned)
    normalized = normalized.replace("\u0964", " ").replace("\u0965", " ")
    normalized = normalized.replace("\u200c", "").replace("\u200d", "")
    normalized = _DEV_ONLY_RE.sub(" ", normalized)
    return " ".join(normalized.split())


def normalize_ipa(text: str) -> str:
    """Normalize IPA transcriptions for phone/character error rate computation."""
    cleaned = strip_ctc_special_tokens(text or "")
    normalized = unicodedata.normalize("NFC", cleaned)
    return _IPA_STRIP_RE.sub("", normalized)


def normalize_text(text: str, *, lang: str = "en") -> str:
    """Dispatch normalization by language/script convention."""
    if lang.lower() in {"hi", "hindi", "devanagari", "hinglish"}:
        return normalize_devanagari(text)
    if lang.lower() == "ipa":
        return normalize_ipa(text)
    return normalize_english(text)


def detect_script_hallucination(text: str) -> dict[str, Any]:
    """Detect non-Latin / non-Devanagari script outputs (e.g., Arabic/Urdu/CJK flips).

    Flags Whisper hallucinations such as Arabic ``شكراً لكم`` or Urdu script so
    they are reported explicitly via ``whisper_v3_hallucination_rate`` rather than
    silently corrupting WER/CER averages.
    """
    cleaned = unicodedata.normalize("NFC", strip_ctc_special_tokens(text or "")).strip()
    if not cleaned:
        return {
            "is_script_hallucination": False,
            "foreign_alpha_count": 0,
            "foreign_alpha_ratio": 0.0,
            "devanagari_count": 0,
            "latin_count": 0,
        }

    dev_count = 0
    lat_count = 0
    foreign_count = 0
    for ch in cleaned:
        if "\u0900" <= ch <= "\u097F":
            dev_count += 1
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            lat_count += 1
        elif unicodedata.category(ch).startswith("L"):
            # Allow Latin extended letters (diacritics like ā, ī, ū) as Latin,
            # while flagging Arabic/Urdu, CJK, Cyrillic, Greek, etc. as foreign.
            name = unicodedata.name(ch, "")
            if "LATIN" in name:
                lat_count += 1
            else:
                foreign_count += 1

    total_alpha = dev_count + lat_count + foreign_count
    foreign_ratio = (foreign_count / total_alpha) if total_alpha > 0 else 0.0
    is_hallucination = bool(foreign_count >= 2 or foreign_ratio > 0.10)
    return {
        "is_script_hallucination": is_hallucination,
        "foreign_alpha_count": int(foreign_count),
        "foreign_alpha_ratio": float(foreign_ratio),
        "devanagari_count": int(dev_count),
        "latin_count": int(lat_count),
    }


def levenshtein_distance(ref_seq: Sequence[str], hyp_seq: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    n = len(ref_seq)
    m = len(hyp_seq)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r_i = ref_seq[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_i == hyp_seq[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev, curr = curr, prev
    return prev[m]


def semi_global_edit_distance(target_seq: Sequence[str], hyp_seq: Sequence[str]) -> int:
    """Minimum edit distance aligning ``target_seq`` anywhere inside ``hyp_seq``."""
    n = len(target_seq)
    m = len(hyp_seq)
    if n == 0:
        return 0
    if m == 0:
        return n

    prev = [0] * (m + 1)
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        t_i = target_seq[i - 1]
        for j in range(1, m + 1):
            cost = 0 if t_i == hyp_seq[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev, curr = curr, prev
    return min(prev)


def compute_wer(reference: str, hypothesis: str, *, lang: str = "en") -> float:
    """Compute Word Error Rate using ``jiwer`` when available, else exact Levenshtein."""
    ref_norm = normalize_text(reference, lang=lang)
    hyp_norm = normalize_text(hypothesis, lang=lang)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    if not hyp_norm:
        return 1.0
    if _jiwer is not None:
        return float(_jiwer.wer(ref_norm, hyp_norm))
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    return float(levenshtein_distance(ref_words, hyp_words)) / float(len(ref_words))


def compute_cer(reference: str, hypothesis: str, *, lang: str = "hi") -> float:
    """Compute Character Error Rate using ``jiwer`` when available, else exact Levenshtein."""
    ref_norm = normalize_text(reference, lang=lang)
    hyp_norm = normalize_text(hypothesis, lang=lang)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    if not hyp_norm:
        return 1.0
    if _jiwer is not None:
        return float(_jiwer.cer(ref_norm, hyp_norm))
    return float(levenshtein_distance(list(ref_norm), list(hyp_norm))) / float(
        len(ref_norm)
    )


def compute_per(reference_ipa: str, hypothesis_ipa: str) -> float:
    """Compute full-sequence IPA Phone Error Rate."""
    ref_norm = normalize_ipa(reference_ipa)
    hyp_norm = normalize_ipa(hypothesis_ipa)
    if not ref_norm:
        return 0.0 if not hyp_norm else 1.0
    return float(levenshtein_distance(list(ref_norm), list(hyp_norm))) / float(
        len(ref_norm)
    )


def compute_target_ipa_per(
    expected_ipa_targets: Sequence[str],
    hypothesis_ipa: str,
) -> float:
    """Compute mean targeted IPA PER via semi-global alignment against utterance IPA."""
    targets = [normalize_ipa(t) for t in expected_ipa_targets if normalize_ipa(t)]
    if not targets:
        return 0.0
    hyp_norm = normalize_ipa(hypothesis_ipa)
    if not hyp_norm:
        return 1.0
    scores = [
        float(semi_global_edit_distance(list(target), list(hyp_norm))) / float(len(target))
        for target in targets
    ]
    return float(sum(scores) / len(scores))


def detect_silent_translation(
    whisper_text: str,
    devanagari_ref: str | None,
    milestone: str,
    prompt_text: str | None = None,
) -> dict[str, Any]:
    """Detect when Whisper silently translates Hindi/Hinglish into English prose."""
    if milestone not in HINDI_HINGLISH_MILESTONES or not devanagari_ref:
        return {
            "is_silent_translation": False,
            "reason": "not_applicable",
            "devanagari_ratio": 0.0,
            "latin_ratio": 0.0,
            "romanized_overlap": 0.0,
            "english_marker_ratio": 0.0,
        }

    text = unicodedata.normalize("NFC", whisper_text or "").strip()
    if not text:
        return {
            "is_silent_translation": False,
            "reason": "empty_output",
            "devanagari_ratio": 0.0,
            "latin_ratio": 0.0,
            "romanized_overlap": 0.0,
            "english_marker_ratio": 0.0,
        }

    n_dev = len(_DEVANAGARI_RE.findall(text))
    n_lat = len(_LATIN_RE.findall(text))
    total_alpha = n_dev + n_lat
    if total_alpha == 0:
        return {
            "is_silent_translation": False,
            "reason": "no_alphabetic_chars",
            "devanagari_ratio": 0.0,
            "latin_ratio": 0.0,
            "romanized_overlap": 0.0,
            "english_marker_ratio": 0.0,
        }

    dev_ratio = n_dev / total_alpha
    lat_ratio = n_lat / total_alpha

    if dev_ratio >= 0.15:
        return {
            "is_silent_translation": False,
            "reason": "devanagari_present",
            "devanagari_ratio": float(dev_ratio),
            "latin_ratio": float(lat_ratio),
            "romanized_overlap": 0.0,
            "english_marker_ratio": 0.0,
        }

    hyp_tokens = normalize_english(text).split()
    if not hyp_tokens:
        return {
            "is_silent_translation": False,
            "reason": "no_latin_tokens",
            "devanagari_ratio": float(dev_ratio),
            "latin_ratio": float(lat_ratio),
            "romanized_overlap": 0.0,
            "english_marker_ratio": 0.0,
        }

    en_hits = sum(1 for tok in hyp_tokens if tok in _ENGLISH_TRANSLATION_MARKERS)
    en_ratio = en_hits / len(hyp_tokens)

    romanized_overlap = 0.0
    if prompt_text:
        prompt_tokens = set(normalize_english(prompt_text).split())
        if prompt_tokens:
            matched = sum(1 for tok in hyp_tokens if tok in prompt_tokens)
            romanized_overlap = matched / len(hyp_tokens)
            hindi_prompt_tokens = {
                tok for tok in prompt_tokens if tok not in _ENGLISH_TRANSLATION_MARKERS
            }
            hindi_preserved = (
                sum(1 for tok in set(hyp_tokens) if tok in hindi_prompt_tokens)
                / max(1, len(hindi_prompt_tokens))
            )
        else:
            hindi_preserved = 0.0
    else:
        hindi_preserved = 0.0

    is_translated = False
    reason = "romanized_latin_transcription"
    if en_hits >= 2 and en_ratio >= 0.15 and romanized_overlap < 0.55:
        is_translated = True
        reason = "english_translation_detected"
    elif en_ratio >= 0.30 and hindi_preserved < 0.35:
        is_translated = True
        reason = "english_translation_high_marker_ratio"

    return {
        "is_silent_translation": bool(is_translated),
        "reason": reason,
        "devanagari_ratio": float(dev_ratio),
        "latin_ratio": float(lat_ratio),
        "romanized_overlap": float(romanized_overlap),
        "english_marker_ratio": float(en_ratio),
    }


@runtime_checkable
class WhisperTranscriber(Protocol):
    """Protocol for Whisper ASR transcribers (real HF or injectable mock)."""

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
        task: str = "transcribe",
    ) -> str: ...


@runtime_checkable
class CTCScorer(Protocol):
    """Protocol for LM-free CTC acoustic recognizers (real HF or injectable mock)."""

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str: ...


def _resample_to_16k(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample mono float32 audio to 16 kHz for Whisper/Wav2Vec2 encoders."""
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sample_rate == 16000 or wav.size == 0:
        return wav
    from math import gcd
    from scipy.signal import resample_poly

    g = gcd(sample_rate, 16000)
    return resample_poly(wav, 16000 // g, sample_rate // g).astype(np.float32)


class HFWhisperTranscriber:
    """Lazy HuggingFace Whisper wrapper supporting ``whisper-large-v3`` and Hindi Whisper."""

    def __init__(
        self,
        model_id: str = WHISPER_LARGE_V3_ID,
        *,
        device: str | None = None,
        torch_dtype: str = "float16",
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = (
            torch.float16
            if (resolved_device.startswith("cuda") and self.torch_dtype == "float16")
            else torch.float32
        )
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        ).to(resolved_device)
        gen_cfg = getattr(self._model, "generation_config", None)
        if gen_cfg is not None:
            if getattr(gen_cfg, "forced_decoder_ids", None) is not None:
                gen_cfg.forced_decoder_ids = None
            if getattr(gen_cfg, "suppress_tokens", None) == []:
                gen_cfg.suppress_tokens = None
            if getattr(gen_cfg, "begin_suppress_tokens", None) == []:
                gen_cfg.begin_suppress_tokens = None
        cfg_obj = getattr(self._model, "config", None)
        if cfg_obj is not None:
            if getattr(cfg_obj, "forced_decoder_ids", None) is not None:
                cfg_obj.forced_decoder_ids = None
            if getattr(cfg_obj, "suppress_tokens", None) == []:
                cfg_obj.suppress_tokens = None
            if getattr(cfg_obj, "begin_suppress_tokens", None) == []:
                cfg_obj.begin_suppress_tokens = None
        self._model.eval()
        self._device = resolved_device
        self._dtype = dtype

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int,
        *,
        language: str | None = None,
        task: str = "transcribe",
    ) -> str:
        self._ensure_loaded()
        import torch

        wav_16k = _resample_to_16k(audio, sample_rate)
        inputs = self._processor(
            wav_16k,
            sampling_rate=16000,
            return_tensors="pt",
        )
        input_features = inputs.input_features.to(self._device, dtype=self._dtype)
        gen_cfg = getattr(self._model, "generation_config", None)
        supports_lang_kwarg = bool(getattr(gen_cfg, "lang_to_id", None))
        gen_kwargs: dict[str, Any] = {}
        if supports_lang_kwarg or gen_cfg is None:
            gen_kwargs["task"] = task
            if language is not None:
                gen_kwargs["language"] = language
        elif language is not None and hasattr(self._processor, "get_decoder_prompt_ids"):
            gen_kwargs["forced_decoder_ids"] = self._processor.get_decoder_prompt_ids(
                language=language, task=task
            )
        with torch.inference_mode():
            pred_ids = self._model.generate(input_features, **gen_kwargs)
        decoded = self._processor.batch_decode(pred_ids, skip_special_tokens=True)
        return str(decoded[0]).strip() if decoded else ""


class HFCTCScorer:
    """Lazy HuggingFace LM-free greedy-argmax CTC recognizer (IPA or Hindi Devanagari)."""

    def __init__(
        self,
        model_id: str = CTC_IPA_MODEL_ID,
        *,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self._processor: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import (
            AutoModelForCTC,
            AutoProcessor,
            Wav2Vec2CTCTokenizer,
            Wav2Vec2FeatureExtractor,
            Wav2Vec2Processor,
        )

        resolved_device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._processor = AutoProcessor.from_pretrained(
                self.model_id, do_phonemize=False
            )
        except Exception:
            fe = Wav2Vec2FeatureExtractor.from_pretrained(self.model_id)
            tok = Wav2Vec2CTCTokenizer.from_pretrained(self.model_id)
            self._processor = Wav2Vec2Processor(feature_extractor=fe, tokenizer=tok)
        self._model = AutoModelForCTC.from_pretrained(self.model_id).to(resolved_device)
        self._model.eval()
        self._device = resolved_device

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
        self._ensure_loaded()
        import torch

        wav_16k = _resample_to_16k(audio, sample_rate)
        inputs = self._processor(
            wav_16k,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        input_values = inputs.input_values.to(self._device)
        with torch.inference_mode():
            logits = self._model(input_values).logits
            pred_ids = torch.argmax(logits, dim=-1)
        try:
            decoded = self._processor.batch_decode(pred_ids, skip_special_tokens=True)
        except TypeError:
            decoded = self._processor.batch_decode(pred_ids)
        raw = str(decoded[0]).strip() if decoded else ""
        return strip_ctc_special_tokens(raw)


class DualASREvaluator:
    """Runs the PhonoCode Dual-ASR + LM-free CTC evaluation policy per milestone."""

    def __init__(
        self,
        *,
        whisper_v3: WhisperTranscriber | None = None,
        whisper_hi: WhisperTranscriber | None = None,
        ctc_ipa: CTCScorer | None = None,
        ctc_hindi: CTCScorer | None = None,
        device: str | None = None,
    ) -> None:
        self.whisper_v3 = whisper_v3 or HFWhisperTranscriber(
            WHISPER_LARGE_V3_ID, device=device
        )
        self.whisper_hi = whisper_hi or HFWhisperTranscriber(
            WHISPER_HINDI_LARGE_V2_ID, device=device
        )
        self.ctc_ipa = ctc_ipa or HFCTCScorer(CTC_IPA_MODEL_ID, device=device)
        self.ctc_hindi = ctc_hindi or HFCTCScorer(CTC_HINDI_MODEL_ID, device=device)

    def evaluate_utterance(
        self,
        prompt: PromptItem,
        audio: np.ndarray,
        sample_rate: int,
    ) -> dict[str, Any]:
        """Evaluate one synthesized utterance according to its milestone's ASR policy."""
        milestone = prompt.milestone

        if milestone in ENGLISH_MILESTONES:
            v3_text = self.whisper_v3.transcribe(
                audio, sample_rate, language="en", task="transcribe"
            )
            halluc = detect_script_hallucination(v3_text)
            is_halluc = bool(halluc["is_script_hallucination"])
            en_wer = None if is_halluc else compute_wer(prompt.text, v3_text, lang="en")
            en_cer = None if is_halluc else compute_cer(prompt.text, v3_text, lang="en")

            ipa_text = ""
            ipa_per: float | None = None
            if prompt.expected_ipa_targets:
                ipa_text = strip_ctc_special_tokens(
                    self.ctc_ipa.transcribe(audio, sample_rate)
                )
                ipa_per = compute_target_ipa_per(prompt.expected_ipa_targets, ipa_text)

            return {
                "asr_policy": "english_whisper_v3",
                "whisper_v3_text": v3_text,
                "whisper_v3_en_text": v3_text,
                "whisper_v3_hallucination": is_halluc,
                "whisper_v3_hallucination_info": halluc,
                "whisper_en_wer": en_wer,
                "whisper_en_cer": en_cer,
                "whisper_v3_devanagari_wer": None,
                "whisper_v3_devanagari_cer": None,
                "whisper_hi_text": None,
                "whisper_hi_wer": None,
                "whisper_hi_cer": None,
                "ctc_ipa_text": ipa_text,
                "ctc_ipa_per": ipa_per,
                "ctc_hindi_text": None,
                "ctc_hindi_cer": None,
                "silent_translation": False,
                "silent_translation_info": {
                    "is_silent_translation": False,
                    "reason": "not_applicable",
                },
                "primary_wer": en_wer,
                "primary_cer": en_cer,
            }

        # M2_phonetics, M3_romanized_hindi, M4_codeswitch:
        # Force language="hi" on whisper-large-v3 (prevents Arabic/Urdu flips) +
        # vasista22/whisper-hindi-large-v2 + LM-free CTC (IPA + Hindi Devanagari).
        # On M4_codeswitch, also run an explicit language="en" pass on whisper-large-v3
        # for English code-switch spans and homograph disambiguation.
        dev_ref = prompt.devanagari_ref or ""
        v3_hi_text = self.whisper_v3.transcribe(
            audio, sample_rate, language="hi", task="transcribe"
        )
        halluc = detect_script_hallucination(v3_hi_text)
        is_v3_halluc = bool(halluc["is_script_hallucination"])

        st_info = detect_silent_translation(
            v3_hi_text,
            dev_ref,
            milestone,
            prompt_text=prompt.text,
        )
        if dev_ref and not is_v3_halluc:
            v3_dev_wer = compute_wer(dev_ref, v3_hi_text, lang="hi")
            v3_dev_cer = compute_cer(dev_ref, v3_hi_text, lang="hi")
        else:
            v3_dev_wer = None
            v3_dev_cer = None

        v3_en_text: str | None = None
        if milestone == "M4_codeswitch":
            v3_en_text = self.whisper_v3.transcribe(
                audio, sample_rate, language="en", task="transcribe"
            )

        hi_text = self.whisper_hi.transcribe(
            audio, sample_rate, language="hi", task="transcribe"
        )
        hi_halluc = detect_script_hallucination(hi_text)
        if dev_ref and not hi_halluc["is_script_hallucination"]:
            hi_wer = compute_wer(dev_ref, hi_text, lang="hi")
            hi_cer = compute_cer(dev_ref, hi_text, lang="hi")
        else:
            hi_wer = None
            hi_cer = None

        ipa_text = strip_ctc_special_tokens(self.ctc_ipa.transcribe(audio, sample_rate))
        ipa_per = (
            compute_target_ipa_per(prompt.expected_ipa_targets, ipa_text)
            if prompt.expected_ipa_targets
            else None
        )

        ctc_hi_text = strip_ctc_special_tokens(
            self.ctc_hindi.transcribe(audio, sample_rate)
        )
        ctc_hi_cer = compute_cer(dev_ref, ctc_hi_text, lang="hi") if dev_ref else None

        return {
            "asr_policy": (
                "dual_asr_hi_en_plus_lm_free_ctc"
                if milestone == "M4_codeswitch"
                else "dual_asr_hi_plus_lm_free_ctc"
            ),
            "whisper_v3_text": v3_hi_text,
            "whisper_v3_en_text": v3_en_text,
            "whisper_v3_hallucination": is_v3_halluc,
            "whisper_v3_hallucination_info": halluc,
            "whisper_en_wer": None,
            "whisper_en_cer": None,
            "whisper_v3_devanagari_wer": v3_dev_wer,
            "whisper_v3_devanagari_cer": v3_dev_cer,
            "whisper_hi_text": hi_text,
            "whisper_hi_wer": hi_wer,
            "whisper_hi_cer": hi_cer,
            "ctc_ipa_text": ipa_text,
            "ctc_ipa_per": ipa_per,
            "ctc_hindi_text": ctc_hi_text,
            "ctc_hindi_cer": ctc_hi_cer,
            "silent_translation": bool(st_info["is_silent_translation"]),
            "silent_translation_info": st_info,
            "primary_wer": hi_wer,
            "primary_cer": hi_cer,
        }
