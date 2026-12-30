"""Unit and end-to-end tests for the 48-utterance dev suite and evaluation harness."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eval.asr_metrics import (
    DualASREvaluator,
    compute_cer,
    compute_per,
    compute_target_ipa_per,
    compute_wer,
    detect_script_hallucination,
    detect_silent_translation,
    normalize_devanagari,
    normalize_english,
    strip_ctc_special_tokens,
)
from eval.bootstrap import bootstrap_ci, paired_bootstrap_delta
from eval.eval_dev import _parse_args, load_dev_prompts, load_wav, run_eval_dev
from eval.psp_diagnostics import (
    compute_aspiration_proxy,
    compute_audio_sanity,
    compute_ctc_phonological_metrics,
    compute_npvi,
    compute_psp_diagnostics,
    compute_retroflexion_proxy,
    compute_vowel_monophthong_proxy,
    evaluate_homograph_pairs,
    npvi_from_durations,
    score_homograph_utterance,
)
from eval.speaker_sim import (
    SpeakerSimilarityEvaluator,
    SpectralSpeakerEmbedder,
    cosine_similarity,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEV_PROMPTS_PATH = REPO_ROOT / "data" / "dev_prompts.jsonl"
DATA_README_PATH = REPO_ROOT / "data" / "README.md"

EXPECTED_SCHEMA_KEYS = {
    "id",
    "milestone",
    "text",
    "devanagari_ref",
    "target_phenomena",
    "expected_ipa_targets",
    "homograph_pair",
    "listening_cue",
}

EXPECTED_MILESTONE_COUNTS = {
    "M1_accent": 10,
    "M2_phonetics": 10,
    "M3_romanized_hindi": 10,
    "M4_codeswitch": 12,
    "R0_us_english_regression": 6,
}

HOMOGRAPH_KEYS = {
    "pair_id",
    "surface_form",
    "sense_lang",
    "partner_id",
    "disambiguation_target",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


# ---------------------------------------------------------------------------
# 1. Dev Suite (data/dev_prompts.jsonl & data/README.md) Validation
# ---------------------------------------------------------------------------


def test_dev_prompts_schema_counts_and_constraints() -> None:
    assert DEV_PROMPTS_PATH.is_file(), "data/dev_prompts.jsonl must exist"
    assert DATA_README_PATH.is_file(), "data/README.md must exist"

    raw_lines = [
        line.strip()
        for line in DEV_PROMPTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(raw_lines) == 48, f"Expected exactly 48 rows, got {len(raw_lines)}"

    records = [json.loads(line) for line in raw_lines]

    # Unique IDs & exact schema keys on every row.
    ids = [r["id"] for r in records]
    assert len(set(ids)) == 48, "All utterance IDs must be unique"

    for r in records:
        assert set(r.keys()) == EXPECTED_SCHEMA_KEYS, f"Schema mismatch on {r.get('id')}"
        assert isinstance(r["text"], str) and r["text"].strip()
        # Strict 7-bit printable ASCII only in text.
        for ch in r["text"]:
            assert 0x20 <= ord(ch) <= 0x7E, f"Non-ASCII char {ch!r} in {r['id']}"
        assert isinstance(r["target_phenomena"], list) and len(r["target_phenomena"]) >= 1
        assert isinstance(r["expected_ipa_targets"], list) and len(r["expected_ipa_targets"]) >= 1
        assert isinstance(r["listening_cue"], str) and len(r["listening_cue"].strip()) > 10

        ms = r["milestone"]
        if ms in {"M1_accent", "R0_us_english_regression"}:
            assert r["devanagari_ref"] is None, f"{r['id']} must have devanagari_ref=None"
        else:
            assert isinstance(r["devanagari_ref"], str) and r["devanagari_ref"].strip()
            assert DEVANAGARI_RE.search(r["devanagari_ref"]), (
                f"{r['id']} devanagari_ref must contain Devanagari characters"
            )

    # Exact milestone counts.
    counts = Counter(r["milestone"] for r in records)
    assert dict(counts) == EXPECTED_MILESTONE_COUNTS


def test_dev_prompts_reciprocal_homograph_pairs_in_m4() -> None:
    records = [
        json.loads(line)
        for line in DEV_PROMPTS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {r["id"]: r for r in records}

    paired = [r for r in records if r["homograph_pair"] is not None]
    assert len(paired) >= 6, "M4 must contain at least 3 reciprocal homograph pairs (6 utterances)"

    pair_groups: dict[str, list[dict[str, Any]]] = {}
    for r in paired:
        assert r["milestone"] == "M4_codeswitch"
        hp = r["homograph_pair"]
        assert isinstance(hp, dict)
        assert set(hp.keys()) == HOMOGRAPH_KEYS

        partner = by_id[hp["partner_id"]]
        assert partner["homograph_pair"] is not None
        assert partner["homograph_pair"]["partner_id"] == r["id"]
        assert partner["homograph_pair"]["pair_id"] == hp["pair_id"]
        assert partner["homograph_pair"]["surface_form"] == hp["surface_form"]
        assert {hp["sense_lang"], partner["homograph_pair"]["sense_lang"]} == {"en", "hi"}

        # Surface form must appear as a standalone word in text (case-insensitive).
        surface_re = re.compile(rf"\b{re.escape(hp['surface_form'])}\b", re.IGNORECASE)
        assert surface_re.search(r["text"]), (
            f"Surface form {hp['surface_form']!r} missing in {r['id']}: {r['text']}"
        )
        pair_groups.setdefault(hp["pair_id"], []).append(r)

    assert len(pair_groups) >= 3
    for pair_id, members in pair_groups.items():
        assert len(members) == 2, f"Homograph pair {pair_id} must have exactly 2 utterances"


def test_dev_prompts_zero_overlap_with_rishabh_sentence() -> None:
    forbidden_substrings = (
        "rishabh",
        "reschedule",
        "kar sakte",
        "thoda late",
        "ho jayega",
        "kal ki meeting",
    )
    probe_tokens = set(
        normalize_english(
            "Hey Rishabh, kal ki meeting reschedule kar sakte hain? Mujhe thoda late ho jayega."
        ).split()
    )

    prompts = load_dev_prompts(DEV_PROMPTS_PATH)
    assert len(prompts) == 48
    for p in prompts:
        lowered = p.text.lower()
        for phrase in forbidden_substrings:
            assert phrase not in lowered, f"Forbidden phrase {phrase!r} found in {p.id}"
        utt_tokens = set(normalize_english(p.text).split())
        jaccard = len(utt_tokens & probe_tokens) / max(1, len(utt_tokens | probe_tokens))
        assert jaccard < 0.20, f"Excessive token overlap ({jaccard:.2f}) with probe in {p.id}"


def test_data_readme_documents_schema_and_isolation() -> None:
    readme = DATA_README_PATH.read_text(encoding="utf-8")
    for token in (
        "dev_prompts.jsonl",
        "M1_accent",
        "M2_phonetics",
        "M3_romanized_hindi",
        "M4_codeswitch",
        "R0_us_english_regression",
        "homograph_pair",
        "phonocode_heldout",
    ):
        assert token in readme


# ---------------------------------------------------------------------------
# 2. ASR Metrics, Silent-Translation Detector & LM-Free CTC
# ---------------------------------------------------------------------------


def test_wer_cer_per_and_normalization() -> None:
    # Whisper-compatible English number & punctuation normalization.
    assert normalize_english("Hello, World! It's 5 o'clock.") == "hello world it's five o clock"
    assert normalize_english("arrived 40 minutes") == normalize_english("arrived forty minutes")
    assert normalize_english("open until 9 every") == normalize_english("open until nine every")
    assert compute_wer(
        "The monsoon train from Pune arrived forty minutes behind schedule.",
        "The monsoon train from Pune arrived 40 minutes behind schedule,",
        lang="en",
    ) == 0.0
    assert compute_wer(
        "The neighborhood library stays open until nine every Thursday evening.",
        "The neighborhood library stays open until 9 every Thursday evening.",
        lang="en",
    ) == 0.0

    # Devanagari Unicode NFC normalization & CTC <s> special-token stripping.
    assert normalize_devanagari("आज मौसम बहुत सुहाना है।") == "आज मौसम बहुत सुहाना है"
    raw_ctc_m4_01 = (
        "<s>क<s>ो<s>ड<s>र<s>व<s>्<s>य<s>ू<s> <s>क<s>े<s> <s>ब<s>आ<s>ह<s>ु<s>म<s>न<s>े<s> "
        "<s>फ<s>ि<s>क<s>्स<s> <s>क<s>ो<s> <s>म<s>े<s>न<s> <s>ब<s>्<s>र<s>ा<s>ं<s>च<s> "
        "<s>म<s>े<s>न<s> <s>म<s>र<s>्<s>च<s> <s>क<s>ा<s> द<s>ि<s>य<s>ा<s> "
    )
    ref_m4_01 = "कोड रिव्यू के बाद हमने फिक्स को मेन ब्रांच में मर्ज कर दिया।"
    assert "s" not in strip_ctc_special_tokens(raw_ctc_m4_01)
    m4_ctc_cer = compute_cer(ref_m4_01, raw_ctc_m4_01, lang="hi")
    assert 0.0 < m4_ctc_cer < 0.25, f"Expected sensible low CER on M4_01, got {m4_ctc_cer}"
    assert compute_cer(
        ref_m4_01,
        "कोड रिव्यू के बाद हमने फिक्स मेन ब्रांच में मर्ज किया",
        lang="hi",
    ) < 0.15

    assert compute_wer("Good morning everyone.", "good morning everyone", lang="en") == 0.0
    assert compute_wer("one two three four", "one two five four", lang="en") == pytest.approx(0.25)

    assert compute_cer("ठंडा पानी", "ठंडा पानी।", lang="hi") == 0.0
    assert compute_cer("abcd", "abxd", lang="en") == pytest.approx(0.25)

    assert compute_per("/ʈʰəɳɖaː/", "ʈʰəɳɖaː") == 0.0
    assert compute_target_ipa_per(["ʈʰəɳɖaː", "t̪aːzaː"], "tʃʰət̪pəɾʈʰəɳɖaːpaːniːt̪aːzaː") == 0.0
    assert compute_target_ipa_per(["ʈʰəɳɖaː"], "d̪əndaː") > 0.3


def test_script_hallucination_detector() -> None:
    assert detect_script_hallucination("شكراً لكم")["is_script_hallucination"] is True
    assert detect_script_hallucination("آج موسم با خود سوهانه های")["is_script_hallucination"] is True
    assert detect_script_hallucination("आज मौसम बहुत सुहाना है।")["is_script_hallucination"] is False
    assert detect_script_hallucination("Code review ke baad merge kar diya.")["is_script_hallucination"] is False


def test_silent_translation_detector() -> None:
    # Pure English translation of M3 Hindi -> must trigger.
    res_translated = detect_silent_translation(
        "The weather is very pleasant today, let us go for a walk in the garden this evening.",
        "आज मौसम बहुत सुहाना है, शाम को बाग में घूमने चलते हैं।",
        "M3_romanized_hindi",
        prompt_text="Aaj mausam bahut suhana hai, shaam ko baag mein ghoomne chalte hain.",
    )
    assert res_translated["is_silent_translation"] is True

    # Genuine Devanagari transcription -> must NOT trigger.
    res_dev = detect_silent_translation(
        "आज मौसम बहुत सुहाना है, शाम को बाग में घूमने चलते हैं।",
        "आज मौसम बहुत सुहाना है, शाम को बाग में घूमने चलते हैं।",
        "M3_romanized_hindi",
        prompt_text="Aaj mausam bahut suhana hai, shaam ko baag mein ghoomne chalte hain.",
    )
    assert res_dev["is_silent_translation"] is False

    # Romanized Hindi transcription (not translated into English) -> must NOT trigger.
    res_rom = detect_silent_translation(
        "Aaj mausam bahut suhana hai shaam ko baag mein ghoomne chalte hain",
        "आज मौसम बहुत सुहाना है, शाम को बाग में घूमने चलते हैं।",
        "M3_romanized_hindi",
        prompt_text="Aaj mausam bahut suhana hai, shaam ko baag mein ghoomne chalte hain.",
    )
    assert res_rom["is_silent_translation"] is False

    # English M1/R0 -> never applicable.
    res_en = detect_silent_translation(
        "The neighborhood library stays open until nine.",
        None,
        "R0_us_english_regression",
    )
    assert res_en["is_silent_translation"] is False


def test_dual_asr_policy_dispatch_and_ctc() -> None:
    calls: list[tuple[str, str | None, str]] = []

    class RecordingWhisper:
        def __init__(self, tag: str, output: str) -> None:
            self.tag = tag
            self.output = output

        def transcribe(
            self,
            audio: np.ndarray,
            sample_rate: int,
            *,
            language: str | None = None,
            task: str = "transcribe",
        ) -> str:
            calls.append((self.tag, language, task))
            return self.output

    class FixedCTC:
        def __init__(self, output: str) -> None:
            self.output = output

        def transcribe(self, audio: np.ndarray, sample_rate: int) -> str:
            return self.output

    prompts = load_dev_prompts(DEV_PROMPTS_PATH)
    m1_prompt = next(p for p in prompts if p.milestone == "M1_accent")
    m2_prompt = next(p for p in prompts if p.milestone == "M2_phonetics")
    m4_prompt = next(p for p in prompts if p.milestone == "M4_codeswitch")

    audio = np.zeros(24000, dtype=np.float32)

    ev_en = DualASREvaluator(
        whisper_v3=RecordingWhisper("v3", m1_prompt.text),
        whisper_hi=RecordingWhisper("hi", ""),
        ctc_ipa=FixedCTC(" ".join(m1_prompt.expected_ipa_targets)),
        ctc_hindi=FixedCTC(""),
    )
    out_m1 = ev_en.evaluate_utterance(m1_prompt, audio, 24000)
    assert out_m1["asr_policy"] == "english_whisper_v3"
    assert out_m1["whisper_en_wer"] == 0.0
    assert out_m1["whisper_hi_text"] is None
    assert ("v3", "en", "transcribe") in calls

    calls.clear()
    ev_hi = DualASREvaluator(
        whisper_v3=RecordingWhisper("v3", "شكراً لكم"),
        whisper_hi=RecordingWhisper("hi", m2_prompt.devanagari_ref or ""),
        ctc_ipa=FixedCTC(" ".join(m2_prompt.expected_ipa_targets)),
        ctc_hindi=FixedCTC("<s>" + (m2_prompt.devanagari_ref or "") + "<s>"),
    )
    out_m2 = ev_hi.evaluate_utterance(m2_prompt, audio, 24000)
    assert out_m2["asr_policy"] == "dual_asr_hi_plus_lm_free_ctc"
    assert out_m2["whisper_v3_hallucination"] is True
    assert out_m2["whisper_v3_devanagari_wer"] is None  # Excluded from averages on hallucination
    assert out_m2["whisper_hi_wer"] == 0.0
    assert out_m2["ctc_ipa_per"] == 0.0
    assert out_m2["ctc_hindi_cer"] == 0.0
    assert ("v3", "hi", "transcribe") in calls
    assert ("hi", "hi", "transcribe") in calls

    calls.clear()
    ev_m4 = DualASREvaluator(
        whisper_v3=RecordingWhisper("v3", m4_prompt.devanagari_ref or ""),
        whisper_hi=RecordingWhisper("hi", m4_prompt.devanagari_ref or ""),
        ctc_ipa=FixedCTC("meːn"),
        ctc_hindi=FixedCTC(m4_prompt.devanagari_ref or ""),
    )
    out_m4 = ev_m4.evaluate_utterance(m4_prompt, audio, 24000)
    assert out_m4["asr_policy"] == "dual_asr_hi_en_plus_lm_free_ctc"
    assert ("v3", "hi", "transcribe") in calls
    assert ("v3", "en", "transcribe") in calls
    assert ("hi", "hi", "transcribe") in calls


def test_ctc_phonological_metrics_and_rescore_cli() -> None:
    prompts = load_dev_prompts(DEV_PROMPTS_PATH)
    m1_08 = next(p for p in prompts if p.id == "M1_08")
    m1_04 = next(p for p in prompts if p.id == "M1_04")
    r0_01 = next(p for p in prompts if p.id == "R0_01")
    m2_01 = next(p for p in prompts if p.id == "M2_01")

    # US English flap in "water bottle" -> positive flap rate vs crisp Indian stops -> 0.0.
    us_flap = compute_ctc_phonological_metrics(
        m1_08, {"ctc_ipa_text": "k ʊ dʒ j uː p æ s ð ə w ɑː ɾ ɚ b ɑː ɾ ʊ l", "ctc_ipa_per": 0.49}
    )
    in_crisp = compute_ctc_phonological_metrics(
        m1_08, {"ctc_ipa_text": "k ʊ d j uː p aː s d̪ ə ʋ ɔː ʈ ə r b ɔ ʈ ə l", "ctc_ipa_per": 0.05}
    )
    assert us_flap["m1_us_flap_count"] == 2
    assert us_flap["m1_us_flap_rate"] > 0.5
    assert in_crisp["m1_us_flap_rate"] == 0.0

    # Diphthong retention vs Indian monophthongization.
    us_diph = compute_ctc_phonological_metrics(
        r0_01, {"ctc_ipa_text": "n eɪ b ɚ h ʊ d s t eɪ z oʊ p ə n θ ɚ z d eɪ", "ctc_ipa_per": 0.06}
    )
    in_mono = compute_ctc_phonological_metrics(
        m1_04, {"ctc_ipa_text": "ʈ r eː n f r ʌ m p uː n eː f ɔː ʈ iː", "ctc_ipa_per": 0.08}
    )
    assert us_diph["m1_diphthong_rate"] == pytest.approx(1.0)
    assert in_mono["m1_diphthong_rate"] == pytest.approx(0.0)

    # M2 targeted IPA PER surfaced on M2_phonetics only.
    m2_ph = compute_ctc_phonological_metrics(
        m2_01, {"ctc_ipa_text": "tʃ a t p a r θ a n d a", "ctc_ipa_per": 0.51}
    )
    assert m2_ph["m2_target_ipa_per"] == pytest.approx(0.51)
    assert m2_ph["m1_diphthong_rate"] is None

    # --rescore-dir CLI parsing works without --exp-id.
    parsed = _parse_args(["--rescore-dir", "runs/stage0_base"])
    assert parsed.rescore_dir == "runs/stage0_base"
    assert parsed.exp_id is None


# ---------------------------------------------------------------------------
# 3. Speaker Similarity
# ---------------------------------------------------------------------------


def test_speaker_cosine_similarity_and_embedders() -> None:
    assert cosine_similarity(np.array([1.0, 2.0]), np.array([2.0, 4.0])) == pytest.approx(1.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert cosine_similarity(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(-1.0)
    assert cosine_similarity(np.zeros(4), np.ones(4)) == 0.0

    sr = 24000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    voice_a = 0.25 * np.sin(2 * np.pi * 180 * t) + 0.15 * np.sin(2 * np.pi * 540 * t)
    voice_a_scaled = 0.5 * voice_a
    voice_b = 0.25 * np.sin(2 * np.pi * 1400 * t) + 0.2 * np.sin(2 * np.pi * 3200 * t)

    embedder = SpectralSpeakerEmbedder()
    ev = SpeakerSimilarityEvaluator(embedder=embedder)
    ev.set_reference_from_audios({"u1": (voice_a, sr)})

    same_res = ev.evaluate_utterance("u1", voice_a_scaled, sr)
    diff_res = ev.evaluate_utterance("u1", voice_b, sr)
    assert same_res["speaker_cosine_sim"] > 0.99
    assert diff_res["speaker_cosine_sim"] < same_res["speaker_cosine_sim"]

    # Injectable mock embedder.
    class MockEmbedder:
        backend_name = "mock_ve"

        def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
            return np.array([1.0, 0.0, 0.0], dtype=np.float64)

    mock_ev = SpeakerSimilarityEvaluator(
        embedder=MockEmbedder(),
        reference_embedding=np.array([1.0, 0.0, 0.0]),
    )
    assert mock_ev.evaluate_utterance("x", voice_a, sr)["speaker_cosine_sim"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. PSP Acoustic Diagnostics & Homograph Scoring
# ---------------------------------------------------------------------------


def _make_pulsed_signal(durations_ms: list[float], gap_ms: float = 90.0, sr: int = 24000) -> np.ndarray:
    chunks: list[np.ndarray] = []
    gap = np.zeros(int(sr * gap_ms / 1000.0), dtype=np.float64)
    chunks.append(gap)
    for dur in durations_ms:
        n = int(sr * dur / 1000.0)
        t = np.linspace(0, dur / 1000.0, n, endpoint=False)
        env = np.hanning(n)
        # Vocalic harmonic complex around 500 Hz + 1500 Hz
        sig = 0.4 * env * (np.sin(2 * np.pi * 500 * t) + 0.5 * np.sin(2 * np.pi * 1500 * t))
        chunks.append(sig)
        chunks.append(gap)
    return np.concatenate(chunks).astype(np.float32)


def test_psp_diagnostics_npvi_sanity_monophthong_and_aspiration() -> None:
    # Exact nPVI formula verification.
    assert npvi_from_durations([100.0, 100.0, 100.0, 100.0]) == pytest.approx(0.0)
    assert npvi_from_durations([40.0, 120.0, 40.0, 120.0]) == pytest.approx(100.0)

    sr = 24000
    # Syllable-timed (equal syllable widths) vs stress-timed (alternating short/long).
    syllable_timed_wav = _make_pulsed_signal([140, 140, 140, 140, 140, 140], sr=sr)
    stress_timed_wav = _make_pulsed_signal([70, 220, 70, 220, 70, 220], sr=sr)
    npvi_syl = compute_npvi(syllable_timed_wav, sr)
    npvi_str = compute_npvi(stress_timed_wav, sr)
    assert npvi_syl["syllable_count"] >= 4
    assert npvi_str["syllable_count"] >= 4
    assert npvi_syl["npvi"] < npvi_str["npvi"]

    # Audio sanity checks.
    assert compute_audio_sanity(syllable_timed_wav, sr)["sanity_ok"] is True
    assert compute_audio_sanity(np.zeros(sr, dtype=np.float32), sr)["is_silent"] is True
    clipped = np.ones(sr, dtype=np.float32)
    assert compute_audio_sanity(clipped, sr)["is_clipped"] is True
    assert compute_audio_sanity(clipped, sr)["sanity_ok"] is False

    # Monophthong steadiness: steady harmonics vs sweeping diphthong.
    t = np.linspace(0, 0.6, int(0.6 * sr), endpoint=False)
    env = np.hanning(t.size)
    monophthong = (0.3 * env * (np.sin(2 * np.pi * 450 * t) + 0.6 * np.sin(2 * np.pi * 2100 * t))).astype(np.float32)
    # Frequency-gliding diphthong (F1/F2 sweep)
    f1_phase = 2 * np.pi * np.cumsum(np.linspace(400, 750, t.size)) / sr
    f2_phase = 2 * np.pi * np.cumsum(np.linspace(1100, 2400, t.size)) / sr
    diphthong = (0.3 * env * (np.sin(f1_phase) + 0.6 * np.sin(f2_phase))).astype(np.float32)
    mono_res = compute_vowel_monophthong_proxy(monophthong, sr)
    diph_res = compute_vowel_monophthong_proxy(diphthong, sr)
    assert mono_res["monophthong_steadiness"] > diph_res["monophthong_steadiness"]

    # Aspiration proxy: HF noise burst post-closure vs LF-only onset.
    rng = np.random.default_rng(7)
    silence = np.zeros(int(0.1 * sr))
    t_burst = np.linspace(0, 0.05, int(0.05 * sr), endpoint=False)
    hf_burst = 0.35 * np.sin(2 * np.pi * 4500 * t_burst) + 0.2 * rng.normal(0, 0.4, t_burst.size)
    lf_burst = 0.35 * np.sin(2 * np.pi * 300 * t_burst)
    t_vowel = np.linspace(0, 0.25, int(0.25 * sr), endpoint=False)
    vowel = 0.25 * np.sin(2 * np.pi * 400 * t_vowel)
    asp_wav = np.concatenate([silence, hf_burst, vowel]).astype(np.float32)
    unasp_wav = np.concatenate([silence, lf_burst, vowel]).astype(np.float32)
    assert (
        compute_aspiration_proxy(asp_wav, sr)["aspiration_proxy_score"]
        > compute_aspiration_proxy(unasp_wav, sr)["aspiration_proxy_score"]
    )

    # Retroflexion proxy and combined PSP diagnostics produce finite scores.
    retro = compute_retroflexion_proxy(asp_wav, sr)
    assert 0.0 <= retro["retroflex_proxy_score"] <= 1.0
    full = compute_psp_diagnostics(syllable_timed_wav, sr)
    for key in (
        "duration_sec",
        "rms_dbfs",
        "clipping_rate",
        "retroflex_proxy_score",
        "aspiration_proxy_score",
        "monophthong_steadiness",
        "vowel_duration_ratio",
        "npvi",
    ):
        assert key in full and np.isfinite(full[key])


def test_homograph_disambiguation_scoring() -> None:
    prompts = load_dev_prompts(DEV_PROMPTS_PATH)
    m4_01 = next(p for p in prompts if p.id == "M4_01")  # main (en) -> मेन / meːn
    m4_02 = next(p for p in prompts if p.id == "M4_02")  # main (hi) -> मैं / mɛ̃ː

    r1_ok = score_homograph_utterance(
        m4_01,
        {
            "whisper_v3_text": "Code review के बाद fix को main branch में merge कर दिया",
            "whisper_hi_text": "कोड रिव्यू के बाद हमने फिक्स को मेन ब्रांच में मर्ज कर दिया",
            "ctc_hindi_text": "कोड रिव्यू के बाद मेन ब्रांच में मर्ज कर दिया",
            "ctc_ipa_text": "koːɖɾɪʋjuːmeːnbɾaːntʃmɛ̃ː",
        },
    )
    r2_ok = score_homograph_utterance(
        m4_02,
        {
            "whisper_v3_text": "आज शाम को मैं ऑफिस से सीधा एयरपोर्ट निकल जाऊंगा",
            "whisper_hi_text": "आज शाम को मैं ऑफिस से सीधा एयरपोर्ट के लिए निकल जाऊंगा",
            "ctc_hindi_text": "आज शाम को मैं ऑफिस से सीधा एयरपोर्ट",
            "ctc_ipa_text": "aːdʒʃaːmkoːmɛ̃ːɔːfɪsseːsiːd̪ʱaː",
        },
    )
    assert r1_ok is not None and r1_ok["homograph_correct"] is True
    assert r2_ok is not None and r2_ok["homograph_correct"] is True

    agg_ok = evaluate_homograph_pairs(
        [
            {"id": "M4_01", "homograph_result": r1_ok},
            {"id": "M4_02", "homograph_result": r2_ok},
        ]
    )
    assert agg_ok["homograph_utterance_accuracy"] == 1.0
    assert agg_ok["homograph_pair_accuracy"] == 1.0

    # Collapse Hindi 'main' to English /meːn/ (मेन) -> fails utterance & reciprocal pair.
    r2_bad = score_homograph_utterance(
        m4_02,
        {
            "whisper_v3_text": "Aaj shaam ko main office se",
            "whisper_hi_text": "आज शाम को मेन ऑफिस से सीधा एयरपोर्ट",
            "ctc_hindi_text": "आज शाम को मेन ऑफिस",
            "ctc_ipa_text": "aːdʒʃaːmkoːmeːnɔːfɪs",
        },
    )
    assert r2_bad is not None and r2_bad["homograph_correct"] is False
    agg_bad = evaluate_homograph_pairs(
        [
            {"id": "M4_01", "homograph_result": r1_ok},
            {"id": "M4_02", "homograph_result": r2_bad},
        ]
    )
    assert agg_bad["homograph_utterance_accuracy"] == pytest.approx(0.5)
    assert agg_bad["homograph_pair_accuracy"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 5. Deterministic Paired Bootstrap 95% CIs
# ---------------------------------------------------------------------------


def test_paired_bootstrap_determinism_and_alignment() -> None:
    vals = [0.10, 0.15, 0.20, 0.25, 0.30, 0.18, 0.22, 0.14]
    ci_a = bootstrap_ci(vals, n_resamples=2000, seed=42)
    ci_b = bootstrap_ci(vals, n_resamples=2000, seed=42)
    assert ci_a == ci_b
    assert ci_a["B"] == 2000 and ci_a["seed"] == 42
    assert ci_a["ci_low"] <= ci_a["mean"] <= ci_a["ci_high"]

    # Candidate consistently improves (reduces WER by ~0.15) over baseline.
    base = {f"U{i:02d}": 0.35 + 0.01 * i for i in range(12)}
    cand = {f"U{i:02d}": 0.20 + 0.01 * i for i in reversed(range(12))}  # scrambled order
    delta = paired_bootstrap_delta(cand, base, n_resamples=2000, seed=42)
    assert delta["n_paired"] == 12
    assert delta["delta_mean"] == pytest.approx(-0.15)
    assert delta["ci_high"] < 0.0
    assert delta["significant"] is True

    # Zero delta -> not significant.
    same = paired_bootstrap_delta(base, base, n_resamples=2000, seed=42)
    assert same["delta_mean"] == pytest.approx(0.0)
    assert same["significant"] is False


# ---------------------------------------------------------------------------
# 6. End-to-End run_eval_dev Dry Run (48 Utterances)
# ---------------------------------------------------------------------------


class _MockRunner:
    """Deterministic CPU mock runner matching PhonoCodeRunner.synthesize contract."""

    def __init__(self, freq_shift_hz: float = 0.0) -> None:
        self.freq_shift_hz = freq_shift_hz
        self.calls: list[dict[str, Any]] = []

    def synthesize(
        self,
        text: str,
        seed: int | None = None,
        audio_prompt_path: str | Path | None = None,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        self.calls.append(
            {"text": text, "seed": seed, "audio_prompt_path": audio_prompt_path}
        )
        sr = 24000
        # Deterministic short voiced waveform with 4 syllables (~0.8s)
        base_f = 420.0 + self.freq_shift_hz + (len(text) % 50)
        chunks = []
        gap = np.zeros(int(sr * 0.06), dtype=np.float64)
        chunks.append(gap)
        for k in range(4):
            dur = 0.10 + 0.02 * (k % 2)
            t = np.linspace(0, dur, int(sr * dur), endpoint=False)
            env = np.hanning(t.size)
            chunks.append(0.3 * env * (np.sin(2 * np.pi * base_f * t) + 0.4 * np.sin(2 * np.pi * 3 * base_f * t)))
            chunks.append(gap)
        wav = np.concatenate(chunks).astype(np.float32)
        return wav, sr, {
            "seed": seed,
            "official_wsp_compliant": audio_prompt_path is None,
        }


class _PromptAwareMockASR(DualASREvaluator):
    """Offline mock DualASREvaluator with controllable error rate for baseline vs candidate runs."""

    def __init__(self, *, degraded: bool = False) -> None:
        self.degraded = degraded

    def evaluate_utterance(
        self,
        prompt: Any,
        audio: np.ndarray,
        sample_rate: int,
    ) -> dict[str, Any]:
        # Delegate directly to real DualASREvaluator logic using prompt-specific mock transcribers.
        if prompt.milestone in {"M1_accent", "R0_us_english_regression"}:
            v3_out = (
                " ".join(prompt.text.split()[:-1] + ["wrongword"])
                if self.degraded
                else prompt.text
            )
            hi_out = ""
            ctc_hi_out = ""
            ipa_out = " ".join(prompt.expected_ipa_targets)
        else:
            dev_ref = prompt.devanagari_ref or ""
            if self.degraded:
                v3_out = "Today the weather is very pleasant and people are walking outside."
                hi_out = " ".join(dev_ref.split()[:-2]) if len(dev_ref.split()) > 2 else "गलत"
                ctc_hi_out = hi_out
                ipa_out = "d̪əndaː"
            else:
                v3_out = dev_ref
                hi_out = dev_ref
                ctc_hi_out = dev_ref
                ipa_out = " ".join(prompt.expected_ipa_targets)

        class _W:
            def __init__(self, out: str) -> None:
                self.out = out

            def transcribe(self, a: np.ndarray, sr: int, *, language: str | None = None, task: str = "transcribe") -> str:
                return self.out

        class _C:
            def __init__(self, out: str) -> None:
                self.out = out

            def transcribe(self, a: np.ndarray, sr: int) -> str:
                return self.out

        delegate = DualASREvaluator(
            whisper_v3=_W(v3_out),
            whisper_hi=_W(hi_out),
            ctc_ipa=_C(ipa_out),
            ctc_hindi=_C(ctc_hi_out),
        )
        return delegate.evaluate_utterance(prompt, audio, sample_rate)


def test_run_eval_dev_end_to_end_and_paired_baseline(tmp_path: Path) -> None:
    runs_root = tmp_path / "runs"

    # 1. Baseline dry run across all 48 utterances.
    base_runner = _MockRunner(freq_shift_hz=0.0)
    base_metrics = run_eval_dev(
        exp_id="base_zero",
        prompts_path=DEV_PROMPTS_PATH,
        output_root=runs_root,
        runner=base_runner,
        asr_evaluator=_PromptAwareMockASR(degraded=True),
        speaker_evaluator=SpeakerSimilarityEvaluator(embedder=SpectralSpeakerEmbedder()),
        bootstrap_b=2000,
        bootstrap_seed=42,
    )

    assert base_metrics["num_utterances"] == 48
    assert base_metrics["official_wsp_compliant"] is True
    assert base_metrics["audio_prompt_path"] is None
    assert all(call["audio_prompt_path"] is None for call in base_runner.calls)

    base_dir = runs_root / "base_zero"
    assert (base_dir / "metrics.json").is_file()
    assert (base_dir / "per_utterance.jsonl").is_file()
    wav_files = list((base_dir / "wavs").glob("*.wav"))
    assert len(wav_files) == 48

    # Verify WAV readability.
    sample_wav, sample_sr = load_wav(base_dir / "wavs" / "M4_01.wav")
    assert sample_sr == 24000 and sample_wav.size > 0

    # Verify all 5 milestones present in metrics.json.
    assert set(base_metrics["per_milestone"].keys()) == set(EXPECTED_MILESTONE_COUNTS.keys())
    for ms, expected_cnt in EXPECTED_MILESTONE_COUNTS.items():
        assert base_metrics["per_milestone"][ms]["count"] == expected_cnt

    # 2. Candidate run compared against baseline_metrics via paired bootstrap (B=2000, seed=42)
    #    and against base_wav_dir for speaker similarity.
    cand_runner = _MockRunner(freq_shift_hz=5.0)
    cand_metrics = run_eval_dev(
        exp_id="cand_wsp",
        prompts_path=DEV_PROMPTS_PATH,
        output_root=runs_root,
        runner=cand_runner,
        base_wav_dir=base_dir / "wavs",
        baseline_metrics_path=base_dir / "metrics.json",
        asr_evaluator=_PromptAwareMockASR(degraded=False),
        speaker_evaluator=SpeakerSimilarityEvaluator(embedder=SpectralSpeakerEmbedder()),
        bootstrap_b=2000,
        bootstrap_seed=42,
    )

    assert cand_metrics["overall"]["means"]["primary_wer"] == pytest.approx(0.0)
    assert cand_metrics["overall"]["means"]["ctc_ipa_per"] == pytest.approx(0.0)
    assert cand_metrics["overall"]["means"]["silent_translation_rate"] == pytest.approx(0.0)
    assert cand_metrics["homograph_disambiguation"]["num_homograph_pairs"] == 4
    assert cand_metrics["homograph_disambiguation"]["homograph_pair_accuracy"] == pytest.approx(1.0)
    assert cand_metrics["overall"]["means"]["speaker_cosine_sim"] > 0.90

    paired = cand_metrics["paired_bootstrap_vs_baseline"]
    assert paired is not None
    wer_delta = paired["overall"]["primary_wer"]
    assert wer_delta["n_paired"] == 48
    assert wer_delta["B"] == 2000
    assert wer_delta["seed"] == 42
    assert wer_delta["delta_mean"] < 0.0
    assert wer_delta["significant"] is True

    # 3. Pre-synthesized wav_dir mode works without a runner.
    rescore = run_eval_dev(
        exp_id="rescore_wavs",
        prompts_path=DEV_PROMPTS_PATH,
        output_root=runs_root,
        wav_dir=runs_root / "cand_wsp" / "wavs",
        asr_evaluator=_PromptAwareMockASR(degraded=False),
        speaker_evaluator=SpeakerSimilarityEvaluator(embedder=SpectralSpeakerEmbedder()),
        limit=6,
    )
    assert rescore["num_utterances"] == 6
    assert len(list((runs_root / "rescore_wavs" / "wavs").glob("*.wav"))) == 6
