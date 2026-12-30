# PhonoCode Disjoint Development Suite (`data/dev_prompts.jsonl`)

This directory contains the 48-utterance development prompt suite used for iterative Weight-Space Programming (WSP) development, ablation studies, acoustic diagnostics, and milestone verification on **PhonoCode**.

## Strict Isolation from the Held-Out Set

- **Air-Gapped Held-Out Set:** `~/phonocode_heldout/` is strictly air-gapped. No agent, script, test, or workflow in this repository may ever read, list, inspect, or reference `~/phonocode_heldout/`.
- **Zero Benchmark Overlap:** `data/dev_prompts.jsonl` is 100% disjoint from the held-out evaluation suite and has zero lexical or paraphrase overlap with external demo prompts (specifically excluding the `"Hey Rishabh, kal ki meeting reschedule kar sakte hain? Mujhe thoda late ho jayega."` probe sentence).

## Milestone Breakdown (48 Utterances Total)

| Milestone | Count | Description | `devanagari_ref` |
| --- | ---: | --- | --- |
| `M1_accent` | 10 | Urban Indian English accent, monophthongs, retroflexion, and syllable-timed prosody | `null` |
| `M2_phonetics` | 10 | Targeted phonological contrasts in Romanized Hindi (retroflex vs. dental stops, voiced/voiceless aspiration, phonemic vowel length) | Devanagari string |
| `M3_romanized_hindi` | 10 | Full natural Romanized Hindi sentences written in strict 7-bit ASCII | Devanagari string |
| `M4_codeswitch` | 12 | Natural Hinglish code-switched sentences, including 4 explicit reciprocal homograph pairs (8 paired utterances) + 4 general Hinglish utterances | Mixed Devanagari string |
| `R0_us_english_regression` | 6 | Pure standard US English utterances guarding against English intelligibility or prosodic degradation | `null` |

## JSONL Schema

Every line in `data/dev_prompts.jsonl` is a JSON object containing **all 8 keys**:

- `id` (`str`): Stable utterance identifier (`M1_01`–`M1_10`, `M2_01`–`M2_10`, `M3_01`–`M3_10`, `M4_01`–`M4_12`, `R0_01`–`R0_06`).
- `milestone` (`str`): One of the 5 milestone names above.
- `text` (`str`): Input prompt passed directly to monolingual `ChatterboxTTS` (`EnTokenizer`). **Strictly 7-bit printable ASCII** (`0x20`–`0x7E`).
- `devanagari_ref` (`str | null`): Canonical Devanagari/mixed orthographic reference for `M2_phonetics`, `M3_romanized_hindi`, and `M4_codeswitch`; `null` for `M1_accent` and `R0_us_english_regression`.
- `target_phenomena` (`list[str]`): Phonological, prosodic, or code-switching phenomena exercised by the utterance.
- `expected_ipa_targets` (`list[str]`): Target IPA phone sequences scored by the LM-free CTC phoneme recognizer (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`).
- `homograph_pair` (`dict | null`): Populated on paired `M4_codeswitch` homograph utterances (`null` otherwise) with keys:
  - `pair_id`: Shared identifier linking the English-sense and Hindi-sense utterances.
  - `surface_form`: Exact shared lowercase ASCII spelling appearing in both utterances.
  - `sense_lang`: `"en"` or `"hi"`.
  - `partner_id`: Utterance `id` of the reciprocal partner in the opposite language sense.
  - `disambiguation_target`: Structured target dict (`devanagari`, `contrast_devanagari`, `ipa`, `contrast_ipa`, `en_token`, `gloss`) used to score acoustic + ASR disambiguation.
- `listening_cue` (`str`): Concise human auditory-review cue for manual WAV inspection.

## Reciprocal Homograph Pairs in `M4_codeswitch`

To ensure zero-gradient WSP resolves context-dependent English vs. Hindi pronunciation from surrounding tokens rather than static word memorization, `M4_codeswitch` includes **4 reciprocal homograph pairs (8 utterances)**:

| `pair_id` | Surface Form | English Sense (`en`) | Hindi Sense (`hi`) |
| --- | --- | --- | --- |
| `hg_main` | `main` | `M4_01`: *"main branch"* (`/meːn/`, मेन) | `M4_02`: *"main office se..."* (`/mɛ̃ː/`, मैं) |
| `hg_log` | `log` | `M4_03`: *"error log"* (`/lɔɡ/`, लॉग) | `M4_04`: *"kaafi log"* (`/loːɡ/`, लोग) |
| `hg_pal` | `pal` | `M4_05`: *"college pal"* (`/pæl/`, पैल) | `M4_06`: *"ek pal ruko"* (`/pəl/`, पल) |
| `hg_sun` | `sun` | `M4_07`: *"sun set"* (`/sʌn/`, सन) | `M4_08`: *"poori baat sun"* (`/sʊn/`, सुन) |

Both individual utterance disambiguation accuracy and strict **reciprocal pair accuracy** (both English and Hindi senses simultaneously correct) are computed by `eval/psp_diagnostics.py` and aggregated in `eval/eval_dev.py`.
