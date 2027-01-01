# M1 listening review · Indian English

[Open the blind A/B/C comparison](index.html) · [Word and pitch measurements](DETAILS.md) · [Full metric tables](#paired-comparisons)

**Keep the short-lag T3 edit for listening review.** Its strongest result is a clearer stop in place of the American tap. M1 timing also becomes more even on average. The voice remains recognizable, with audible US vowel glides and some rushed syllables. The evidence supports a partial accent change.

The [listening page](index.html) shuffles the three recordings independently for each sentence. Compare the voices before revealing names. The letters stay fixed when you reveal or hide the labels. Save notes before closing or reloading the page. The saved file includes each sentence’s answer key.

## What changed

- **Stops.** The average M1 tap rate fell from 0.1873 to 0.0250, versus 0.1766 under matched random edits. The paired difference was −0.1623 against Stage 0 and −0.1516 against random. Both 95% intervals exclude zero. In the original stop screen (M1_03, 04, 08, 09 and 10), **6 of 8** baseline taps became aligned stops with a detectable burst, versus **0 of 8** under random edits. Five became /t/ and one /d/. Across [all ten M1 prompts](DETAILS.md#original-tap-positions), the same test found **8 of 10** conversions versus **1 of 10** for random. “Updated” and “quarterly” retained tap labels in the edited run.
- **Rhythm.** M1 nPVI fell from 52.93 to 47.05, versus 53.14 for random. This measures variation between neighboring syllable intervals estimated from the audio envelope. The difference against Stage 0 was −5.88 [−10.35, −1.56]. Against random it was −6.09 [−12.16, +0.49]. The evidence for a timing shift is stronger against Stage 0. The M1 pitch span held near 12.8 semitones and phrase endings fell more. R0 nPVI moved in the opposite direction.
- **Voice and intelligibility.** English WER was zero on all ten M1 and six R0 prompts. Speaker cosine averaged 0.948 on M1 and 0.959 on R0. The M1 score trails random by 0.013 [0.007, 0.017]. On a separate diagnostic sentence, “Her daughter put a bottle of water on the table”, the edit compressed “put” enough for Whisper to hear “puts”. The official English scores miss this weakness.
- **Side effects.** On the full 48-prompt evaluation, primary WER rose from **0.629 to 0.825 on M2** and **0.494 to 0.578 on M4**. The respective increases were 19.6 percentage points [9.2, 29.0] and 8.5 points [1.9, 15.8]. M3 changed from 0.681 to 0.671. Keep Stage 0 as the reference for subsequent work.

## Listening notes

| Prompt | What to listen for |
|---|---|
| M1_01 | The final speaker pauses after “everyone”. “Take” still glides, “open” was already fairly steady and “your” gains a glide. The diphthong rate rises from 0.25 to 0.40. |
| M1_04 | “Forty” has a more distinct stop in the final clip. The end of “arrived” is abrupt. “Train” retains its glide and “Pune” still sounds like “Poona”. The random clip keeps the tap but has a clearer final vowel in “Pune”. |
| M1_08 | “Water bottle” has two clearly separated stops in the final clip, versus quick taps in both references. The vowel in “water” is brief and the line is faster, 2.68 seconds against 3.00 in Stage 0. The /l/ in “ceiling” is light. |
| R0_01 | The speaker is recognizable and the library sentence remains fluent. Listen to the glide through “stays open”. |
| R0_03 | “Autumn” gains a stop. “Scattered” still has a tap. The /v/ in “leaves” remains audible. |
| R0_06 | The bakery sentence remains clear. There is still movement in “loaves”, with no audible breakup in the closing phrase. |

Across the other M1 lines, “Saturday” has a firmer stop, “vegetable vendors” sounds rushed and the syllables in “afternoon” run together. The full R0 set was intelligible with no audible vocoder breakup. These are listening impressions from this review, pending independent human judgment.

**Six additional sentences.** The [separate check after selection](DETAILS.md#six-additional-english-sentences) also showed fewer taps (0.028 final, 0.272 base, 0.300 random). In “The waiter put a metal kettle on the tray”, the opening sounds compressed. Whisper heard “the way to put”. This one sentence raised mean per-sentence English WER to 0.037, versus zero in both references. Speaker cosine averaged 0.912 against 0.936 for random. The edited “editor” and “meeting” have more distinct stops. The rhythm comparison changed order on this set, with lower nPVI for random than for the final edit.

## Why the vowel edits were left out

The M1 diphthong rate moved from 0.5521 to 0.5083, versus 0.6083 for random. Both paired intervals include zero. Only eight prompts have a usable denominator. The six comparable M1 FACE vowels actually showed more average formant movement than either reference at both measurement settings. “Metro” acquired a steadier /oː/ label, while “take” and “train” kept /eɪ/. The metric also counts unrelated vowels, so an extra glide in “your” can shift a sentence score.

The late T3 changes that suppressed a glide most strongly could change vowel identity. In different screens “wait” approached “wet” and “near” sounded like “nayr”. A substitution can remove a diphthong from the count without producing the intended vowel. S3Gen could reduce movement within a vowel while weakening neighboring sounds.

**Best combined comparison.** [Pair C](../EXPERIMENT_LOG.md) added six S3Gen feed-forward columns to the short-lag T3 edit (8,192 values total, L2 28.110109). On the same 16 English prompts it had zero WER, M1 tap 0.0268, diphthong 0.4938, nPVI 44.87 and speaker cosine 0.9495. The extra rate change involved “your” and “near”. Movement on six common FACE vowels decreased relative to T3 alone, but the comparison with its own random control depended on the formant ceiling. The /l/ in “ceiling” sounded weak and R0 nPVI rose to 56.31. The review uses the simpler T3-only checkpoint.

**IPA vocabulary.** Both **/eː/ (ID 51)** and **/ʈ/ (ID 213)** are present in the [loaded CTC recognizer’s vocabulary](../experiments/m1/ipa_vocabulary.json). Neither appeared as a standalone phone in the 55 paired English screens or in the final M1 and R0 results. Token availability does not guarantee reliable detection. A burst supports a released stop. It cannot establish tongue position, and we have no solid evidence for consistent retroflexion or FACE monophthongization.

## What the edit does

Five T3 feed-forward features responded strongly at taps in isolated contrasts. The script computes a unit direction from the difference between nine short-lag stop codes following /s/ and eight tap codes in the frozen speech readout, scaled by the final RMSNorm weights. It adds this direction to the selected output columns with signed gains. Block 22 uses column 1113 (+10), block 24 uses 2205 (−10) and block 25 uses 2257 (−10), 1117 (−10) and 1627 (−5). The last feature responded early, so it gets half the magnitude.

The standalone rebuild matched all 292 T3 tensors in the selected screen bit for bit. S3Gen, voice encoder, tokenizer and conditioning files retained the frozen hashes. Only 0.000643% of editable scalars changed. All three evaluations use the original prompts, seed 1337, exaggeration 0.5, CFG weight 0.5 and no audio prompt. This is one matched random draw on a development set used for model selection.

## English prompts

| Group | Checkpoint | WER | IPA PER | Diphthong rate | Tap rate | nPVI | Speaker cosine |
|---|---|---:|---:|---:|---:|---:|---:|
| M1 (10) | Stage 0 | 0.0000 | 0.4655 | 0.5521 | 0.1873 | 52.9339 | 1.0000 |
| M1 (10) | Final | 0.0000 | 0.4348 | 0.5083 | 0.0250 | 47.0520 | 0.9478 |
| M1 (10) | Random | 0.0000 | 0.4498 | 0.6083 | 0.1766 | 53.1387 | 0.9604 |
| R0 (6) | Stage 0 | 0.0000 | 0.1295 | 0.7083 | 0.1698 | 46.8279 | 1.0000 |
| R0 (6) | Final | 0.0000 | 0.1189 | 0.6944 | 0.0819 | 52.4722 | 0.9595 |
| R0 (6) | Random | 0.0000 | 0.1612 | 0.7222 | 0.1421 | 46.0381 | 0.9719 |

Rates use only prompts with a valid denominator. Speaker cosine is relative to the same prompt in Stage 0. The [word and pitch checks](DETAILS.md) show which sounds changed, where labels went missing and what happened on six new sentences.

## Verified perturbation

| Tensor | Changed | L2 | Random L2 | L∞ | Random L∞ |
|---|---:|---:|---:|---:|---:|
| `t3_cfg.safetensors / tfmr.layers.22.mlp.down_proj.weight` | 1,024 | 10.0000003 | 10.0000002 | 1.29129004 | 1.11381209 |
| `t3_cfg.safetensors / tfmr.layers.24.mlp.down_proj.weight` | 1,024 | 10.0000003 | 10.0000002 | 1.29129004 | 1.14246678 |
| `t3_cfg.safetensors / tfmr.layers.25.mlp.down_proj.weight` | 3,072 | 15.0000004 | 15.0000004 | 1.29129004 | 0.941739917 |

Overall 5,120 of 796,447,041 editable scalars changed. Total L2 20.615528663619 and control L2 20.615528652508. The [control metadata](../runs/m1_random_control/control_metadata.json) reports the per-layer floating-point error. Counts match exactly. The control randomizes the locations within each tensor as well as the directions.

## Paired comparisons

Each delta is final minus the indicated reference. Brackets show paired 95% bootstrap intervals over prompts (2,000 resamples, seed 42). Parentheses give valid pairs. Means use all valid values in each arm. A missing value is not zero. Multiple exploratory comparisons use the same development set.

Speaker similarity uses the frozen voice encoder and each prompt’s Stage 0 waveform. Stage 0 compares against itself. The IPA recognizer counts all relevant phones across the utterance. A lower rate alone cannot establish a retroflex closure or a steady vowel.

### M1_accent · 10

| Metric | Stage 0 | Final | Random | Δ vs Stage 0 | Δ vs random |
|---|---:|---:|---:|---:|---:|
| primary_wer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| primary_cer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| whisper_en_wer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| whisper_en_cer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| ctc_ipa_per | 0.4655 | 0.4348 | 0.4498 | -0.0307 [-0.0800, +0.0087] (10) | -0.0151 [-0.0700, +0.0300] (10) |
| m1_diphthong_rate | 0.5521 | 0.5083 | 0.6083 | -0.0437 [-0.1875, +0.0563] (8) | -0.1000 [-0.2500, +0.0333] (8) |
| m1_us_flap_rate | 0.1873 | 0.0250 | 0.1766 | -0.1623 [-0.3014, -0.0607] (10) | -0.1516 [-0.2961, -0.0411] (10) |
| speaker_cosine_sim | 1.0000 | 0.9478 | 0.9604 | -0.0522 [-0.0604, -0.0448] (10) | -0.0126 [-0.0172, -0.0072] (10) |
| npvi | 52.9339 | 47.0520 | 53.1387 | -5.8819 [-10.3457, -1.5575] (10) | -6.0866 [-12.1620, +0.4866] (10) |
| duration_sec | 3.3960 | 3.3120 | 3.3760 | -0.0840 [-0.2120, +0.0440] (10) | -0.0640 [-0.1720, +0.0320] (10) |
| rms_dbfs | -18.0762 | -18.2768 | -18.3889 | -0.2006 [-0.5981, +0.0960] (10) | +0.1121 [-0.2757, +0.4378] (10) |
| clipping_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| whisper_v3_hallucination_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| silent_translation_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| sanity_ok_rate | 1.0000 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |

### R0_us_english_regression · 6

| Metric | Stage 0 | Final | Random | Δ vs Stage 0 | Δ vs random |
|---|---:|---:|---:|---:|---:|
| primary_wer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |
| primary_cer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |
| whisper_en_wer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |
| whisper_en_cer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |
| ctc_ipa_per | 0.1295 | 0.1189 | 0.1612 | -0.0106 [-0.0556, +0.0238] (6) | -0.0423 [-0.0952, +0.0000] (6) |
| m1_diphthong_rate | 0.7083 | 0.6944 | 0.7222 | -0.0139 [-0.1667, +0.1250] (6) | -0.0278 [-0.2222, +0.1944] (6) |
| m1_us_flap_rate | 0.1698 | 0.0819 | 0.1421 | -0.0879 [-0.1556, -0.0268] (6) | -0.0601 [-0.1268, +0.0000] (6) |
| speaker_cosine_sim | 1.0000 | 0.9595 | 0.9719 | -0.0405 [-0.0465, -0.0349] (6) | -0.0124 [-0.0301, +0.0018] (6) |
| npvi | 46.8279 | 52.4722 | 46.0381 | +5.6443 [-5.6254, +20.0254] (6) | +6.4341 [-3.4607, +20.5088] (6) |
| duration_sec | 3.4467 | 3.4333 | 3.4400 | -0.0133 [-0.0800, +0.0467] (6) | -0.0067 [-0.0933, +0.0600] (6) |
| rms_dbfs | -17.9006 | -18.5504 | -18.0284 | -0.6498 [-1.1321, -0.1526] (6) | -0.5219 [-1.1081, -0.0092] (6) |
| clipping_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |
| whisper_v3_hallucination_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |
| silent_translation_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |
| sanity_ok_rate | 1.0000 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] (6) | +0.0000 [+0.0000, +0.0000] (6) |

### overall · 48

| Metric | Stage 0 | Final | Random | Δ vs Stage 0 | Δ vs random |
|---|---:|---:|---:|---:|---:|
| primary_wer | 0.3965 | 0.4562 | 0.4062 | +0.0596 [+0.0137, +0.1068] (48) | +0.0499 [+0.0020, +0.0997] (48) |
| primary_cer | 0.2915 | 0.3372 | 0.2755 | +0.0457 [+0.0064, +0.0888] (48) | +0.0618 [+0.0037, +0.1285] (48) |
| whisper_en_wer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (16) | +0.0000 [+0.0000, +0.0000] (16) |
| whisper_en_cer | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (16) | +0.0000 [+0.0000, +0.0000] (16) |
| whisper_v3_devanagari_wer | 0.7860 | 0.7904 | 0.7502 | +0.0044 [-0.0702, +0.0790] (32) | +0.0402 [-0.0172, +0.0965] (32) |
| whisper_v3_devanagari_cer | 0.4217 | 0.4317 | 0.3776 | +0.0101 [-0.0859, +0.1007] (32) | +0.0541 [-0.0095, +0.1246] (32) |
| whisper_hi_wer | 0.5948 | 0.6842 | 0.6093 | +0.0895 [+0.0205, +0.1541] (32) | +0.0749 [-0.0032, +0.1478] (32) |
| whisper_hi_cer | 0.4373 | 0.5059 | 0.4132 | +0.0686 [+0.0065, +0.1309] (32) | +0.0926 [-0.0028, +0.1858] (32) |
| ctc_ipa_per | 0.4542 | 0.4512 | 0.4459 | -0.0030 [-0.0233, +0.0168] (48) | +0.0053 [-0.0155, +0.0251] (48) |
| ctc_hindi_cer | 0.3985 | 0.4570 | 0.3905 | +0.0585 [+0.0089, +0.1123] (32) | +0.0665 [+0.0187, +0.1156] (32) |
| m1_diphthong_rate | 0.6190 | 0.5881 | 0.6571 | -0.0310 [-0.1250, +0.0500] (14) | -0.0690 [-0.1881, +0.0548] (14) |
| m1_us_flap_rate | 0.1807 | 0.0464 | 0.1636 | -0.1344 [-0.2238, -0.0622] (16) | -0.1173 [-0.2077, -0.0408] (16) |
| m2_target_ipa_per | 0.5154 | 0.5284 | 0.5132 | +0.0129 [-0.0273, +0.0555] (10) | +0.0151 [-0.0232, +0.0545] (10) |
| speaker_cosine_sim | 1.0000 | 0.9433 | 0.9534 | -0.0567 [-0.0633, -0.0508] (48) | -0.0101 [-0.0149, -0.0052] (48) |
| npvi | 49.1333 | 48.6184 | 48.5712 | -0.5149 [-3.8037, +3.0742] (48) | +0.0472 [-3.8507, +3.9932] (48) |
| duration_sec | 4.0783 | 3.9633 | 4.1125 | -0.1150 [-0.2200, -0.0166] (48) | -0.1492 [-0.2817, -0.0267] (48) |
| rms_dbfs | -17.8862 | -18.1441 | -17.9709 | -0.2578 [-0.4333, -0.0914] (48) | -0.1732 [-0.3549, +0.0176] (48) |
| clipping_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (48) | +0.0000 [+0.0000, +0.0000] (48) |
| whisper_v3_hallucination_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (48) | +0.0000 [+0.0000, +0.0000] (48) |
| silent_translation_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (48) | +0.0000 [+0.0000, +0.0000] (48) |
| sanity_ok_rate | 1.0000 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] (48) | +0.0000 [+0.0000, +0.0000] (48) |
| homograph_utterance_accuracy | 0.3750 | 0.3750 | 0.6250 | — | — |
| homograph_pair_accuracy | 0.0000 | 0.2500 | 0.2500 | — | — |
| m4_homograph_acc | 0.3750 | 0.3750 | 0.6250 | — | — |

### M2_phonetics · 10

| Metric | Stage 0 | Final | Random | Δ vs Stage 0 | Δ vs random |
|---|---:|---:|---:|---:|---:|
| primary_wer | 0.6294 | 0.8250 | 0.6797 | +0.1956 [+0.0917, +0.2900] (10) | +0.1453 [+0.0374, +0.2352] (10) |
| primary_cer | 0.5079 | 0.6672 | 0.4597 | +0.1593 [+0.0544, +0.2631] (10) | +0.2074 [+0.0445, +0.3558] (10) |
| whisper_v3_devanagari_wer | 0.7961 | 0.8706 | 0.8467 | +0.0745 [+0.0008, +0.1545] (10) | +0.0239 [-0.0824, +0.1182] (10) |
| whisper_v3_devanagari_cer | 0.3569 | 0.4613 | 0.3697 | +0.1044 [+0.0699, +0.1401] (10) | +0.0916 [+0.0354, +0.1499] (10) |
| whisper_hi_wer | 0.6294 | 0.8250 | 0.6797 | +0.1956 [+0.0917, +0.2900] (10) | +0.1453 [+0.0374, +0.2352] (10) |
| whisper_hi_cer | 0.5079 | 0.6672 | 0.4597 | +0.1593 [+0.0544, +0.2631] (10) | +0.2074 [+0.0445, +0.3558] (10) |
| ctc_ipa_per | 0.5154 | 0.5284 | 0.5132 | +0.0129 [-0.0273, +0.0555] (10) | +0.0151 [-0.0232, +0.0545] (10) |
| ctc_hindi_cer | 0.4145 | 0.4624 | 0.4013 | +0.0479 [-0.0260, +0.1162] (10) | +0.0611 [-0.0043, +0.1293] (10) |
| m2_target_ipa_per | 0.5154 | 0.5284 | 0.5132 | +0.0129 [-0.0273, +0.0555] (10) | +0.0151 [-0.0232, +0.0545] (10) |
| speaker_cosine_sim | 1.0000 | 0.9246 | 0.9410 | -0.0754 [-0.0904, -0.0606] (10) | -0.0164 [-0.0264, -0.0050] (10) |
| npvi | 49.0999 | 44.6676 | 45.7932 | -4.4324 [-12.6652, +4.3710] (10) | -1.1257 [-12.5333, +10.1166] (10) |
| duration_sec | 3.8760 | 3.6800 | 3.8960 | -0.1960 [-0.4960, +0.1200] (10) | -0.2160 [-0.4921, +0.0680] (10) |
| rms_dbfs | -18.0476 | -18.0680 | -17.8303 | -0.0204 [-0.3776, +0.3354] (10) | -0.2377 [-0.6444, +0.2185] (10) |
| clipping_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| whisper_v3_hallucination_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| silent_translation_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| sanity_ok_rate | 1.0000 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |

### M3_romanized_hindi · 10

| Metric | Stage 0 | Final | Random | Δ vs Stage 0 | Δ vs random |
|---|---:|---:|---:|---:|---:|
| primary_wer | 0.6814 | 0.6705 | 0.6658 | -0.0109 [-0.1623, +0.1295] (10) | +0.0047 [-0.1446, +0.1364] (10) |
| primary_cer | 0.5013 | 0.4813 | 0.4912 | -0.0199 [-0.1483, +0.1060] (10) | -0.0098 [-0.1930, +0.1686] (10) |
| whisper_v3_devanagari_wer | 0.6867 | 0.7280 | 0.6803 | +0.0413 [-0.1039, +0.1990] (10) | +0.0477 [-0.0526, +0.1543] (10) |
| whisper_v3_devanagari_cer | 0.2793 | 0.3207 | 0.2913 | +0.0414 [-0.0408, +0.1261] (10) | +0.0294 [-0.0248, +0.0936] (10) |
| whisper_hi_wer | 0.6814 | 0.6705 | 0.6658 | -0.0109 [-0.1623, +0.1295] (10) | +0.0047 [-0.1446, +0.1364] (10) |
| whisper_hi_cer | 0.5013 | 0.4813 | 0.4912 | -0.0199 [-0.1483, +0.1060] (10) | -0.0098 [-0.1930, +0.1686] (10) |
| ctc_ipa_per | 0.5832 | 0.5781 | 0.5617 | -0.0051 [-0.0307, +0.0210] (10) | +0.0164 [-0.0123, +0.0476] (10) |
| ctc_hindi_cer | 0.3955 | 0.4376 | 0.3961 | +0.0421 [-0.0285, +0.1201] (10) | +0.0415 [-0.0152, +0.0960] (10) |
| speaker_cosine_sim | 1.0000 | 0.9454 | 0.9501 | -0.0546 [-0.0659, -0.0439] (10) | -0.0047 [-0.0156, +0.0065] (10) |
| npvi | 46.6273 | 49.9671 | 47.6026 | +3.3398 [-4.2121, +12.2829] (10) | +2.3645 [-5.4932, +10.5213] (10) |
| duration_sec | 4.2040 | 4.0800 | 4.3520 | -0.1240 [-0.4080, +0.1521] (10) | -0.2720 [-0.6881, +0.1561] (10) |
| rms_dbfs | -17.6102 | -17.8932 | -17.8398 | -0.2829 [-0.6319, +0.1211] (10) | -0.0533 [-0.4462, +0.3506] (10) |
| clipping_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| whisper_v3_hallucination_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| silent_translation_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |
| sanity_ok_rate | 1.0000 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] (10) | +0.0000 [+0.0000, +0.0000] (10) |

### M4_codeswitch · 12

| Metric | Stage 0 | Final | Random | Δ vs Stage 0 | Δ vs random |
|---|---:|---:|---:|---:|---:|
| primary_wer | 0.4937 | 0.5783 | 0.5037 | +0.0847 [+0.0187, +0.1580] (12) | +0.0747 [-0.0552, +0.2004] (12) |
| primary_cer | 0.3252 | 0.3919 | 0.3095 | +0.0667 [+0.0029, +0.1307] (12) | +0.0824 [-0.0369, +0.1953] (12) |
| whisper_v3_devanagari_wer | 0.8604 | 0.7757 | 0.7282 | -0.0848 [-0.2092, +0.0442] (12) | +0.0475 [-0.0369, +0.1414] (12) |
| whisper_v3_devanagari_cer | 0.5942 | 0.4996 | 0.4563 | -0.0945 [-0.3051, +0.1414] (12) | +0.0434 [-0.1030, +0.2303] (12) |
| whisper_hi_wer | 0.4937 | 0.5783 | 0.5037 | +0.0847 [+0.0187, +0.1580] (12) | +0.0747 [-0.0552, +0.2004] (12) |
| whisper_hi_cer | 0.3252 | 0.3919 | 0.3095 | +0.0667 [+0.0029, +0.1307] (12) | +0.0824 [-0.0369, +0.1953] (12) |
| ctc_ipa_per | 0.4488 | 0.4610 | 0.4325 | +0.0122 [-0.0378, +0.0588] (12) | +0.0285 [-0.0128, +0.0685] (12) |
| ctc_hindi_cer | 0.3875 | 0.4686 | 0.3767 | +0.0811 [-0.0215, +0.1954] (12) | +0.0919 [-0.0097, +0.2033] (12) |
| speaker_cosine_sim | 1.0000 | 0.9451 | 0.9513 | -0.0549 [-0.0717, -0.0408] (12) | -0.0062 [-0.0171, +0.0024] (12) |
| npvi | 49.2349 | 50.1652 | 49.1536 | +0.9303 [-2.4736, +3.8842] (12) | +1.0116 [-1.7064, +3.9422] (12) |
| duration_sec | 5.0267 | 4.9100 | 5.0433 | -0.1167 [-0.3267, +0.0900] (12) | -0.1333 [-0.3767, +0.1667] (12) |
| rms_dbfs | -17.8163 | -18.1028 | -17.8200 | -0.2865 [-0.5994, +0.0569] (12) | -0.2828 [-0.5801, +0.0346] (12) |
| clipping_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (12) | +0.0000 [+0.0000, +0.0000] (12) |
| whisper_v3_hallucination_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (12) | +0.0000 [+0.0000, +0.0000] (12) |
| silent_translation_rate | 0.0000 | 0.0000 | 0.0000 | +0.0000 [+0.0000, +0.0000] (12) | +0.0000 [+0.0000, +0.0000] (12) |
| sanity_ok_rate | 1.0000 | 1.0000 | 1.0000 | +0.0000 [+0.0000, +0.0000] (12) | +0.0000 [+0.0000, +0.0000] (12) |
| homograph_utterance_accuracy | 0.3750 | 0.3750 | 0.6250 | — | — |
| homograph_pair_accuracy | 0.0000 | 0.2500 | 0.2500 | — | — |
| m4_homograph_acc | 0.3750 | 0.3750 | 0.6250 | — | — |

### Additional harness checks

| Metric | Stage 0 | Final | Random |
|---|---:|---:|---:|
| r0_ctc_ipa_per | 0.1295 | 0.1189 | 0.1612 |
| m1_ctc_ipa_per | 0.4655 | 0.4348 | 0.4498 |
| m2_target_ipa_per | 0.5154 | 0.5284 | 0.5132 |
| r0_m1_diphthong_rate | 0.7083 | 0.6944 | 0.7222 |
| m1_diphthong_rate | 0.5521 | 0.5083 | 0.6083 |
| r0_m1_us_flap_rate | 0.1698 | 0.0819 | 0.1421 |
| m1_us_flap_rate | 0.1873 | 0.0250 | 0.1766 |
| r0_separates_from_m1_m2_ipa | True | True | True |

## Prompt checks

Each cell lists Stage 0 / final / random.

| Prompt | English WER | Diphthong | Tap | nPVI | Speaker cosine |
|---|---|---|---|---|---|
| M1_01 | 0.0000 / 0.0000 / 0.0000 | 0.2500 / 0.4000 / 0.2000 | 0.0000 / 0.0000 / 0.0000 | 48.7595 / 46.6309 / 49.5530 | 1.0000 / 0.9589 / 0.9711 |
| M1_02 | 0.0000 / 0.0000 / 0.0000 | 1.0000 / 0.5000 / 1.0000 | 0.1429 / 0.0000 / 0.0000 | 56.1791 / 55.4083 / 57.2891 | 1.0000 / 0.9561 / 0.9746 |
| M1_03 | 0.0000 / 0.0000 / 0.0000 | 0.6667 / 0.6667 / 0.6667 | 0.1250 / 0.1250 / 0.1111 | 46.2502 / 49.8105 / 50.3745 | 1.0000 / 0.9572 / 0.9696 |
| M1_04 | 0.0000 / 0.0000 / 0.0000 | 0.5000 / 0.5000 / 0.6667 | 0.2000 / 0.0000 / 0.2500 | 44.8095 / 46.7692 / 45.3636 | 1.0000 / 0.9284 / 0.9416 |
| M1_05 | 0.0000 / 0.0000 / 0.0000 | — / — / — | 0.0000 / 0.0000 / 0.0000 | 58.6389 / 57.5475 / 43.9912 | 1.0000 / 0.9617 / 0.9760 |
| M1_06 | 0.0000 / 0.0000 / 0.0000 | 0.6667 / 0.6667 / 0.6667 | 0.0000 / 0.0000 / 0.0000 | 67.9459 / 49.3817 / 63.5305 | 1.0000 / 0.9526 / 0.9440 |
| M1_07 | 0.0000 / 0.0000 / 0.0000 | 1.0000 / 1.0000 / 1.0000 | 0.1667 / 0.0000 / 0.1667 | 44.3410 / 36.9760 / 53.2484 | 1.0000 / 0.9494 / 0.9579 |
| M1_08 | 0.0000 / 0.0000 / 0.0000 | — / — / — | 0.6667 / 0.0000 / 0.6667 | 61.9935 / 54.6138 / 57.4652 | 1.0000 / 0.9205 / 0.9445 |
| M1_09 | 0.0000 / 0.0000 / 0.0000 | 0.3333 / 0.3333 / 0.3333 | 0.2857 / 0.0000 / 0.2857 | 58.8148 / 45.5331 / 65.6758 | 1.0000 / 0.9519 / 0.9633 |
| M1_10 | 0.0000 / 0.0000 / 0.0000 | 0.0000 / 0.0000 / 0.3333 | 0.2857 / 0.1250 / 0.2857 | 41.6070 / 27.8496 / 44.8953 | 1.0000 / 0.9414 / 0.9614 |
| R0_01 | 0.0000 / 0.0000 / 0.0000 | 0.7500 / 1.0000 / 1.0000 | 0.0000 / 0.0000 / 0.0000 | 49.3238 / 52.2084 / 48.3291 | 1.0000 / 0.9628 / 0.9715 |
| R0_02 | 0.0000 / 0.0000 / 0.0000 | 0.3333 / 0.3333 / 0.6667 | 0.3333 / 0.1667 / 0.1667 | 49.6463 / 38.5412 / 46.9114 | 1.0000 / 0.9593 / 0.9602 |
| R0_03 | 0.0000 / 0.0000 / 0.0000 | 0.5000 / 0.5000 / 0.5000 | 0.4000 / 0.2000 / 0.4000 | 41.3587 / 49.6148 / 46.7665 | 1.0000 / 0.9475 / 0.9529 |
| R0_04 | 0.0000 / 0.0000 / 0.0000 | 0.6667 / 0.6667 / 0.6667 | 0.2857 / 0.1250 / 0.2857 | 49.1544 / 47.8042 / 49.1545 | 1.0000 / 0.9536 / 1.0000 |
| R0_05 | 0.0000 / 0.0000 / 0.0000 | 1.0000 / 0.6667 / 1.0000 | 0.0000 / 0.0000 / 0.0000 | 34.1587 / 73.7601 / 33.7812 | 1.0000 / 0.9630 / 0.9912 |
| R0_06 | 0.0000 / 0.0000 / 0.0000 | 1.0000 / 1.0000 / 0.5000 | 0.0000 / 0.0000 / 0.0000 | 57.3252 / 52.9044 / 51.2860 | 1.0000 / 0.9705 / 0.9555 |

## Additional acoustic checks

These are utterance-wide diagnostics from the harness. They also include vowels and consonants outside the targeted words. Counts sum across prompts. Other rows use the arithmetic mean of available measurements.

| Group | Metric | Stage 0 | Final | Random |
|---|---|---:|---:|---:|
| M1 | m1_us_flap_count | 10 | 2 | 9 |
| M1 | m1_coronal_stop_count | 47 | 56 | 48 |
| M1 | m1_diphthong_count | 10 | 11 | 13 |
| M1 | m1_monophthong_eo_count | 11 | 11 | 11 |
| M1 | monophthong_steadiness | 0.6725 | 0.6812 | 0.6783 |
| M1 | vowel_duration_ratio | 2.7073 | 2.9331 | 2.7232 |
| M1 | retroflex_proxy_score | 0.5311 | 0.5075 | 0.5585 |
| M1 | retroflex_burst_centroid_hz | 2943.9506 | 3034.6895 | 2827.8570 |
| M1 | retroflex_f3_f2_gap_hz | 865.8557 | 867.5649 | 869.0986 |
| M1 | retroflex_burst_count | 154 | 152 | 152 |
| M1 | aspiration_proxy_score | 0.3175 | 0.3270 | 0.2684 |
| M1 | aspiration_hf_energy_ratio | 0.1963 | 0.2014 | 0.1655 |
| M1 | aspiration_vot_proxy_ms | 9.2107 | 9.6099 | 7.8517 |
| M1 | syllable_count | 174 | 168 | 169 |
| M1 | voiced_nuclei_count | 139 | 136 | 140 |
| M1 | mean_syllable_dur_ms | 71.8426 | 69.3030 | 73.1801 |
| M1 | peak_abs | 0.8929 | 0.8804 | 0.9560 |
| M1 | rms | 0.1253 | 0.1223 | 0.1209 |
| M1 | is_silent | 0 | 0 | 0 |
| M1 | is_clipped | 0 | 0 | 0 |
| M1 | CTC /eɪ/ count | 8 | 8 | 9 |
| M1 | CTC /e/ count | 0 | 0 | 0 |
| M1 | CTC /eː/ count | 0 | 0 | 0 |
| M1 | CTC /oʊ/ count | 2 | 3 | 4 |
| M1 | CTC /o/ count | 0 | 0 | 0 |
| M1 | CTC /oː/ count | 11 | 11 | 11 |
| M1 | CTC /ɾ/ count | 10 | 2 | 9 |
| M1 | CTC /t/ count | 30 | 37 | 30 |
| M1 | CTC /ʈ/ count | 0 | 0 | 0 |
| M1 | CTC /d/ count | 17 | 19 | 18 |
| M1 | CTC /ɖ/ count | 0 | 0 | 0 |
| R0 | m1_us_flap_count | 6 | 3 | 5 |
| R0 | m1_coronal_stop_count | 31 | 35 | 32 |
| R0 | m1_diphthong_count | 13 | 12 | 13 |
| R0 | m1_monophthong_eo_count | 5 | 5 | 4 |
| R0 | monophthong_steadiness | 0.6576 | 0.6707 | 0.6613 |
| R0 | vowel_duration_ratio | 2.2948 | 2.5002 | 2.5163 |
| R0 | retroflex_proxy_score | 0.5783 | 0.5331 | 0.5580 |
| R0 | retroflex_burst_centroid_hz | 2740.8379 | 2903.9905 | 2757.1789 |
| R0 | retroflex_f3_f2_gap_hz | 873.0687 | 881.7904 | 905.3389 |
| R0 | retroflex_burst_count | 101 | 105 | 101 |
| R0 | aspiration_proxy_score | 0.2142 | 0.2338 | 0.2351 |
| R0 | aspiration_hf_energy_ratio | 0.1322 | 0.1457 | 0.1465 |
| R0 | aspiration_vot_proxy_ms | 6.2539 | 6.6387 | 6.6680 |
| R0 | syllable_count | 97 | 97 | 95 |
| R0 | voiced_nuclei_count | 83 | 87 | 85 |
| R0 | mean_syllable_dur_ms | 75.8257 | 72.1007 | 72.3857 |
| R0 | peak_abs | 0.9681 | 0.8947 | 0.9557 |
| R0 | rms | 0.1276 | 0.1185 | 0.1256 |
| R0 | is_silent | 0 | 0 | 0 |
| R0 | is_clipped | 0 | 0 | 0 |
| R0 | CTC /eɪ/ count | 10 | 10 | 10 |
| R0 | CTC /e/ count | 0 | 0 | 0 |
| R0 | CTC /eː/ count | 0 | 0 | 0 |
| R0 | CTC /oʊ/ count | 3 | 2 | 3 |
| R0 | CTC /o/ count | 0 | 0 | 0 |
| R0 | CTC /oː/ count | 5 | 5 | 4 |
| R0 | CTC /ɾ/ count | 6 | 3 | 5 |
| R0 | CTC /t/ count | 15 | 18 | 15 |
| R0 | CTC /ʈ/ count | 0 | 0 | 0 |
| R0 | CTC /d/ count | 16 | 17 | 17 |
| R0 | CTC /ɖ/ count | 0 | 0 | 0 |

## Evidence and reproduction

The [standalone edit](../edits/m1_accent/apply_m1.py) uses the original English checkpoint. See the [worker instructions](../experiments/m1/README.md) and [experiment log](../EXPERIMENT_LOG.md).

The [parameter report](../runs/m1_final/constraints.json), [script and immutable hashes](../runs/m1_final/audit.json), [independent reconstruction](../runs/m1_final/replication.json) and [random control report](../runs/m1_random_control/constraints.json) record what changed.

Full metrics including per-arm intervals are in [Stage 0](../runs/stage0_base/metrics.json), [final](../runs/m1_final/metrics.json) and [random](../runs/m1_random_control/metrics.json). The [paired control comparison](../runs/m1_final/vs_control.json) uses the same bootstrap settings. The [audio checksums](SHA256SUMS) cover all 18 review files.
